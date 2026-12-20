"""Rest / Stress / Activity classification from one Empatica E4 wrist recording.

One run() call processes one recording in five steps:

  1. input        sensor columns -> float64 arrays, rows in time order, faulty values repaired
  2. blocks       consecutive 10 s blocks from the first sample (the scoring unit)
  3. features     197 features per block from EDA, BVP, heart rate, inter-beat intervals and skin temperature
  4. model        XGBoost (ONNX) -> probabilities of Rest, Stress and Activity for every block
  5. decision     HMM smoothing of the probabilities -> one label per block, copied to every row of the block

No future data in the features
  Every feature of block b is computed only from samples recorded up to the end of block b:
  - windows are trailing (they end at the end of block b), never centred;
  - baselines (running minimum / maximum / percentile / rank, EMA) start at the first sample and only look back;
  - filters are causal (forward-only IIR), never zero-phase;
  - a heartbeat or skin conductance response needs a few samples after its peak to be measured, so it is
    counted in the block where it is confirmed (0.75 s / 5.25 s later), never in an earlier block.
  No protocol information is used either: no elapsed time, block index, phase order or phase duration.

Decision smoothing: hidden Markov model (hmm_decide)
  The model scores every block on its own, but a real state lasts minutes, so isolated label flips are almost
  always errors. The block probabilities are therefore smoothed with a 3-state HMM whose states are Rest, Stress
  and Activity: from one block to the next the state is kept with probability `stay` (0.9) and moves to each of
  the two other states with probability (1 - stay) / 2.
  - forward filter (causal): belief_b = normalise((belief_b-1 x T) * p_b) combines everything seen up to block b;
  - fixed-lag backward pass: the belief of block b is also weighted by the model probabilities of the next `lag`
    blocks (lag = 3, i.e. 30 s), so a single noisy block cannot switch the label;
  - label_b = argmax(belief_b x class_weight); the class weights (Rest 0.8, Stress 4.0, Activity 1.0) offset the
    rarity of Stress.
  This bounded 30 s delay is the only use of later data: the label of a block is final 30 s after the block ends.
  stay, lag and class_weight are read from the ONNX metadata; with lag = 0 the whole pipeline is strictly causal.

Faulty inputs (see sanitize_inputs and fill_empty_blocks; clean recordings are not changed)
  - temperature outside 20-42 C and HR outside 30-220 bpm -> last valid value of the same sensor;
  - no temperature at all -> 33 C; no HR at all -> HR computed from the inter-beat intervals;
  - blocks with rows but no sensor value -> label of the last block that had data.

Units: EDA uS (4 Hz), BVP a.u. (64 Hz), HR bpm (1 Hz), inter-beat interval s (events), temperature C (4 Hz).
Feature names: a suffix _10 / _30 / _60 / _120 / _180 / _300 is the trailing window in seconds.

Code layout
  constants              sensors, filters, the 197 feature names (one-line description each)
  block-series helpers   causal rolling statistics on series with one value per 10 s block
  fast paths             direct calls of the scipy / pandas kernels, checked against the public API at import
  input preparation      read_sensors, sanitize_inputs, Grid, Samples, Workspace
  feature families       eda_features, temperature_features, hr_features, bvp_features, ibi_features,
                         cross_features, rank_features
  build_features         runs the families and builds the model input matrix
  decision               hmm_decide, fill_empty_blocks
  WristStateClassifier            load_model (ONNX session and metadata) and run()

Dependencies: numpy, pandas, scipy, onnxruntime.
"""
from __future__ import annotations

import json
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import pandas as pd
from scipy import ndimage, signal

from competition_base_class import ADM_Base

Array = np.ndarray                        # numpy array (float64 unless stated otherwise)
FeatureDict = dict[str, Array]             # feature name -> one value per 10 s block

# ============================================================================ constants
SENSORS = ('BVP', 'EDA', 'HR', 'IBI_duration', 'Temperature')     # sensor columns used (IBI_dt is not needed)
LABELS = np.array(['Rest', 'Stress', 'Activity'])                   # class order of the model output
BLOCK_NS = 10_000_000_000                                           # block length: 10 s in nanoseconds
FS_BVP = 64.0                                                       # BVP sampling rate (Hz)
SLOW_HALF_LIFE = 30                                                 # half-life of the slow baseline: 30 blocks = 5 min
SOS_BVP = signal.butter(2, [0.5, 8.0], btype='bandpass', fs=FS_BVP, output='sos')       # pulse band 0.5-8 Hz
SOS_EDASYMP = signal.butter(2, [0.045, 0.25], btype='bandpass', fs=4.0, output='sos')    # sympathetic EDA band
# A peak's prominence is measured with wlen // 2 samples after it, so a peak is only known that much later:
SCR_CONFIRM = 21      # EDA samples (4 Hz): 5.25 s after a skin conductance response
BEAT_CONFIRM = 48     # BVP samples (64 Hz): 0.75 s after a heartbeat
HANN640 = np.hanning(640)                                           # spectral window for one 10 s block of BVP
SPEC_FREQS = np.fft.rfftfreq(1024, 1 / FS_BVP)[:129]                # frequencies 0-8 Hz of a 1024-point FFT
_RAMP = np.arange(1 << 18) * 1e-12                                  # tie-break ramp, see _tiebreak

# ============================================================================ the 197 model features
# Listed in training order (the ONNX metadata 'features' gives the column order the model expects).
# Every window ends at the end of the current block; 'running' = since the first sample of the recording;
# EMA = causal exponential moving average over blocks. A value that cannot be computed is NaN (the trees
# handle missing values).
BASE_FEATURES: tuple[str, ...] = (
    # --- EDA level (uS)
    'eda_mean_10',            # mean skin conductance over the current 10 s block
    'eda_std_10',             # SD of the EDA samples in the block
    'eda_mean_30',            # mean EDA over 30 s
    'eda_std_30',             # SD of EDA over 30 s
    'eda_mean_60',            # mean EDA over 60 s
    'eda_std_60',             # SD of EDA over 60 s
    'eda_d30',                # eda_mean_10 minus its value 30 s earlier (fast rise after a stressor)
    'eda_d60',                # eda_mean_30 minus its value 30 s earlier (change across the last minute)
    'eda_d180',               # eda_mean_30 minus its value 150 s earlier (~3 min tonic build-up)
    'eda_rel_min',            # eda_mean_30 minus its running minimum (above the person's calmest level)
    'eda_logratio_min',       # log((eda_mean_30 + 0.05) / (running min + 0.05)): gain-free version
    'eda_vs_slow',            # eda_mean_10 minus its 5 min half-life EMA (deviation from the recent baseline)
    'eda_logratio_slow',      # log((eda_mean_10 + 0.05) / (5 min EMA + 0.05))
    'eda_logratio_max',       # log((eda_mean_30 + 0.05) / (running max + 0.05)) <= 0 (distance below the peak)
    # --- EDA phasic (EDA - tonic; tonic = minimum of the last 8 s)
    'eda_phasic_mean_10',     # mean phasic EDA in the block (fast sweat bursts)
    'eda_phasic_std_10',      # SD of the phasic EDA in the block
    'eda_phasic_mean_60',     # mean phasic EDA over 60 s
    'eda_phasic_std_60',      # SD of the phasic EDA over 60 s
    # --- skin conductance responses (peaks of the causal 1 s mean EDA, counted when confirmed 5 s later)
    'scr_a_count_60',         # number of SCRs with prominence >= 0.01 uS in the last 60 s
    'scr_a_count_180',        # same over 3 min
    'scr_b_count_60',         # number of clear SCRs (>= 0.05 uS) in the last 60 s
    'scr_b_count_180',        # same over 3 min
    'scr_amp_sum_60',         # sum of the SCR prominences of the last 60 s (total response size)
    'scr_amp_rel_60',         # scr_amp_sum_60 / (eda_mean_30 + 0.05): response size relative to the level
    # --- skin temperature (C): vasoconstriction lowers it under stress, exercise heats it
    'temp_mean_10',           # mean skin temperature in the block
    'temp_std_30',            # SD of the temperature over 30 s
    'temp_d60',               # 30 s mean minus its value 30 s earlier
    'temp_d180',              # 30 s mean minus its value 150 s earlier (~3 min trend)
    'temp_vs_slow',           # temp_mean_10 minus its 5 min half-life EMA
    'temp_rel_max',           # 30 s mean minus its running maximum (cooling since the warmest point)
    # --- device heart rate (E4 HR, bpm)
    'hr_mean_10',             # mean HR in the block (cardiac load)
    'hr_mean_60',             # mean HR over 60 s
    'hr_std_30',              # SD of HR over 30 s
    'hr_std_60',              # SD of HR over 60 s
    'hr_d30',                 # hr_mean_10 minus its value 30 s earlier (fast onset: HR half-response ~20 s)
    'hr_d180',                # 30 s mean HR minus its value 150 s earlier (exercise ramp, recovery)
    'hr_rel_min',             # 30 s mean HR minus its running minimum (above the resting floor)
    'hr_vs_slow',             # hr_mean_10 minus its 5 min half-life EMA (reactivity)
    'hr_up_60',               # sum of the 1 Hz HR increases over 60 s (accelerations)
    'hr_down_60',             # sum of the 1 Hz HR decreases over 60 s (decelerations, vagal recovery)
    # --- BVP amplitude (band-pass 0.5-8 Hz, causal): motion inflates it, vasoconstriction lowers it
    'bvp_logsd_10',           # log SD of the filtered BVP in the block (pulse-band energy)
    'bvp_logsd_60',           # same over 60 s
    'bvp_logsd_vs_slow',      # bvp_logsd_10 minus its 5 min EMA
    'bvp_logsd_rel_min',      # bvp_logsd_10 minus the running minimum of the 30 s log SD
    'bvp_rough_rel',          # log(mean |raw BVP change| / filtered SD): high-frequency roughness = motion marker
    # --- BVP spectrum of the block (Hann window, 1024-point FFT)
    'bvp_spec_hr',            # dominant frequency in 0.6-3.5 Hz, in bpm (optical heart rate)
    'bvp_spec_peakfrac',      # power of that peak / power in 0.5-8 Hz (clean, peaked pulse)
    'bvp_spec_cardfrac',      # share of the power inside the cardiac band 0.6-3.5 Hz
    'bvp_spec_hf',            # share of the power above 3.5 Hz (motion content)
    'bvp_spec_entropy',       # spectral entropy in the cardiac band (irregular / noisy pulse)
    'bvp_spec_hr_med_60',     # mean of bvp_spec_hr over 60 s (empty blocks count as 0)
    'hr_minus_spec',          # device HR minus optical HR (device HR locking onto the pedalling cadence)
    # --- own beat detector on the BVP (beats counted when confirmed 0.75 s later; NN = 0.3-1.6 s, < 25 % jump)
    'beat_nn_frac_60',        # share of the beat intervals of the last 60 s that are NN (pulse regularity)
    'beat_ibi_mean_60',       # mean NN interval over 60 s (heart period)
    'beat_sdnn_60',           # SD of the NN intervals over 60 s (overall pulse-rate variability)
    'beat_rmssd_60',          # RMS of successive NN differences over 60 s (vagal tone)
    'beat_pnn50_60',          # share of successive NN differences > 50 ms over 60 s
    'beat_rmssd_rel',         # beat_rmssd_60 / beat_ibi_mean_60
    # --- inter-beat intervals delivered by the E4 (it rejects beats during wrist motion)
    'ibi_rate_60',            # E4 beats per second over 60 s (~0 in Activity, ~0.6 at rest: motion detector)
    'ibi_rate_10',            # E4 beats per second in the block
    'ibi_mean_60',            # mean E4 interval over 60 s
    'ibi_rmssd_60',           # RMSSD of truly consecutive E4 beats over 60 s (vagal tone)
    'ibi_cons_frac_60',       # share of E4 beats that directly follow another accepted beat (continuity)
    # --- data quality
    'grid_cov',               # rows in the block / 640 (partial blocks at the start, end, gaps)
    # --- more EDA
    'eda_tonic_mean_10',      # mean tonic EDA in the block (slow level without the responses)
    'eda_phasic_energy_60',   # mean squared phasic EDA over 60 s (total phasic activity)
    'eda_diff_energy_10',     # mean squared sample-to-sample EDA change in the block
    'scr_amp_mean_60',        # mean SCR prominence over 60 s (typical response size)
    'scr_rise_mean_60',       # mean SCR rise time (s, onset to peak) over 60 s (response shape)
    'eda_slope_60',           # least-squares slope of eda_mean_10 over 60 s
    # --- more E4 intervals (plausible 0.3-1.6 s)
    'ibi_mean_10',            # mean E4 interval in the block
    'ibi_sdnn_60',            # SD of the E4 intervals over 60 s
    'ibi_cv_60',              # ibi_sdnn_60 / mean interval
    'ibi_trend_60',           # mean interval over 60 s minus its value 60 s earlier (slowing / speeding)
    # --- more beat-detector HRV
    'beat_ibi_mean_10',       # mean NN interval in the block (heart period where the E4 drops beats)
    'beat_cv_60',             # beat_sdnn_60 / beat_ibi_mean_60
    'beat_trend_60',          # beat_ibi_mean_60 minus its value 60 s earlier
    'beat_pnn20_60',          # share of successive NN differences > 20 ms over 60 s
    'beat_entropy_60',        # entropy of the successive-difference histogram (25 ms bins) over 60 s
    # --- pulse morphology of every cycle (peak -> foot -> next peak)
    'pulse_logamp_10',        # mean log pulse amplitude in the block (vasoconstriction shrinks it)
    'pulse_amp_cv_60',        # coefficient of variation of the pulse amplitude over 60 s
    'pulse_rise_60',          # mean systolic rise time (s, foot to peak) over 60 s
    'pulse_rise_frac_60',     # mean rise time / cycle length over 60 s (best Activity vs Stress separator)
    'pulse_width_60',         # mean pulse area / amplitude over 60 s
    'pulse_logslope_60',      # mean log(amplitude / rise time) over 60 s (upstroke steepness)
    'pulse_area_rel_60',      # mean area / (amplitude x cycle length) over 60 s (shape-only fullness)
    'bvp_d1_rel_10',          # sqrt(1st-derivative energy / signal energy) in the block (waveform steepness)
    'bvp_d2_rel_10',          # sqrt(2nd-derivative energy / 1st-derivative energy) (curvature, notch, artefacts)
    # --- cross-signal coupling (1 Hz series)
    'hr_eda_corr_60',         # correlation HR / EDA over 60 s (stress moves them together)
    'hr_temp_corr_120',       # correlation HR / temperature over 2 min (exercise heats, stress cools)
    'eda_temp_corr_120',      # correlation EDA / temperature over 2 min
    'eda_per_hr_change',      # eda_d30 / (|hr_d30| + 1): EDA change per bpm (mental vs physical load)
)
# Load pack (sports-science training-load transforms) of 7 core series:
#   hr = hr_mean_10, eda = eda_mean_10 + 0.05, phasic = eda_phasic_mean_10, temp = temp_mean_10,
#   bvpamp = bvp_logsd_10, ibi = beat_ibi_mean_10, pamp = pulse_logamp_10.
#   <key>_ewm_acute  EMA with a 30 s half-life ("acute" level)
#   <key>_acwr       acute vs 5 min EMA ("chronic"): log ratio for hr / eda / phasic / ibi, difference otherwise
#   <key>_z_past     z-score against the mean and SD of the 18 PREVIOUS blocks (3 min), clipped to +-20
#   <key>_spike      robust z-score: (value - median) / (1.4826 MAD) of the 18 previous blocks, clipped to +-20
#   <key>_slope_120  least-squares slope over the last 2 min (per block)
PACK_KEYS = ('hr', 'eda', 'phasic', 'temp', 'bvpamp', 'ibi', 'pamp')
PACK_STATS = ('ewm_acute', 'acwr', 'z_past', 'spike', 'slope_120')
# Foster's monotony / strain over 60 s of hr, eda and phasic (same series as the load pack):
#   <key>_monotony_60  mean / SD (steady plateau vs fluctuating signal); <key>_strain_60  log(1 + |sum| x monotony)
MONOTONY_KEYS = ('hr', 'eda', 'phasic')
# Block deltas: <key>_d1 = value minus its value in the previous block (onset of a change)
DELTA_KEYS = ('hr_mean_10', 'eda_phasic_mean_10', 'eda_tonic_mean_10', 'beat_ibi_mean_10', 'pulse_logamp_10',
              'temp_mean_10', 'scr_a_count_60', 'bvp_logsd_10')
BASE_FEATURES += tuple(f'{k}_{s}' for k in PACK_KEYS for s in PACK_STATS)
BASE_FEATURES += tuple(f'{k}_{s}' for k in MONOTONY_KEYS for s in ('monotony_60', 'strain_60'))
BASE_FEATURES += (
    'eda_range_60',           # max - min EDA over 60 s
    'eda_tonic_slope_60',     # slope of eda_tonic_mean_10 over 60 s (tonic staircase)
    'eda_tonic_up_ratio_60',  # tonic rises / (rises + falls) over 60 s: 1 = only climbing
    'eda_tonic_time_corr_60', # correlation of the 1 Hz tonic EDA with time over 60 s (monotonic trend)
    'eda_dpos_frac_10',       # share of rising EDA samples in the block
    'eda_dmax_60',            # steepest EDA rise (uS/s) over 60 s
    'scr_recovery_60',        # mean SCR half-recovery time (s) of the recoveries seen in the last 60 s
    'hr_range_60',            # max - min HR over 60 s
    'ibi_valid_frac_60',      # E4 beats in 60 s / hr_mean_60: share of the expected beats the device kept
    'beat_meannn_120',        # mean NN interval over 2 min
    'beat_sdnn_120',          # SD of the NN intervals over 2 min
    'beat_sd2_120',           # Poincare SD2 over 2 min (long-term variability)
    'beat_stdhr_60',          # SD of the instantaneous heart rate (60 / NN) over 60 s
    'beat_valid_frac_60',     # NN beats in 60 s / hr_mean_60 (our detector keeps ~70 % in exercise, the E4 ~5 %)
    'pulse_amp_rmssd_60',     # RMS of the beat-to-beat change of the log pulse amplitude over 60 s
    'bvp_skew_10',            # skewness of the filtered BVP in the block (pulse shape / quality)
) + tuple(f'{k}_d1' for k in DELTA_KEYS)
PHYS_FEATURES = (
    'tvs_logpow_30',          # log power of EDA in 0.045-0.25 Hz over 30 s (EDASymp, sympathetic band)
    'tvs_logpow_60',          # same over 60 s
    'tvs_logpow_120',         # same over 2 min
    'tvs_rel_60',             # 60 s band power / squared EDA level (gain-free)
    'scr_adapt_60',           # SCR onsets above a person-adaptive threshold (3 x MAD of the previous 2 min), 60 s
    'scr_adapt_180',          # same over 3 min
    'temp_slope_60',          # temperature change over the last minute, C per minute
    'temp_slope_300',         # temperature change over the last 5 min, C per minute
)
# Person-relative features (causal, inside the recording; absolute levels do not transfer between people):
#   <key>_prank  percentile rank of the value among all blocks so far (ties = 1/2), shrunk to 0.5 (weight 6 blocks)
#   <key>_dp10   value minus its running 10th percentile (the person's own "floor")
RANK_KEYS = ('hr_mean_10', 'eda_mean_10', 'eda_tonic_mean_10', 'eda_phasic_mean_10', 'temp_mean_10',
             'beat_ibi_mean_10', 'ibi_mean_10', 'pulse_logamp_10', 'pulse_rise_frac_60', 'bvp_logsd_10',
             'bvp_rough_rel', 'scr_a_count_60', 'beat_rmssd_60', 'hr_std_60', 'eda_std_30')
# pamp_rel_med600 / hr_rel_med600: pulse_logamp_10 / hr_mean_10 minus their median over the last 10 min
MEDIAN_KEYS = (('pulse_logamp_10', 'pamp_rel_med600'), ('hr_mean_10', 'hr_rel_med600'))
RANK_FEATURES = (tuple(f'{k}_prank' for k in RANK_KEYS) + tuple(f'{k}_dp10' for k in RANK_KEYS)
                 + tuple(dst for _, dst in MEDIAN_KEYS))
FEATURES = BASE_FEATURES + PHYS_FEATURES + RANK_FEATURES             # 157 + 8 + 32 = 197


# ============================================================================ block-series helpers
# Block series are float arrays with one value per 10 s block (NaN = not available). The helpers work on the
# last axis, so several series can be processed at once as the rows of a 2-D array.
def _roll(v: Array, w: int) -> Array:
    """Causal sum over the last w blocks (current block included)."""
    c = np.cumsum(v, axis=-1)
    out = c.copy()
    out[..., w:] -= c[..., :-w]
    return out


def _lag(v: Array, k: int) -> Array:
    """Value k blocks earlier (NaN before the start)."""
    out = np.full_like(v, np.nan)
    if k < v.shape[-1]:
        out[..., k:] = v[..., :v.shape[-1] - k]
    return out


def _div(a: Array, b: Array | float) -> Array:
    """a / b with every non-finite result set to NaN."""
    r = a / b
    r[~np.isfinite(r)] = np.nan
    return r


def _ctx_mean_std(n: Array, s: Array, q: Array, w: int, min_n: int) -> tuple[Array, Array]:
    """Mean and std over the last w blocks from per-block counts n, sums s and sums of squares q."""
    N, S, Q = _roll(n, w), _roll(s, w), _roll(q, w)
    m = S / N
    sd = np.sqrt(np.maximum(Q / N - m * m, 0))
    m[N < min_n] = np.nan
    sd[N < max(min_n, 2)] = np.nan
    return m, sd


def _ctx_mean(n: Array, s: Array, w: int, min_n: int) -> Array:
    """Mean of events over the last w blocks (NaN with fewer than min_n events)."""
    N = _roll(n, w)
    return _div(_roll(s, w), np.where(N >= min_n, N, np.nan))


def _ema(v: Array, half_life: float) -> Array:
    """Causal exponential moving average over blocks, NaN-aware and bias-corrected at the start."""
    a = 1 - 0.5 ** (1 / half_life)
    m = np.isfinite(v)
    num = signal.lfilter([a], [1, a - 1], np.where(m, v, 0.0), axis=-1)
    den = signal.lfilter([a], [1, a - 1], m.astype(float), axis=-1)
    out = np.full(v.shape, np.nan)
    good = den > 1e-3
    out[good] = num[good] / den[good]
    return out


def _expanding_min(v: Array) -> Array:
    """Running minimum since the first block, ignoring NaN (NaN until the first finite value)."""
    out = np.minimum.accumulate(np.where(np.isfinite(v), v, np.inf))
    out[~np.isfinite(out)] = np.nan
    return out


def _expanding_max(v: Array) -> Array:
    """Running maximum since the first block, ignoring NaN (NaN until the first finite value)."""
    out = np.maximum.accumulate(np.where(np.isfinite(v), v, -np.inf))
    out[~np.isfinite(out)] = np.nan
    return out


def _roll_max(v: Array, w: int) -> Array:
    """Maximum over the last w blocks, NaN-aware."""
    f = np.where(np.isfinite(v), v, -np.inf)
    r = np.lib.stride_tricks.sliding_window_view(np.r_[np.full(w - 1, -np.inf), f], w).max(axis=1)
    r[~np.isfinite(r)] = np.nan
    return r


def _roll_min(v: Array, w: int) -> Array:
    """Minimum over the last w blocks, NaN-aware."""
    return -_roll_max(-v, w)


def _roll_slope(v: Array, k: int) -> Array:
    """Least-squares slope (per block) over the last k blocks, NaN-aware (>= 3 values)."""
    m = np.isfinite(v).astype(float)
    x = np.where(m > 0, v, 0.0)
    t = np.arange(v.shape[-1], dtype=float)
    n, st, sx = _roll(m, k), _roll(m * t, k), _roll(x, k)
    stt, stx = _roll(m * t * t, k), _roll(x * t, k)
    den = n * stt - st * st
    return _div(n * stx - st * sx, np.where((n >= 3) & (den > 1e-9), den, np.nan))


def _past_stats(v: Array, k: int) -> tuple[Array, Array]:
    """Mean and std of the k blocks BEFORE the current one (>= 3 values)."""
    m = np.isfinite(v)
    x = np.where(m, v, 0.0)
    n = _lag(_roll(m.astype(float), k), 1)
    s = _lag(_roll(x, k), 1)
    q = _lag(_roll(x * x, k), 1)
    n = np.where(n >= 3, n, np.nan)
    mean = _div(s, n)
    return mean, np.sqrt(np.maximum(_div(q, n) - mean * mean, 0))


def _past_median_mad(v: Array, k: int) -> tuple[Array, Array]:
    """Median and median absolute deviation of the k blocks BEFORE the current one (>= 3 values)."""
    pad = np.concatenate([np.full(v.shape[:-1] + (k,), np.nan), v[..., :-1]], axis=-1)
    win = np.lib.stride_tricks.sliding_window_view(pad, k, axis=-1)
    valid = np.isfinite(win)
    cnt = valid.sum(axis=-1)
    lo = np.clip((cnt - 1) // 2, 0, k - 1)[..., None]
    hi = np.clip(cnt // 2, 0, k - 1)[..., None]

    def median_of(vals: Array) -> Array:
        """Median of the valid values of every window (invalid entries are +inf and sort last)."""
        s = np.sort(vals, axis=-1)
        out = 0.5 * (np.take_along_axis(s, lo, -1)[..., 0] + np.take_along_axis(s, hi, -1)[..., 0])
        out[cnt < 3] = np.nan
        return out

    med = median_of(np.where(valid, win, np.inf))
    mad = median_of(np.where(valid, np.abs(win - med[..., None]), np.inf))
    return med, mad


def _roll_corr_at_blocks(a: Array, b: Array, w: int, size: int) -> Array:
    """Pearson correlation of two 1 Hz series over the w seconds ending at each block end (>= w / 2 s)."""
    m = np.isfinite(a) & np.isfinite(b)
    x, y = np.where(m, a, 0.0), np.where(m, b, 0.0)

    def cs(z: Array) -> Array:
        """Prefix sums with a leading 0, so the sum over seconds [i, j) is cs[j] - cs[i]."""
        return np.cumsum(np.r_[0.0, z])

    N, X, Y, XY, XX, YY = cs(m.astype(float)), cs(x), cs(y), cs(x * y), cs(x * x), cs(y * y)
    end = np.minimum((np.arange(size) + 1) * 10, len(a))
    start = np.maximum(end - w, 0)
    n = N[end] - N[start]
    sx, sy = X[end] - X[start], Y[end] - Y[start]
    nn = np.maximum(n, 1)
    cov = (XY[end] - XY[start]) - sx * sy / nn
    vx = (XX[end] - XX[start]) - sx * sx / nn
    vy = (YY[end] - YY[start]) - sy * sy / nn
    r = _div(cov, np.sqrt(np.maximum(vx * vy, 0)) + 1e-12)
    r[(n < w * 0.5) | (vx <= 1e-9) | (vy <= 1e-9)] = np.nan
    return np.clip(r, -1, 1)


# ---------------------------------------------------------------------------- fast paths
# Direct calls of the compiled kernels behind scipy.signal.find_peaks and pandas' rolling / expanding windows,
# without the per-call argument checks and Series wrapping. They are private APIs, so at import each one is
# compared with the public function on synthetic data (identical results required); if the import or the
# comparison fails, the public functions are used instead.
def _peaks_public(x: Array, distance: int, wlen: int) -> tuple[Array, Array, Array]:
    """Peaks of x at least `distance` samples apart, with their prominences (window wlen) and left bases."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        peaks, props = signal.find_peaks(x, distance=distance, prominence=0.0, wlen=wlen)
    return peaks, props['prominences'], props['left_bases']


def _window_public(kind: str, v: Array, w: int, minp: int) -> Array:
    """pandas expanding 10th percentile ('quantile10'), rolling median ('median') or rolling mean ('mean') of v
    over w values, with at least minp values."""
    s = pd.Series(v)
    if kind == 'quantile10':
        return s.expanding(min_periods=minp).quantile(0.10).to_numpy()
    if kind == 'median':
        return s.rolling(w, min_periods=minp).median().to_numpy()
    return s.rolling(w, min_periods=minp).mean().to_numpy()


try:
    from pandas._libs.window import aggregations as _window_agg  # type: ignore[attr-defined]
    from scipy.signal._peak_finding_utils import _local_maxima_1d, _peak_prominences, _select_by_peak_distance

    def _peaks_fast(x: Array, distance: int, wlen: int) -> tuple[Array, Array, Array]:
        """Peaks of find_peaks(x, distance=distance, wlen=wlen) before the prominence condition, with their
        prominences and left bases; the caller keeps the peaks with threshold <= prominence (as find_peaks)."""
        peaks = _local_maxima_1d(x)[0]
        peaks = peaks[_select_by_peak_distance(peaks, x[peaks], distance)]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            prom, left, _ = _peak_prominences(x, peaks, np.intp(wlen))
        return peaks, prom, left

    def _window_fast(kind: str, v: Array, w: int, minp: int) -> Array:
        """pandas' expanding 10th percentile (kind 'quantile10', w unused), rolling median or rolling mean."""
        end = np.arange(1, len(v) + 1, dtype=np.int64)
        if kind == 'quantile10':
            return _window_agg.roll_quantile(v, np.zeros(len(v), np.int64), end, minp, 0.10, 'linear')
        start = np.maximum(end - w, 0)
        if kind == 'median':
            return _window_agg.roll_median_c(v, start, end, minp)
        return _window_agg.roll_mean(v, start, end, minp)

    def _fast_paths_ok() -> bool:
        """True if the fast paths give exactly the public results on synthetic data with plateaus, NaN and ties."""
        rng = np.random.default_rng(12345)
        x = np.cumsum(rng.normal(size=4000))
        x[100:110] = x[100]                                             # a plateau
        for distance, wlen in ((19, 97), (4, 41)):
            if not all(np.array_equal(a, b) for a, b in zip(_peaks_fast(x, distance, wlen),
                                                            _peaks_public(x, distance, wlen))):
                return False
        v = rng.normal(size=300)
        v[rng.random(300) < 0.1] = np.nan
        v[:5] = np.nan
        v[50:60] = np.round(v[50:60])                                   # ties
        return all(np.array_equal(_window_fast(*a), _window_public(*a), equal_nan=True)
                   for a in (('quantile10', v, 0, 3), ('median', v, 60, 3), ('mean', v, 3, 1)))

    if not _fast_paths_ok():
        raise ImportError('fast path differs from the public API')
    _find_peaks, _window = _peaks_fast, _window_fast
except Exception:                                                       # other scipy / pandas build: public API
    _find_peaks, _window = _peaks_public, _window_public


def _tiebreak(x: Array, out: Array | None = None) -> Array:
    """x plus 1e-12 x sample index. find_peaks chooses between equal neighbouring peaks with a sort over the
    whole array, so the choice could depend on later samples; this tiny increasing ramp breaks such ties
    locally, which keeps the peak detection causal."""
    global _RAMP
    if len(_RAMP) < len(x):
        _RAMP = np.arange(len(x)) * 1e-12
    return np.add(x, _RAMP[:len(x)], out=out)


# ============================================================================ input preparation
def read_sensors(frame: pd.DataFrame, order: Array | None = None) -> dict[str, Array]:
    """Dict sensor name -> float64 array of that column, rows reordered by `order` when given.
    A missing column gives an all-NaN array, non-numeric values become NaN, a duplicated column name uses the
    first column. The input frame is never modified."""
    out = {}
    cols = set(frame.columns)
    for name in SENSORS:
        if name not in cols:
            out[name] = np.full(len(frame), np.nan)
            continue
        col = frame[name]
        if isinstance(col, pd.DataFrame):
            col = col.iloc[:, 0]
        try:
            a = col.to_numpy(dtype=np.float64, copy=False)
        except (TypeError, ValueError):
            a = pd.to_numeric(col, errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)
        out[name] = a if order is None else a[order]
    return out


VALID_RANGE = {'Temperature': (20.0, 42.0), 'HR': (30.0, 220.0)}     # C, bpm: values outside = sensor fault
TEMP_FALLBACK = 33.0                                                # C, typical wrist skin temperature


def sanitize_inputs(sig: dict[str, Samples], grid: Grid) -> None:
    """Repair faulty temperature and HR, in place on the dict of Samples (clean recordings are unchanged):
    1. samples outside VALID_RANGE take the last valid value of the same sensor (the first valid value if the
       sensor starts faulty), so the sampling positions are kept;
    2. no valid temperature at all -> constant TEMP_FALLBACK at 4 Hz;
    3. no valid HR at all -> HR = 60 / inter-beat interval (0.3-2.0 s), averaged per second, carried forward
       and averaged over the last 10 s (causal), written at 1 Hz."""
    for name, (lo, hi) in VALID_RANGE.items():
        s = sig[name]
        valid = (s.x >= lo) & (s.x <= hi)
        if valid.all():
            continue
        if not valid.any():
            sig[name] = Samples(np.full(len(grid.ticks), np.nan), grid)
            continue
        last = np.maximum.accumulate(np.where(valid, np.arange(len(valid)), -1))
        last[last < 0] = np.argmax(valid)
        s.x = s.x[last]                                                  # new array: the input is never modified
    if not len(sig['Temperature'].x):
        v = np.full(len(grid.ticks), np.nan)
        v[::16] = TEMP_FALLBACK
        sig['Temperature'] = Samples(v, grid)
    ibi = sig['IBI_duration']
    if not len(sig['HR'].x) and len(ibi.x) > 10:
        sel = (ibi.x > 0.3) & (ibi.x < 2.0)
        t0 = grid.ticks[0]
        n_sec = int(np.ceil((grid.ticks[-1] - t0) / 1e9 + 1))
        sec = (ibi.t[sel] - t0) // 1_000_000_000
        cnt = np.bincount(sec, minlength=n_sec)[:n_sec]
        hr_s = np.bincount(sec, weights=60.0 / ibi.x[sel], minlength=n_sec)[:n_sec] / np.maximum(cnt, 1)
        last = np.maximum.accumulate(np.where(cnt > 0, np.arange(n_sec), -1))
        hr_s = np.where(last >= 0, hr_s[np.maximum(last, 0)], np.nan)  # forward fill
        ok = np.isfinite(hr_s)
        k = _roll(ok.astype(float), 10)
        hr_s = np.where(k > 0, _roll(np.where(ok, hr_s, 0.0), 10) / np.maximum(k, 1), np.nan)
        pos = np.searchsorted(grid.ticks, t0 + np.arange(n_sec, dtype=np.int64) * 1_000_000_000)
        keep = pos < len(grid.ticks)
        v = np.full(len(grid.ticks), np.nan)
        v[pos[keep]] = hr_s[keep]
        sig['HR'] = Samples(v, grid)


# ============================================================================ block grid
class Grid:
    """10 s blocks from the first sample: block b covers [t0 + 10 b s, t0 + 10 (b + 1) s).
    ticks: row times (ns, sorted); size: number of blocks; starts: first row of every block (size + 1 entries);
    counts: rows per block; rb: block of every row."""
    __slots__ = ('ticks', 'size', 'starts', 'counts', 'rb')
    ticks: Array                               # int64 ns
    size: int
    starts: Array                              # int64
    counts: Array                              # int64
    rb: Array                                  # int64

    def __init__(self, ticks: Array, ws: Workspace) -> None:
        """Build the blocks from the sorted row times `ticks` (ns); ws is the Workspace holding `rb`."""
        t0 = ticks[0]
        self.ticks = ticks                                              # ns, sorted
        self.size = int((ticks[-1] - t0) // BLOCK_NS) + 1
        self.starts = np.searchsorted(ticks, t0 + np.arange(self.size + 1, dtype=np.int64) * BLOCK_NS)
        self.counts = np.diff(self.starts)                              # rows per block
        rb = ws.get('rb', len(ticks), np.int64)                         # block of each row
        rb.fill(0)
        np.add.at(rb, self.starts[1:-1], 1)                             # +1 at every block start
        self.rb = np.cumsum(rb, out=rb)


class Samples:
    """The finite samples of one sensor column: values x, block b and time t (ns) of every sample, number of
    samples per block n, first sample of every block (starts, size + 1 entries), and recording start t0."""
    __slots__ = ('x', 'b', 't', 't0', 'starts', 'n')
    x: Array                                   # float64 values
    b: Array                                   # int64 block of every sample
    t: Array                                   # int64 ns
    t0: int                                    # ns
    starts: Array                              # int64
    n: Array                                   # float64 samples per block

    def __init__(self, values: Array, grid: Grid) -> None:
        """Keep the finite entries of `values` (one per row of the grid)."""
        ok = np.isfinite(values)
        if ok.all():                                    # complete signal: no copy
            self.x, self.b, self.t, self.starts = values, grid.rb, grid.ticks, grid.starts
        else:                                           # sparse signal (EDA / temperature 4 Hz, HR 1 Hz, IBI)
            idx = np.flatnonzero(ok)
            self.x, self.b, self.t = values[idx], grid.rb[idx], grid.ticks[idx]
            self.starts = np.searchsorted(self.b, np.arange(grid.size + 1))
        self.n = np.diff(self.starts).astype(float)
        self.t0 = grid.ticks[0]

    def bsum(self, w: Array) -> Array:
        """Per-block sums of the per-sample weights w (np.bincount: exact sequential sums)."""
        return np.bincount(self.b, weights=w, minlength=len(self.n))

    def seg_sum(self, w: Array) -> Array:
        """Per-block sums of w for the dense 64 Hz BVP (np.add.reduceat over contiguous blocks, faster than
        bincount at this rate)."""
        out = np.zeros(len(self.n))
        ne = self.n > 0
        if ne.any():
            out[ne] = np.add.reduceat(w, self.starts[:-1][ne])
        return out

    def extrema(self, w: Array) -> tuple[Array, Array]:
        """Per-block minimum and maximum of w (NaN for an empty block)."""
        lo, hi = np.full(len(self.n), np.nan), np.full(len(self.n), np.nan)
        ne = self.n > 0
        if ne.any():
            lo[ne] = np.minimum.reduceat(w, self.starts[:-1][ne])
            hi[ne] = np.maximum.reduceat(w, self.starts[:-1][ne])
        return lo, hi

    def per_second(self, w: Array, n_sec: int) -> Array:
        """1 Hz grid: mean of w over each second from the first row (NaN for an empty second)."""
        sec = (self.t - self.t0) // 1_000_000_000
        c = np.bincount(sec, minlength=n_sec)[:n_sec].astype(float)
        s = np.bincount(sec, weights=w, minlength=n_sec)[:n_sec]
        out = np.full(n_sec, np.nan)
        out[c > 0] = s[c > 0] / c[c > 0]
        return out


class Workspace:
    """Reusable scratch arrays for sample-level computations (about 1 MB each at 64 Hz). Allocating new large
    arrays at every run() call costs time, so each buffer is created once and only grows. The contents are only
    valid inside one call."""

    def __init__(self) -> None:
        """Start with no buffer; buffers are created on first use by get()."""
        self._buf: dict[str, Array] = {}

    def get(self, name: str, shape: int | tuple[int, ...], dtype: npt.DTypeLike = np.float64) -> Array:
        """Array view of the requested shape and dtype on the buffer `name` (uninitialised values)."""
        shape = (shape,) if np.isscalar(shape) else tuple(shape)
        n = int(np.prod(shape))
        b = self._buf.get(name)
        if b is None or b.dtype != dtype or b.size < n:
            b = self._buf[name] = np.empty(n, dtype)
        return b[:n].reshape(shape)


def _nan(F: FeatureDict, names: Iterable[str], size: int) -> None:
    """Set the features `names` to NaN for every block (signal too short to compute them)."""
    for k in names:
        F[k] = np.full(size, np.nan)


# ============================================================================ EDA (4 Hz, uS)
def eda_features(F: FeatureDict, eda: Samples, size: int) -> None:
    """EDA features (written into F): skin conductance level and its changes, tonic / phasic split, skin
    conductance responses (SCR), sympathetic band power and SCR onsets above an adaptive threshold.
    tonic = minimum of the last 8 s (lower envelope), phasic = EDA - tonic. SCRs = peaks of the causal 1 s mean
    EDA with prominence >= 0.01 uS, counted in the block where they are confirmed (5.25 s later)."""
    x, b = eda.x, eda.b
    n, s, q = eda.n, eda.bsum(x), eda.bsum(x * x)                   # per-block count, sum, sum of squares
    # level: mean / SD over 10, 30, 60 s
    for w, tag in ((1, '10'), (3, '30'), (6, '60')):
        F[f'eda_mean_{tag}'], F[f'eda_std_{tag}'] = _ctx_mean_std(n, s, q, w, 2)
    m10, m30 = F['eda_mean_10'], F['eda_mean_30']
    # changes over 30 s, 1 min, ~3 min
    F['eda_d30'] = m10 - _lag(m10, 3)
    F['eda_d60'] = m30 - _lag(m30, 3)
    F['eda_d180'] = m30 - _lag(m30, 15)
    # level against running references (the person's own minimum, maximum and 5 min baseline); the log ratios
    # (+0.05 uS) cancel the conductance gain, which differs ~100x between people
    F['eda_rel_min'] = m30 - _expanding_min(m30)
    F['eda_logratio_min'] = np.log(_div(m30 + 0.05, _expanding_min(m30) + 0.05))
    slow = _ema(m10, SLOW_HALF_LIFE)
    F['eda_vs_slow'] = m10 - slow
    F['eda_logratio_slow'] = np.log(_div(m10 + 0.05, slow + 0.05))
    F['eda_logratio_max'] = np.log(_div(m30 + 0.05, _expanding_max(m30) + 0.05))
    F['eda_slope_60'] = _roll_slope(m10, 6)                         # uS per block over the last minute

    if len(x) < 8:
        _nan(F, ('eda_phasic_mean_10', 'eda_phasic_std_10', 'eda_phasic_mean_60', 'eda_phasic_std_60',
                 'scr_a_count_60', 'scr_a_count_180', 'scr_b_count_60', 'scr_b_count_180', 'scr_amp_sum_60',
                 'scr_amp_rel_60', 'eda_tonic_mean_10', 'eda_phasic_energy_60', 'eda_diff_energy_10',
                 'scr_amp_mean_60', 'scr_rise_mean_60'), size)
    else:
        # tonic / phasic
        tonic = ndimage.minimum_filter1d(x, 32, mode='nearest', origin=15)    # min of the last 32 samples (8 s)
        phasic = x - tonic
        ps, pq = eda.bsum(phasic), eda.bsum(phasic * phasic)
        for w, tag in ((1, '10'), (6, '60')):
            F[f'eda_phasic_mean_{tag}'], F[f'eda_phasic_std_{tag}'] = _ctx_mean_std(n, ps, pq, w, 2)
        N6 = _roll(n, 6)
        F['eda_phasic_energy_60'] = _div(_roll(pq, 6), np.where(N6 > 0, N6, np.nan))   # mean squared phasic, 60 s
        ts = eda.bsum(tonic)
        F['eda_tonic_mean_10'] = _div(ts, np.where(n > 0, n, np.nan))
        de = np.diff(x, prepend=x[0])                                         # uS per sample
        F['eda_diff_energy_10'] = _div(eda.bsum(de * de), np.where(n > 0, n, np.nan))  # fast changes in the block
        # SCRs
        sm = np.convolve(x, np.ones(4) / 4, mode='full')[:len(x)]             # causal 1 s mean
        peaks, amp, left = _find_peaks(_tiebreak(sm), 4, 41)
        conf = (0.01 <= amp) & (peaks + SCR_CONFIRM < len(sm))                 # prominence >= 0.01 uS, confirmed
        peaks, amp, left = peaks[conf], amp[conf], left[conf]
        pk_blk = b[peaks + SCR_CONFIRM]                                        # block of confirmation
        # SCR counts over 1 / 3 min: 'a' = all responses (>= 0.01 uS), 'b' = clear responses (>= 0.05 uS)
        for thr, tag in ((0.01, 'a'), (0.05, 'b')):
            cnt = np.bincount(pk_blk[amp >= thr], minlength=size).astype(float)
            F[f'scr_{tag}_count_60'], F[f'scr_{tag}_count_180'] = _roll(cnt, 6), _roll(cnt, 18)
        amp_sum = np.bincount(pk_blk, weights=amp, minlength=size)
        F['scr_amp_sum_60'] = _roll(amp_sum, 6)                                # total response size, 60 s
        F['scr_amp_rel_60'] = _div(F['scr_amp_sum_60'], m30 + 0.05)            # ... relative to the level
        if len(peaks):
            c6 = _roll(np.bincount(pk_blk, minlength=size).astype(float), 6)
            c6 = np.where(c6 > 0, c6, np.nan)
            rise = np.clip((peaks - left) / 4.0, 0, 10)                       # s from onset to peak
            F['scr_amp_mean_60'] = _div(_roll(amp_sum, 6), c6)
            F['scr_rise_mean_60'] = _div(_roll(np.bincount(pk_blk, weights=rise, minlength=size), 6), c6)
        else:
            _nan(F, ('scr_amp_mean_60', 'scr_rise_mean_60'), size)

    # reactivity (needs > 10 s of EDA)
    if len(x) <= 40:
        _nan(F, ('eda_range_60', 'eda_tonic_slope_60', 'eda_tonic_up_ratio_60', 'eda_tonic_time_corr_60',
                 'eda_dpos_frac_10', 'eda_dmax_60', 'scr_recovery_60'), size)
    else:
        lo, hi = eda.extrema(x)
        F['eda_range_60'] = _roll_max(hi, 6) - _roll_min(lo, 6)               # max - min over 60 s
        F['eda_tonic_slope_60'] = _roll_slope(F['eda_tonic_mean_10'], 6)
        # is the tonic level climbing steadily (staircase under repeated stressors)?
        dt = np.diff(tonic, prepend=tonic[0])
        up = _roll(eda.bsum(np.maximum(dt, 0)), 6)
        down = _roll(eda.bsum(np.maximum(-dt, 0)), 6)
        F['eda_tonic_up_ratio_60'] = _div(up, up + down + 1e-9)               # 1 = only rising, 0 = only falling
        ton_s = eda.per_second(tonic, size * 10)
        F['eda_tonic_time_corr_60'] = _roll_corr_at_blocks(ton_s, np.arange(size * 10, dtype=float), 60, size)
        de4 = de * 4.0                                                         # uS / s
        F['eda_dpos_frac_10'] = _div(eda.bsum((de4 > 0).astype(float)), np.where(n > 0, n, np.nan))  # rising share
        F['eda_dmax_60'] = _roll_max(eda.extrema(de4)[1], 6)                  # steepest rise over 60 s
        # SCR half-recovery time, known only once the recovery happened -> assigned to that block
        if len(peaks):
            look = np.arange(1, 33)
            idx = np.minimum(peaks[:, None] + look[None, :], len(sm) - 1)
            below = sm[idx] <= (sm[peaks] - amp / 2)[:, None]
            k = np.argmax(below, axis=1) + 1
            rec_idx = np.maximum(peaks + k, peaks + SCR_CONFIRM)
            has = below.any(axis=1) & (rec_idx < len(sm))                     # recovery observed in the data
            rb_rec = b[rec_idx[has]]
            c = _roll(np.bincount(rb_rec, minlength=size).astype(float), 6)
            F['scr_recovery_60'] = _div(_roll(np.bincount(rb_rec, weights=(k / 4.0)[has], minlength=size), 6),
                                        np.where(c > 0, c, np.nan))
        else:
            F['scr_recovery_60'] = np.full(size, np.nan)

    # sympathetic band power (0.045-0.25 Hz, Posada-Quintero 2016) and adaptive-threshold SCR onsets
    if len(x) < 40:
        _nan(F, PHYS_FEATURES[:6], size)
        return
    bp = signal.sosfilt(SOS_EDASYMP, x - x[0])                                # causal band-pass 0.045-0.25 Hz
    sp = eda.bsum(bp ** 2)                                                    # band power per block
    for w, tag in ((3, '30'), (6, '60'), (12, '120')):
        nw = _roll(n, w)
        pw = np.divide(_roll(sp, w), nw, out=np.full(size, np.nan), where=nw > 0)
        F[f'tvs_logpow_{tag}'] = np.log(pw + 1e-10)
        if tag == '60':
            lvl = np.divide(_roll(s, w), nw, out=np.full(size, np.nan), where=nw > 0)
            F['tvs_rel_60'] = np.log(pw / (lvl ** 2 + 1e-6) + 1e-10)
    es = signal.lfilter(np.ones(3) / 3, [1.0], x)                             # causal 0.75 s mean
    d = np.diff(es, prepend=es[0])                                            # smoothed EDA derivative
    th = np.repeat(_adaptive_thresholds(d, eda.starts, size), eda.n.astype(np.int64))
    cross = (d >= th) & (np.r_[np.inf, d[:-1]] < th)                          # upward threshold crossing
    cnt = np.bincount(b[cross], minlength=size).astype(float)
    F['scr_adapt_60'], F['scr_adapt_180'] = _roll(cnt, 6), _roll(cnt, 18)


def _adaptive_thresholds(d: Array, starts: Array, size: int) -> Array:
    """SCR onset threshold of every block: 3 x 1.4826 x MAD of the smoothed EDA derivative d over the 12
    previous blocks (>= 20 samples), at least 0.002 uS; 0.005 uS while the history is shorter.
    Blocks with a full 2 min history share one window length (np.partition); the others (start of the
    recording, gaps) use a NaN-padded sort. Both give the exact median."""
    blk = np.arange(size)
    lo_i = starts[np.maximum(blk - 12, 0)]
    lens = starts[blk] - lo_i
    thr = np.full(size, 0.005)
    ok = lens >= 20
    if not ok.any():
        return thr
    L = int(lens.max())
    full = lens == L
    W = np.lib.stride_tricks.sliding_window_view(d, L)[lo_i[full]]
    med = _row_median(W)
    thr[full] = np.maximum(0.002, 3 * 1.4826 * _row_median(np.abs(W - med[:, None])))
    short = ok & ~full
    if short.any():
        n_ = lens[short]
        cols = np.arange(n_.max())
        valid = cols[None, :] < n_[:, None]
        W = np.where(valid, d[np.minimum(lo_i[short][:, None] + cols[None, :], len(d) - 1)], np.nan)
        med = _padded_median(W, n_)
        thr[short] = np.maximum(0.002, 3 * 1.4826 * _padded_median(np.abs(W - med[:, None]), n_))
    return thr


def _row_median(W: Array) -> Array:
    """Exact median of every row of W (np.partition instead of a full sort)."""
    hi = W.shape[1] // 2
    P = np.partition(W, hi, axis=1)
    upper = P[:, hi]
    lower = P[:, :hi].max(axis=1) if W.shape[1] % 2 == 0 else upper
    return (lower + upper) / 2


def _padded_median(W: Array, n: Array) -> Array:
    """Median of the first n[i] values of every row of a NaN-padded matrix (NaN sorts last)."""
    s = np.sort(W, axis=1)
    r = np.arange(len(n))
    return (s[r, (n - 1) // 2] + s[r, n // 2]) / 2


# ================================================ BVP (64 Hz): amplitude, spectrum, beats, pulse shape
BVP_FEATURES = ('bvp_logsd_10', 'bvp_logsd_60', 'bvp_logsd_vs_slow', 'bvp_logsd_rel_min', 'bvp_rough_rel',
                'bvp_spec_hr', 'bvp_spec_peakfrac', 'bvp_spec_cardfrac', 'bvp_spec_hf', 'bvp_spec_entropy',
                'bvp_spec_hr_med_60', 'hr_minus_spec', 'beat_nn_frac_60', 'beat_ibi_mean_60', 'beat_sdnn_60',
                'beat_rmssd_60', 'beat_pnn50_60', 'beat_rmssd_rel')
BEAT_FEATURES = ('beat_ibi_mean_10', 'beat_cv_60', 'beat_trend_60', 'beat_pnn20_60', 'beat_entropy_60',
                 'pulse_logamp_10', 'pulse_amp_cv_60', 'pulse_rise_60', 'pulse_rise_frac_60', 'pulse_width_60',
                 'pulse_logslope_60', 'pulse_area_rel_60', 'bvp_d1_rel_10', 'bvp_d2_rel_10',
                 'beat_meannn_120', 'beat_sdnn_120', 'beat_sd2_120', 'beat_stdhr_60', 'beat_valid_frac_60',
                 'pulse_amp_rmssd_60', 'bvp_skew_10')


def bvp_features(F: FeatureDict, bvp: Samples, grid: Grid, ws: Workspace) -> None:
    """BVP features (written into F) from the band-passed signal (0.5-8 Hz, causal filter): pulse-band energy,
    roughness of the raw signal, spectrum of every block, heartbeats -> pulse-rate variability, shape of every
    pulse (amplitude, rise time, width, area), derivatives and skewness.
    A heartbeat is counted in the block where it is confirmed (0.75 s later). ws holds the scratch arrays."""
    size = grid.size
    if len(bvp.x) <= 64:
        _nan(F, BVP_FEATURES + BEAT_FEATURES, size)
        return
    bx, n = bvp.x, bvp.n
    work = ws.get('work', len(bx))                                      # scratch for sample-level products
    bf = signal.sosfilt(SOS_BVP, np.subtract(bx, bx[0], out=work))
    s, q = bvp.seg_sum(bf), bvp.seg_sum(np.multiply(bf, bf, out=work))
    _, sd10 = _ctx_mean_std(n, s, q, 1, 64)
    _, sd30 = _ctx_mean_std(n, s, q, 3, 64)
    _, sd60 = _ctx_mean_std(n, s, q, 6, 64)
    logsd10 = np.log(sd10 + 1e-3)
    F['bvp_logsd_10'], F['bvp_logsd_60'] = logsd10, np.log(sd60 + 1e-3)
    F['bvp_logsd_vs_slow'] = logsd10 - _ema(logsd10, SLOW_HALF_LIFE)
    F['bvp_logsd_rel_min'] = logsd10 - _expanding_min(np.log(sd30 + 1e-3))
    work[0] = 0.0
    np.subtract(bx[1:], bx[:-1], out=work[1:])                          # raw sample-to-sample changes
    rough = bvp.seg_sum(np.abs(work, out=work))
    F['bvp_rough_rel'] = np.log(_div(rough / np.maximum(n, 1), sd10) + 1e-3)
    _bvp_spectrum(F, bf, bvp, grid, ws)

    # systolic peaks, prominence >= 0.6 x the block's filtered SD
    peaks, prom, _ = _find_peaks(_tiebreak(bf, out=work), 19, 97)
    thr = np.nan_to_num(sd10, nan=0.0)[bvp.b[peaks]] * 0.6 + 1e-6      # threshold at the candidate peaks only
    peaks = peaks[(thr <= prom) & (peaks + BEAT_CONFIRM < len(bf))]     # unconfirmed beats at the end: ignored
    ibi = np.diff(bvp.t[peaks] / 1e9)                                   # s, closing beat = peaks[1:]
    pbk = bvp.b[peaks + BEAT_CONFIRM][1:]                               # block where the closing beat is confirmed
    good = (ibi > 0.3) & (ibi < 1.6)
    nn = good & (np.abs(np.r_[1.0, ibi[1:] / ibi[:-1]] - 1) < 0.25)    # normal-to-normal: < 25 % jump
    xn, bn = ibi[nn], pbk[nn]
    n_nn = np.bincount(bn, minlength=size).astype(float)
    s_nn = np.bincount(bn, weights=xn, minlength=size)
    q_nn = np.bincount(bn, weights=xn ** 2, minlength=size)
    F['beat_nn_frac_60'] = _div(_roll(n_nn, 6), _roll(np.bincount(pbk, minlength=size).astype(float), 6))
    mean60 = F['beat_ibi_mean_60'] = _ctx_mean(n_nn, s_nn, 6, 10)
    c6 = _roll(n_nn, 6)
    sdnn60 = F['beat_sdnn_60'] = np.sqrt(np.maximum(_div(_roll(q_nn, 6), np.where(c6 >= 10, c6, np.nan))
                                                    - mean60 ** 2, 0))
    succ = nn[1:] & nn[:-1]
    dd, db = np.diff(ibi)[succ], pbk[1:][succ]                          # successive NN differences
    dsq = np.bincount(db, weights=dd ** 2, minlength=size)
    dcnt = np.bincount(db, minlength=size).astype(float)
    dc6 = _roll(dcnt, 6)
    dc6 = np.where(dc6 >= 8, dc6, np.nan)
    F['beat_rmssd_60'] = np.sqrt(_div(_roll(dsq, 6), dc6))
    F['beat_pnn50_60'] = _div(_roll(np.bincount(db, weights=(np.abs(dd) > 0.05).astype(float), minlength=size), 6),
                              dc6)
    F['beat_rmssd_rel'] = F['beat_rmssd_60'] / (mean60 + 1e-6)
    if len(peaks) <= 10:
        _nan(F, BEAT_FEATURES, size)
        return

    # pulse-rate variability from our beats
    F['beat_ibi_mean_10'] = _div(s_nn, np.where(n_nn >= 3, n_nn, np.nan))
    F['beat_cv_60'] = _div(sdnn60, mean60)
    F['beat_trend_60'] = mean60 - _lag(mean60, 6)
    F['beat_pnn20_60'] = _div(_roll(np.bincount(db, weights=(np.abs(dd) > 0.02).astype(float), minlength=size), 6),
                              dc6)
    bins = np.clip(((dd + 0.2) / 0.025).astype(np.int64), 0, 16)        # 25 ms bins over +-200 ms
    H = np.bincount(db * 17 + bins, minlength=size * 17).reshape(size, 17).astype(float)
    Hc = np.cumsum(H, axis=0)
    Hw = Hc.copy()
    Hw[6:] -= Hc[:-6]                                                    # histogram of the last 60 s
    tot = Hw.sum(axis=1, keepdims=True)
    P = Hw / np.maximum(tot, 1)
    ent = -(P * np.log(P + 1e-12)).sum(axis=1)
    ent[tot[:, 0] < 8] = np.nan
    F['beat_entropy_60'] = ent
    mean120, sd120 = _ctx_mean_std(n_nn, s_nn, q_nn, 12, 20)
    F['beat_meannn_120'], F['beat_sdnn_120'] = mean120, sd120
    _, sdsd120 = _ctx_mean_std(dcnt, np.bincount(db, weights=dd, minlength=size), dsq, 12, 15)
    F['beat_sd2_120'] = np.sqrt(np.maximum(2 * sd120 ** 2 - 0.5 * sdsd120 ** 2, 0))     # Poincare SD2
    hrb = 60.0 / xn
    _, F['beat_stdhr_60'] = _ctx_mean_std(n_nn, np.bincount(bn, weights=hrb, minlength=size),
                                          np.bincount(bn, weights=hrb * hrb, minlength=size), 6, 10)
    F['beat_valid_frac_60'] = _div(_roll(n_nn, 6), F['hr_mean_60'])

    # pulse morphology of every cycle (peak p0 -> peak p1, foot = minimum in between)
    p0, p1 = peaks[:-1], peaks[1:]
    trough = _segment_argmin(bf, p0, p1)
    base = bf[trough]
    amp = bf[p1] - base
    rise = (p1 - trough) / FS_BVP
    dur = (p1 - p0) / FS_BVP
    area = (np.add.reduceat(bf, peaks)[:-1] - base * (p1 - p0)) / FS_BVP
    okb = nn & (amp > 0) & (rise > 0)

    def ctx(vals: Array, w: int, min_n: int = 5) -> tuple[Array, Array]:
        """Mean and SD of a per-cycle value over the cycles confirmed in the last w blocks."""
        m = okb & np.isfinite(vals)
        bm, vm = pbk[m], vals[m]
        return _ctx_mean_std(np.bincount(bm, minlength=size).astype(float),
                             np.bincount(bm, weights=vm, minlength=size),
                             np.bincount(bm, weights=vm ** 2, minlength=size), w, min_n)

    logamp = np.log(np.maximum(amp, 1e-3))
    F['pulse_logamp_10'] = ctx(logamp, 1, 3)[0]
    am, asd = ctx(amp, 6)
    F['pulse_amp_cv_60'] = _div(asd, am)
    F['pulse_rise_60'] = ctx(rise, 6)[0]
    F['pulse_rise_frac_60'] = ctx(_div(rise, dur), 6)[0]
    F['pulse_width_60'] = ctx(_div(area, amp), 6)[0]
    F['pulse_logslope_60'] = ctx(np.log(_div(amp, rise) + 1e-3), 6)[0]
    F['pulse_area_rel_60'] = ctx(_div(area, amp * dur), 6)[0]
    pos = nn & (amp > 0)
    pair = pos[1:] & pos[:-1]
    dla, dbk = np.diff(logamp)[pair], pbk[1:][pair]                     # beat-to-beat change of log amplitude
    c = _roll(np.bincount(dbk, minlength=size).astype(float), 6)
    F['pulse_amp_rmssd_60'] = np.sqrt(_div(_roll(np.bincount(dbk, weights=dla * dla, minlength=size), 6),
                                           np.where(c >= 8, c, np.nan)))

    # waveform shape: first / second derivative energy relative to the signal, skewness
    d1 = ws.get('d1', len(bf))
    d1[0] = 0.0
    np.subtract(bf[1:], bf[:-1], out=d1[1:])                            # first derivative
    work[0] = 0.0
    np.subtract(d1[1:], d1[:-1], out=work[1:])                          # second derivative
    q1 = bvp.seg_sum(np.multiply(d1, d1, out=d1))
    q2 = bvp.seg_sum(np.multiply(work, work, out=work))
    F['bvp_d1_rel_10'] = np.sqrt(_div(q1, q + 1e-9))
    F['bvp_d2_rel_10'] = np.sqrt(_div(q2, q1 + 1e-9))
    np.multiply(bf, bf, out=work)
    s3 = bvp.seg_sum(np.multiply(work, bf, out=work))                   # third moment
    n64 = np.where(n >= 64, n, np.nan)
    m, m2 = _div(s, n64), _div(q, n64)
    var = np.maximum(m2 - m * m, 1e-12)
    F['bvp_skew_10'] = np.clip(_div(_div(s3, n) - 3 * m * m2 + 2 * m ** 3, var ** 1.5), -10, 10)


def _bvp_spectrum(F: FeatureDict, bf: Array, bvp: Samples, grid: Grid, ws: Workspace) -> None:
    """Spectral BVP features (written into F) from the Hann-windowed spectrum of every 10 s block of filtered
    BVP bf (zero-padded to 1024 points: 0.0625 Hz resolution, 0-8 Hz kept)."""
    size = grid.size
    G = ws.get('grid', (size, 1024))
    t = bvp.t
    step = ws.get('step', len(t) - 1, np.int64)
    if (t[0] == grid.ticks[0] and t[-1] - t[0] == (len(t) - 1) * 15_625_000
            and (np.subtract(t[1:], t[:-1], out=step) == 15_625_000).all()):
        full, rest = divmod(len(bf), 640)                              # regular 64 Hz grid: plain reshape
        np.multiply(bf[:full * 640].reshape(full, 640), HANN640, out=G[:full, :640])
        G[full:, :640] = 0.0
        np.multiply(bf[full * 640:], HANN640[:rest], out=G[full:full + 1, :rest])
    else:
        G[:, :640] = 0.0
        pos = (t - grid.ticks[0]) % BLOCK_NS * 64 // 1_000_000_000
        G[bvp.b, np.clip(pos, 0, 639)] = bf
        G[:, :640] *= HANN640
    G[:, 640:] = 0.0                                                    # zero padding to 1024 points
    z = np.fft.rfft(G, axis=1, out=ws.get('fft', (size, 513), np.complex128))[:, :len(SPEC_FREQS)]
    spec = z.real ** 2 + z.imag ** 2
    f = SPEC_FREQS
    card = (f >= 0.6) & (f <= 3.5)                                      # 36-210 bpm
    tot = spec[:, (f >= 0.5) & (f <= 8)].sum(axis=1) + 1e-9
    cs = spec[:, card]
    F['bvp_spec_hr'] = f[card][np.argmax(cs, axis=1)] * 60
    F['bvp_spec_peakfrac'] = cs.max(axis=1) / tot
    F['bvp_spec_cardfrac'] = cs.sum(axis=1) / tot
    F['bvp_spec_hf'] = spec[:, (f > 3.5) & (f <= 8)].sum(axis=1) / tot
    p = cs / (cs.sum(axis=1, keepdims=True) + 1e-12)
    F['bvp_spec_entropy'] = -(p * np.log(p + 1e-12)).sum(axis=1)
    empty = bvp.n < 320                                                 # < 5 s of BVP in the block
    for k in ('bvp_spec_hr', 'bvp_spec_peakfrac', 'bvp_spec_cardfrac', 'bvp_spec_hf', 'bvp_spec_entropy'):
        F[k][empty] = np.nan
    F['bvp_spec_hr_med_60'] = _ctx_mean(np.ones(size), np.nan_to_num(F['bvp_spec_hr']), 6, 1)
    F['hr_minus_spec'] = F['hr_mean_10'] - F['bvp_spec_hr']


def _segment_argmin(x: Array, starts: Array, ends: Array, max_len: int = 104) -> Array:
    """Position of the minimum of x between consecutive beats: for every segment [starts_i, ends_i) (limited to
    its last max_len samples), the first index of its minimum. Used to find the foot of every pulse."""
    lo = np.maximum(starts, ends - max_len)
    bounds = np.empty(2 * len(lo) + 1, np.int64)
    bounds[0], bounds[1::2], bounds[2::2] = 0, lo, ends                # segment i = [bounds[2i+1], bounds[2i+2])
    mins = np.minimum.reduceat(x, bounds)                               # minimum of every segment
    seg = np.bincount(bounds[1:], minlength=len(x) + 1)[:len(x)]
    np.cumsum(seg, out=seg)                                             # segment index of every sample
    cand = np.flatnonzero(x == mins[seg])                               # samples equal to their segment minimum
    return cand[np.searchsorted(cand, lo)]                              # first one inside each segment


# ================================================ heart rate: Empatica HR (1 Hz, bpm), IBI events (s)
def hr_features(F: FeatureDict, hr: Samples, size: int) -> None:
    """Device heart-rate features (written into F): level, variability, changes over 30 s and 3 min, distance to
    the running minimum and to the 5 min baseline, summed rises / falls and range over the last minute."""
    x, b = hr.x, hr.b
    n, s, q = hr.n, hr.bsum(x), hr.bsum(x * x)
    h10, _ = _ctx_mean_std(n, s, q, 1, 1)                        # 10 s mean
    h30, F['hr_std_30'] = _ctx_mean_std(n, s, q, 3, 2)          # 30 s mean / SD
    F['hr_mean_60'], F['hr_std_60'] = _ctx_mean_std(n, s, q, 6, 2)
    F['hr_mean_10'] = h10
    F['hr_d30'] = h10 - _lag(h10, 3)                              # change over 30 s
    F['hr_d180'] = h30 - _lag(h30, 15)                            # change over ~3 min
    F['hr_rel_min'] = h30 - _expanding_min(h30)                   # above the running minimum (resting floor)
    F['hr_vs_slow'] = h10 - _ema(h10, SLOW_HALF_LIFE)             # against the 5 min baseline
    if len(x) > 1:
        dh = np.diff(x)
        same = b[1:] == b[:-1]                                   # changes inside a block
        F['hr_up_60'] = _roll(np.bincount(b[1:][same], weights=np.maximum(dh[same], 0), minlength=size), 6)
        F['hr_down_60'] = _roll(np.bincount(b[1:][same], weights=np.maximum(-dh[same], 0), minlength=size), 6)
    else:
        _nan(F, ('hr_up_60', 'hr_down_60'), size)
    if len(x):
        lo, hi = hr.extrema(x)
        F['hr_range_60'] = _roll_max(hi, 6) - _roll_min(lo, 6)
    else:
        F['hr_range_60'] = np.full(size, np.nan)


def ibi_features(F: FeatureDict, ibi: Samples, size: int) -> None:
    """Features (written into F) of the inter-beat intervals delivered by the E4: rate of accepted beats (it falls
    when the wrist moves), mean interval, RMSSD of consecutive beats, variability of the plausible intervals
    (0.3-1.6 s)."""
    x, b, cnt = ibi.x, ibi.b, ibi.n
    cnt6 = _roll(cnt, 6)                                                  # E4 beats in the last 60 s
    F['ibi_rate_60'] = cnt6 / 60.0                                        # accepted beats per second
    F['ibi_rate_10'] = cnt / 10.0
    F['ibi_mean_60'] = _ctx_mean(cnt, ibi.bsum(x), 6, 5)                  # mean interval, all events
    F['ibi_valid_frac_60'] = _div(cnt6, F['hr_mean_60'])                 # accepted beats / expected beats
    if len(x) > 2:
        gap = np.diff(ibi.t / 1e9)
        cons = ((np.abs(gap - x[1:]) < 0.1) & (x[1:] > 0.3) & (x[:-1] > 0.3) & (x[1:] < 1.6) & (x[:-1] < 1.6))
        dd, db = np.diff(x)[cons], b[1:][cons]                            # differences of consecutive beats
        dc6 = _roll(np.bincount(db, minlength=size).astype(float), 6)
        F['ibi_rmssd_60'] = np.sqrt(_div(_roll(np.bincount(db, weights=dd ** 2, minlength=size), 6),
                                         np.where(dc6 >= 5, dc6, np.nan)))
        F['ibi_cons_frac_60'] = _div(dc6, cnt6)
    else:
        _nan(F, ('ibi_rmssd_60', 'ibi_cons_frac_60'), size)
    ok = (x > 0.3) & (x < 1.6)
    xv, bv = x[ok], b[ok]
    n = np.bincount(bv, minlength=size).astype(float)
    s = np.bincount(bv, weights=xv, minlength=size)
    q = np.bincount(bv, weights=xv * xv, minlength=size)
    F['ibi_mean_10'] = _div(s, np.where(n >= 3, n, np.nan))
    mean60, sd60 = _ctx_mean_std(n, s, q, 6, 5)
    F['ibi_sdnn_60'] = sd60
    F['ibi_cv_60'] = _div(sd60, mean60)
    F['ibi_trend_60'] = mean60 - _lag(mean60, 6)


# ============================================================================ skin temperature (4 Hz, C)
def temperature_features(F: FeatureDict, tmp: Samples, size: int) -> None:
    """Skin temperature features (written into F): level, changes over 1 and 3 min, slopes over 1 and 5 min.
    Peripheral vasoconstriction lowers the temperature under stress; it rises during recovery."""
    n, s, q = tmp.n, tmp.bsum(tmp.x), tmp.bsum(tmp.x * tmp.x)
    t10, _ = _ctx_mean_std(n, s, q, 1, 2)                                # 10 s mean
    t30, t30sd = _ctx_mean_std(n, s, q, 3, 2)                            # 30 s mean / SD
    F['temp_mean_10'], F['temp_std_30'] = t10, t30sd
    F['temp_d60'] = t30 - _lag(t30, 3)                                    # change across the last minute
    F['temp_d180'] = t30 - _lag(t30, 15)                                  # change over ~3 min
    F['temp_vs_slow'] = t10 - _ema(t10, SLOW_HALF_LIFE)                  # against the 5 min baseline
    F['temp_rel_max'] = t30 - _expanding_max(t30)                        # cooling since the warmest point
    if len(tmp.x) < 8:
        _nan(F, ('temp_slope_60', 'temp_slope_300'), size)
        return
    # 30 s mean of the block means (empty blocks carry the last value forward); pandas' rolling mean is used
    # because the model was trained on its exact values
    tb = np.divide(s, n, out=np.full(size, np.nan), where=n > 0)
    last = np.maximum.accumulate(np.where(np.isnan(tb), -1, np.arange(size)))
    tb = np.where(last >= 0, tb[np.maximum(last, 0)], np.nan)                     # forward fill
    recent = _window('mean', tb, 3, 1)
    for lag, tag in ((6, '60'), (27, '300')):
        F[f'temp_slope_{tag}'] = (recent - _lag(recent, lag)) / (lag * 10 / 60)     # C per minute


# ============================================================================ cross-signal and running references
def cross_features(F: FeatureDict, hr: Samples, eda: Samples, tmp: Samples, size: int) -> None:
    """Cross-signal and trend features (written into F; needs the EDA, HR, temperature and BVP features):
    correlations between signals over 1-2 min, load pack of 7 core series (30 s and 5 min EMA, z-score and robust
    z-score against the previous 3 min, 2 min slope), monotony / strain over 1 min, block-to-block changes."""
    n_sec = size * 10
    hr_s, eda_s, tmp_s = hr.per_second(hr.x, n_sec), eda.per_second(eda.x, n_sec), tmp.per_second(tmp.x, n_sec)
    F['hr_eda_corr_60'] = _roll_corr_at_blocks(hr_s, eda_s, 60, size)
    F['hr_temp_corr_120'] = _roll_corr_at_blocks(hr_s, tmp_s, 120, size)
    F['eda_temp_corr_120'] = _roll_corr_at_blocks(eda_s, tmp_s, 120, size)
    F['eda_per_hr_change'] = _div(F['eda_d30'], np.abs(F['hr_d30']) + 1.0)     # EDA change per bpm of HR change

    # load pack: the 7 series as the rows of one array; 'ratio' rows use the log ratio of the two EMAs
    V = np.stack([F['hr_mean_10'], F['eda_mean_10'] + 0.05, F['eda_phasic_mean_10'], F['temp_mean_10'],
                  F['bvp_logsd_10'], F['beat_ibi_mean_10'], F['pulse_logamp_10']])
    ratio = np.array([True, True, True, False, False, True, False])[:, None]
    acute, chronic = _ema(V, 3), _ema(V, 30)
    acwr = np.where(ratio, np.log(_div(acute + 1e-3, chronic + 1e-3)), acute - chronic)
    mu, sd = _past_stats(V, 18)
    z = np.clip(_div(V - mu, sd + 1e-6), -20, 20)
    med, mad = _past_median_mad(V, 18)
    spike = np.clip(_div(V - med, 1.4826 * mad + 1e-6), -20, 20)
    slope = _roll_slope(V, 12)
    for i, key in enumerate(PACK_KEYS):
        for stat, arr in zip(PACK_STATS, (acute, acwr, z, spike, slope)):
            F[f'{key}_{stat}'] = arr[i]

    # monotony (mean / SD) and strain over 1 min of HR, EDA and phasic EDA (rows 0-2 of V)
    v = V[:3]
    m = np.isfinite(v)
    n6 = _roll(m.astype(float), 6)
    n6 = np.where(n6 >= 3, n6, np.nan)
    s6 = _roll(np.where(m, v, 0.0), 6)
    q6 = _roll(np.where(m, v * v, 0.0), 6)
    mean6 = _div(s6, n6)
    sd6 = np.sqrt(np.maximum(_div(q6, n6) - mean6 ** 2, 0))
    mono = np.clip(_div(mean6, sd6 + 1e-3 * np.abs(mean6) + 1e-9), 0, 1e3)
    strain = np.log1p(np.abs(s6) * mono)
    for i, key in enumerate(MONOTONY_KEYS):
        F[f'{key}_monotony_60'], F[f'{key}_strain_60'] = mono[i], strain[i]

    for k in DELTA_KEYS:
        F[f'{k}_d1'] = F[k] - _lag(F[k], 1)


# ============================================================================ person-relative (within-recording) ranks
def rank_features(F: FeatureDict, ws: Workspace) -> None:
    """Person-relative features (written into F): each core feature compared with the same person's past in the
    recording, because absolute levels differ between people. Percentile rank among all blocks so far (shrunk
    towards 0.5 while the history is short), distance to the running 10th percentile, distance to the median of
    the last 10 min. Computed on the float32 values of the features, as in training."""
    X = np.array([F[k] for k in RANK_KEYS], dtype=np.float32)
    X[~np.isfinite(X)] = np.nan
    X = X.astype(np.float64)
    R = _causal_rank(X, ws)
    for i, k in enumerate(RANK_KEYS):
        F[f'{k}_prank'] = R[i]
        F[f'{k}_dp10'] = X[i] - _window('quantile10', X[i], 0, 3)       # minus the running 10th percentile
    for src, dst in MEDIAN_KEYS:
        y = X[RANK_KEYS.index(src)]
        F[dst] = y - _window('median', y, 60, 3)                         # minus the median of the last 10 min


def _causal_rank(X: Array, ws: Workspace, shrink: int = 6) -> Array:
    """Percentile rank of x[t] among x[0..t] (ties count one half, NaN ignored) for every row of X (series x
    blocks), shrunk towards 0.5 with a weight of `shrink` blocks. All pairs of blocks are compared at once in
    uint8 workspace arrays."""
    m, n = X.shape
    code = ws.get('rank_code', (m, n, n), np.uint8)
    tmp = ws.get('rank_tmp', (m, n, n), np.uint8)
    np.less(X[:, None, :], X[:, :, None], out=code.view(bool))         # [i, t, j] = x_j < x_t   (NaN -> 0)
    np.less_equal(X[:, None, :], X[:, :, None], out=tmp.view(bool))
    code += tmp                                                          # 2 = less, 1 = equal
    code *= np.tril(np.ones((n, n), np.uint8))[None]                   # j <= t only
    fin = np.isfinite(X)
    cnt = np.cumsum(fin, axis=1)
    r = (code.sum(axis=2, dtype=np.int64) / 2) / np.maximum(cnt, 1)
    r = (cnt * r + shrink * 0.5) / (cnt + shrink)
    r[~fin] = np.nan
    return r


# ============================================================================ feature matrix
def build_features(sensors: dict[str, Array], grid: Grid, columns: Sequence[str], ws: Workspace,
                   nan_twin: bool = False) -> tuple[Array, Array]:
    """Model input matrix (blocks x columns, float32, in the model's column order) and the number of real sensor
    samples in every block. sensors: dict name -> float64 array aligned with grid.ticks; ws: Workspace.
    nan_twin: append a second copy of the columns with NaN replaced by -inf (input layout of the ONNX model,
    see WristStateClassifier.load_model)."""
    size = grid.size
    sig = {k: Samples(sensors[k], grid) for k in SENSORS}
    n_finite: Array = sum(s.n for s in sig.values())  # type: ignore[assignment]  # real samples per block
    sanitize_inputs(sig, grid)
    F: FeatureDict = {}
    with np.errstate(all='ignore'):
        eda_features(F, sig['EDA'], size)
        temperature_features(F, sig['Temperature'], size)
        hr_features(F, sig['HR'], size)
        bvp_features(F, sig['BVP'], grid, ws)
        ibi_features(F, sig['IBI_duration'], size)
        cross_features(F, sig['HR'], sig['EDA'], sig['Temperature'], size)
        F['grid_cov'] = grid.counts / 640.0                             # rows per block / (64 Hz x 10 s)
        rank_features(F, ws)
    k = len(columns)
    X = np.empty((size, 2 * k if nan_twin else k), np.float32)         # C-contiguous (blocks, columns)
    for j, c in enumerate(columns):
        X[:, j] = F[c]                                                  # float64 -> float32, as np.array(...)
    head = X[:, :k]
    head[~np.isfinite(head)] = np.nan
    if nan_twin:
        twin = X[:, k:]
        twin[...] = head
        twin[np.isnan(head)] = -np.inf
    return X, n_finite


# ============================================================================ post-processing
def hmm_decide(prob: Array, stay: float, lag: int, class_weight: Sequence[float]) -> Array:
    """Label of every block (0 Rest, 1 Stress, 2 Activity) from the model probabilities `prob` (blocks x 3).

    3-state HMM, transition matrix T: P(same state) = stay, P(each other state) = (1 - stay) / 2.
    1. forward filter (causal): alpha_b = normalise((alpha_b-1 @ T) * p_b), alpha starts uniform;
    2. fixed-lag backward pass: beta_b = T diag(p_b+1) T diag(p_b+2) ... T diag(p_b+lag) 1, i.e. the evidence of
       the next `lag` blocks only (fewer at the end of the recording); lag = 0 skips it (strictly causal);
    3. label_b = argmax(alpha_b * beta_b * class_weight).
    The look-ahead is therefore lag x 10 s."""
    T = np.full((3, 3), (1.0 - stay) / 2.0)
    np.fill_diagonal(T, stay)
    p = np.clip(prob, 1e-6, 1.0)
    (t00, t01, t02), (t10, t11, t12), (t20, t21, t22) = T.tolist()
    a0 = a1 = a2 = 1.0 / 3.0
    rows = []
    for p0, p1, p2 in p.tolist():                       # forward filter, plain floats (3 states: no numpy overhead)
        b0 = (a0 * t00 + a1 * t10 + a2 * t20) * p0
        b1 = (a0 * t01 + a1 * t11 + a2 * t21) * p1
        b2 = (a0 * t02 + a1 * t12 + a2 * t22) * p2
        s = b0 + b1 + b2
        a0, a1, a2 = b0 / s, b1 / s, b2 / s
        rows.append((a0, a1, a2))
    out = np.array(rows).reshape(len(p), 3)
    if lag > 0:
        beta = np.ones_like(p)
        for _ in range(lag):
            nxt = np.ones_like(p)
            nxt[:-1] = p[1:] * beta[1:]
            beta = nxt @ T.T
            beta /= beta.sum(axis=1, keepdims=True)
        out = out * beta
        out /= out.sum(axis=1, keepdims=True)
    return np.argmax(out * np.asarray(class_weight)[None, :], axis=1)


def fill_empty_blocks(pred: Array, n_finite: Array, n_rows: Array, min_rows: int = 64) -> Array:
    """Blocks with at least min_rows rows (1 s at 64 Hz) but no sensor value (a gap in the recording) take the
    label of the last block that had data ('Rest' if none): the model has nothing to read there."""
    hole = (n_finite == 0) & (n_rows >= min_rows)
    if not hole.any():
        return pred
    last = np.maximum.accumulate(np.where(~hole, np.arange(len(pred)), -1))
    return np.where(last >= 0, pred[np.maximum(last, 0)], 0)


# ============================================================================ model I/O
class WristStateClassifier(ADM_Base):
    """Rest / Stress / Activity per 10 s block of an E4 recording (see the module docstring)."""

    session: ort.InferenceSession
    input_name: str
    prob_output: str                           # name of the probability output
    columns: tuple[str, ...]                   # model features, in input order
    stay: float                                # HMM probability of staying in the same state
    lag: int                                   # smoothing look-ahead in blocks (0 = causal)
    class_weight: tuple[float, ...]            # decision weights of Rest, Stress, Activity
    nan_twin: bool                             # input layout: features + copy with NaN -> -inf
    workspace: Workspace

    def load_model(self, onnx_file: Path) -> None:
        """Open the ONNX model on one thread, read and check its metadata (feature list, smoothing parameters,
        class weights, input layout), then run one warm-up call."""
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(onnx_file), sess_options=options, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        outputs = [o.name for o in self.session.get_outputs()]
        self.prob_output = 'probabilities' if 'probabilities' in outputs else outputs[-1]
        meta = self.session.get_modelmeta().custom_metadata_map
        missing = [k for k in ('features', 'post', 'class_weight') if k not in meta]
        if missing:
            raise ValueError(f'ONNX metadata missing: {missing}')
        self.columns = tuple(json.loads(meta['features']))
        unknown = [c for c in self.columns if c not in FEATURES]
        if unknown:
            raise ValueError(f'features not computed by this runtime: {unknown[:5]}')
        if meta['post'] != 'hmm':
            raise ValueError(f"post-processing {meta['post']!r} not supported (only 'hmm')")
        for key in ('mask_temp', 'ranges', 'hampel'):          # input filters this runtime does not implement
            if meta.get(key, '0') != '0':
                raise ValueError(f'metadata {key}={meta[key]} is not supported by this runtime')
        self.stay = float(meta.get('stay', 0.9))
        self.lag = int(meta.get('lag', '0'))                   # look-ahead of the smoothing in blocks (0 = causal)
        self.class_weight = tuple(float(v) for v in meta['class_weight'].split(','))
        # nan_twin = 1: the input holds the features twice, the second copy with NaN -> -inf. Tree nodes that send
        # missing values to the 'x < threshold' branch read that copy, so the model needs no NaN test (faster in
        # ONNX Runtime) and reaches exactly the same leaves.
        self.nan_twin = meta.get('nan_twin', '0') == '1'
        width = self.session.get_inputs()[0].shape[1]
        if isinstance(width, int) and width != len(self.columns) * (2 if self.nan_twin else 1):
            raise ValueError(f'ONNX input width {width} does not match the feature list')
        self.workspace = Workspace()
        self.run(_warmup_recording())               # allocate buffers and initialise ONNX Runtime once

    def run(self, input: pd.DataFrame) -> pd.DataFrame:
        """One recording (rows with a DatetimeIndex, sensor columns) -> DataFrame with one 'Activity' label per
        row, same index and row order as the input."""
        if not len(input):
            return pd.DataFrame({'Activity': pd.Series(dtype=str)}, index=input.index)
        if not isinstance(input.index, pd.DatetimeIndex):
            raise TypeError('Input must have a DatetimeIndex')
        ticks = input.index.asi8 if input.index.unit == 'ns' else input.index.as_unit('ns').asi8
        order = None
        if not input.index.is_monotonic_increasing:              # process in time order, answer in input order
            order = np.argsort(ticks, kind='stable')
            ticks = ticks[order]
        grid = Grid(ticks, self.workspace)
        X, n_finite = build_features(read_sensors(input, order), grid, self.columns, self.workspace, self.nan_twin)
        prob = np.asarray(self.session.run([self.prob_output], {self.input_name: X})[0], dtype=np.float64)
        pred = fill_empty_blocks(hmm_decide(prob, self.stay, self.lag, self.class_weight), n_finite, grid.counts)
        block_of_row = grid.rb
        if order is not None:                                    # back to the caller's row order
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            block_of_row = block_of_row[inv]
        labels = pd.array(LABELS[pred], dtype='str').take(block_of_row)
        return pd.DataFrame({'Activity': labels}, index=input.index)


def _warmup_recording(minutes: int = 40) -> pd.DataFrame:
    """Synthetic 40 min E4 recording (64 Hz rows, each sensor at its own rate) for the warm-up call of
    load_model: it sizes the reusable buffers and runs every code path once."""
    n = minutes * 60 * 64
    t = np.arange(n) / 64.0
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(np.nan, index=pd.date_range('2026-01-01', periods=n, freq='15625us'),
                         columns=['BVP', 'EDA', 'HR', 'IBI_dt', 'IBI_duration', 'Temperature'])
    frame['BVP'] = 50 * np.sin(2 * np.pi * 1.2 * t) + rng.normal(0, 5, n)
    q, s = np.arange(0, n, 16), np.arange(0, n, 64)
    frame.iloc[q, 1] = 2 + 0.5 * np.sin(2 * np.pi * t[q] / 120) ** 8 + 0.002 * t[q] / 60
    frame.iloc[q, 5] = 33 + 0.3 * np.sin(2 * np.pi * t[q] / 900)
    frame.iloc[s, 2] = 72 + 8 * np.sin(2 * np.pi * t[s] / 300)
    beats = np.arange(0, n, 53)
    frame.iloc[beats, 3] = t[beats]
    frame.iloc[beats, 4] = 53 / 64.0
    return frame


def get_model() -> WristStateClassifier:
    """Entry point of the evaluation: the model loaded from the ONNX file next to this module."""
    model = WristStateClassifier()
    model.load_model(Path(__file__).with_suffix('.onnx'))
    return model

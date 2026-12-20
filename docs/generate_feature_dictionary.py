"""Generate docs/feature_dictionary.md: one English definition per model feature (all 197).

The definitions below are written from the runtime code (wrist_state_classifier.py: eda_features, bvp_features,
hr_features, ibi_features, temperature_features, cross_features, rank_features). The script imports the runtime
and fails if a feature of the model is not described or a described feature is not in the model, so the
dictionary cannot drift from the code.

    python docs/generate_feature_dictionary.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name('feature_dictionary.md')

# --------------------------------------------------------------------------------------------- shared wording
W = {1: 'the current 10 s block', 3: 'the last 30 s (3 blocks)', 6: 'the last 60 s (6 blocks)',
     12: 'the last 2 min (12 blocks)', 18: 'the last 3 min (18 blocks)'}

D: dict[str, tuple[str, str, str]] = {}          # name -> (family, definition, why it helps)


def add(family, name, definition, why):
    assert name not in D, name
    D[name] = (family, definition, why)


# --------------------------------------------------------------------------------------------- EDA (4 Hz, uS)
F = 'EDA level'
for w, tag in ((1, '10'), (3, '30'), (6, '60')):
    add(F, f'eda_mean_{tag}', f'Mean skin conductance (uS) over {W[w]}.',
        'Sympathetic arousal raises sweat-gland activity, hence the conductance level.')
    add(F, f'eda_std_{tag}', f'Standard deviation of the EDA samples over {W[w]}.',
        'Fluctuating conductance = skin conductance responses (arousal) or contact artefacts.')
add(F, 'eda_d30', '`eda_mean_10` minus its value 30 s earlier.', 'Fast rise of conductance after a stressor.')
add(F, 'eda_d60', '`eda_mean_30` minus its value 30 s earlier (change across the last minute).',
    'EDA half-response to a task is ~1-1.5 min: this horizon matches it.')
add(F, 'eda_d180', '`eda_mean_30` minus its value 150 s earlier (change over ~3 min).',
    'Slow tonic build-up across a whole task.')
add(F, 'eda_rel_min', '`eda_mean_30` minus its running minimum since the start of the recording.',
    'Level against the person\'s own calmest value so far (removes between-person offsets).')
add(F, 'eda_logratio_min', 'log((`eda_mean_30` + 0.05) / (running minimum of `eda_mean_30` + 0.05)).',
    'Same as `eda_rel_min` but gain-free: conductance gains differ by 100x between people.')
add(F, 'eda_logratio_max', 'log((`eda_mean_30` + 0.05) / (running maximum of `eda_mean_30` + 0.05)), <= 0.',
    'How far below the highest arousal seen so far (recovery vs peak).')
add(F, 'eda_vs_slow', '`eda_mean_10` minus its causal EMA with a 5 min half-life.',
    'Short-term deviation from the person\'s recent baseline.')
add(F, 'eda_logratio_slow', 'log((`eda_mean_10` + 0.05) / (5 min EMA + 0.05)).', 'Gain-free version of `eda_vs_slow`.')
add(F, 'eda_slope_60', 'Least-squares slope of `eda_mean_10` over the last 6 blocks (uS per block).',
    'Rising conductance = ongoing sympathetic activation.')
add(F, 'eda_range_60', 'Maximum minus minimum EDA sample over the last 60 s.', 'Amplitude of recent EDA activity.')

F = 'EDA tonic / phasic'
add(F, 'eda_tonic_mean_10', 'Mean of the tonic EDA over the current block; tonic = minimum of the last 32 samples '
    '(8 s, causal lower envelope).', 'Slow skin conductance level without the fast responses.')
for w, tag in ((1, '10'), (6, '60')):
    add(F, f'eda_phasic_mean_{tag}', f'Mean phasic EDA (EDA - tonic) over {W[w]}.',
        'Fast sweat-gland bursts riding on the tonic level: typical of mental stress.')
    add(F, f'eda_phasic_std_{tag}', f'Standard deviation of the phasic EDA over {W[w]}.', 'Burstiness of the responses.')
add(F, 'eda_phasic_energy_60', 'Mean squared phasic EDA over the last 60 s.', 'Total phasic activity in the last minute.')
add(F, 'eda_diff_energy_10', 'Mean squared sample-to-sample EDA change in the current block.',
    'Fast conductance changes (responses or motion artefacts).')
add(F, 'eda_tonic_slope_60', 'Least-squares slope of `eda_tonic_mean_10` over the last 6 blocks.',
    'Tonic staircase under repeated stressors.')
add(F, 'eda_tonic_up_ratio_60', 'Sum of tonic increases / (sum of increases + decreases) over the last 60 s.',
    '1 = tonic only climbing (activation), 0 = only falling (recovery).')
add(F, 'eda_tonic_time_corr_60', 'Pearson correlation between the 1 Hz tonic EDA and time over the last 60 s.',
    'How monotonic the tonic trend is (+1 steady rise, -1 steady fall).')
add(F, 'eda_dpos_frac_10', 'Fraction of EDA samples of the block that are higher than the previous sample.',
    'Share of rising conductance in the block.')
add(F, 'eda_dmax_60', 'Largest EDA derivative (uS/s) over the last 60 s.', 'Steepest response onset in the last minute.')

F = 'EDA skin conductance responses (SCR)'
for thr, tag in (('0.01', 'a'), ('0.05', 'b')):
    for w, wt in ((6, '60'), (18, '180')):
        add(F, f'scr_{tag}_count_{wt}', f'Number of SCRs with prominence >= {thr} uS confirmed in {W[w]}. SCRs are '
            'peaks of the causal 1 s mean EDA; a peak is counted in the block where it is confirmed (5 s later).',
            'SCR frequency is the classic marker of sympathetic (stress) arousal'
            + (' (small responses included).' if tag == 'a' else ' (clear responses only).'))
add(F, 'scr_amp_sum_60', 'Sum of the prominences (uS) of the SCRs confirmed in the last 60 s.',
    'Total response magnitude in the last minute.')
add(F, 'scr_amp_rel_60', '`scr_amp_sum_60` / (`eda_mean_30` + 0.05).', 'Response magnitude relative to the level (gain-free).')
add(F, 'scr_amp_mean_60', 'Mean prominence of the SCRs confirmed in the last 60 s.', 'Typical response size.')
add(F, 'scr_rise_mean_60', 'Mean rise time (s, onset base to peak, clipped to 0-10 s) of the SCRs of the last 60 s.',
    'Response shape: genuine SCRs rise in 1-3 s, artefacts are steps or spikes.')
add(F, 'scr_recovery_60', 'Mean half-recovery time (s, searched up to 8 s after the peak) of the SCRs whose '
    'recovery was observed in the last 60 s; assigned to the block where the recovery is seen.',
    'Slow recovery = sustained sympathetic tone.')
for w, wt in ((6, '60'), (18, '180')):
    add(F, f'scr_adapt_{wt}', f'Number of SCR onsets in {W[w]}: upward crossings of the smoothed EDA derivative above '
        'a person-adaptive threshold (3 x 1.4826 x MAD of the derivative over the previous 2 min, >= 0.002 uS).',
        'SCR count that adapts to each person\'s noise level instead of a fixed amplitude.')

F = 'EDA sympathetic band (EDASymp)'
for w, wt in ((3, '30'), (6, '60'), (12, '120')):
    add(F, f'tvs_logpow_{wt}', f'Log mean power of the EDA band-passed to 0.045-0.25 Hz (causal Butterworth) over {W[w]}.',
        'Spectral index of sympathetic activity (Posada-Quintero 2016 band).')
add(F, 'tvs_rel_60', 'log(60 s band power / (mean EDA level over 60 s)^2).', 'Band power relative to the level (gain-free).')

# --------------------------------------------------------------------------------------------- temperature
F = 'skin temperature'
add(F, 'temp_mean_10', 'Mean skin temperature (C) over the current block.',
    'Peripheral vasoconstriction lowers wrist temperature under stress; exercise heats it.')
add(F, 'temp_std_30', 'Standard deviation of the temperature samples over the last 30 s.', 'Thermal instability (contact, motion).')
add(F, 'temp_d60', '30 s mean temperature minus its value 30 s earlier (change across the last minute).',
    'Short-term cooling / warming.')
add(F, 'temp_d180', '30 s mean temperature minus its value 150 s earlier (~3 min change).', 'Slow thermal trend.')
add(F, 'temp_vs_slow', '`temp_mean_10` minus its causal EMA with a 5 min half-life.', 'Deviation from the recent baseline.')
add(F, 'temp_rel_max', '30 s mean temperature minus its running maximum since the start (<= 0).',
    'Cooling relative to the warmest value seen.')
add(F, 'temp_slope_60', 'Change of the 30 s mean temperature over the last 60 s, in C per minute.', 'Rate of cooling / warming.')
add(F, 'temp_slope_300', 'Change of the 30 s mean temperature over the last 4.5 min (5 min span), in C per minute.',
    'Slow vasomotor trend across a task or recovery.')

# --------------------------------------------------------------------------------------------- device HR
F = 'device heart rate (E4 HR, 1 Hz)'
add(F, 'hr_mean_10', 'Mean device heart rate (bpm) over the current block.', 'Cardiac load (stress and exercise both raise it).')
add(F, 'hr_mean_60', 'Mean device heart rate over the last 60 s.', 'Smoother cardiac load.')
add(F, 'hr_std_30', 'Standard deviation of the HR samples over the last 30 s.', 'Short-term HR instability.')
add(F, 'hr_std_60', 'Standard deviation of the HR samples over the last 60 s.', 'HR instability over a minute.')
add(F, 'hr_d30', '`hr_mean_10` minus its value 30 s earlier.', 'HR reaches half its stress response in ~20 s: fast onset marker.')
add(F, 'hr_d180', '30 s mean HR minus its value 150 s earlier (~3 min change).', 'Sustained HR change (exercise ramp, recovery).')
add(F, 'hr_rel_min', '30 s mean HR minus its running minimum since the start.', 'HR above the person\'s own resting floor.')
add(F, 'hr_vs_slow', '`hr_mean_10` minus its causal EMA with a 5 min half-life.', 'HR reactivity against the recent baseline.')
add(F, 'hr_up_60', 'Sum of the positive 1 Hz HR increments (inside blocks) over the last 60 s.', 'Accelerations of the heart.')
add(F, 'hr_down_60', 'Sum of the negative 1 Hz HR increments (absolute value, inside blocks) over the last 60 s.',
    'Decelerations (vagal recovery).')
add(F, 'hr_range_60', 'Maximum minus minimum HR sample over the last 60 s.', 'HR swing in the last minute.')

# --------------------------------------------------------------------------------------------- E4 IBI events
F = 'E4 inter-beat intervals (IBI events)'
add(F, 'ibi_rate_10', 'Number of IBI events delivered by the E4 in the current block / 10 (beats per s).',
    'The E4 rejects beats during wrist motion: ~0 in Activity, ~0.6 at rest. A free motion detector.')
add(F, 'ibi_rate_60', 'Number of E4 IBI events in the last 60 s / 60.', 'Beat acceptance rate over a minute (motion).')
add(F, 'ibi_valid_frac_60', 'E4 IBI events in the last 60 s / `hr_mean_60` (accepted beats / expected beats).',
    'Share of beats the device could measure: falls with motion.')
add(F, 'ibi_cons_frac_60', 'Share of the IBI events of the last 60 s that follow another accepted beat directly.',
    'Continuity of the beat series (motion breaks it).')
add(F, 'ibi_mean_60', 'Mean IBI duration (s) of all E4 events in the last 60 s (>= 5 events).', 'Heart period from the device beats.')
add(F, 'ibi_mean_10', 'Mean plausible IBI (0.3-1.6 s) in the current block (>= 3 beats).', 'Instantaneous heart period.')
add(F, 'ibi_sdnn_60', 'Standard deviation of the plausible IBIs over the last 60 s.', 'Heart-rate variability (overall).')
add(F, 'ibi_cv_60', '`ibi_sdnn_60` / mean plausible IBI over 60 s.', 'Variability relative to the heart period.')
add(F, 'ibi_trend_60', 'Mean plausible IBI over 60 s minus its value 60 s earlier.', 'Heart slowing down or speeding up.')
add(F, 'ibi_rmssd_60', 'RMS of successive differences of truly consecutive E4 beats (both 0.3-1.6 s, no gap) over 60 s.',
    'Vagal (parasympathetic) tone: drops under stress.')

# --------------------------------------------------------------------------------------------- BVP signal
F = 'BVP amplitude and waveform'
add(F, 'bvp_logsd_10', 'Log standard deviation of the band-passed BVP (0.5-8 Hz, causal) over the current block.',
    'Pulse-band energy: motion inflates it, vasoconstriction lowers it.')
add(F, 'bvp_logsd_60', 'Log standard deviation of the band-passed BVP over the last 60 s.', 'Smoother pulse-band energy.')
add(F, 'bvp_logsd_vs_slow', '`bvp_logsd_10` minus its causal EMA with a 5 min half-life.', 'Energy change against the recent baseline.')
add(F, 'bvp_logsd_rel_min', '`bvp_logsd_10` minus the running minimum of the 30 s log SD.', 'Energy above the calmest level seen.')
add(F, 'bvp_rough_rel', 'log(mean absolute sample-to-sample change of the RAW BVP / band-passed SD) over the block.',
    'High-frequency roughness that a clean pulse wave does not have: motion marker (Activity vs Rest AUC 0.75).')
add(F, 'bvp_d1_rel_10', 'sqrt(energy of the 1st derivative / energy of the band-passed BVP) over the block.',
    'Steepness of the waveform (sharper with motion or vasodilation).')
add(F, 'bvp_d2_rel_10', 'sqrt(energy of the 2nd derivative / energy of the 1st derivative) over the block.',
    'Waveform curvature / notch content (pulse morphology and artefacts).')
add(F, 'bvp_skew_10', 'Skewness of the band-passed BVP over the block (clipped to +-10).',
    'Asymmetry of the pulse wave: a validated PPG quality / morphology index.')

F = 'BVP spectrum'
add(F, 'bvp_spec_hr', 'Frequency (bpm) of the largest spectral peak in 0.6-3.5 Hz of the block (Hann window, 1024-point FFT).',
    'Heart rate estimated from the optical signal itself.')
add(F, 'bvp_spec_peakfrac', 'Power of that peak / total power in 0.5-8 Hz.', 'How clean (peaked) the pulse spectrum is.')
add(F, 'bvp_spec_cardfrac', 'Share of the 0.5-8 Hz power inside the cardiac band 0.6-3.5 Hz.', 'Pulse vs non-cardiac (motion) power.')
add(F, 'bvp_spec_hf', 'Share of the 0.5-8 Hz power above 3.5 Hz.', 'High-frequency (motion) content.')
add(F, 'bvp_spec_entropy', 'Shannon entropy of the normalised spectrum inside the cardiac band.', 'Spread spectrum = noisy or irregular pulse.')
add(F, 'bvp_spec_hr_med_60', 'Mean of `bvp_spec_hr` over the last 6 blocks (blocks with < 5 s of BVP count as 0).',
    'Smoothed optical heart rate.')
add(F, 'hr_minus_spec', '`hr_mean_10` minus `bvp_spec_hr`.',
    'Flags the device HR disagreeing with the optical spectrum, e.g. locking onto the pedalling cadence.')

F = 'own beat detector (pulse-rate variability)'
BEAT = ('Beats = systolic peaks of the band-passed BVP (>= 0.3 s apart, prominence >= 0.6 x block SD), each counted in '
        'the block where it is confirmed (0.75 s later); NN intervals = 0.3-1.6 s and < 25 % change from the previous one.')
add(F, 'beat_nn_frac_60', 'Share of the beat intervals of the last 60 s that are NN (plausible and regular). ' + BEAT,
    'Regularity of the detected pulse: falls with motion artefacts.')
add(F, 'beat_valid_frac_60', 'NN beats in the last 60 s / `hr_mean_60` (detected beats / expected beats).',
    'Our detector keeps ~70 % of beats during exercise (E4: ~5 %): a second motion index.')
add(F, 'beat_ibi_mean_10', 'Mean NN interval (s) in the current block (>= 3 beats).', 'Heart period where the E4 drops beats.')
add(F, 'beat_ibi_mean_60', 'Mean NN interval over the last 60 s (>= 10 beats).', 'Heart period over a minute.')
add(F, 'beat_meannn_120', 'Mean NN interval over the last 2 min (>= 20 beats).', 'Slow heart-period baseline.')
add(F, 'beat_sdnn_60', 'Standard deviation of the NN intervals over the last 60 s.', 'Overall pulse-rate variability.')
add(F, 'beat_sdnn_120', 'Standard deviation of the NN intervals over the last 2 min.', 'Variability over 2 min.')
add(F, 'beat_cv_60', '`beat_sdnn_60` / `beat_ibi_mean_60`.', 'Variability relative to the heart period.')
add(F, 'beat_trend_60', '`beat_ibi_mean_60` minus its value 60 s earlier.', 'Heart slowing down (recovery) or speeding up.')
add(F, 'beat_rmssd_60', 'RMS of successive NN differences over the last 60 s (>= 8 pairs).', 'Vagal tone: falls under stress and exercise.')
add(F, 'beat_rmssd_rel', '`beat_rmssd_60` / `beat_ibi_mean_60`.', 'Vagal tone normalised by the heart period.')
add(F, 'beat_pnn50_60', 'Share of successive NN differences larger than 50 ms over the last 60 s.', 'Classic vagal index.')
add(F, 'beat_pnn20_60', 'Share of successive NN differences larger than 20 ms over the last 60 s.',
    'More sensitive vagal index for short windows.')
add(F, 'beat_entropy_60', 'Shannon entropy of the histogram of successive NN differences (17 bins of 25 ms, +-200 ms) over 60 s.',
    'Complexity of the beat-to-beat dynamics.')
add(F, 'beat_sd2_120', 'Poincare SD2 = sqrt(2 SDNN^2 - SDSD^2 / 2) over the last 2 min.', 'Long-term variability (sympathetic + vagal).')
add(F, 'beat_stdhr_60', 'Standard deviation of the instantaneous heart rate (60 / NN) over the last 60 s.',
    'HR variability in bpm, robust to the device HR smoothing.')

F = 'pulse morphology (every cycle: peak -> foot -> next peak)'
add(F, 'pulse_logamp_10', 'Mean log pulse amplitude (peak minus preceding foot of the band-passed BVP) of the NN cycles of the block.',
    'Vasoconstriction (stress) shrinks the pulse; exercise enlarges it.')
add(F, 'pulse_amp_cv_60', 'Coefficient of variation of the pulse amplitude over the last 60 s.', 'Amplitude instability (motion, breathing).')
add(F, 'pulse_amp_rmssd_60', 'RMS of the beat-to-beat changes of the log pulse amplitude over the last 60 s.',
    'Beat-to-beat amplitude modulation.')
add(F, 'pulse_rise_60', 'Mean systolic rise time (s, foot to peak) over the last 60 s.', 'Arterial stiffness / vascular tone.')
add(F, 'pulse_rise_frac_60', 'Mean rise time / cycle duration over the last 60 s.',
    'Best single Activity vs Stress separator (strength 0.85): motion and exercise change the upstroke share.')
add(F, 'pulse_width_60', 'Mean pulse area / amplitude (s) over the last 60 s.', 'Pulse width (vascular tone).')
add(F, 'pulse_logslope_60', 'Mean log(amplitude / rise time) over the last 60 s.', 'Upstroke steepness (contractility, vascular tone).')
add(F, 'pulse_area_rel_60', 'Mean area / (amplitude x cycle duration) over the last 60 s.', 'Shape-only fullness of the pulse wave.')

# --------------------------------------------------------------------------------------------- cross-signal
F = 'cross-signal coupling'
add(F, 'hr_eda_corr_60', 'Pearson correlation of 1 Hz HR and EDA over the last 60 s (>= 30 s of data).',
    'Stress moves HR and EDA together; exercise raises HR with little EDA response.')
add(F, 'hr_temp_corr_120', 'Pearson correlation of 1 Hz HR and skin temperature over the last 2 min.',
    'Exercise: HR up with heating; stress: HR up with cooling.')
add(F, 'eda_temp_corr_120', 'Pearson correlation of 1 Hz EDA and skin temperature over the last 2 min.',
    'Sweating with cooling (stress) vs thermoregulatory sweating (exercise).')
add(F, 'eda_per_hr_change', '`eda_d30` / (|`hr_d30`| + 1): EDA change per bpm of HR change.',
    'Large EDA response for a small HR change = mental rather than physical load.')

F = 'load pack (training-load transforms of 7 core series)'
PACK = {'hr': ('`hr_mean_10`', 'log ratio'), 'eda': ('`eda_mean_10` + 0.05', 'log ratio'),
        'phasic': ('`eda_phasic_mean_10`', 'log ratio'), 'temp': ('`temp_mean_10`', 'difference'),
        'bvpamp': ('`bvp_logsd_10`', 'difference'), 'ibi': ('`beat_ibi_mean_10` (own beat detector)', 'log ratio'),
        'pamp': ('`pulse_logamp_10`', 'difference')}
for key, (src, form) in PACK.items():
    add(F, f'{key}_ewm_acute', f'Causal EMA (30 s half-life) of {src}.', '"Acute" load: smoothed current level.')
    add(F, f'{key}_acwr', f'Acute:chronic ratio of {src}: {form} of the 30 s EMA and the 5 min EMA.',
        'Sports-science ACWR: a recent surge above the person\'s chronic level.')
    add(F, f'{key}_z_past', f'z-score of {src} against the mean and SD of the 18 PREVIOUS blocks (3 min), clipped to +-20.',
        'How unusual the current block is versus the last 3 min.')
    add(F, f'{key}_spike', f'Robust z-score of {src}: (value - median) / (1.4826 x MAD) of the 18 previous blocks, clipped to +-20.',
        'Outlier-proof surge detector.')
    add(F, f'{key}_slope_120', f'Least-squares slope of {src} over the last 12 blocks (2 min), per block.', 'Medium-term trend.')

F = 'monotony / strain (Foster)'
for key, src in (('hr', '`hr_mean_10`'), ('eda', '`eda_mean_10` + 0.05'), ('phasic', '`eda_phasic_mean_10`')):
    add(F, f'{key}_monotony_60', f'Mean / SD of {src} over the last 6 blocks (SD floored at 0.1 % of the mean, clipped to 0-1000).',
        'Steady plateau (exercise) vs fluctuating signal (stress tasks).')
    add(F, f'{key}_strain_60', f'log(1 + |sum of {src} over 6 blocks| x `{key}_monotony_60`).', 'Load x monotony (Foster strain).')

F = 'block-to-block deltas'
for k in ('hr_mean_10', 'eda_phasic_mean_10', 'eda_tonic_mean_10', 'beat_ibi_mean_10', 'pulse_logamp_10', 'temp_mean_10',
          'scr_a_count_60', 'bvp_logsd_10'):
    add(F, f'{k}_d1', f'`{k}` minus its value in the previous block (10 s change).', 'Onset of a change (task start / end).')

F = 'data quality'
add(F, 'grid_cov', 'Rows in the block / 640 (64 Hz x 10 s).', 'Flags partial blocks (start, end, gaps) so the model can trust them less.')

# --------------------------------------------------------------------------------------------- person-relative
F = 'person-relative (causal, within the recording)'
RANK = ('hr_mean_10', 'eda_mean_10', 'eda_tonic_mean_10', 'eda_phasic_mean_10', 'temp_mean_10', 'beat_ibi_mean_10',
        'ibi_mean_10', 'pulse_logamp_10', 'pulse_rise_frac_60', 'bvp_logsd_10', 'bvp_rough_rel', 'scr_a_count_60',
        'beat_rmssd_60', 'hr_std_60', 'eda_std_30')
for k in RANK:
    add(F, f'{k}_prank', f'Percentile rank of `{k}` among all blocks of the recording so far (ties count one half), '
        'shrunk towards 0.5 with a weight of 6 blocks while the history is short.',
        'The person against their own past: transfers to new people whose absolute levels differ.')
    add(F, f'{k}_dp10', f'`{k}` minus its running 10th percentile since the start (>= 3 blocks).',
        'Distance to the person\'s own "floor" (robust to a recording that starts in stress).')
add(F, 'pamp_rel_med600', '`pulse_logamp_10` minus its median over the last 10 min (60 blocks).',
    'Pulse amplitude against the recent personal norm.')
add(F, 'hr_rel_med600', '`hr_mean_10` minus its median over the last 10 min (60 blocks).', 'HR against the recent personal norm.')


# --------------------------------------------------------------------------------------------- write
def runtime_features():
    sys.path.insert(0, str(FINAL))                                 # competition_base_class.py lives in 
    spec = importlib.util.spec_from_file_location('wrist_state_classifier', FINAL / 'wrist_state_classifier.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.FEATURES)


def main():
    feats = runtime_features()
    missing, extra = sorted(set(feats) - set(D)), sorted(set(D) - set(feats))
    if missing or extra or len(feats) != len(D):
        raise SystemExit(f'dictionary out of sync with the runtime: missing {missing}, extra {extra}')
    lines = [
        '# Feature dictionary: the 197 model features',
        '',
        'Generated by [generate_feature_dictionary.py](generate_feature_dictionary.py) from the runtime feature list '
        '(`wrist_state_classifier.FEATURES`, the column order of the model); the script fails if a feature is missing or extra.',
        'Family overview, costs and design choices: [features.md](features.md).',
        '',
        '**Conventions.** A block is 10 s, anchored on the first sample. Every window is *trailing*: it ends at the end '
        'of the current block and never uses later samples. A suffix `_10 / _30 / _60 / _120 / _180 / _300` is the '
        'window in seconds. "Running" minimum / maximum / percentile = since the first sample of the recording. '
        'EMA = causal exponential moving average over blocks (NaN-aware). A value that cannot be computed (no '
        'signal, too few beats) is NaN and handled natively by the trees. Units: EDA uS, temperature C, HR bpm, '
        'intervals s.',
        '',
    ]
    fams = []
    for name in feats:
        if D[name][0] not in fams:
            fams.append(D[name][0])
    order = {n: i for i, n in enumerate(feats)}
    for fam in fams:
        names = sorted((n for n in D if D[n][0] == fam), key=order.get)
        lines += [f'## {fam} ({len(names)})', '', '| # | feature | definition | why it helps |', '|---:|---|---|---|']
        lines += [f'| {order[n] + 1} | `{n}` | {D[n][1]} | {D[n][2]} |' for n in names]
        lines.append('')
    OUT.write_text('\n'.join(lines), encoding='utf-8')
    print(f'{OUT.name}: {len(feats)} features in {len(fams)} families')


if __name__ == '__main__':
    main()

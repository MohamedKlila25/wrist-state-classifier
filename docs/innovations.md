# What is new in this solution

One page for the jury: each item says what we did, the number that supports it, and where to find the code or
the evidence. Every number is copied from a project document, and the source is named. "pt" means official
points (80 x delta macro-F1).

![pipeline](figures/a_pipeline.png)

## 1. Causality checked by test, including two hidden look-aheads in `find_peaks`
- **What.** A *truncation test*: delete every sample after block b, recompute the features, compare. It
  found two look-aheads that a code review misses:
  - `find_peaks(wlen=...)` measures prominence with up to `wlen // 2` *future* samples: 5 s for skin
    conductance responses (SCRs), 0.75 s for heartbeats;
  - with equal-height neighbours, `find_peaks` breaks the tie with a sort over the **whole** array. A peak
    53 s in the past could change when new samples arrived.
- **Fix.** A peak is counted in the block where it is *confirmed* (`SCR_CONFIRM`, `BEAT_CONFIRM`). A 1e-12
  per-sample ramp (`_tiebreak`) makes ties local and deterministic.
- **Proof.**
  - v4 failed the test on 10-25 % of the checked blocks. After the fix, **0 / 131** blocks change
    ([features.md 3.2](features.md#32-removing-hidden-look-ahead-from-peak-detectors)).
  - The fix cost no measurable F1 ([validation 3.1](validation_and_experiments.md)).
  - The streaming demo confirms it end to end: labels computed online equal the offline labels in **100 %** of
    blocks (section 9).

## 2. Validation views that break the protocol, and an honest local-vs-official calibration
- **What.** Each candidate is scored on four views of the data, with features recomputed from the start of
  each piece:
  - *splice*: phases cut into chunks and shuffled across sessions;
  - *hard*: 30-300 s chunks with random EDA / BVP gains;
  - *crop*: 15-35 min pieces that start anywhere;
  - *natural*: the recordings as recorded.

  The post-processing is tuned **nested** (chosen on 4 participant groups, applied to the 5th).
- **Proof.**
  - The splice and hard views caught every model that learned the protocol order. One example is v7: natural
    +0.050 F1, but splice / hard -0.09 to -0.10, and official 70 < 71.
  - We compared 11 local predictions with the official changes (figure below). Two kinds of change
    transferred: smoothing of the model probabilities (local +0.5, official **+2**) and speed (+1 predicted,
    **+1** official). Look-ahead features and recording-relative features gained locally and failed officially
    (-1 to -3).
  - Source: [validation 4](validation_and_experiments.md#4-the-local-vs-official-lesson),
    `reports/submission_log.csv`.

![local vs official](figures/c_local_vs_official.png)

## 3. The person against their own past, causally, instead of calibration
- **What.** New participants come without calibration data. For 15 core signals the model gets:
  - the percentile rank of the current value among all previous blocks, shrunk towards 0.5 while the history
    is short;
  - the distance to the running 10th percentile, a personal floor;
  - the distance to the 10 min median.
- **Why.** EDA at rest ranges from 0.11 to 27 uS between people, while stress moves it by 0.18 uS within a
  person.
- **Proof.**
  - Pooled Stress-vs-Rest AUC, raw -> rank: HR 0.63 -> 0.71, EDA 0.57 -> 0.67, beat interval
    0.66 -> 0.71 ([features.md 3.1](features.md#31-causal-person-relative-normalisation)).
  - The exact rank is O(blocks^2) uint8 comparisons and takes 3.6 ms at 210 blocks
    (`_causal_rank`, [robustness 4.1](robustness_and_resources.md)).
  - Honest limit: removing the absolute levels gained 0.8-1.5 pt on the 5-group screen but lost 1.1-1.8 pt on
    the 6 held-out people, three times. v20 keeps both forms.

## 4. Fixed-lag HMM: +2 official points for a bounded, declared 30 s delay
- **What.** A 3-state HMM forward filter (causal). It is multiplied by a backward message over the **next 3
  blocks only** (forward-backward cut at b + 3). `lag` is read from the ONNX metadata; lag 0 is strictly causal.
- **Proof.**
  - Four official points isolate the effect: v18 72, v25 (strong *causal* smoothing) 72, v20 (fixed-lag 3)
    **74**, v22 / v24 (30 s look-ahead *features*) 73 ([validation 3.5](validation_and_experiments.md)).
  - The gain comes from centred smoothing of the probabilities. It does not come from stability or from
    future features.
  - Cost: 0.4 ms per run (`hmm_decide`).
  - On a device the causal label is shown at once and corrected 30 s later (section 9).

![timelines](figures/b_timelines.png)

## 5. Two data discoveries: the temperature fault and the cadence lock
- **Temperature fault.** The E4 thermopile reports ~209 C in 4 recordings. Absolute temperature is a top-3
  feature. Our fix: values outside 20-42 C take the last valid value, and a missing channel becomes 33 C.
  10 s accuracy on the faulty recordings goes from 0.71 / 0.76 to **0.89 / 0.89** (ANAEROBIC S02 / S05) and from
  0.93 to 0.98 (AEROBIC S07). Pooled macro-F1 goes from 0.445 to 0.491 on their 595 blocks; S09 0.89 -> 0.88
  ([robustness 3.3](robustness_and_resources.md)).
- **Cadence lock.** The device HR locks onto the pedalling cadence in early protocol-v2 aerobic phases. For f01
  at 70 / 75 / 80 rpm the HR reads 70.8 / 75.2 / 79.1 bpm. For f12 at 75-95 rpm the HR reads 67-77 bpm, while
  the inter-beat intervals give 110-124 bpm (`research_decisions.md`, deep review).
  The feature `hr_minus_spec` (device HR vs the optical spectrum peak) exposes this disagreement to the model.

## 6. Motion detection without an accelerometer
The E4 data has no accelerometer, so we built motion markers from the optical signal
([features.md 2.2-2.3](features.md)):
- **Pulse rise-time fraction** (`pulse_rise_frac_60`) is the top-1 SHAP driver of **36 %** of all decisions.
- **BVP roughness** (`bvp_rough_rel`, the sample-to-sample change of the raw BVP relative to the pulse band):
  Activity vs Rest AUC **0.75**.
- **Beat-detection coverage.** Our own beat detector keeps **70 %** of the beats during exercise, where the E4
  keeps **5 %**. The E4 beat acceptance rate itself falls from 0.56 at rest to about 0 in Activity.

Family ablation shows the value of this signal: removing the BVP / pulse family costs **-3.03 pt**, the largest
loss of any family.

## 7. Graceful degradation with measured before / after
Fallbacks in `sanitize_inputs`, a no-op on clean data (the final runtime gives the v20 labels on the 81
recordings without the fault):

| case | before | after |
|---|---:|---:|
| temperature absent | -19.1 pt | -1.0 pt |
| HR absent (HR from E4 IBI) | -19.1 pt | -1.3 pt |
| 209 C temperature for 10 min | -1.9 pt | -0.2 pt |

65 / 65 corruption cases pass the output contract. EDA or BVP absent is **not** compensated (-12.9 / -18.9 pt).
Source: [robustness 3](robustness_and_resources.md).

![robustness](figures/e_robustness.png)

## 8. 2.2x faster, exactly the same labels, 7x less transient memory
- **What.** The runtime was rewritten to give the same labels faster:
  - in-buffer BVP filtering;
  - `reduceat` block sums;
  - strided trough search;
  - exact uint8 ranks;
  - sample-level scratch buffers reused between calls;
  - ONNX forced to 1 thread (53.6 -> 6.7 ms measured on v4).
- **Proof.**
  - **0 label differences** vs v20 on the 81 clean recordings (502 calls).
  - MET 18.7 / 26.5 / 32.8 ms at 15 / 25 / 35 min, against 38-47 ms for the original zip at 35 min on a quiet
    machine (0.45-0.50x in an interleaved A/B).
  - Peak memory per call at 35 min: **24.8 -> 3.4 MB**.
  - Official **74 -> 75** from speed alone, as predicted (`submission_log.csv` v37).
  - Complexity is O(n), about 1.4 ms per minute + 14 ms.

![speed](figures/d_speed.png)

## 9. Runs online, with a provisional label at 0 s and the final label at 30 s
[`streaming/`](../streaming/README.md) feeds real recordings to the unmodified module in 10 s chunks.
**Final streamed labels = offline run() labels in 100 % of blocks.** This holds for 35 min and for a 2 h day of
three sessions, and the provisional labels equal the offline lag-0 run in 100 % of blocks. The median latency
per 10 s chunk is 19 ms (35 min of history) to 64 ms (2 h), so the processor is busy < 1.3 % of real time on one
core. Capping the history at 30 min bounds the state to a 5.3 MB buffer + 7.3 MB scratch with a flat ~25 ms per
chunk. On the 2 h day, 98.9 % of the final labels are unchanged and the macro-F1 is the same (0.975, in-sample).

## What is not new (for honesty)
- The model is plain XGBoost (500 x 3 trees, depth 6).
- The features build on standard EDA / HRV / pulse physiology (Posada-Quintero band, Foster monotony,
  time-domain HRV).
- The HMM is textbook (Rabiner 1989).

The novelty is in how these parts are made causal, person-relative, robust and checked.

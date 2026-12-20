# Robustness, resources and real-time use

Sources:
- [`../reports/robustness_report.md`](../reports/robustness_report.md): v20 package, before input sanitation;
- [`../reports/resources.md`](../reports/resources.md): v20 package;
- measurements of the final runtime `wrist_state_classifier.py` made on 2026-11-29 while writing this document
  (marked *final*).

"pt" = official points = 80 x delta macro-F1.

## 1. Summary

| property | value |
|---|---|
| output contract under corruption | **65 / 65** cases pass, for the v20 package and for the final runtime |
| clean recordings | final runtime = v20 labels on the 81 recordings without a temperature fault |
| missing temperature channel | -19.1 pt (v20) -> **-1.0 pt** (final), 7 recordings x 3 seeds |
| missing HR channel | -19.1 pt -> **-1.3 pt** (HR rebuilt from E4 inter-beat intervals), 12 recordings |
| 209 C temperature fault on 10 min | -1.9 pt -> **-0.2 pt** |
| missing EDA / BVP | -12.9 / -18.9 pt: **not compensated** (limitation) |
| run() time, 35 min, 1 core | original v20 zip 38-47 ms (quiet machine); **final package 32.8 ms** (benchmark_resources.py, 1 pinned core; 0.45x the original in an interleaved A/B) |
| complexity | O(n) in recording length: about 1.4 ms per minute + 14 ms fixed |
| memory per call (15-35 min) | 5-10 MB transient; model 3.9 MB on disk, +25 MB in RAM |
| look-ahead | 30 s, fixed-lag smoothing only (`lag` = 3 in metadata); `lag` = 0 is strictly causal (official 72 vs 74) |

## 2. Output contract under corrupted input

`tests/test_robustness.py` runs 65 cases on real recordings. Each case checks that:
- the result is a DataFrame with the single column `Activity`;
- the index is identical to the input index, in the same order (duplicates and unsorted indexes included);
- there is no missing value and only `Rest / Stress / Activity` labels;
- the input frame is not modified.

The cases fall into these groups:

| group | cases |
|---|---|
| sizes | empty frame, no columns, 1 row, 5 s, 9 s, exactly 10 s, 10 s + 1 row, 60 s, 2 h and 3 h recordings |
| missing channels | each channel absent or all-NaN; all signals NaN; BVP only; constant signals; flat BVP |
| gaps | 5 min of rows removed or set to NaN; two sessions 1 h apart; 20 % random NaN values or rows; 5 % rows dropped |
| sensor faults | 209 C temperature (whole / segment); negative EDA; EDA spikes and 1e6 segments; BVP clipping, saturation and 1e9 spikes; HR 0 / 300 bpm; negative / huge IBI; inf values |
| index | duplicated timestamps (1 % / every row), shuffled, reversed, 3 ms / 20 ms jitter, 0.2 % clock drift, microsecond unit, UTC timezone |
| dtypes | float32, int64 BVP, nullable Float64 / Int64, extra and reordered columns |
| start state | recordings that start in Stress, in cycling, in a sprint |

**Result: 65 / 65 pass** for the v20 package and for the final runtime (re-run on 2026-11-29, same script).

How the runtime achieves this:
- every channel is read as a float64 view; non-numeric values become NaN and a missing column is all-NaN;
- an unsorted index is processed in time order and answered in input order;
- every window statistic is NaN-aware, and the trees have learned default directions for missing values;
- blocks that contain rows but no finite sensor value repeat the last label decided on real data ("Rest" before
  any data).

## 3. Graceful degradation

### 3.1 Standard degradation study
`test_robustness.py`: 7 training recordings x 3 seeds. Clean pooled macro-F1 is 0.984; these recordings are
in-sample, so the deltas measure sensitivity, not generalisation.

| corruption | v20 (before sanitation) | final runtime |
|---|---:|---:|
| 20 % random NaN values | -1.2 pt (agreement 97.1 %) | -1.2 pt |
| 20 % random NaN rows | -1.2 pt | -1.2 pt |
| 3 ms timestamp jitter | -0.1 pt | -0.1 pt |
| 5 % rows dropped | -0.4 pt | -0.4 pt |
| IBI channels absent | -0.3 pt | -0.3 pt |
| **temperature absent** | **-19.1 pt** (agreement 80.5 %) | **-1.0 pt** (agreement 98.2 %) |

### 3.2 Input-sanitation study (`adapt.py`)
12 training recordings, pooled 10 s macro-F1, clean = 0.987 (in-sample), v20 model. The column "sanitation" is
the policy now built into `sanitize_inputs`:
- temperature outside 20-42 C and HR outside 30-220 bpm take the last valid value, at the channel's own sample
  positions;
- no valid temperature -> 33 C at 4 Hz;
- no HR -> causal HR = 60 / IBI, mean of the last 10 s, at 1 Hz.

| scenario | no sanitation | sanitation |
|---|---:|---:|
| temperature absent | -13.9 pt | **-1.6 pt** |
| temperature = 209 C everywhere | -2.9 pt | **-1.6 pt** |
| temperature = 209 C for 10 min | -1.9 pt | **-0.2 pt** |
| HR = 0 for 5 min | +0.5 pt | -0.2 pt |
| HR absent | -19.1 pt | **-1.3 pt** (HR from E4 IBI) |
| IBI absent | -0.2 pt | -0.2 pt |
| EDA absent | -12.9 pt | -12.9 pt (a constant 1 or 5 uS EDA was tested and was worse, so not adopted) |
| BVP absent | -18.9 pt | -18.9 pt (no substitute: BVP carries beats, pulse shape and motion) |

Honest reading:
- The HR = 0 case is slightly worse with sanitation (-0.2 vs +0.5 pt). Within noise, we kept the simpler rule.
- Range-only sanitation without the 33 C fallback would turn "209 C everywhere" into "temperature absent"
  (-13.9 pt). This is why the fallback is part of the policy.

### 3.3 The real fault in the training data
On the 4 recordings with the 209 C fault, the final runtime changes the v20 labels only through sanitation.
10 s accuracy:

| recording | v20 | final |
|---|---:|---:|
| ANAEROBIC/S02 | 0.71 | 0.89 |
| ANAEROBIC/S05 | 0.76 | 0.89 |
| AEROBIC/S07 | 0.93 | 0.98 |
| AEROBIC/S09 (11 % faulty) | 0.89 | 0.88 |

Pooled macro-F1 over their 595 blocks goes from 0.445 to 0.491. Macro-F1 is low because exercise sessions
contain almost no Stress. These recordings were excluded from training, but their participants were not, so this
is not a subject-independent figure.

The organisers stated that the validation data has no gaps and no erroneous values. Sanitation is therefore
insurance for real-world use, and it is a no-op on clean data.

### 3.4 Not handled
- Missing EDA or BVP: the model was trained with every channel present. A per-channel fallback model would be
  needed.
- Sensor-gain changes are covered by the hard view (EDA / BVP x0.5-2), where macro-F1 is 0.647 vs 0.742 natural.
  Part of that drop comes from the shorter chunks, not from the gains.
- Recordings that start in Stress or Activity are handled without crash, but they are less accurate in their
  first minutes. See [validation_and_experiments.md](validation_and_experiments.md) section 3.4.

## 4. Resources

### 4.1 Execution time
Protocol (`tests/benchmark_resources.py`):
- one pinned logical core; every BLAS / OpenMP pool and ONNX Runtime set to 1 thread, sequential execution;
- 2 warm-up calls, then the mean of 20 calls, 3 rounds, median of the round means;
- real recordings concatenated on one time axis; parquet reading is not timed;
- run() includes features, ONNX, HMM and output construction.

| minutes | 10 s blocks | v20 MET, loaded machine (ms) | speed term |
|---:|---:|---:|---:|
| 5 | 30 | 21.2 | - |
| 15 | 90 | 35.7 | 17.6 / 20 |
| 25 | 150 | 50.9 | 16.6 / 20 |
| 35 | 210 | 58.7 | 16.1 / 20 |
| 60 | 360 | 97.9 | - |
| 120 | 720 | 265.0 | - |

On a quiet machine the same package gave 25 ms at 15 min and 38-47 ms at 35 min, i.e. a speed term of 16.9-18.3.
The "fast" runtime that is now `wrist_state_classifier.py` measured 18-19.5 / 28-30 / 44-46 ms at 15 / 25 / 35 min
(`reports/submission_log.csv`, v20_fast).

**Final runtime** (benchmark_resources.py, one pinned core, 1 thread; machine shared with other jobs): **18.7 ms at
15 min, 26.5 ms at 25 min, 32.8 ms at 35 min** (speed term 18.75 / 18.23 / 17.81), time linear in length (exponent
0.98). Interleaved A/B against the original v20 zip: 0.50x / 0.47x / 0.45x. ONNX inference is ~9 ms of it (fixed).
Peak memory per call at 35 min: 3.4 MB (tracemalloc; original 24.8 MB) + 8.65 MB of persistent scratch buffers.

**Complexity is O(n).**
- Linear fit on 5-60 min: 1.38 ms per minute + 14.3 ms (R^2 = 0.995). The log-log exponent over 15-120 min is 0.95.
- Every stage is a single pass or a fixed-window operation:
  - IIR filters, peak finding, `bincount` / `cumsum` block sums, one batched FFT;
  - a tree ensemble evaluated once per block;
  - an HMM forward pass plus a 3-block backward pass, O(blocks x 3^2).
- The one super-linear piece is the causal percentile rank, O(blocks^2) comparisons in uint8. It takes 3.6 ms at
  210 blocks and stays a minor share up to 3 h (the 3 h robustness case runs in 0.32 s).

**Where the time goes** (final runtime, 35 min, median of 22 calls, total run() 33.0 ms in that session):

| stage | ms | share |
|---|---:|---:|
| ONNX XGBoost (1 500 trees, 210 x 197) | 8.6 | 26 % |
| BVP: filter, spectrum, beat detection, pulse morphology | 8.2 | 25 % |
| EDA: tonic / phasic, SCR, EDASymp | 4.2 | 13 % |
| person-relative ranks / P10 / medians | 3.6 | 11 % |
| cross-signal, load pack, deltas | 2.0 | 6 % |
| temperature + HR + IBI + grid + sanitation | 1.4 | 4 % |
| HMM (lag 3) | 0.4 | 1 % |
| input reading, matrix assembly, output DataFrame | ~4.6 | 14 % |

Cost-driven decisions:
- 1 000 trees instead of 500: +0.003 F1 for +10 ms (net loss).
- Pulse-wave morphology and Fourier families: +29 ms raw for a gain below the bar.
- The ONNX session is forced to 1 thread: with default threads on one pinned core the ONNX call took 53.6 ms
  instead of 6.7 ms (measured on v4).

### 4.2 Memory and size

| item | value |
|---|---|
| transient memory of one call | 4.8 MB (15 min), 10.2 MB (35 min), 61 MB (120 min), tracemalloc peak |
| RSS peak above pre-call | 5.3 / 6.8 / 49.9 MB at 15 / 35 / 120 min |
| input frame | never copied or modified (read-only float64 views); sample-level scratch buffers are reused between calls |
| process | 149 MB after importing numpy / pandas / scipy / onnxruntime (imposed); +25 MB after `get_model()` |
| model | ONNX 3.9 MB, one `TreeEnsembleClassifier` node, 1 500 trees, depth <= 6, 125 942 nodes; zip 0.8 MB (limit 50 MB) |
| per-block inference | <= 1 500 x 6 = 9 000 comparisons per 10 s of signal |
| start-up | module import 6 ms; `get_model()` 141 ms; first run() equals the steady state (no lazy compilation) |
| hardware | one CPU core, no GPU, no thread pool; numpy / pandas / scipy / onnxruntime only |

## 5. Look-ahead and latency in free-living use

**What the look-ahead is.**
- Features are causal.
- The label of block b is argmax of `alpha_b x beta_b x w`, where:
  - `alpha_b` is the causal HMM forward filter;
  - `beta_b` is the backward message over the **next 3 blocks** of model probabilities (forward-backward
    truncated at b + 3, Rabiner 1989);
  - `w` holds the decision weights.

So a final label needs 30 s of future signal. The `lag` value is read from the ONNX metadata; 0, 1, 2 or 3 are
possible without retraining (0-3 evaluated; the decision weights were tuned for lag 3).

**Latency budget of a streaming device** (the same algorithm, run per block):

| setting | first label of a 10 s block | final label | official score |
|---|---|---|---:|
| lag 0 (causal) | at the end of the block | same | 72 |
| lag 3 (submitted) | provisional = causal label at the end of the block | revised 30 s later | 74 |

The forward filter is the lag-0 decision. A device can therefore show the causal label at once and correct it
30 s later: the 30 s delay costs no real-time responsiveness, only a late correction. Compute per new block is (estimate)
below 1 ms. The batch run() costs about 0.2 ms per block amortised; an incremental version would update rolling
sums and states only.

**Is 30 s acceptable?** Stress episodes and exercise bouts last minutes, and EDA itself needs about 84 s to
reach half its response. A 30 s confirmation delay is therefore shorter than the physiological response it
classifies. Use cases that need immediate feedback, such as a biofeedback prompt, should use the causal label.
The cost of the causal setting:

| measure | causal (lag 0) vs lag 3 |
|---|---|
| official | 72 vs 74 (-2 pt) |
| LOSO, v18 model | 0.680 vs 0.699 mean2 |

**What free-living use would still need** (not implemented, the competition is per-recording):
- **Bounded history.** Ranks, P10 and expanding min / max currently use the whole recording. For multi-day wear
  they need a sliding horizon (for example the last few hours) or a decay. The rank's O(blocks^2) cost must
  become O(log n) per block (sorted buffer).
- **Warm-up.** The error rate is 26.5 % in the first 2 min and about 12 % after 5 min (crop view). A device
  should flag the first minutes as low-confidence, or keep a personal baseline across sessions (not allowed
  here: each run() is independent).
- **Other activities.** All training Activity is cycling. Walking, typing or arm motion are untested.

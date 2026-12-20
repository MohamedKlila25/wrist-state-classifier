# Stress or Sweat? Rest / Stress / Activity from a wrist-worn Empatica E4

![python](https://img.shields.io/badge/python-3.13-3776ab) ![model](https://img.shields.io/badge/model-XGBoost%20%E2%86%92%20ONNX-2f6fdb) ![features](https://img.shields.io/badge/features-197%20causal-2ca58d) ![runtime](https://img.shields.io/badge/run()-12--23%20ms%20on%201%20core-e8603c) ![size](https://img.shields.io/badge/package-0.78%20MB-6b7280)

**Huawei Finland Tech Arena 2026, an international data-science competition (completed).** Final leaderboard score: **75 / 100**, with a 0.78 MB model that labels a 35 min recording in 23 ms on one CPU core.

| | |
|---|---|
| Competition score | **75 / 100** = 80 x macro-F1 term + 20 x speed term (see [section 1](#1-the-task-and-the-score)) |
| Accuracy | macro-F1 **0.742** on held-out participants (leave-one-participant-out, natural view) |
| Speed | **12 / 17 / 23 ms** for a whole recording of 15 / 25 / 35 min on one CPU core, 2.2x faster than the first runtime |
| Model | XGBoost, 1 500 trees, ONNX, 0.78 MB package |

> **TL;DR**
> - Task: label every 10 s block of a wrist recording as **Rest**, **Stress** or **Activity**, for **new participants**, with BVP, EDA, heart rate, inter-beat intervals and skin temperature (no accelerometer).
> - Solution: **197 causal features** per block, an **XGBoost** model exported to **ONNX**, and a small **hidden Markov model** that smooths the decisions with a bounded 30 s look-ahead.
> - What made the difference: validation that breaks the protocol (so the model cannot learn the phase order), person-relative features for unseen people, exact speed-ups, and graceful handling of damaged inputs.
> - Everything that did not transfer (other models, feature selection, look-ahead features) is documented with its numbers.

## Contents
1. [The task and the score](#1-the-task-and-the-score)
2. [Pipeline](#2-pipeline)
3. [Time series and data processing](#3-time-series-and-data-processing)
4. [Features](#4-features)
5. [Decision smoothing](#5-decision-smoothing)
6. [Validation](#6-validation)
7. [Results](#7-results)
8. [What did not help](#8-what-did-not-help)
9. [How the score was optimised](#9-how-the-score-was-optimised)
10. [Robustness and speed](#10-robustness-and-speed)
11. [Repository and how to run](#11-repository-and-how-to-run)
12. [Limitations](#12-limitations)
13. [AI tools, pretrained models and data declaration](#13-ai-tools-pretrained-models-and-data-declaration)

---

## 1. The task and the score

A recording holds BVP at 64 Hz, EDA at 4 Hz, device heart rate at 1 Hz, inter-beat intervals (IBI) as events, and skin temperature at 4 Hz. There is no accelerometer. The test recordings are 15-35 min long, come from new participants, can start in any state and do not follow the training protocol.

**How the competition scored a solution** (out of 100):

```
score = 80 x macro-F1  +  20 x max(0, 1 - MET / 0.3 s)
```

- **macro-F1** is the F1 score of each class (Rest, Stress, Activity) averaged with equal weight, computed over all 10 s windows of all test recordings. It rewards getting the rare Stress class right (about 8 % of the windows), where plain accuracy would not.
- **MET** is the mean execution time of the whole `run()` call on one CPU core: reading the input, features, model, post-processing and output. Ten milliseconds are worth 0.67 points.
- Final result: **75 / 100** on the competition leaderboard. The local macro-F1 of the final model is 0.742 (leave-one-participant-out, natural view) and its whole `run()` takes 12 / 17 / 23 ms for recordings of 15 / 25 / 35 min, which gives a speed term of 19.2 / 18.8 / 18.5 out of 20.

## 2. Pipeline

![pipeline](assets/pipeline.png)

One `run()` call: sensor columns to float arrays, faulty values repaired, 10 s blocks from the first sample, 197 features per block, one ONNX call, HMM smoothing, one label per block copied to every row of the block. The post-processing parameters and the feature order are stored in the ONNX metadata.

![timelines](assets/b_timelines.png)

*True phases and predicted labels over a recording (participant held out for the predictions).*

## 3. Time series and data processing

**The data.** 85 recordings of 35 participants (14-52 min each) in three sessions: a stress session with mental tasks, and two exercise sessions (aerobic and anaerobic cycling). Each recording is one multi-rate time series: BVP at 64 Hz, EDA and skin temperature at 4 Hz, heart rate at 1 Hz, and inter-beat intervals as irregular events. The phases are mapped to three classes: Rest (baseline, rest), Stress (Stroop, memory counting, opinion and subtraction tasks) and Activity (warm-up, cycling, sprint, cool-down). Windows of phases outside this mapping are not scored.

**From signals to blocks.** The sensors are stored on one 64 Hz row grid, with NaN where a sensor has no sample. Rows are sorted by time, each sensor keeps only its real samples, and the recording is cut into consecutive **10 s blocks** from the first sample. A block is the unit of prediction and of scoring (its label is the majority label of its rows).

**Signal processing, always forward in time.**
- BVP: causal band-pass filter (0.5-8 Hz, forward-only, so no look-ahead), then peak detection for heartbeats and pulse shape, and a per-block spectrum.
- EDA: a causal 8 s lower envelope as the slow tonic level, the remainder as the fast phasic part, peaks of the 1 s mean as skin conductance responses, and a causal band-pass for sympathetic activity.
- Statistics per block are computed with cumulative sums, so any trailing window (10 s to 10 min) costs the same.
- Slow context is kept with running states: exponential moving averages, running minimum, maximum and 10th percentile, and the rank of the current value among all earlier blocks of the same recording.
- Peak detectors need a few samples after a peak, so each peak is counted in the block where it is confirmed.

**Sequence model on top.** The classifier sees one block at a time, then an HMM links the blocks in time (section 5), because a real state lasts minutes.

**Training set.** Features are computed with the runtime itself, so training and inference use the same code. The set holds every natural recording (weight 3) and two spliced copies per participant (60-240 s pieces of the participant's sessions in random order, so that the phase order cannot be learnt). Ten recordings with a sensor fault or no response are removed from training, blocks with too few rows or less than 50 % labelled rows are dropped, and each block is weighted by its label quality and by an inverse class-frequency weight (power 0.75) because Stress is only about 8 % of the blocks.

**Faulty data.** Temperature outside 20-42 C (a 209 C sensor fault occurs in four recordings) and heart rate outside 30-220 bpm are replaced by the last valid value, a missing channel gets a fallback, and gaps keep the last label (section 10).

## 4. Features

All 197 features are **causal**: a feature of block *b* uses samples up to the end of block *b* only (trailing windows, running baselines, forward-only filters). A heartbeat or a skin conductance response is counted in the block where it is confirmed. A truncation test (recompute after deleting every later sample) changed **0 values in 131 random blocks**.

| family | what it captures |
|---|---|
| EDA level, tonic / phasic, skin conductance responses | sympathetic arousal (sweat glands) |
| BVP energy, spectrum, own beat detector, pulse shape | perfusion, motion, heart period and vagal tone where the E4 drops beats |
| device HR and E4 inter-beat intervals | cardiac load; the E4 beat acceptance rate falls with wrist motion |
| skin temperature | peripheral vasoconstriction and recovery |
| cross-signal coupling, load pack, monotony, deltas | HR-EDA-temperature coherence, short-versus-long trends |
| **person-relative ranks and floors** | each person against their own past, so that unseen people transfer |

Motion is detected without an accelerometer from optical side effects: the pulse rise-time fraction, BVP roughness, and the gap between the E4 beat rate and our own beat detector (the E4 keeps about 5 % of the beats during exercise, ours about 70 %).

![families](assets/families.png)

Every feature has a one-line English description in [`wrist_state_classifier.py`](wrist_state_classifier.py) and a full definition in [`docs/feature_dictionary.md`](docs/feature_dictionary.md). Design choices and costs: [`docs/features.md`](docs/features.md).

## 5. Decision smoothing

The model scores every block alone, but a real state lasts minutes, so an isolated flip is almost always an error. The probabilities go through a 3-state HMM that keeps the state with probability 0.9: a causal forward filter, then a backward pass over the **next 3 blocks only** (fixed-lag smoothing), then an argmax weighted by the class weights (Rest 0.8, Stress 4.0, Activity 1.0).

This 30 s delay is the **only** use of later data. `lag = 0` (an ONNX metadata value) makes the whole pipeline strictly causal and scored 72.

![lag](assets/lag.png)

A streaming demo shows the two labels a device would show: a provisional one at once, the final one 30 s later ([`streaming/`](streaming/)).

## 6. Validation

Leave-one-participant-out over the 35 participants, with post-processing tuned nested over 5 participant groups and a paired participant bootstrap for the intervals. Each change is judged on four views of the data:

| view | what it is | what it prevents |
|---|---|---|
| natural | the recordings as they are | - |
| splice | 60-240 s chunks of one person's sessions in random order | learning the phase order |
| hard | 30-300 s chunks plus random sensor gains | learning durations and sensor gain |
| crop | 15-35 min crops starting anywhere | a calm start being assumed |

This rule rejected several changes that looked good locally (for example a model trained on natural recordings only: +0.050 locally, **70 officially**, because it learnt the protocol). Details: [`docs/validation_and_experiments.md`](docs/validation_and_experiments.md).

## 7. Results

![score history](assets/score_history.png)

| version | change | local macro-F1 (natural) | official |
|---|---|---:|---:|
| v1 | XGBoost on window statistics | 0.576 | 69 |
| v4 | LightGBM, 157 causal features | 0.711 | 71 |
| v18 | XGBoost, class weights, corrupted recordings removed, causal HMM | 0.737 | 72 |
| v20 | v18 + 30 s fixed-lag smoothing | 0.742 | 74 |
| **final** | **v20 model, rewritten runtime (about 2x faster, input repair)** | **= v20** | **75** |

Per class (leave-one-participant-out, natural view): Rest 0.826, Stress 0.510, Activity 0.891, macro 0.742.

## 8. What did not help

The model and feature set were checked as carefully as the pipeline, always with the exact training recipe of the submitted model.

![models](assets/models.png)

| experiment | result |
|---|---|
| LightGBM (depth 3, tuned) | -0.16 pt at 500 trees, -1.04 pt at 300 trees; faster, but not better |
| XGBoost depth 3 | +0.08 pt, inside the noise |
| CatBoost (many regularised configurations) | 0.6-1.4 pt below XGBoost |
| logistic regression distilled from XGBoost | -3.3 pt at best |
| **nested feature elimination** (ranking learnt on the training groups only) | flat from 197 to 60 features, **-3.6 pt at 20** |
| look-ahead features (neighbouring blocks, up to 30 s) | +0.011 locally, **73 officially** |
| regularised CatBoost on the 80 best features | +2 pt locally, **71 officially** |

![rfe](assets/rfe.png)

Fewer features do not reduce overfitting here: the train-validation gap stays at 0.20 from 197 down to 60 features. The lesson, repeated several times: local gains below about 1 point are noise, and only smoothing and speed transferred to the leaderboard.

## 9. How the score was optimised

**Accuracy (macro-F1)**

| lever | what was done | effect |
|---|---|---|
| Validation | leave-one-participant-out, nested tuning, four views that break the protocol ([section 6](#6-validation)) | selected changes that transfer; rejected several that looked good locally |
| Class imbalance | class weights (inverse frequency to the power 0.75) and decision weights tuned nested (Stress x4, Rest x0.8) | Stress is the rare class that macro-F1 punishes |
| Training data | corrupted recordings removed, quality weights per block, spliced copies of the recordings | stops the model from learning the phase order and the 209 C sensor fault |
| Features | 197 causal features, motion markers without an accelerometer, person-relative ranks for unseen people | Stress-vs-Rest AUC of HR 0.63 to 0.71, EDA 0.57 to 0.67 |
| Time | HMM smoothing with a 30 s look-ahead | **+2 official points** (72 to 74) |
| Model choice | XGBoost against LightGBM, CatBoost, tuned hyper-parameters, logistic regression, feature elimination ([section 8](#8-what-did-not-help)) | nothing beat it outside the noise |

**Speed (MET)**

| lever | what was done |
|---|---|
| Vectorisation | the whole `run()` is numpy / scipy with no Python loop over samples; window statistics from cumulative sums |
| Exact fast paths | direct calls of the compiled kernels behind `find_peaks` and the pandas rolling windows, checked against the public API at import |
| Faster trees | the ONNX input is duplicated with NaN replaced by -inf, so the trees need no missing-value test and ONNX Runtime takes its faster loop, with exactly the same leaves |
| Memory | reusable scratch buffers, the feature matrix written in place, one warm-up call when the model is loaded |
| Inference | one thread, sequential execution, a single 4 MB model |
| Cost-aware design | a larger model was rejected whenever its F1 gain did not pay for its time |

Result: **2.2x faster with identical labels** (51 to 23 ms at 35 min), worth about one official point. The speed term at 35 min went from 16.6 to 18.5 of 20, and the memory per call from 24.8 MB to 3.4 MB.

## 10. Robustness and speed

The runtime repairs faulty inputs without changing clean recordings: temperature outside 20-42 C and heart rate outside 30-220 bpm take the last valid value, a missing temperature becomes 33 C, a missing heart rate is rebuilt from the inter-beat intervals, and gaps keep the last label. 65 of 65 contract and corruption cases pass ([`tests/`](tests/)).

![robustness](assets/robustness.png)

A missing EDA or BVP channel is not compensated (-12.9 and -18.9 pt): the model was trained with every channel present.

The whole `run()` is vectorised numpy / scipy with no Python loop over samples, and exact fast paths are checked against the public API at import. Peak memory is 3.4 MB.

![speed](assets/speed.png)

Mean of 50 interleaved calls of both runtimes on one pinned core of a laptop, one ONNX thread, recordings of 14.1 / 25.0 / 34.8 min (the closest in the data). Absolute times differ by up to 1.6x between the cores of this machine (the same test on another core gave 19 / 28 / 37 ms against 42 / 61 / 82 ms), the ratio stays at 2.2x. Further benchmarks: [`reports/resources.md`](reports/resources.md).

## 11. Repository and how to run

```
wrist_state_classifier.py    the runtime: input repair, features, ONNX call, HMM smoothing, output
wrist_state_classifier.onnx  XGBoost model + metadata (feature list, smoothing parameters, class weights)
wrist_state_classifier.zip   the competition package (the two files above)
cli.py                       single entry point: test | bench | verify | package | train | compare
tools/                       zip builder and zip check
tests/                       65 robustness cases, resource benchmark
train/                       rebuild of the model from the raw data
streaming/                   online use in 10 s chunks
docs/                        features, validation, robustness, innovations, feature dictionary
reports/                     benchmark reports and the log of every submission
assets/                      README figures and their script
```

The competition data and the organisers' `competition_base_class.py` (starter kit) are **not included**. Put `competition_base_class.py` at the repository root and the `STRESS/`, `AEROBIC/`, `ANAEROBIC/` parquet folders in `data/` (or set `WRIST_DATA`).

```bash
pip install -r requirements-runtime.txt     # numpy, pandas, scipy, onnxruntime (+ pyarrow, scikit-learn)
pip install -r requirements-train.txt       # + xgboost, onnx, onnxmltools, ... for training
```

```python
import pandas as pd, wrist_state_classifier
model = wrist_state_classifier.get_model()                    # ONNX Runtime, 1 thread
frame = pd.read_parquet('data/STRESS/S01.parquet').drop(columns='Phase')
labels = model.run(frame)                                     # DataFrame, column 'Activity', same index
```

| command | what it does |
|---|---|
| `python cli.py verify` | check of the competition zip: 2 files, training libraries blocked, `run()` on the 85 recordings, output contract, time at 15 / 25 / 35 min |
| `python cli.py test` | 65 contract and corruption cases + degradation study |
| `python cli.py bench` | time versus length, memory, ONNX statistics, cold start |
| `python cli.py package` | build the zip from `wrist_state_classifier.py` + `wrist_state_classifier.onnx` |
| `python cli.py train` | rebuild the model from the raw data (about 2.5 min on CPU) |
| `python cli.py compare` | retrained package versus the submitted one |

The retrained model matches the submitted one to 99.4 % of the labels. The trees are not bit-identical because XGBoost's row sampling differs between Linux and Windows for the same seed ([`train/README_train.md`](train/README_train.md)). The development notebooks and lab scripts quoted in the docs are not part of this repository.

## 12. Limitations

- **Stress is the weak class** (F1 0.51 natural, 0.32-0.34 on the protocol-breaking views). Some participants show almost no wrist response, and EDA needs about 84 s to reach half its response, longer than a 30 s task.
- **All Activity training data is ergometer cycling.** The strongest features may be partly specific to pedalling.
- **Start of the recording.** The error rate is about 26 % in the first 2 min against 12 % after 5 min, because person-relative references need history. A causal fix recovered at most 0.3 pt.
- **Local scores are noisy.** With 35 participants the paired bootstrap interval is about +-0.9 pt, so small differences in this repository should not be over-read.
- **Batch, not streaming.** `run()` recomputes the whole recording. An incremental version is possible because every feature is a trailing window or a running state, but it is not written.

## 13. AI tools, pretrained models and data declaration

- **AI assistant:** Claude Code (Anthropic) was used for code, analyses and documentation. Decisions were taken on measured results, and every number comes from a script or report in this repository.
- **Pretrained models:** none in the submission. The ONNX model is an XGBoost model trained from scratch on the competition data. Tabular foundation models were evaluated offline only and never used or distilled into the submitted model.
- **External data:** none. Only the sponsor-provided training data (85 recordings, 35 participants).

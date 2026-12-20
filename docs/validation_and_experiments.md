# Validation protocol and experiments

Sources: `reports/submission_log.csv` (every submission with its local and official score) and the experiments of the project, run on rented GPU / CPU machines.

"pt" = official points = 80 x delta macro-F1.

## 1. Data and metric

- 85 recordings (STRESS, AEROBIC, ANAEROBIC sessions) from 35 participants: S01-S18 = protocol v1, f01-f18 =
  protocol v2, some sessions missing. Lengths are 14-52 min, median 33 min. The natural view has 14 746 scored
  10 s blocks.
- The metric is reproduced exactly:
  - 10 s windows; window label = majority of the rows, ties -> first occurrence;
  - phases outside the mapping (`Undefined`) are not scored;
  - macro-F1 **pooled** over all windows.
- Our code reproduces the stored block labels of all 85 recordings. Aligning windows on the wall clock instead
  of the first sample moves the score by +0.0016 only.
- 10 recordings are "corrupted":
  - 4 with the 209 C temperature fault;
  - 5 collapsed;
  - 1 without any stress response (f13, also excluded by the dataset authors).

  They are removed from training but kept in evaluation. They hold 12 % of the scored blocks and 27 % of the
  errors (macro-F1 0.528 on them vs 0.784 on the clean recordings).

## 2. Protocol

### 2.1 Splits
| split | use |
|---|---|
| **LOSO, 35 folds** | main estimate: train on 34 participants, test on the held-out one |
| **5 fixed participant groups** | cheaper screening, and **nested** tuning of every post-processing parameter. A 5-group number is never compared with a LOSO number. |
| 6-person "holdout" (S16, S17, S18, f11, f12, f13) | kept out of model selection from notebook 18 on. It was reused across notebooks, so by the end it was a second opinion, not a true holdout. |
| official leaderboard | the only unseen test, read as an integer and with its own noise (section 4) |

### 2.2 Views
The validation recordings do not follow the training protocol. Every candidate is therefore scored on views that
destroy the phase order and duration. Features are recomputed from the start of each piece, as run() would do.

| view | construction | role |
|---|---|---|
| natural | the 85 recordings as recorded | comparable over the whole history |
| splice | one person's phases cut into 60-240 s chunks, shuffled across their sessions, re-joined (seed 0; seeds 1-2 are used for training) | breaks protocol order |
| hard | 30-300 s chunks, random start, sensor gains EDA x0.5-2 and BVP x0.5-2, temperature +-1.5 C | new-device / free-living robustness |
| crop (from notebook 29) | 3 random 15-35 min crops per recording, starting anywhere | matches the official statement "15-35 min, may start in any state" |
| cut10 / cut2 | recordings cut in 10 / 2 min pieces | short-context stress test (cut2 later judged irrelevant: official recordings are >= 15 min) |

Decision metric: **mean2 = (natural + splice) / 2**, with hard (and later crop) required not to degrade.
Submission bar: **+0.01 mean2** (about +0.8 pt), and later also a prediction switch rate <= v20 (section 4).

### 2.3 Training recipe of the submitted model (v18 / v20)
- Rows:
  - the natural recordings, weight x3;
  - 2 spliced copies per training participant;
  - the 10 corrupted recordings removed;
  - blocks with >= 320 rows and >= 50 % scored rows.
- Sample weight = class weight x scored fraction x label purity.
- Class weight = (balanced weight)^0.75 ("pow75"), normalised so that the mean row weight is 1.
- XGBoost `multi:softprob`, 500 rounds, eta 0.05, depth 6, min_child_weight 5, subsample 0.8, colsample 0.6,
  lambda 5, alpha 0.1, hist, 256 bins (the training lab of the project).
- The final model is refit on all participants with the same recipe, then exported to ONNX.
  Parity ONNX vs XGBoost: max |dp| 6.9e-7, label agreement 1.0.

### 2.4 Nested post-processing
- HMM `stay` in {0.5, 0.8, 0.9, 0.95, 0.98}, Stress decision weight in {1 ... 4} (later up to 6), Rest weight in
  {0.8, 1, 1.25}, smoothing lag in {0 ... 3}.
- For each of the 5 groups, these are chosen on the out-of-fold predictions of the other 4 groups and applied
  to the 5th. Every quoted local score is therefore nested.
- Submitted values: stay 0.9, Rest 0.8, Stress 4.0, lag 3. These were the most frequent choices; Stress 4.0 was
  the top of the grid.

### 2.5 Uncertainty
- **Paired participant bootstrap** (5 000 draws) of the difference between two models evaluated on the same
  blocks. We report the 95 % CI and the share of draws where the candidate wins.
- With 35 participants the CI half-width between close models is about **+-0.011 F1 (+-0.9 pt)**.
- Resampling 8-20 people gives an SD of (v20 - v18) of 0.3-0.7 pt.
- Gains below about 1 pt cannot be resolved locally, and are invisible on an integer leaderboard.

## 3. Main experiments and what we learned

### 3.1 Features (v1 -> v6): the large gains
| step | mean2 | official |
|---|---:|---:|
| v1 window statistics | 0.561 | 69 |
| v2 causal multi-scale + splice | 0.623 | 70 |
| v3 HRV / pulse / load | 0.671 | 70 |
| v4 reactivity / quality | 0.675 | 71 |
| v6 strictly causal + natural x3 | 0.689 | 71 |

Removing the hidden look-ahead (v4 -> v6) cost nothing measurable. From notebook 27 on, every new family was
neutral or negative (see [features.md section 4](features.md#4-what-did-not-make-it-feature-side)).

### 3.2 Models
| model (same features unless stated) | result | decision |
|---|---|---|
| LightGBM 500 trees | 0.675 mean2 (v4 era) | kept until v6 |
| XGBoost 0.669, CatBoost 0.661, logistic regression 0.634, TabM 0.630 | (v4 era) | - |
| XGBoost + pow75 weights + corrupted recordings out (v18) | 0.690 vs 0.6875 (CI -0.010..+0.015) | official 72, kept |
| LightGBM 1 000 trees | +0.003 F1 but +10 ms ONNX | net loss |
| GRU / 1D-CNN on raw signals | 0.639 / 0.648 | below boosting; CNN too slow |
| TabPFN (offline) | 0.687 vs 0.692 LightGBM | no gain; unusable on 1 core |
| LimiX-16M / Kumo-Tabular (offline, in-context) | +0.34 pt / -0.81 pt crop; LimiX mean2 -1.04 pt | not deployable, no consistent gain |
| RealMLP | -0.18 pt crop | rejected |
| CatBoost depth 4, crop training (notebooks 34-35) | local crop +1.6 to +2.0 pt, hard -7.7 to -8.3 pt | official 74 (197 features) / 71 (80 new features) |
| model averages (LightGBM + XGBoost + hierarchical) | +0.005 | below bar |
| capacity: depth 4 / mcw 20 vs v20 | 0.774 vs 0.770 (5 groups, clean) | capacity is not the bottleneck |

### 3.3 Class imbalance and weighting (notebook 19, later a 24-variant study)
Stress is the minority class: under pow75 a Stress row weighs about 3.5x a Rest row.

| scheme | 5-group mean2 |
|---|---:|
| **pow75 (kept)** | **0.6882** |
| balanced | 0.6867 |
| sqrt | 0.6857 |
| none | 0.6827 |
| class-balanced beta | 0.6814-0.6838 |
| focal gamma 1 / 2 | 0.6791 / 0.6777 |
| asymmetric focal | 0.6720-0.6769 (Stress recall 0.64 but precision 0.42) |

The study of 24 sample-weight variants (per person / per phase balance, onset ramps, post-task Rest down-weighting,
difficulty reweighting) found none above +0.22 pt, and none survived removing its top-2 participants. Lesson:
the nested decision weights already set the Rest/Stress trade-off; losses and weights only move it.

### 3.4 Temporal modelling and smoothing
- **Temporal stacking** of probabilities (LR / LightGBM meta) and **hierarchical** Activity-then-Stress models:
  -0.007 to -0.015. They learn phase durations and hurt the splice view.
- **HMM variants** (notebooks 25, 33), nested:

  | variant | result |
  |---|---|
  | per-class stay | +0.30 to +0.47 pt in notebook 33, -0.15 pt in notebook 25 (within selection noise) |
  | minimum duration | +0.20 pt |
  | asymmetric transitions | +0.31 pt, but they encode the protocol order, so excluded |
  | emission power, prior-scaled emissions | no gain / -1.70 pt |
  | logistic stacker over b-3..b+3 | no gain |

- **Error analysis** (notebook 26, v20 LOSO natural): 2 449 errors in 14 746 blocks (16.6 %). By origin, 86 %
  come from the model, 8 % from smoothing and 6 % from decision weights. Errors are persistent: 76 % sit inside
  predicted segments of >= 2 min. Score at stake per confusion cell (if every error of the cell were fixed):

  | true -> predicted | blocks | pt at stake | note |
  |---|---:|---:|---|
  | Stress -> Rest | 378 | +6.1 | half TMCT |
  | Rest -> Stress | 399 | +3.8 | mostly post-task Rest |
  | Rest -> Activity | 709 | +2.9 | post-exercise Rest |

  Stress <-> Activity confusions across session types (v1 cycling at 60-85 rpm -> Stress, speaking tasks ->
  Activity) are 23 % of errors. Clustering the errors (DBSCAN / HDBSCAN) found no dense error type.
- **Start of recording** (notebook 29, crop view):

  | time since crop start | error rate |
  |---|---:|
  | 0-2 min | 26.5 % |
  | 2-5 min | 20.2 % |
  | 5-20 min | ~12 % |

  A recording that starts in Stress has 32 % errors in its first 5 min. Removing the 11 start-anchored features:
  -0.98 pt (CI -2.17..+0.13), official 73. Removing all 41 start-dependent features: -1.67 pt. Training on crops:
  -0.88 pt.

### 3.5 Look-ahead study (notebooks 20-25)
Look-ahead budget <= 30 s, our own rule. The organisers allow look-ahead, but the jury penalises it.

| option | LOSO / 5-group result | official |
|---|---|---|
| fixed-lag HMM smoothing, lag 0 / 1 / 2 / 3 (v18 model, stay 0.9) | 0.680 / 0.689 / 0.695 / 0.699 mean2 | lag 0 = 72, lag 3 = **74** |
| v20 = v18 + lag 3: LOSO mean2 0.6962 vs 0.6899 (+0.0062, CI -0.003..+0.015, 90 %), hard +0.0085 (CI +0.003..+0.013) | holdout 0.634 vs 0.621 | **74** |
| 105 hand-made look-ahead features (future change, centred contrasts, <= 30 s) | -0.5 to -0.9 pt at lag 0 | not submitted |
| features of the block 30 s later + 100 past / future context features (v22) | +0.0108 mean2 (CI +0.003..+0.019), holdout +0.0105 | 73 |
| v22 with stronger causal smoothing (v24, 9.8-10.8 switches / h) | stability matched to v20 | 73, 73 |
| v20 with lag 0, i.e. strong but causal smoothing (v25 diagnostic) | - | 72 |

Conclusion from four official points: the +2 of v20 comes from **centred smoothing of the model probabilities**.
It does not come from stability alone (v25) or from look-ahead features (v22 / v24).

## 4. The local-vs-official lesson

| submission | local prediction | official vs reference | verdict |
|---|---|---|---|
| v1 -> v4 | mean2 +0.114 (about +9 pt) | +2 | local gains about 5x too large |
| v7 natural-only | natural +0.050, splice / hard -0.09 to -0.10 | 70 (< v6 71) | protocol learning caught by splice / hard |
| v18 -> v20 (smoothing) | +0.5 pt | **+2** | temporal smoothing under-estimated locally |
| v22 (look-ahead features) | +0.9 pt (CI > 0) | -1 | features with future context did not transfer |
| v30 (pulse respiration) | +0.39 pt crop | -1 | noise-level gain |
| v29 (no start-anchored min / max) | -0.98 pt crop | -1 | consistent |
| v35 CatBoost, 80 new features | +2.0 pt crop (clean metric) | -3 | recording-relative features did not transfer |
| v35 CatBoost, 197 v20 features | +1.6 pt crop, -7.7 pt hard | 0 | neither the gain nor the loss showed |
| v20_fast (same labels, faster) | +0.7 pt (speed only) | 0 | below integer resolution |

What we take from it:
1. **35 participants are not enough to rank changes below about 1 pt.** The official set is a different
   population and protocol, and the leaderboard is an integer read of one noisy sample.
   v20 = 74 is the best of about 15 submissions, so part of it is probably selection luck.
2. **Views that break the protocol caught every protocol-learning model** (v7, temporal stacking, +62 features).
   No crop / natural metric predicted *which* physiological change would transfer.
3. **Feature-level look-ahead and recording-relative features gained locally and failed officially.**
   Smoothing the probabilities of a fixed causal model was the one robust gain. We therefore kept the simplest
   model and spent the remaining time on robustness, speed and documentation, not on further tuning.
4. **The class-switch rate** of the predictions is a cheap extra check: v22 switched class 10.9 times / h, v20
   7.7 times / h, the truth 4.9 times / h. A candidate should not be less stable than the reference.

## 5. Open questions we could not settle
- The exact window anchor of the official scorer (first sample vs wall clock): +0.0016 locally, so minor.
- Whether lag 1 / 2 (10 / 20 s) keeps most of the official +2. The zips exist (`submissions/v28_v20_lag{1,2}_*.zip`)
  but were never submitted. Locally lag 2 keeps about 80 % of the lag-3 gain (0.6947 vs 0.6799 at lag 0 and 0.6988 at lag 3).
- How the cycling-only Activity training transfers to other activities: not measurable with this data.

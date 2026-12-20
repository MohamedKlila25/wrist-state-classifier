# Training the submitted model (v20 trees, shipped in the final package v37, official score 75)

This folder rebuilds the submitted model from the raw training parquet files only (no external data, no
pretrained model, no AutoML).

| file | role |
|---|---|
| `train_model.py` | the whole training pipeline: block features, training set, weights, XGBoost, ONNX export, package |
| `compare_with_submitted_model.py` | compares a retrained package with the submitted zip on the 85 training recordings |

Both import the final runtime `../wrist_state_classifier.py` (and `../competition_base_class.py`, `../tools/`): the training features
are computed by the same functions as `run()` (`read_sensors` -> `Grid` -> `build_features`), so training == inference.

## Usage

```bash
pip install -r ../requirements-train.txt
python ../cli.py train   [--data <folder with STRESS/ AEROBIC/ ANAEROBIC/>] [--out ../build] [--device cpu|cuda]
                             [--nthread 4] [--jobs 4] [--tune-post] [--seed 42] [--v20-features]
python ../cli.py compare [--ref ../wrist_state_classifier.zip] [--new ../build/wrist_state_classifier.zip]
```

`--data` defaults to `$WRIST_DATA`, else `<repository>/data`. Outputs in `--out` (default `build/`):
`wrist_state_classifier.zip` (`wrist_state_classifier.py` + `wrist_state_classifier.onnx`, ready to submit, same 19 ONNX metadata keys as the
submitted model), the folder `wrist_state_classifier/`, the XGBoost model (`.ubj`), the feature-table cache
(`blocks_runtime.parquet`, reused on the next run; `--rebuild` ignores it) and
`v20_v18_pow75__lag3_xgboost_train_summary.json` (rows, class weights, parameters, ONNX hash, versions, timings).

## What the script does (= the final cell of `notebooks/20_hf_lookahead_30s.ipynb`)

1. **Block features.** Each recording is processed alone, exactly as `run()` does: `wrist_state_classifier.read_sensors`,
   `Grid` (10 s blocks), `build_features` (input sanitation included), 197 causal features (`wrist_state_classifier.FEATURES`).
   Versus the development runtime that produced the submitted trees (`submission_src/wrist_v8.py`, no sanitation),
   measured on the 47 725 blocks of the feature table: 195 / 197 columns bit-identical and 2 within 1e-15 on every
   block outside the 4 temperature-fault participants. The only real difference is intended: in the spliced
   recordings of S02, S05, S07 and S09, pieces of their faulty recordings (skin temperature ~209 C) now enter the
   trailing windows sanitised, which changes 20 temperature / cross-signal columns on 1 625 of the 38 796 training
   rows (the faulty recordings themselves are never training rows). `--v20-features` switches the sanitation off
   during training to reproduce the original v20 feature table.
2. **Labels.** Block label = majority class of the rows (phase mapping of the organisers; tie -> class seen first).
3. **Training views.** Every natural recording + 2 spliced recordings per participant (all of the person's recordings
   cut at phase boundaries into 60-240 s pieces, shuffled, concatenated; seeds `1000 k + 1` and `1000 k + 2`,
   k = rank of the participant id). The splices teach the model that a recording may start in any state.
4. **Training rows.** Blocks with >= 320 rows and >= 50 % labelled rows, not from the 10 corrupted recordings
   (temperature fault > 1 % of samples: AEROBIC S07, S09, ANAEROBIC S02, S05; collapsed signals: AEROBIC S16, S17,
   STRESS S15, S17, f17; no stress response: STRESS f13) -> **38 796 rows** (12 936 natural, 25 860 spliced),
   classes Rest / Stress / Activity = 15 678 / 2 994 / 20 124.
5. **Weights.** class weight `(N / 3 n_c) ** 0.75` normalised to a mean of 1 (Rest 0.908, Stress 3.143,
   Activity 0.753) x labelled share x purity x 3 for natural rows, normalised to a mean of 1.
6. **XGBoost 3.4.1** `multi:softprob`, 500 rounds, eta 0.05, depth 6, min_child_weight 5, subsample 0.8,
   colsample_bytree 0.6, lambda 5, alpha 0.1, `hist`, 256 bins, base_score 0.5, seed 42.
7. **Post-processing** written in the ONNX metadata and applied by `run()`: HMM forward filter (stay 0.9),
   fixed-lag backward pass over the next 3 blocks (30 s look-ahead), decision weights Rest 0.8 / Stress 4.0 /
   Activity 1.0. These values were chosen on the leave-one-subject-out out-of-fold probabilities (grid stay
   {0.5, 0.8, 0.9, 0.95, 0.98} x Stress {1, 1.5, 2, 3, 4} x Rest {0.8, 1, 1.25}, mean macro-F1 of the natural and
   spliced views); `--tune-post` re-runs this 35-fold LOSO and uses the re-tuned values. Its tuning function
   was checked to return exactly what the project's `scripts/lab20.tune_post` returns on the same probabilities; the
   full 35-fold run was not repeated for this README (the v20 values come from the notebook run: LOSO OOF score
   0.6988, LOSO macro-F1 natural 0.742 / splice 0.650).
8. **Export.** `onnxmltools.convert_xgboost` (opset 15), ZipMap removed, output `probabilities`, the 19 metadata
   keys of `wrist_state_classifier.onnx` (same values); ONNX vs XGBoost parity checked (max |dP| 8.9e-7).

## Verification against the submitted model (Windows 11 laptop, Python 3.13.1, numpy 2.5.4)

Reference = the submitted package `wrist_state_classifier.zip` (v37, official 75: v20 trees + final runtime).

| retrained model | identical trees | max abs dP (15 964 blocks) | `run()` labels identical (rows / blocks) | in-sample macro-F1 |
|---|---|---|---|---|
| submitted package (reference) | - | - | - | 0.9182 |
| this script, default (final-runtime features), CPU, seed 42, 3 threads, 2026-11-30 | no | 0.400 | 99.45 % / 99.44 % | 0.9164 |

Measured with the previous version of this script (v20 runtime `wrist_v8` for features and `run()`; reference =
the v20 zip, in-sample F1 0.9163):

| retrained model | identical trees | max abs dP | `run()` labels identical (rows / blocks) | in-sample macro-F1 |
|---|---|---|---|---|
| CPU, seed 42 (2 or 4 threads: same trees) | no | 0.286 | 99.39 % / 99.39 % | 0.9144 |
| seed 43, vs the submitted model | no | 0.349 | 99.35 % / 99.34 % | 0.9164 |
| seed 43 vs seed 42 (both local) | no | 0.300 | 99.37 % / 99.36 % | - |

The retrained package also passes `cli.py verify` (85 recordings, output contract, training libraries blocked).

In-sample macro-F1 = all 85 recordings, 14 746 scored blocks, full `run()` (it measures fit, not generalisation; the
LOSO estimate of v20 is 0.742 natural / 0.650 splice).

**Why it is not bit-identical.** v20 was trained on a rented Linux machine (Python 3.12.4, numpy 2.5.5, XGBoost
3.4.1, 8 threads). Two measured causes:
- *Same data, other random draws.* 99.17 % of the 62 221 split thresholds of the submitted trees are exactly
  histogram cut points of the rebuilt training matrix (cut points depend only on the data and the weights), for
  192 of the 197 features 100 %: rows, labels and weights are the same. Yet tree 0 already splits `ibi_mean_60` at
  another cut point: XGBoost draws a different row sample from the same seed on Windows (its sampling uses the C++
  standard-library distributions, which differ between MSVC and GCC). Thread count does not matter (2 vs 4 threads:
  identical trees).
- *5 features differ slightly between the two platforms* (measured with the v20 runtime) (`bvp_d1_rel_10`, `bvp_d2_rel_10`, `pamp_acwr`,
  `hr_rel_min`, `scr_amp_sum_60`: 249 thresholds are not local cut points, nearest local cut 1e-4 relative,
  max 4.5e-2 for `pamp_acwr`): floating-point differences of the BVP derivative / beat-amplitude computations
  between the two numpy builds. The 17 natural-block features stored from the Linux run (analysis table
  `blocs_tous.parquet`) are bit-identical to the rebuilt ones.

The difference between the retrained and the submitted model is therefore the size of a seed change (row 3 of the
table), with the same in-sample quality. Bit-identical trees need Linux x86-64 + the library versions above.

## Run time (shared 12-thread laptop, measured)

| step | time |
|---|---|
| block tables (85 recordings + 70 spliced recordings, 4 workers) | 23 s |
| XGBoost 500 rounds, 4 threads | 109 s (205 s when the machine was busy) |
| XGBoost, 2 threads | 488 s (machine busy) |
| ONNX export + parity + zip | < 5 s |
| **total, default options** | **137 s** (2026-11-30, final-runtime features from cache, 3 threads: 141 s, fit 132 s) |
| `--tune-post` (35 LOSO fits more) | not run to the end here (machine shared): about 35 x the 4-thread fit time, ~1 h on an idle 4-core CPU (estimate) |
| `compare_with_submitted_model.py` (2 x 85 `run()` calls) | 29-37 s |

`--device cuda`: the XGBoost 3.4.1 wheel is built for CUDA 13; with the laptop's driver (560.94, CUDA 12.6) XGBoost
sees no GPU and silently trains on the CPU (the script now prints a warning). On a working GPU the model is a
seed-like variant, not the submitted trees; the data set is small (38 796 x 197), so the CPU is fast enough.

## Determinism notes
- Feature tables: deterministic (fixed numpy generators for the splices; no other randomness).
- Training row order: blocks sorted by (`subject|protocol|view|seed`, block), exactly as in the original table; it
  matters because XGBoost row sampling follows the row order.
- `OMP_NUM_THREADS` etc. are set to 1 for numpy / scipy; XGBoost threads via `--nthread` (no effect on the result).
- ONNX bytes differ run to run only by the random graph name written by onnxmltools; compare trees with
  `compare_with_submitted_model.py`, not file hashes.

Note: `wrist_state_classifier.onnx` (final package) contains exactly the trees of the v20 `wrist_v8.onnx`
(checked attribute by attribute); only two metadata keys (`description`, `runtime`) were added. This script writes
both keys.

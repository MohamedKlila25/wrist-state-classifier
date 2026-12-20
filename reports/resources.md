# Resource efficiency - memory, computational complexity, model size

Reproduce: `python tests/benchmark_resources.py --pkg <package dir or zip> --module <name> --json out.json`
(script: [`tests/benchmark_resources.py`](../tests/benchmark_resources.py)).

Measured on **submissions/v20_fast_same_predictions.zip** (module `wrist_v8`, the model of the official 74 run),
2026-11-29, laptop Intel Alder Lake (Family 6 Model 154, 12 logical CPUs), Windows 11, Python 3.13.1,
numpy 2.5.4, pandas 3.1.1, onnxruntime 1.31.1. **The machine was shared with a training job during the
measurement (cores at 30-80 %)**, so absolute times are pessimistic: earlier quiet-machine measurements of the same
zip gave 25 ms at 15 min and 38-47 ms at 35 min. Re-run the script on the final package on an idle machine.

## Protocol
- Process pinned to **one logical core** (`psutil.Process().cpu_affinity([11])`), `OMP/OPENBLAS/MKL_NUM_THREADS=1`,
  `threadpoolctl.threadpool_limits(1)`; the package itself creates the ONNX Runtime session with
  1 intra-op thread, 1 inter-op thread, sequential execution.
- Input: real recording STRESS/f01 (52 min) continued by STRESS/f03 and f13 on one 64 Hz time axis, sliced to the
  first N minutes. Parquet reading is not timed; everything inside `run()` is (features, ONNX, HMM smoothing,
  output DataFrame).
- MET = mean of 20 calls after 2 warm-up calls; 3 rounds, the median of the 3 round means is reported.

## Execution time vs recording length

| minutes | rows (64 Hz) | 10 s blocks | MET (ms) | median | min | p95 | round means |
|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 19 200 | 30 | **21.2** | 20.7 | 20.2 | 23.4 | 20.9, 21.2, 22.9 |
| 10 | 38 400 | 60 | **27.5** | 26.5 | 25.0 | 30.4 | 26.4, 27.5, 37.8 |
| 15 | 57 600 | 90 | **35.7** | 34.8 | 30.8 | 38.2 | 36.2, 35.7, 33.3 |
| 25 | 96 000 | 150 | **50.9** | 47.6 | 44.3 | 59.0 | 48.7, 52.1, 50.9 |
| 35 | 134 400 | 210 | **58.7** | 58.0 | 54.1 | 64.0 | 61.1, 58.7, 57.2 |
| 60 | 230 400 | 360 | **97.9** | 96.3 | 90.4 | 110.5 | 102.0, 97.9, 94.6 |
| 120 | 460 800 | 720 | **265.0** | 266.1 | 242.2 | 284.9 | 273.7, 265.0, 258.9 |

**Complexity is linear in the recording length, O(n)**:
- fit on 5-60 min: MET = **1.38 ms per minute + 14.3 ms** (R^2 = 0.995); the 14 ms intercept is the fixed cost
  (pandas/ONNX call overhead, output construction);
- fit on all points 5-120 min: 2.09 ms/min - 1.0 ms (R^2 = 0.970), log-log exponent 15-120 min = 0.95.
- The 120 min point is above the 5-60 min line because the cost depends on the content, not only on the length:
  the 60-120 min part alone (other recordings, denser beats / SCRs) takes 137 ms against 93 ms for 0-60 min;
  0-60 + 60-120 = 230 ms vs 270 ms for the full 120 min (~15 % extra, cache effects of a 50-60 MB working set);
  150 min = 350 ms, i.e. +2.7 ms/min after 120 min: still linear, no quadratic term.
- Every algorithm in `run()` is a single pass or a fixed-window operation over the samples (IIR filter, peak
  finding, `bincount`/`cumsum` block aggregation, fixed-length rolling windows over 10 s blocks), then a tree
  ensemble evaluated once per 10 s block, and an HMM forward pass + 3-block fixed-lag backward pass
  (O(blocks x 3^2)).

Model share: the ONNX session alone takes **10.2 ms** for 210 blocks x 197 features (35 min), i.e. ~17 % of the
35 min MET; the rest is feature extraction.

## Official speed term 20 x max(0, 1 - MET / 300 ms)

| minutes | MET (ms, loaded machine) | speed term | earlier quiet-machine MET | speed term |
|---:|---:|---:|---:|---:|
| 15 | 35.7 | 17.62 / 20 | 25 | 18.3 / 20 |
| 25 | 50.9 | 16.61 / 20 | - | - |
| 35 | 58.7 | 16.09 / 20 | 38-47 | 16.9-17.5 / 20 |

## Memory

| minutes | tracemalloc peak of one call (MB) | RSS peak above pre-call RSS (MB) | input frame (MB) |
|---:|---:|---:|---:|
| 15 | 4.8 | 5.3 | 3.1 |
| 35 | 10.2 | 6.8 | 7.2 |
| 120 | 61.2 | 49.9 | 24.6 |

- tracemalloc counts Python + numpy allocations; RSS is sampled every ~1 ms by a background thread (max of 3 calls)
  and includes ONNX Runtime buffers. At the official 15-35 min the transient memory of one call is **5-10 MB,
  about 1.4x the input DataFrame**; the input frame is never copied (read-only float64 views) and never modified.
- Process footprint (fresh process, median of 5): 17 MB empty interpreter -> **149 MB after importing
  numpy / pandas / scipy / onnxruntime** (the libraries, imposed by the evaluation environment) ->
  **173 MB after `get_model()`** (+25 MB: ONNX session with the 1 500 trees).

## Model size and structure (read from the ONNX graph)

| item | value |
|---|---|
| submission zip | 0.75 MB (`wrist_v8.py` 98 KB + `wrist_v8.onnx`), limit 50 MB |
| ONNX file | 3.9 MB, opset ai.onnx.ml 1, a single `TreeEnsembleClassifier` node |
| trees | 1 500 (500 boosting rounds x 3 classes, XGBoost) |
| depth | max 6, mean leaf depth 5.69 |
| nodes | 125 942 (62 221 splits, 63 721 leaves) |
| features | 197 inputs (196 used in at least one split), computed per 10 s block |
| cost per block | 1 500 trees x <= 6 comparisons = <= 9 000 comparisons per 10 s of signal |
| metadata | feature list, class weights (0.8 / 4.0 / 1.0), HMM stay 0.9, lag 3 blocks (look-ahead 30 s) |

## Start-up cost (fresh process, median of 5, same pinned core)

| step | time |
|---|---:|
| import numpy + pandas + scipy.signal + onnxruntime | 2 550 ms (machine under load; cold libraries, Windows) |
| import of the submission module itself | 6 ms |
| `get_model()` (ONNX session creation, metadata parsing) | 141 ms |
| first `run()` on 35 min (no warm-up) | 59 ms (= steady state: no lazy compilation or cache) |

## Summary for the jury
- One 35 min recording is processed in ~40-60 ms on one core (10 s of signal costs < 0.3 ms),
  i.e. > 35 000x faster than real time; complexity O(n) in the number of samples.
- Peak extra memory 5-10 MB per call, model 3.9 MB on disk / +25 MB in RAM; no GPU, no thread pool, only the
  libraries of the evaluation environment.
- Robustness evidence: [robustness_report.md](robustness_report.md) (65 / 65 corruption cases pass the output contract).

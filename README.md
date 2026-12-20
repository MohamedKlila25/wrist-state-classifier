# Rest / Stress / Activity classification from a wrist-worn Empatica E4

![python](https://img.shields.io/badge/python-3.13-3776ab) ![model](https://img.shields.io/badge/model-XGBoost%20%E2%86%92%20ONNX-2f6fdb) ![features](https://img.shields.io/badge/features-197%20causal-2ca58d) ![runtime](https://img.shields.io/badge/run()-12--23%20ms%20on%201%20core-e8603c)

**Huawei Finland Tech Arena 2026, international data-science competition. Final leaderboard score: 75 / 100.**

| | |
|---|---|
| Competition score | **75 / 100** |
| Accuracy | macro-F1 **0.742** on held-out participants (leave-one-participant-out, natural view) |
| Speed | **12 / 17 / 23 ms** for a whole recording of 15 / 25 / 35 min on one CPU core |
| Model | XGBoost, 1 500 trees, ONNX, 0.78 MB package |

The task: label every 10 s block of a wrist recording (BVP 64 Hz, EDA 4 Hz, heart rate, inter-beat intervals, skin temperature, no accelerometer) as **Rest**, **Stress** or **Activity**, for participants never seen in training.

## Score

```
score = 80 x macro-F1  +  20 x max(0, 1 - MET / 0.3 s)
```

- **macro-F1**: F1 of each class averaged with equal weight over all 10 s windows. It rewards the rare Stress class (about 8 % of the windows).
- **MET**: mean time of the whole `run()` call (input, features, model, output) on one CPU core. 10 ms are worth 0.67 points.

## Pipeline

![pipeline](assets/pipeline.png)

1. **Blocks.** Sensors on a 64 Hz row grid are cut into consecutive 10 s blocks from the first sample.
2. **Features.** 197 per block, all causal: a block uses samples up to its own end only (trailing windows, forward-only filters, running baselines). Peaks are counted when confirmed. A truncation test (delete every later sample, recompute) changed 0 values in 131 random blocks.
3. **Model.** XGBoost (500 rounds x 3 classes, depth 6) exported to ONNX.
4. **Smoothing.** A 3-state HMM smooths the block probabilities with a bounded 30 s look-ahead (see [below](#decision-smoothing-with-a-hidden-markov-model)). This delay is the only use of later data.

Feature families: EDA (tonic / phasic, skin conductance responses), BVP (energy, spectrum, own beat detector, pulse shape), heart rate and E4 inter-beat intervals, skin temperature, cross-signal and trend features, and **person-relative ranks** so that unseen people transfer. Motion is detected without an accelerometer from optical side effects (pulse rise-time fraction, BVP roughness, E4 beat acceptance rate). Every feature is described in [`docs/feature_dictionary.md`](docs/feature_dictionary.md).

![families](assets/families.png)

## Feature formulas

`x_b` is the value of a signal in block `b` (10 s). Every window ends at block `b`, never later. The main formulas are below, and all 197 definitions are in [`docs/feature_dictionary.md`](docs/feature_dictionary.md).

### 1. Sweat (EDA)

The signal is split into a slow level and fast bursts. The slow level is the minimum of the last 8 s (32 samples):

```math
\text{tonic}_t = \min(e_{t-31}, \dots, e_t)
\qquad\qquad
\text{phasic}_t = e_t - \text{tonic}_t
```

The level is compared with the lowest level of the same person so far, which cancels the sensor gain:

```math
\text{level}_b = \log \frac{\bar e_b + 0.05}{\min_{k \le b} \bar e_k + 0.05}
```

Here the bar is the mean over 30 s. Peaks of at least 0.01 µS are counted as skin conductance responses over 1 and 3 min.

### 2. Pulse (BVP)

Heart-rate variability comes from the intervals NN between normal beats. It falls under stress and effort:

```math
\text{RMSSD} = \sqrt{\mathrm{mean}\,\left( (NN_{i+1} - NN_i)^2 \right)}
```

The share of each pulse spent rising is the best separator of Activity and Stress:

```math
\text{rise fraction} = \frac{t_{\text{peak}} - t_{\text{foot}}}{\text{length of the cycle}}
```

Roughness compares sample-to-sample jumps of the raw signal with the size of the filtered pulse. Motion makes it rise, so it replaces an accelerometer:

```math
\text{roughness} = \log\left( \frac{\mathrm{mean}\,|v_t - v_{t-1}|}{\mathrm{SD}\,(v^{\text{filtered}})} + 10^{-3} \right)
```

### 3. Heart rate and sweat together

Mental stress moves sweat more than heart rate, and exercise does the opposite:

```math
\text{coupling} = \frac{\Delta_{30\,\text{s}}\,\text{EDA}}{|\Delta_{30\,\text{s}}\,\text{HR}| + 1}
```

### 4. Trends

A fast average (half-life 30 s) is divided by a slow one (half-life 5 min). A sudden rise gives a positive value, a plateau gives zero:

```math
\text{trend}_b = \log \frac{\text{fast}_b + 10^{-3}}{\text{slow}_b + 10^{-3}}
```

The z-score says how unusual the block is compared with the 3 min before it:

```math
z_b = \frac{x_b - \mu_{\text{past 3 min}}}{\sigma_{\text{past 3 min}} + 10^{-6}}
```

### 5. Person-relative rank

Resting levels differ more between people than between states. Each value is therefore ranked among the `n` blocks seen so far for the same person:

```math
r_b = \frac{\text{number of blocks below } x_b \;+\; \tfrac{1}{2}\,\text{number of blocks equal to } x_b}{n}
```

Early in a recording the history is short, so the rank is pulled towards 0.5:

```math
\text{rank}_b = \frac{n \, r_b + 6 \times 0.5}{n + 6}
```

## Decision smoothing with a hidden Markov model

![hmm](assets/hmm.png)

**Why.** XGBoost scores each block alone. A real state lasts minutes, so one block that differs from its neighbours is usually an error. The HMM uses the neighbours to correct it.

**Step 1: how states change.** From one block to the next, the state stays the same with probability 0.9 and moves to each other state with probability 0.05:

```math
T = \begin{pmatrix} 0.90 & 0.05 & 0.05 \\ 0.05 & 0.90 & 0.05 \\ 0.05 & 0.05 & 0.90 \end{pmatrix}
```

**Step 2: forward pass, the past and the present.** The belief of the previous block is moved by `T`, then multiplied by the XGBoost probabilities `p_b`:

```math
\alpha_b \;\propto\; (\alpha_{b-1} \, T) \odot p_b
```

**Step 3: backward pass, the next 30 s.** The same idea in reverse, over the next 3 blocks only, starting from 1 at block `b+3`:

```math
\beta_b \;\propto\; T \, (p_{b+1} \odot \beta_{b+1})
```

**Step 4: decision.** The label is the class with the largest product:

```math
\text{label}_b = \arg\max_{c} \; \alpha_b(c) \times \beta_b(c) \times w_c
\qquad\quad
w = (0.8,\; 4.0,\; 1.0)
```

The weights are for Rest, Stress and Activity. Stress is rare, and macro-F1 counts it as much as the other classes, so it gets a larger weight.

**Effect.** The label of a block is final 30 s after the block ends. This delay raised the official score from 72 to 74. Without it (`lag = 0`) the system is strictly causal.

![lag](assets/lag.png)

## Validation

Leave-one-participant-out over 35 participants, post-processing tuned nested over 5 participant groups, paired participant bootstrap for the intervals. Each change is scored on four views that break the training protocol: natural recordings, spliced chunks in random order, chunks with random sensor gains, and 15-35 min crops starting anywhere. Details: [`docs/validation_and_experiments.md`](docs/validation_and_experiments.md).

![score history](assets/score_history.png)

| version | change | local macro-F1 | official |
|---|---|---:|---:|
| v1 | XGBoost on window statistics | 0.576 | 69 |
| v4 | LightGBM, 157 causal features | 0.711 | 71 |
| v18 | XGBoost, class weights, corrupted recordings removed, causal HMM | 0.737 | 72 |
| v20 | v18 + 30 s fixed-lag smoothing | 0.742 | 74 |
| **final** | **v20 model, rewritten runtime, 2.2x faster** | **= v20** | **75** |

Per class: Rest 0.826, Stress 0.510, Activity 0.891.

## How performance was optimised

| accuracy | speed |
|---|---|
| validation that matches the test (held-out people, protocol-breaking views) | whole `run()` vectorised, no Python loop over samples |
| class weights and nested-tuned decision weights for the rare Stress class | window statistics from cumulative sums |
| corrupted recordings removed, block quality weights, spliced training copies | compiled kernels called directly, checked against the public API at import |
| person-relative features for unseen people | ONNX input duplicated with NaN to -inf: no missing-value test in the trees, same leaves |
| 30 s HMM smoothing: **+2 official points** | reusable buffers, in-place feature matrix, one warm-up call, one ONNX thread |

Other models (LightGBM, CatBoost, tuned hyper-parameters, logistic regression distillation) and feature selection did not beat the submitted XGBoost outside the noise:

![models](assets/models.png)

## Robustness and speed

Faulty inputs are repaired without changing clean recordings: temperature outside 20-42 C and heart rate outside 30-220 bpm take the last valid value, a missing temperature becomes 33 C, a missing heart rate is rebuilt from the inter-beat intervals, gaps keep the last label. 65 of 65 contract and corruption cases pass.

![robustness](assets/robustness.png)

![speed](assets/speed.png)

*Mean of 50 interleaved calls on one pinned core, one ONNX thread. Absolute times vary up to 1.6x between cores of the test laptop; the ratio stays at 2.2x.*

## Repository and usage

```
wrist_state_classifier.py    runtime: input repair, features, ONNX call, HMM smoothing, output
wrist_state_classifier.onnx  XGBoost model + metadata (features, smoothing parameters, class weights)
wrist_state_classifier.zip   the competition package
cli.py                       entry point: test | bench | verify | package | train
tools/  tests/  train/       zip builder and check, 65 robustness cases and benchmark, model training
streaming/                   online use in 10 s chunks
docs/  reports/  assets/     documentation, reports, figures
```

The competition data and the organisers' starter-kit file are not included: save it as `competition_base_class.py` at the repository root and put the `STRESS/`, `AEROBIC/`, `ANAEROBIC/` parquet folders in `data/` (or set `WRIST_DATA`).

```bash
pip install -r requirements-runtime.txt     # numpy, pandas, scipy, onnxruntime
pip install -r requirements-train.txt       # + xgboost, onnx, onnxmltools for training
```

```python
import pandas as pd, wrist_state_classifier
model = wrist_state_classifier.get_model()
labels = model.run(pd.read_parquet('data/STRESS/S01.parquet').drop(columns='Phase'))   # column 'Activity'
```

`python cli.py train` rebuilds the model from the raw data in about 2.5 min; `python cli.py verify` checks the zip; `python cli.py test` and `bench` run the robustness cases and the benchmark.

## Limitations

- **Stress is the weak class** (F1 0.51 natural): some participants show almost no wrist response, and EDA needs about 84 s to reach half its response.
- **All Activity data is ergometer cycling**, so some features may be specific to pedalling.
- **Start of a recording** is harder (error 26 % in the first 2 min against 12 % after 5 min) because person-relative references need history.
- **Local scores are noisy**: with 35 participants the paired bootstrap interval is about +-0.9 point.
- **Batch, not streaming**: `run()` recomputes the whole recording.

## AI tools, pretrained models and data

- **AI assistant:** Claude Code (Anthropic) was used for code, analyses and documentation. Decisions were taken on measured results.
- **Pretrained models:** none. The model is trained from scratch on the competition data.
- **External data:** none. Only the sponsor-provided training data (85 recordings, 35 participants).

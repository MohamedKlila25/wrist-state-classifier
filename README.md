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

Notation: block $b$ lasts 10 s, $x_b$ is a block value, $\mathrm{EMA}_H$ is the causal exponential moving average over blocks with half-life $H$ (smoothing $\alpha = 1 - 0.5^{1/H}$), and $\bar{x}_{b}^{(w)}$ is the mean over the last $w$ blocks. Every window ends at block $b$.

| family | feature | formula |
|---|---|---|
| EDA level | change over 30 s, 1 min | $\bar{e}_b^{(1)} - \bar{e}_{b-3}^{(1)}$, $\;\bar{e}_b^{(3)} - \bar{e}_{b-3}^{(3)}$ |
| EDA, person-relative level | log ratio to the running minimum | $\log\dfrac{\bar{e}_b^{(3)} + 0.05}{\min_{k \le b}\bar{e}_k^{(3)} + 0.05}$ |
| EDA tonic / phasic | tonic, phasic | $\text{tonic}_t = \min(e_{t-31}, \dots, e_t)$ (8 s), $\;\text{phasic}_t = e_t - \text{tonic}_t$ |
| Skin conductance responses | count over 1 / 3 min | peaks of $s_t = \tfrac14\sum_{i=0}^{3} e_{t-i}$ with prominence $\ge 0.01$ or $0.05\,\mu$S, counted in the block where they are confirmed (5.25 s later) |
| Adaptive SCR onsets | threshold | $\text{thr}_b = \max\big(0.002,\; 3 \cdot 1.4826 \cdot \mathrm{MAD}(\dot e)_{\text{previous 12 blocks}}\big)$ |
| Sympathetic EDA band | log power | $\log\big(\overline{y_t^2} + 10^{-10}\big)$, $y$ = EDA band-passed to 0.045-0.25 Hz |
| BVP energy | log SD | $\log\big(\mathrm{SD}(v^{\text{filt}}) + 10^{-3}\big)$, $v^{\text{filt}}$ = BVP band-passed to 0.5-8 Hz |
| BVP roughness (motion) | roughness | $\log\Big(\dfrac{\overline{\lvert \Delta v^{\text{raw}} \rvert}}{\mathrm{SD}(v^{\text{filt}})} + 10^{-3}\Big)$ |
| BVP spectrum | optical heart rate, peak share | $60 \cdot \arg\max_{f \in [0.6, 3.5]\,\mathrm{Hz}} P(f)$, $\;\dfrac{\max_f P(f)}{\sum_{0.5\text{-}8\,\mathrm{Hz}} P(f)}$ |
| Heart-rate mismatch | device vs optical | $\mathrm{HR}_b - \mathrm{HR}^{\text{spec}}_b$ |
| Heartbeat variability | SDNN, RMSSD, pNN50 | $\mathrm{SD}(\mathrm{NN})$, $\;\sqrt{\overline{(\Delta \mathrm{NN})^2}}$, $\;\overline{\mathbb{1}[\lvert \Delta \mathrm{NN} \rvert > 50\,\mathrm{ms}]}$ |
| | Poincare SD2 | $\sqrt{2\,\mathrm{SDNN}^2 - \tfrac12\,\mathrm{SDSD}^2}$ |
| | normal-to-normal beat | $0.3 < \mathrm{IBI}_k < 1.6\,\mathrm{s}$ and $\lvert \mathrm{IBI}_k / \mathrm{IBI}_{k-1} - 1 \rvert < 0.25$ |
| Pulse shape (per cycle) | amplitude, rise fraction, width | $A = v_{\text{peak}} - v_{\text{foot}}$, $\;\dfrac{t_{\text{peak}} - t_{\text{foot}}}{\text{cycle length}}$, $\;\dfrac{\text{area}}{A}$ |
| Cross-signal | HR-EDA coupling | Pearson correlation of the 1 Hz series over 60 s (120 s for temperature pairs) |
| | EDA per bpm | $\dfrac{\Delta_{30\text{s}}\,\mathrm{EDA}}{\lvert \Delta_{30\text{s}}\,\mathrm{HR} \rvert + 1}$ |
| Load pack (7 series) | acute, ACWR | $\mathrm{EMA}_{3}(x)$, $\;\log\dfrac{\mathrm{EMA}_{3}(x) + 10^{-3}}{\mathrm{EMA}_{30}(x) + 10^{-3}}$ (difference for temperature, BVP, pulse) |
| | z-score vs past 3 min | $\dfrac{x_b - \mu_{b-18:b-1}}{\sigma_{b-18:b-1} + 10^{-6}}$, clipped to $\pm 20$ |
| | robust spike | $\dfrac{x_b - \mathrm{median}}{1.4826\,\mathrm{MAD} + 10^{-6}}$ over the 18 previous blocks, clipped to $\pm 20$ |
| | slope over 2 min | least-squares slope of the last 12 blocks |
| Monotony / strain (Foster) | monotony, strain | $\dfrac{\bar{x}^{(6)}}{\mathrm{SD}^{(6)}}$, $\;\log\big(1 + \lvert \textstyle\sum^{(6)} x \rvert \cdot \text{monotony}\big)$ |
| **Person-relative** | percentile rank | $r_b = \dfrac{\#\{k \le b : x_k < x_b\} + \tfrac12 \#\{k \le b : x_k = x_b\}}{n_b}$, shrunk: $\dfrac{n_b\, r_b + 6 \cdot 0.5}{n_b + 6}$ |
| | distance to personal floor | $x_b - P_{10}(x_0, \dots, x_b)$ |
| | distance to recent median | $x_b - \mathrm{median}(x_{b-59}, \dots, x_b)$ |

The person-relative rows apply to 15 core signals (heart rate, EDA, tonic and phasic EDA, temperature, beat intervals, pulse amplitude and rise fraction, BVP energy and roughness, SCR count, RMSSD, HR and EDA SD): each person is compared with their own past, because absolute levels differ more between people than between states. All 197 definitions are in [`docs/feature_dictionary.md`](docs/feature_dictionary.md).

## Decision smoothing with a hidden Markov model

![hmm](assets/hmm.png)

The classifier scores each block alone, but a real state lasts minutes, so an isolated flip is almost always an error. A 3-state HMM (Rest, Stress, Activity) turns the independent block probabilities into a consistent label sequence.

- **Transitions.** $T_{ii} = \text{stay} = 0.9$ and $T_{ij} = (1 - 0.9)/2 = 0.05$ for $i \neq j$. A state therefore lasts 10 blocks (100 s) on average.
- **Emissions.** The model probabilities $p_b = (p_b^{\text{Rest}}, p_b^{\text{Stress}}, p_b^{\text{Activity}})$, clipped to $[10^{-6}, 1]$.
- **Forward filter (causal).** $\alpha_b \propto (\alpha_{b-1}\,T) \odot p_b$, normalised to sum to 1, starting from the uniform distribution.
- **Fixed-lag backward message.** With $\beta^{(\text{lag})}_{b+\text{lag}} = \mathbf{1}$, $\;\beta_b = T\,\big(p_{b+1} \odot \beta_{b+1}\big)$, normalised, computed over the next $\text{lag} = 3$ blocks only (fewer at the end of the recording).
- **Decision.** $\hat{y}_b = \arg\max_c\; \alpha_b(c)\,\beta_b(c)\,w_c$ with class weights $w = (0.8,\ 4.0,\ 1.0)$ for (Rest, Stress, Activity). The large Stress weight offsets the rarity of Stress, which macro-F1 penalises.

The label of a block is final 30 s after the block ends; with `lag = 0` the pipeline is strictly causal (official score 72 instead of 74). `stay`, `lag` and the class weights are stored in the ONNX metadata and tuned on out-of-fold probabilities, nested over participant groups.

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

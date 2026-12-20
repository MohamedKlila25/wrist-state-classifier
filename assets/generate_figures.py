"""README figures (PNG). Run from the repository root:  python assets/generate_figures.py

Every number below was measured and is documented in docs/ and reports/ (source named in each function).
The nested-RFE curve is read from assets/rfe_curve.csv.
"""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
INK, MUTED, GRID = '#1f2937', '#6b7280', '#e5e7eb'
GREY, BLUE, ORANGE, GREEN = '#9ca3af', '#2f6fdb', '#e8603c', '#2ca58d'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'axes.axisbelow': True, 'font.family': 'DejaVu Sans',
                     'savefig.dpi': 140, 'savefig.bbox': 'tight'})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print('wrote', name)


def pipeline():
    """Pipeline of one run() call (docs/features.md, wrist_state_classifier.py)."""
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 100), ax.set_ylim(0, 34), ax.axis('off')

    def box(x, w, title, body, fc='#f3f4f6', ec=MUTED):
        ax.add_patch(FancyBboxPatch((x, 3), w, 27, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, 28, title, ha='center', va='top', weight='bold', fontsize=9.5, color=INK)
        ax.text(x + w / 2, 24, body, ha='center', va='top', fontsize=7.8, color=INK, linespacing=1.4)

    def arrow(x0, x1):
        ax.annotate('', (x1, 16.5), (x0, 16.5), arrowprops=dict(arrowstyle='->', color=INK, lw=1.2))

    box(0.5, 14, 'E4 recording', 'BVP 64 Hz\nEDA 4 Hz\nHR 1 Hz\ninter-beat intervals\nskin temperature 4 Hz\n\nfaulty values\nrepaired')
    arrow(15.4, 18.4)
    box(19, 11.5, '10 s blocks', 'grid from the\nfirst sample\n\n~210 blocks\nfor 35 min')
    arrow(31.4, 34.4)
    box(35, 27, '197 causal features', 'EDA level, tonic / phasic, SCR  43\nBVP energy, spectrum, beats,\npulse shape  39\ndevice HR 11 | E4 IBI 10 | temp 8\nload pack 35 | monotony 6 | deltas 8\nperson-relative ranks 32\n\nsamples up to the end of\nblock b only', '#eef4ff', BLUE)
    arrow(62.4, 65.4)
    box(66, 13, 'XGBoost', '500 rounds x 3\ndepth 6, ONNX\n1 thread\n\nP(Rest, Stress,\nActivity)')
    arrow(79.4, 82.4)
    box(83, 16.5, 'HMM smoothing', 'forward filter\n+ next 3 blocks\n(30 s)\n\nclass weights\nR 0.8 / S 4 / A 1\n\none label per block')
    ax.text(50, 32.2, 'One run() per recording on one CPU core', ha='center', fontsize=9, color=MUTED)
    save(fig, 'pipeline.png')


def score_history():
    """Official leaderboard score of each submitted version (README results table, reports/submission_log.csv)."""
    v = ['v1', 'v2', 'v3', 'v4', 'v6', 'v7', 'v18', 'v20', 'v22', 'v25\nlag 0', 'v29', 'v35\nCatBoost', 'lean', 'v37\nfinal']
    s = [69, 70, 70, 71, 71, 70, 72, 74, 73, 72, 73, 74, 74, 75]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    col = [BLUE if x == 75 else GREY for x in s]
    b = ax.bar(v, s, color=col, width=0.65)
    for r, x in zip(b, s):
        ax.text(r.get_x() + r.get_width() / 2, x + 0.1, str(x), ha='center', fontsize=9, color=INK)
    ax.set_ylim(66, 76.5), ax.set_ylabel('official score (/100)')
    ax.set_title('Official leaderboard score by version', loc='left', fontsize=11, color=INK)
    ax.grid(axis='x', visible=False)
    save(fig, 'score_history.png')


def lag():
    """Look-ahead of the HMM smoothing (README section 'Design choices'): local LOSO mean2 and official score."""
    lags, loc = [0, 10, 20, 30], [0.680, 0.689, 0.695, 0.699]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(lags, loc, 'o-', color=BLUE, lw=2)
    for x, y in zip(lags, loc):
        ax.text(x, y + 0.0012, f'{y:.3f}', ha='center', fontsize=9)
    ax.annotate('official 72', (0, 0.680), (2, 0.6865), color=ORANGE, fontsize=9, arrowprops=dict(arrowstyle='-', color=ORANGE))
    ax.annotate('official 74', (30, 0.699), (21.5, 0.7035), color=GREEN, fontsize=9, arrowprops=dict(arrowstyle='-', color=GREEN))
    ax.set_xticks(lags), ax.set_xlabel('look-ahead of the smoothing (s)'), ax.set_ylabel('local macro-F1 (LOSO)')
    ax.set_ylim(0.674, 0.708)
    ax.set_title('Smoothing look-ahead', loc='left', fontsize=11, color=INK)
    save(fig, 'lag.png')


def models():
    """Model families, same recipe, LOSO 35 participants, vs the submitted XGBoost (docs/validation_and_experiments.md)."""
    names = ['XGBoost depth 3', 'LightGBM 500 trees', 'LightGBM 300 trees']
    pts = [0.08, -0.16, -1.04]
    lo = [-0.74, -0.88, -1.87]
    hi = [0.85, 0.67, -0.07]
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    y = np.arange(len(names))[::-1]
    ax.errorbar(pts, y, xerr=[np.array(pts) - lo, np.array(hi) - pts], fmt='o', color=BLUE, ecolor=GREY, capsize=4, lw=2)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(y), ax.set_yticklabels(names)
    ax.set_xlabel('points vs submitted XGBoost (80 x delta macro-F1), 95 % bootstrap over participants')
    ax.set_title('No other model beats the submitted XGBoost', loc='left', fontsize=11, color=INK)
    save(fig, 'models.png')


def rfe():
    """Nested recursive feature elimination (ranking learnt on the training groups only), mean of 2 seeds."""
    d = pd.read_csv(OUT / 'rfe_curve.csv').groupby('n')[['f1', 'pts', 'gap']].mean().sort_index()
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.plot(d.index, d.pts, 'o-', color=BLUE, lw=2)
    ax.axhline(0, color=INK, lw=1), ax.axhspan(-1, 1, color=GRID, alpha=0.6, zorder=0)
    ax.text(196, 0.45, 'noise band (+-1 pt)', ha='right', fontsize=8, color=MUTED)
    ax.set_xlabel('number of features kept'), ax.set_ylabel('official points vs 197 features')
    ax.invert_xaxis()
    ax.set_title('Nested feature elimination: the curve is flat from 197 to 60', loc='left', fontsize=11, color=INK)
    save(fig, 'rfe.png')


def speed():
    """Mean of 50 interleaved run() calls on one pinned core: first runtime vs final runtime, same labels."""
    m = ['14 min', '25 min', '35 min']
    before, after = [26.9, 37.1, 51.2], [11.6, 17.4, 22.8]
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.bar(x - 0.19, before, 0.36, color=GREY, label='first runtime')
    ax.bar(x + 0.19, after, 0.36, color=BLUE, label='final runtime')
    for i in range(3):
        ax.text(x[i] - 0.19, before[i] + 0.8, f'{before[i]:.0f}', ha='center', fontsize=8.5)
        ax.text(x[i] + 0.19, after[i] + 0.8, f'{after[i]:.0f}', ha='center', fontsize=8.5)
    ax.set_xticks(x), ax.set_xticklabels(m), ax.set_ylabel('whole run() time (ms)')
    ax.legend(frameon=False), ax.grid(axis='x', visible=False)
    ax.set_title('Speed: same labels, about 2x faster', loc='left', fontsize=11, color=INK)
    save(fig, 'speed.png')


def robustness():
    """Macro-F1 change (points) when an input is damaged: first runtime vs final runtime (docs/robustness_and_resources.md)."""
    sc = ['Temperature\nabsent', 'Heart rate\nabsent', 'Temperature\n209 C, 10 min', 'NaN gap']
    before, after = [-13.9, -19.1, -1.9, -10.5], [-1.6, -1.3, -0.2, -4.3]
    x = np.arange(len(sc))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.bar(x - 0.19, before, 0.36, color=GREY, label='first runtime')
    ax.bar(x + 0.19, after, 0.36, color=BLUE, label='final runtime')
    for i in range(len(sc)):
        ax.text(x[i] - 0.19, before[i] - 0.9, f'{before[i]:.1f}', ha='center', fontsize=8.5)
        ax.text(x[i] + 0.19, after[i] - 0.9, f'{after[i]:.1f}', ha='center', fontsize=8.5)
    ax.set_xticks(x), ax.set_xticklabels(sc), ax.set_ylabel('change in macro-F1 (points)')
    ax.set_ylim(-22, 1), ax.legend(frameon=False, loc='lower right'), ax.grid(axis='x', visible=False)
    ax.set_title('Graceful degradation under damaged inputs', loc='left', fontsize=11, color=INK)
    save(fig, 'robustness.png')


def families():
    """Loss of official points when one signal family is removed (family ablation, docs/features.md)."""
    f = ['BVP / pulse', 'IBI / HRV', 'Heart rate', 'EDA', 'Temperature', 'Cross-signal']
    v = [-3.03, -1.06, -0.89, -0.63, -0.36, -0.06]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    y = np.arange(len(f))[::-1]
    ax.barh(y, v, color=BLUE, height=0.6)
    for yy, x in zip(y, v):
        ax.text(x - 0.08, yy, f'{x:.2f}', ha='right', va='center', fontsize=9)
    ax.set_yticks(y), ax.set_yticklabels(f), ax.set_xlim(-3.7, 0), ax.grid(axis='y', visible=False)
    ax.set_xlabel('official points lost when the family is removed')
    ax.set_title('Every signal family helps', loc='left', fontsize=11, color=INK)
    save(fig, 'families.png')


def hmm():
    """HMM smoothing: transition structure (stay 0.9) and the fixed-lag window of the decision (lag 3)."""
    from matplotlib.patches import Circle
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [1, 1.25]})
    a.set_xlim(-1.6, 1.6), a.set_ylim(-1.5, 1.6), a.axis('off'), a.set_aspect('equal'), a.grid(False)
    pos = {'Rest': (-1.0, -0.6), 'Stress': (0.0, 1.0), 'Activity': (1.0, -0.6)}
    cols = {'Rest': '#5b8def', 'Stress': ORANGE, 'Activity': GREEN}
    for k, (x, y) in pos.items():
        a.add_patch(Circle((x, y), 0.36, fc=cols[k], ec=INK, lw=1.2, alpha=0.9))
        a.text(x, y, k, ha='center', va='center', color='white', weight='bold', fontsize=9)
    names = list(pos)
    for i, u in enumerate(names):
        for v in names[i + 1:]:
            (x0, y0), (x1, y1) = pos[u], pos[v]
            a.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='<->', color=MUTED, lw=1.1, shrinkA=22, shrinkB=22))
            a.text((x0 + x1) / 2 * 1.12, (y0 + y1) / 2 * 1.12 - 0.04, '0.05', fontsize=8.5, color=INK, ha='center')
    for k, (x, y) in pos.items():
        tx, ty = {'Rest': (x - 0.25, y - 0.62), 'Activity': (x + 0.25, y - 0.62), 'Stress': (x + 0.62, y + 0.12)}[k]
        a.text(tx, ty, 'stay 0.9', fontsize=8.5, color=BLUE, ha='center')
    a.set_title('3-state HMM, one step = one 10 s block', loc='left', fontsize=10.5, color=INK)
    b.set_xlim(-0.5, 9.5), b.set_ylim(0, 4), b.axis('off'), b.grid(False)
    for i in range(10):
        c = '#dbe7fb' if i < 5 else ('#fde3d9' if i < 9 else '#f3f4f6')
        if i == 5:
            c = BLUE
        b.add_patch(FancyBboxPatch((i - 0.4, 1.7), 0.8, 0.8, boxstyle='round,pad=0.02,rounding_size=0.1', fc=c, ec=MUTED, lw=0.8))
        b.text(i, 2.1, f'b{i - 5:+d}' if i != 5 else 'b', ha='center', va='center', fontsize=8.5, color='white' if i == 5 else INK)
    b.annotate('', (4.4, 3.05), (-0.4, 3.05), arrowprops=dict(arrowstyle='->', color=BLUE, lw=1.3))
    b.text(2, 3.3, 'forward filter alpha: everything up to block b', ha='center', fontsize=8.8, color=BLUE)
    b.annotate('', (8.4, 1.15), (5.6, 1.15), arrowprops=dict(arrowstyle='<-', color=ORANGE, lw=1.3))
    b.text(7, 0.7, 'backward pass beta: next 3 blocks (30 s)', ha='center', fontsize=8.8, color=ORANGE)
    b.text(9, 1.15, 'not used', ha='center', fontsize=8, color=MUTED)
    b.text(2, 0.2, 'label(b) = argmax( alpha_b  x  beta_b  x  class weights )', ha='left', fontsize=9.2, color=INK, weight='bold')
    b.set_title('Fixed-lag smoothing: the only look-ahead is lag = 3 blocks', loc='left', fontsize=10.5, color=INK)
    save(fig, 'hmm.png')


if __name__ == '__main__':
    for fn in (pipeline, score_history, lag, models, rfe, speed, robustness, families, hmm):
        fn()

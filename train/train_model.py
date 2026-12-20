"""Rebuild the submitted model (the v20 model, shipped unchanged in the final package v37) from the raw data.

    python train/train_model.py [--data <dir containing STRESS/ AEROBIC/ ANAEROBIC/>] [--out build]
                                    [--device cpu|cuda] [--tune-post]

Output: <out>/wrist_state_classifier/{wrist_state_classifier.py, wrist_state_classifier.onnx} and <out>/wrist_state_classifier.zip, a package in the
submission format (the runtime file is copied from wrist_state_classifier.py), plus the XGBoost model (.ubj), the
block-table cache and a JSON summary.

What v20 is (notebooks/20_hf_lookahead_30s.ipynb, final cell "Modèle final, ONNX, zip"; code scripts/lab18.py +
scripts/lab20.py; this script re-implements exactly the parts used by that final cell):

  features   197 causal block features (10 s blocks) = wrist_state_classifier.FEATURES, computed by the final runtime itself
             (wrist_state_classifier.read_sensors -> Grid -> build_features, the exact code path of run(), input sanitation
             included), so training == inference. The development runtime that produced the submitted trees
             (submission_src/wrist_v8.py) gives the same values on the training rows (see README_train.md).
  rows       per participant: every natural recording + 2 "spliced" training recordings (all of the participant's
             recordings cut into 60-240 s pieces at phase boundaries, shuffled and concatenated; numpy
             default_rng(1000 k + seed), seed 1 and 2, k = 1-based rank of the participant id); a block is kept if it
             has >= 320 rows (5 s at 64 Hz), >= 50 % labelled rows and does not come from one of the 10 corrupted
             recordings (temperature fault > 1 % of samples, collapsed signals, no stress response). -> 38 796 rows.
  weights    w = class_weight[y] x scored_fraction x purity x (3 for natural rows, 1 for spliced rows), normalised to a
             mean of 1; class_weight = (N / (3 n_c)) ** 0.75 normalised so the mean row weight is 1 ('pow75').
  model      XGBoost 3.4.1 multi:softprob, 3 classes, 500 rounds, eta 0.05, max_depth 6, min_child_weight 5,
             subsample 0.8, colsample_bytree 0.6, lambda 5, alpha 0.1, hist, max_bin 256, base_score 0.5, seed 42.
  post       HMM forward filter (stay 0.9) + fixed-lag backward pass of 3 blocks (30 s look-ahead), decision weights
             Rest 0.8 / Stress 4.0 / Activity 1.0. These four values were tuned on the leave-one-subject-out (LOSO)
             out-of-fold probabilities of the same recipe (natural + spliced test views, grid stay x stress_w x rest_w);
             --tune-post re-runs that LOSO (35 extra fits) and re-tunes them.
  export     onnxmltools.convert_xgboost (target opset 15, ZipMap removed, output 'probabilities'), the 19 metadata
             keys of wrist_state_classifier.onnx, zip = wrist_state_classifier.py + wrist_state_classifier.onnx.

Determinism (measured, see README_train.md): on one machine the result is bit-identical run to run and for any
--nthread (2 and 4 threads give the same trees). Across platforms it is NOT bit-identical: v20 was fitted on Linux
(Python 3.12, numpy 2.5.5); on Windows the row / column sampling of XGBoost draws other rows from the same seed
(tree 0 already splits ibi_mean_60 at another threshold) and 5 of the 197 features differ slightly, so the trees differ
like a change of seed: 99.4 % identical run() labels on the 85 recordings, same in-sample macro-F1 (+-0.002).
device='cuda' uses another sampling generator too -> also a seed-like change, not the same trees.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
import warnings
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINAL))            # : the runtime wrist_state_classifier.py, competition_base_class.py and tools/

import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

import wrist_state_classifier as RT                 # noqa: E402  the submitted runtime: features computed exactly as in run()
from tools.paths import BUILD, MODULE, data_dir, recordings  # noqa: E402
from tools.build_submission_zip import build_zip       # noqa: E402

warnings.simplefilter('ignore')

# ----------------------------------------------------------------------------------------------- constants of v20
VERSION = 'v20_v18_pow75__lag3_xgboost'   # model version written in the ONNX metadata (unchanged since v20)
CLASSES = ['Rest', 'Stress', 'Activity']
FEATURES = list(RT.FEATURES)              # 197, in the model's column order
TEMP_VALID = RT.VALID_RANGE['Temperature']
DESCRIPTION = ('XGBoost (500 rounds x 3 classes, depth 6) on 197 causal 10 s block features of the Empatica E4 '
               'wrist signals -> P(Rest, Stress, Activity). Runtime: wrist_state_classifier.py (features, then HMM forward '
               'filter stay={stay} + fixed-lag backward pass of lag blocks, then argmax of the posterior x '
               'class_weight). Total look-ahead = lookahead_s seconds, from the smoothing only.')
XGB_PARAMS = dict(eta=0.05, max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0,
                  reg_alpha=0.1, tree_method='hist', max_bin=256, base_score=0.5)
XGB_ROUNDS = 500
SEED = 42
NAT_WEIGHT = 3.0                          # natural recordings count 3x a spliced one
CLASS_POWER = 0.75                        # 'pow75' class weights
SPLICE_TRAIN_SEEDS = (1, 2)               # seed 0 is the 'splice' TEST view (only built with --tune-post)
MIN_ROWS, MIN_SCORED = 320, 0.5           # training block quality: >= 5 s of BVP rows, >= 50 % labelled rows
POST_V20 = {'stay': 0.9, 'stress_w': 4.0, 'rest_w': 0.8, 'lag': 3}
# recordings removed from training (lab18.KNOWN_TEMP_FAULT | COLLAPSED | NO_STRESS_RESPONSE, + any recording whose
# natural blocks have > 1 % of temperature samples outside 20-42 C on average)
KNOWN_TEMP_FAULT = {('S07', 'AEROBIC'), ('S09', 'AEROBIC'), ('S02', 'ANAEROBIC'), ('S05', 'ANAEROBIC')}
COLLAPSED = {('S16', 'AEROBIC'), ('S17', 'AEROBIC'), ('S15', 'STRESS'), ('S17', 'STRESS'), ('f17', 'STRESS')}
NO_STRESS_RESPONSE = {('f13', 'STRESS')}
# decision grid of lab18 (order matters: the first best combination wins)
STAYS = (0.5, 0.8, 0.9, 0.95, 0.98)
STRESS_W = (1.0, 1.5, 2.0, 3.0, 4.0)
REST_W = (0.8, 1.0, 1.25)
GRID = [(s, sw, rw) for s in STAYS for sw in STRESS_W for rw in REST_W]

assert len(FEATURES) == 197


# ----------------------------------------------------------------------------------------------- labels
def target_ids(phases: pd.Series) -> np.ndarray:
    """Phase -> class id (0 Rest, 1 Stress, 2 Activity, -1 unlabelled), references/phase_to_activity_mapping.md."""
    phase = phases.astype('string').str.strip()
    y = np.full(len(phase), -1, dtype=np.int64)
    y[phase.isin(['Baseline', 'Rest']).to_numpy()] = 0
    y[phase.isin(['Stroop', 'TMCT', 'Real opinion', 'Opposite opinion', 'Subtraction']).to_numpy()] = 1
    act = phase.isin(['Warm-up', 'Sprint', 'Cooldown']) | phase.str.contains('rpm', case=False, na=False)
    y[act.fillna(False).to_numpy()] = 2
    return y


def block_labels(rb: np.ndarray, y_rows: np.ndarray, size: int) -> tuple[np.ndarray, ...]:
    """Majority class of the labelled rows of each block (tie -> the class seen first), labelled-row count, row count,
    winning-class count."""
    count = np.bincount(rb, minlength=size)
    votes = np.column_stack([np.bincount(rb[y_rows == c], minlength=size) for c in range(3)])
    first = np.full((size, 3), np.iinfo(np.int64).max)
    idx = np.arange(len(rb))
    for c in range(3):
        m = y_rows == c
        np.minimum.at(first[:, c], rb[m], idx[m])
    best = votes.max(axis=1, keepdims=True)
    cand = np.where(votes == best, first, np.iinfo(np.int64).max)
    return cand.argmin(axis=1), votes.sum(axis=1), count, votes.max(axis=1)


# ----------------------------------------------------------------------------------------------- spliced recordings
def splice(recs: list[pd.DataFrame], rng: np.random.Generator, lo: float = 60, hi: float = 240,
           leftover_rows: int = 64 * 30) -> pd.DataFrame:
    """Cut every recording of a participant into pieces of U(lo, hi) s inside each phase run (a remainder shorter
    than 30 s joins its piece), shuffle all pieces and concatenate them on one continuous 64 Hz time axis."""
    chunks = []
    for df in recs:
        ph = df.Phase.to_numpy()
        change = np.r_[0, np.flatnonzero(ph[1:] != ph[:-1]) + 1, len(df)]
        ticks = df.index.as_unit('ns').asi8
        for a, b in zip(change[:-1], change[1:]):
            start = a
            while start < b:
                length_ns = int(rng.uniform(lo, hi) * 1e9)
                stop = start + np.searchsorted(ticks[start:b], ticks[start] + length_ns)
                stop = max(stop, start + 1)
                if b - stop < leftover_rows:
                    stop = b
                chunks.append(df.iloc[start:stop])
                start = stop
    order = rng.permutation(len(chunks))
    parts, cursor, step = [], np.int64(0), np.int64(15_625_000)
    for i in order:
        c = chunks[i]
        tk = c.index.as_unit('ns').asi8
        new = tk - tk[0] + cursor
        parts.append(c.set_axis(pd.DatetimeIndex(new.astype('datetime64[ns]'), name='t')))
        cursor = new[-1] + step
    return pd.concat(parts)


# ----------------------------------------------------------------------------------------------- block tables
def runtime_features(df: pd.DataFrame, sanitize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(blocks x 197) float32 features of one time-sorted recording and the block of every row, computed exactly as
    WristStateClassifier.run() does (read_sensors -> Grid -> build_features). sanitize=False switches off the runtime's input
    sanitation (wrist_state_classifier.sanitize_inputs) to reproduce the features the submitted v20 trees were trained on:
    the v20 development runtime had no sanitation, which only matters for the spliced recordings of the 4
    temperature-fault participants (S02, S05, S07, S09; 1 625 of the 38 796 training rows)."""
    if not df.index.is_monotonic_increasing:
        raise ValueError('training recordings must be sorted by time')
    ws = RT.Workspace()
    grid = RT.Grid(df.index.as_unit('ns').asi8, ws)
    original = RT.sanitize_inputs
    if not sanitize:
        RT.sanitize_inputs = lambda sig, grid: None
    try:
        X, _ = RT.build_features(RT.read_sensors(df), grid, FEATURES, ws)
    finally:
        RT.sanitize_inputs = original
    return X, grid.rb.copy()                    # grid.rb is a view of a workspace buffer


def block_table(df: pd.DataFrame, subject: str, protocol: str, view: str, seed: int,
                sanitize: bool = True) -> pd.DataFrame:
    """One recording (or spliced recording) -> one row per 10 s block: the 197 runtime features and the
    training-only label / quality / provenance columns."""
    X, rb = runtime_features(df, sanitize)
    size = len(X)
    maj, scored, count, top = block_labels(rb, target_ids(df['Phase']), size)
    t = pd.DataFrame(X, columns=FEATURES)
    t['y'] = maj
    t['rows'] = count
    t['scored_fraction'] = np.divide(scored, count, out=np.zeros(size), where=count > 0)
    t['purity'] = np.divide(top, scored, out=np.zeros(size), where=scored > 0)
    temp = df['Temperature'].to_numpy(float)
    has = np.isfinite(temp)
    bad = has & ((temp < TEMP_VALID[0]) | (temp > TEMP_VALID[1]))
    n_t = np.bincount(rb[has], minlength=size)
    t['temp_bad_frac'] = np.divide(np.bincount(rb[bad], minlength=size), n_t, out=np.zeros(size), where=n_t > 0)
    codes, cats = pd.factorize(df['src'].astype(str))          # session of origin of the block's rows (majority)
    votes = np.zeros((size, len(cats)))
    np.add.at(votes, (rb, codes), 1)
    t['src'] = np.asarray(cats, dtype=object)[votes.argmax(1)].astype(str)
    t['subject'], t['protocol'], t['view'], t['seed'] = subject, protocol, view, seed
    t['rec'] = f'{subject}|{protocol}|{view}|{seed}'
    t['block'] = np.arange(size)
    return t


def build_subject(k: int, subject: str, paths: list[str], splice_seeds: tuple[int, ...],
                  sanitize: bool = True) -> pd.DataFrame:
    """Block tables of one participant: each natural recording + one spliced recording per seed."""
    warnings.simplefilter('ignore')
    recs = []
    for p in paths:
        d = pd.read_parquet(p)
        d['src'] = Path(p).parent.name
        recs.append(d)
    out = [block_table(df, subject, Path(p).parent.name, 'natural', -1, sanitize) for p, df in zip(paths, recs)]
    for seed in splice_seeds:
        out.append(block_table(splice(recs, np.random.default_rng(1000 * k + seed)), subject, 'MIXED',
                               'splice' if seed == 0 else 'splice_tr', seed, sanitize))
    return pd.concat(out, ignore_index=True)


def build_tables(data_root: Path, n_jobs: int, splice_seeds: tuple[int, ...], sanitize: bool = True):
    """Block table of every participant (parallel), corrupted-recording flag, rows in the original v20 order.
    Returns (table, corrupted (subject, session) pairs, number of participants, number of recordings)."""
    from joblib import Parallel, delayed
    by: dict[str, list[str]] = {}
    for p in recordings(data_root):
        by.setdefault(p.stem, []).append(str(p))
    if not by:
        raise FileNotFoundError(f'no STRESS/AEROBIC/ANAEROBIC/*.parquet under {data_root}')
    jobs = [(k, s, paths) for k, (s, paths) in enumerate(sorted(by.items()), 1)]   # k = seed of the splices
    parts = Parallel(n_jobs=n_jobs)(delayed(build_subject)(k, s, paths, splice_seeds, sanitize) for k, s, paths in jobs)
    B = pd.concat(parts, ignore_index=True)
    nat = B[B.view.eq('natural')]
    frac = nat.groupby(['subject', 'protocol']).temp_bad_frac.mean()
    bad = set(frac[frac > 0.01].index) | KNOWN_TEMP_FAULT | COLLAPSED | NO_STRESS_RESPONSE
    B['corrupted'] = np.array([(s, p) in bad for s, p in zip(B.subject, B.src)])
    # the row order of the original block table (it fixes XGBoost's row subsampling, hence the exact trees)
    B = B.sort_values(['rec', 'block'], kind='stable').reset_index(drop=True)
    return B, sorted(bad), len(by), sum(len(v) for v in by.values())


# ----------------------------------------------------------------------------------------------- training set
def class_weights(y: np.ndarray) -> np.ndarray:
    """'pow75' class weights (N / 3 n_c) ** 0.75, normalised to a mean row weight of 1."""
    counts = np.bincount(y, minlength=3).astype(float)
    cw = (counts.sum() / (3 * np.maximum(counts, 1))) ** CLASS_POWER
    return cw / np.average(cw, weights=counts)


def training_set(B: pd.DataFrame, exclude_subject: str | None = None):
    """Rows, labels and weights of the training set (optionally without one participant, for LOSO)."""
    ok = ((B.rows.to_numpy() >= MIN_ROWS) & (B.scored_fraction.to_numpy() >= MIN_SCORED)
          & ~B.corrupted.to_numpy(bool) & B.view.isin(['natural', 'splice_tr']).to_numpy())
    if exclude_subject is not None:
        ok &= B.subject.to_numpy() != exclude_subject
    rows = np.flatnonzero(ok)
    y = B.y.to_numpy(np.int64)[rows]
    wq = (B.scored_fraction * B.purity).to_numpy(float)[rows]
    w = class_weights(y)[y] * wq * np.where(B.view.to_numpy()[rows] == 'natural', NAT_WEIGHT, 1.0)
    return rows, y, w * len(w) / w.sum()


def fit_xgb(X: np.ndarray, y: np.ndarray, w: np.ndarray, device: str, nthread: int, seed: int = SEED):
    """XGBoost booster with the v20 parameters."""
    import xgboost as xgb
    params = dict(XGB_PARAMS, objective='multi:softprob', num_class=3, nthread=nthread, seed=seed, verbosity=0)
    if device == 'cuda':
        params['device'] = 'cuda'
    booster = xgb.train(params, xgb.DMatrix(X, label=y, weight=w, missing=np.nan), XGB_ROUNDS)
    if device == 'cuda':
        used = json.loads(booster.save_config())['learner']['generic_param']['device']
        if not used.startswith('cuda'):           # XGBoost silently falls back to the CPU when it sees no GPU
            print(f'WARNING: --device cuda requested but XGBoost trained on {used!r} (no visible GPU or CPU-only '
                  f'build): the model is the CPU model', flush=True)
        booster.set_param({'device': 'cpu'})      # predict / export on CPU
    return booster


def predict(booster, X: np.ndarray) -> np.ndarray:
    """Class probabilities of the booster."""
    import xgboost as xgb
    return booster.predict(xgb.DMatrix(X, missing=np.nan))


# ----------------------------------------------------------------------------------------------- post-processing tuning
def smooth(P: np.ndarray, stay: float, lag: int) -> np.ndarray:
    """Smoothed probabilities of ONE recording: the computation of wrist_state_classifier.hmm_decide before its weighted
    argmax (forward filter x fixed-lag backward message)."""
    T = np.full((3, 3), (1.0 - stay) / 2.0)
    np.fill_diagonal(T, stay)
    p = np.clip(P, 1e-6, 1.0)
    out = np.empty_like(p)
    a = np.full(3, 1.0 / 3.0)
    for i in range(len(p)):
        a = (a @ T) * p[i]
        a /= a.sum()
        out[i] = a
    if lag > 0:
        beta = np.ones_like(p)
        for _ in range(lag):
            nxt = np.ones_like(p)
            nxt[:-1] = p[1:] * beta[1:]
            beta = nxt @ T.T
            beta /= beta.sum(axis=1, keepdims=True)
        out = out * beta
        out /= out.sum(axis=1, keepdims=True)
    return out


def macro_f1(y: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray]:
    """Pooled macro-F1 and per-class F1 of integer labels 0..2."""
    cm = np.bincount(3 * y + p, minlength=9).reshape(3, 3).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f = np.divide(2 * np.diag(cm), denom, out=np.zeros(3), where=denom > 0)
    return f.mean(), f


def tune_post(B: pd.DataFrame, P: np.ndarray, lag: int, views: tuple[str, ...] = ('natural', 'splice')) -> dict:
    """lab20.tune_post: best (stay, stress_w, rest_w) on the out-of-fold probabilities, mean macro-F1 of the natural
    and spliced test views (blocks with > 50 % labelled rows), all 35 participants."""
    rec = B.rec.to_numpy()
    y = B.y.to_numpy(np.int64)
    ev = (B.rows.to_numpy() > 0) & (B.scored_fraction.to_numpy() > 0.5)
    sm = {}
    for v in views:
        idx = np.flatnonzero(B.view.to_numpy() == v)
        groups = pd.Series(idx).groupby(rec[idx], sort=False).indices
        for s in STAYS:
            S = np.empty((len(idx), 3))
            for g in groups.values():
                S[g] = smooth(P[idx[g]].astype(float), s, lag)
            sm[(v, s)] = (S, y[idx], ev[idx])
    best, best_sc = None, -1.0
    for s, sw, rw in GRID:
        sc = np.mean([macro_f1(yv[e], np.argmax(S[e] * np.array([rw, sw, 1.0]), axis=1))[0]
                      for S, yv, e in (sm[(v, s)] for v in views)])
        if sc > best_sc:
            best, best_sc = (s, sw, rw), sc
    return {'stay': best[0], 'stress_w': best[1], 'rest_w': best[2], 'lag': int(lag), 'oof_score': float(best_sc)}


def loso_oof(B: pd.DataFrame, X_all: np.ndarray, device: str, nthread: int, seed: int = SEED) -> np.ndarray:
    """Out-of-fold probabilities on the natural and spliced test views, one model per left-out participant."""
    test = B.view.isin(['natural', 'splice']).to_numpy()
    P = np.full((len(B), 3), np.nan, np.float32)
    subjects = sorted(B.subject.unique())
    for i, s in enumerate(subjects, 1):
        t = time.perf_counter()
        rows, y, w = training_set(B, exclude_subject=s)
        m = fit_xgb(X_all[rows], y, w, device, nthread, seed)
        te = np.flatnonzero(test & (B.subject.to_numpy() == s))
        P[te] = predict(m, X_all[te])
        print(f'  LOSO {i:2d}/{len(subjects)} {s}: {len(rows)} training rows, {time.perf_counter() - t:.1f} s', flush=True)
    return P


# ----------------------------------------------------------------------------------------------- ONNX + zip
def to_onnx(booster, post: dict, lookahead_s: int) -> bytes:
    """ONNX bytes of the booster with the metadata read by wrist_state_classifier.py (same keys as the submitted model)."""
    import onnx
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType
    onx = convert_xgboost(booster, initial_types=[('input', FloatTensorType([None, len(FEATURES)]))], target_opset=15)
    g = onx.graph
    for node in [n for n in g.node if n.op_type == 'ZipMap']:          # lab18._normalise_outputs
        src, dst = node.input[0], node.output[0]
        g.node.remove(node)
        for o in [o for o in g.output if o.name == dst]:
            g.output.remove(o)
        g.output.append(onnx.helper.make_tensor_value_info(src, onnx.TensorProto.FLOAT, [None, 3]))
    if 'probabilities' not in [o.name for o in g.output]:
        prob = [o.name for o in g.output if o.type.tensor_type.elem_type == onnx.TensorProto.FLOAT][-1]
        for node in g.node:
            node.output[:] = ['probabilities' if x == prob else x for x in node.output]
        for o in g.output:
            if o.name == prob:
                o.name = 'probabilities'
    meta = {'labels': json.dumps(CLASSES), 'features': json.dumps(FEATURES), 'post': 'hmm',
            'stay': str(post['stay']), 'alpha': '1.0', 'class_weight': f"{post['rest_w']},{post['stress_w']},1.0",
            'mask_temp': '0', 'causal': '1' if lookahead_s == 0 else '0', 'version': VERSION, 'ranges': '0',
            'hampel': '0', 'source': 'Sponsor-provided training data only',
            'lag': str(post['lag']), 'lookahead_s': str(lookahead_s), 'experiment': f"v18 (pow75) | lag {post['lag']}",
            'model': 'xgboost', 'weighting': 'pow75', 'description': DESCRIPTION.format(stay=post['stay']),
            'runtime': f'{MODULE}.py'}
    del onx.metadata_props[:]
    for k, v in meta.items():
        p = onx.metadata_props.add()
        p.key, p.value = k, str(v)
    onnx.checker.check_model(onx)
    return onx.SerializeToString()


def onnx_probs(onx_bytes: bytes, X: np.ndarray) -> np.ndarray:
    """Probabilities of the exported graph, one ONNX Runtime thread (as at inference)."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    s = ort.InferenceSession(onx_bytes, so, providers=['CPUExecutionProvider'])
    return np.asarray(s.run(['probabilities'], {s.get_inputs()[0].name: np.ascontiguousarray(X, np.float32)})[0])


# ----------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> dict:
    """Command line: features, final fit, optional LOSO re-tuning, ONNX export, parity check, package."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=None, help='folder containing STRESS/, AEROBIC/ and ANAEROBIC/ parquet files '
                    '(default: $WRIST_DATA, else <repository>/data)')
    ap.add_argument('--out', default=str(BUILD), help='output folder (block table cache, ONNX, zip, summary); '
                    'default build')
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cpu',
                    help="XGBoost device. 'cpu' reproduces the submitted trees; 'cuda' is faster but not bit-identical")
    ap.add_argument('--nthread', type=int, default=4, help='XGBoost threads (CPU); does not change the result')
    ap.add_argument('--seed', type=int, default=SEED, help='XGBoost seed (42 = v20); other values only to measure '
                    'seed-to-seed variation')
    ap.add_argument('--jobs', type=int, default=4, help='parallel workers for the feature tables')
    ap.add_argument('--tune-post', action='store_true',
                    help='also run the 35-fold LOSO and re-tune stay / stress_w / rest_w (lag 3) instead of using '
                         'the v20 values 0.9 / 4.0 / 0.8')
    ap.add_argument('--rebuild', action='store_true', help='ignore the cached block table in --out')
    ap.add_argument('--v20-features', action='store_true',
                    help='train on the features of the original v20 run (runtime input sanitation off); the default '
                         'uses the final runtime exactly as run() does, sanitation included')
    a = ap.parse_args(argv)

    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(v, '1')
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    T0 = time.perf_counter()
    timings = {}

    # 1. block tables --------------------------------------------------------------------------------------------
    seeds = (0,) + SPLICE_TRAIN_SEEDS if a.tune_post else SPLICE_TRAIN_SEEDS
    cache = out / (f"blocks_{'v20_raw_temperature' if a.v20_features else 'runtime'}"
                   f"{'_with_splice_test' if a.tune_post else ''}.parquet")
    t = time.perf_counter()
    if cache.exists() and not a.rebuild:
        B = pd.read_parquet(cache)
        bad = sorted({(s, p) for s, p in zip(B.subject[B.corrupted], B.src[B.corrupted])})
        n_sub, n_rec = B.subject.nunique(), int((B.view.eq('natural') & B.block.eq(0)).sum())
        print(f'block table read from cache {cache.name}')
    else:
        B, bad, n_sub, n_rec = build_tables(data_dir(a.data), a.jobs, seeds, sanitize=not a.v20_features)
        B.to_parquet(cache)
    timings['features_s'] = time.perf_counter() - t
    print(f'block table {B.shape} from {n_rec} recordings / {n_sub} participants in {timings["features_s"]:.0f} s | '
          f'corrupted recordings removed from training ({len(bad)}): {", ".join(f"{p}/{s}" for s, p in bad)}')
    X_all = np.ascontiguousarray(B[FEATURES].to_numpy(np.float32))

    # 2. final model ---------------------------------------------------------------------------------------------
    rows, y, w = training_set(B)
    cw = class_weights(y)
    print(f'training rows {len(rows)} (natural {int((B.view.to_numpy()[rows] == "natural").sum())}, spliced '
          f'{int((B.view.to_numpy()[rows] == "splice_tr").sum())}) | class counts {np.bincount(y, minlength=3).tolist()} '
          f'| class weights Rest/Stress/Activity {np.round(cw, 4).tolist()}')
    t = time.perf_counter()
    booster = fit_xgb(X_all[rows], y, w, a.device, a.nthread, a.seed)
    timings['fit_s'] = time.perf_counter() - t
    print(f'XGBoost ({a.device}, {a.nthread} threads, seed {a.seed}) {XGB_ROUNDS} rounds in {timings["fit_s"]:.1f} s')

    # 3. post-processing values ----------------------------------------------------------------------------------
    post = dict(POST_V20)
    tuned = None
    if a.tune_post:
        t = time.perf_counter()
        P = loso_oof(B, X_all, a.device, a.nthread, a.seed)
        np.save(out / 'oof_loso35.npy', P)
        tuned = tune_post(B, P, POST_V20['lag'])
        timings['loso_tune_s'] = time.perf_counter() - t
        print(f'LOSO + tuning in {timings["loso_tune_s"] / 60:.1f} min -> {tuned} (v20: {POST_V20})')
        post = {k: tuned[k] for k in POST_V20}

    # 4. ONNX, parity, zip -----------------------------------------------------------------------------------------
    onx = to_onnx(booster, post, lookahead_s=10 * post['lag'])
    idx = np.random.default_rng(0).choice(len(X_all), min(5000, len(X_all)), replace=False)
    p_onnx, p_xgb = onnx_probs(onx, X_all[idx]), predict(booster, X_all[idx])
    parity = {'max_abs_dp': float(np.max(np.abs(p_onnx - p_xgb))),
              'label_agreement': float(np.mean(p_onnx.argmax(1) == p_xgb.argmax(1)))}
    assert parity['max_abs_dp'] < 0.02 and parity['label_agreement'] > 0.999, parity
    pkg = out / MODULE
    shutil.rmtree(pkg, ignore_errors=True)
    pkg.mkdir(parents=True)
    (pkg / f'{MODULE}.onnx').write_bytes(onx)
    shutil.copy(FINAL / f'{MODULE}.py', pkg / f'{MODULE}.py')
    zp = build_zip(pkg / f'{MODULE}.py', pkg / f'{MODULE}.onnx', out / f'{MODULE}.zip')
    booster.save_model(str(out / f'{VERSION}.ubj'))
    timings['total_s'] = time.perf_counter() - T0

    import onnx, onnxmltools, onnxruntime, scipy, xgboost    # noqa: E401
    summary = {
        'version': VERSION, 'features_mode': 'v20_raw_temperature' if a.v20_features else 'runtime',
        'device': a.device, 'nthread': a.nthread, 'n_training_rows': int(len(rows)),
        'class_counts': np.bincount(y, minlength=3).tolist(), 'class_weights': cw.tolist(),
        'corrupted_removed': [f'{p}/{s}' for s, p in bad], 'features': FEATURES, 'xgb_params': XGB_PARAMS,
        'xgb_rounds': XGB_ROUNDS, 'seed': a.seed, 'post': post, 'post_retuned': tuned, 'parity_onnx_vs_xgboost': parity,
        'onnx_sha256': hashlib.sha256(onx).hexdigest(), 'zip': str(zp), 'timings_s': timings,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                     'scipy': scipy.__version__, 'xgboost': xgboost.__version__, 'onnx': onnx.__version__,
                     'onnxmltools': onnxmltools.__version__, 'onnxruntime': onnxruntime.__version__},
    }
    (out / f'{VERSION}_train_summary.json').write_text(json.dumps(summary, indent=1))
    print(f'ONNX parity vs XGBoost: max |dp| {parity["max_abs_dp"]:.1e}, labels {100 * parity["label_agreement"]:.2f} %'
          f'\nzip -> {zp}\nONNX sha256 {summary["onnx_sha256"]}\ntotal {timings["total_s"]:.0f} s')
    return summary


if __name__ == '__main__':
    main()

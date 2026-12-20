"""Robustness tests of a packaged submission (get_model().run(frame)) on real and corrupted recordings.

Usage (plain script, prints a pass/fail table, exit code 1 if any case fails):
    python tests/test_robustness.py [--pkg <dir or .zip>] [--module <name>] [--md report.md] [--json out.json]
        --pkg     directory holding <name>.py + <name>.onnx (default: ), or the submission zip
                  (extracted to a temporary folder, competition_base_class.py copied next to it)
        --module  module name (default: wrist_state_classifier)
        --no-degradation   skip the graceful-degradation study (7 recordings x 3 seeds)
Usage (pytest, optional; same defaults):
    [WRIST_PKG=<dir or zip>] [WRIST_MODULE=<name>] python -m pytest tests/test_robustness.py -q

Every case checks the output contract and that no exception is raised:
  - a pandas DataFrame with a single column 'Activity';
  - the same index as the input, in the same order (duplicates and unsorted order included);
  - no missing value, every value in {Rest, Stress, Activity};
  - the input frame is not modified (values, dtypes, column order, index).
Real recordings come from the training data folder (read-only; $WRIST_DATA, else <repository>/data). For mild corruptions the share of samples whose
label is identical to the clean prediction is reported (graceful degradation).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FINAL = Path(__file__).resolve().parents[1]         # the  project folder
sys.path.insert(0, str(FINAL))
from tools.paths import ADM_BASE, SENSORS, data_dir  # noqa: E402

DATA = data_dir()
VALID = {'Rest', 'Stress', 'Activity'}
FS = 64
MIN = 60 * FS                                       # rows per minute at 64 Hz
STRESS_PHASES = {'Stroop', 'TMCT', 'Real opinion', 'Opposite opinion', 'Subtraction'}


# ----------------------------------------------------------------------------------------------------------------
# package loading
# ----------------------------------------------------------------------------------------------------------------
def load_package(pkg: str | os.PathLike, module: str):
    """Import <module> from a directory or a submission zip and return (module, get_model())."""
    pkg = Path(pkg)
    if pkg.suffix.lower() == '.zip':
        tmp = Path(tempfile.mkdtemp(prefix='wrist_pkg_'))
        with zipfile.ZipFile(pkg) as z:
            z.extractall(tmp)
        pkg = tmp
        shutil.copy(ADM_BASE, pkg / 'competition_base_class.py')
    if not (pkg / 'competition_base_class.py').exists():       # never write into a package directory: use the project copy
        sys.path.insert(0, str(ADM_BASE.parent))
    sys.path.insert(0, str(pkg))
    sys.modules.pop(module, None)
    mod = importlib.import_module(module)
    if Path(mod.__file__).resolve().parent != pkg.resolve():
        raise RuntimeError(f'imported the wrong copy of {module}: {mod.__file__}')
    return mod, mod.get_model()


def default_package() -> tuple[str, str]:
    """Package under test and module name: $WRIST_PKG / $WRIST_MODULE, else  and wrist_state_classifier."""
    pkg = os.environ.get('WRIST_PKG', str(FINAL))
    return pkg, os.environ.get('WRIST_MODULE', 'wrist_state_classifier')


# ----------------------------------------------------------------------------------------------------------------
# real recordings
# ----------------------------------------------------------------------------------------------------------------
_CACHE: dict[str, pd.DataFrame] = {}


def rec(rel: str, with_phase: bool = False) -> pd.DataFrame:
    """Recording 'SESSION/subject' as a fresh copy (sensor columns only unless with_phase)."""
    if rel not in _CACHE:
        _CACHE[rel] = pd.read_parquet(DATA / f'{rel}.parquet')
    f = _CACHE[rel]
    cols = SENSORS + (['Phase'] if with_phase else [])
    return f[cols].copy()


BASE = 'STRESS/S01'          # 30.9 min, Baseline -> stress tasks -> rest (inside the official 15-35 min range)
BASE_ACT = 'AEROBIC/f01'     # 41.3 min, Baseline -> warm-up -> cycling -> cool-down -> rest


def concat_continuous(frames, gap_s: float = 1 / FS) -> pd.DataFrame:
    """Concatenate recordings on one time axis (each next one starts gap_s after the previous end)."""
    out, t_end = [], None
    for f in frames:
        f = f.copy()
        if t_end is not None:
            f.index = f.index - f.index[0] + t_end + pd.Timedelta(seconds=gap_s)
        t_end = f.index[-1]
        out.append(f)
    return pd.concat(out)


def _rng(seed=0):
    return np.random.default_rng(seed)


def nan_random(f, frac=0.2, seed=0):
    """Set frac of the observed (non-NaN) values of every sensor to NaN."""
    rng = _rng(seed)
    for c in SENSORS:
        idx = np.flatnonzero(f[c].notna().to_numpy())
        drop = rng.choice(idx, int(frac * len(idx)), replace=False)
        f.iloc[drop, f.columns.get_loc(c)] = np.nan
    return f


def jitter(f, ms=3.0, seed=0):
    """Non-uniform sampling: every timestamp moved by U(-ms, +ms) (|ms| < 7.8 keeps the order)."""
    rng = _rng(seed)
    d = rng.uniform(-ms, ms, len(f)) * 1e6
    f.index = pd.DatetimeIndex(f.index.asi8 + d.astype(np.int64), name=f.index.name)
    return f


def segment(f, start_min, end_min):
    """Row positions of [start_min, end_min) minutes after the start."""
    t = (f.index - f.index[0]).total_seconds().to_numpy()
    return (t >= start_min * 60) & (t < end_min * 60)


def set_observed(f, col, mask, value):
    m = mask & f[col].notna().to_numpy()
    f.loc[m, col] = value
    return f


# ----------------------------------------------------------------------------------------------------------------
# cases: name -> (group, builder, comparable_to_clean_base)
#   group 'spec'  : inputs that respect the documented interface (DatetimeIndex, the six float columns)
#   group 'abuse' : inputs outside the documented interface (should still not crash)
# ----------------------------------------------------------------------------------------------------------------
def _empty():
    return pd.DataFrame({c: pd.Series(dtype='float64') for c in SENSORS},
                        index=pd.DatetimeIndex([], dtype='datetime64[ns]', name='t'))


def _crop_from_phase(rel, phases):
    f = rec(rel, with_phase=True)
    ph = f['Phase'].astype(str)
    hit = ph.isin(phases) if isinstance(phases, set) else ph.str.contains(phases)
    start = int(np.flatnonzero(hit.to_numpy())[0])
    return f.iloc[start:start + 20 * MIN][SENSORS].copy()


def _build_cases():
    C = {}

    def add(name, group, fn, comparable=False):
        C[name] = (group, fn, comparable)

    # --- clean references
    add('clean_stress_30min', 'spec', lambda: rec(BASE), True)
    add('clean_aerobic_41min', 'spec', lambda: rec(BASE_ACT))
    # --- length edge cases
    add('empty_frame', 'spec', _empty)
    add('empty_no_columns', 'abuse', lambda: pd.DataFrame(index=pd.DatetimeIndex([], dtype='datetime64[ns]')))
    add('one_row', 'spec', lambda: rec(BASE).iloc[:1])
    add('len_5s', 'spec', lambda: rec(BASE).iloc[:5 * FS])
    add('len_9s', 'spec', lambda: rec(BASE).iloc[:9 * FS])
    add('len_10s_exact_640rows', 'spec', lambda: rec(BASE).iloc[:10 * FS])
    add('len_10s_plus_1row', 'spec', lambda: rec(BASE).iloc[:10 * FS + 1])
    add('len_60s', 'spec', lambda: rec(BASE).iloc[:60 * FS])
    # --- whole signal missing: column absent / column all-NaN
    for c in SENSORS:
        add(f'absent_{c}', 'spec', lambda c=c: rec(BASE).drop(columns=c), True)
        add(f'allnan_{c}', 'spec', lambda c=c: rec(BASE).assign(**{c: np.nan}), True)
    add('allnan_all_signals', 'spec', lambda: rec(BASE).assign(**{c: np.nan for c in SENSORS}), True)
    add('only_BVP', 'spec', lambda: rec(BASE)[['BVP']], True)
    add('constant_all_signals', 'spec', lambda: _constant(rec(BASE)), True)
    add('BVP_flat_zero', 'spec', lambda: rec(BASE).assign(BVP=0.0), True)
    # --- gaps
    add('gap_5min_rows_removed', 'spec', lambda: _drop_segment(rec(BASE), 10, 15), True)
    add('gap_5min_nan_rows', 'spec',
        lambda: _nan_segment(rec(BASE), 10, 15), True)
    add('two_sessions_1h_apart', 'spec', lambda: concat_continuous([rec(BASE).iloc[:12 * MIN],
                                                                   rec(BASE).iloc[12 * MIN:]], 3600))
    add('nan_random_20pct', 'spec', lambda: nan_random(rec(BASE)), True)
    add('nan_random_20pct_rows', 'spec', lambda: _nan_rows(rec(BASE), 0.2), True)
    add('rows_dropped_5pct', 'spec', lambda: rec(BASE).iloc[np.sort(_rng(1).choice(
        len(rec(BASE)), int(0.95 * len(rec(BASE))), replace=False))], True)
    # --- sensor faults
    add('temp_209C_whole', 'spec', lambda: set_observed(rec(BASE), 'Temperature', np.ones(len(rec(BASE)), bool),
                                                        209.0), True)
    add('temp_209C_segment', 'spec', lambda: _seg(rec(BASE), 'Temperature', 5, 12, 209.0), True)
    add('EDA_negative_segment', 'spec', lambda: _seg(rec(BASE), 'EDA', 8, 13, -0.5), True)
    add('EDA_huge_spikes_1pct', 'spec', lambda: _spikes(rec(BASE), 'EDA', 0.01, 1e3), True)
    add('EDA_1e6_segment', 'spec', lambda: _seg(rec(BASE), 'EDA', 8, 13, 1e6), True)
    add('BVP_clipping_p75', 'spec', lambda: _clip_bvp(rec(BASE), 75), True)
    add('BVP_saturation_2min', 'spec', lambda: _seg(rec(BASE), 'BVP', 6, 8, 2048.0), True)
    add('BVP_1e9_spikes', 'spec', lambda: _spikes(rec(BASE), 'BVP', 0.001, 1e9), True)
    add('HR_0_segment', 'spec', lambda: _seg(rec(BASE), 'HR', 5, 10, 0.0), True)
    add('HR_300_segment', 'spec', lambda: _seg(rec(BASE), 'HR', 5, 10, 300.0), True)
    add('HR_0_whole', 'spec', lambda: set_observed(rec(BASE), 'HR', np.ones(len(rec(BASE)), bool), 0.0), True)
    add('IBI_negative_and_huge', 'spec', lambda: _ibi_bad(rec(BASE)), True)
    add('inf_values_0.5pct', 'spec', lambda: _infs(rec(BASE)), True)
    # --- index problems
    add('dup_timestamps_1pct', 'spec', lambda: _dups(rec(BASE), 0.01))
    add('dup_every_row', 'spec', lambda: _dups(rec(BASE), 1.0))
    add('unsorted_shuffled', 'spec', lambda: rec(BASE).sample(frac=1.0, random_state=0))
    add('reversed_index', 'spec', lambda: rec(BASE).iloc[::-1])
    add('jitter_3ms_sorted', 'spec', lambda: jitter(rec(BASE), 3.0), True)
    add('jitter_20ms_unsorted', 'spec', lambda: jitter(rec(BASE), 20.0, seed=1), True)
    add('clock_drift_0.2pct', 'spec', lambda: _drift(rec(BASE), 1.002), True)
    # --- columns / dtypes
    add('extra_unknown_columns', 'spec', lambda: _extra(rec(BASE)), True)
    add('columns_reordered', 'spec', lambda: rec(BASE)[SENSORS[::-1]], True)
    add('float32_all', 'spec', lambda: rec(BASE).astype('float32'), True)
    add('BVP_int64', 'spec', lambda: rec(BASE).assign(BVP=rec(BASE)['BVP'].fillna(0).round().astype('int64')), True)
    add('nullable_Float64', 'abuse', lambda: rec(BASE).astype('Float64'), True)
    add('nullable_Int64_HR', 'abuse', lambda: rec(BASE).assign(HR=rec(BASE)['HR'].round().astype('Int64')), True)
    add('index_unit_us', 'abuse', lambda: _unit(rec(BASE), 'us'), True)
    add('index_tz_UTC', 'abuse', lambda: _tz(rec(BASE)), True)
    # --- long / cropped recordings
    add('long_2h_concat', 'spec', lambda: concat_continuous([rec('STRESS/f01'), rec('STRESS/f03'),
                                                             rec('STRESS/f13')]).iloc[:120 * MIN])
    add('long_3h_concat', 'spec', lambda: concat_continuous([rec('STRESS/f01'), rec('STRESS/f03'), rec('STRESS/f13'),
                                                             rec('AEROBIC/f01')]).iloc[:180 * MIN])
    add('starts_in_stress', 'spec', lambda: _crop_from_phase(BASE, STRESS_PHASES))
    add('starts_in_activity_cycling', 'spec', lambda: _crop_from_phase(BASE_ACT, 'rpm'))
    add('starts_in_activity_sprint', 'spec', lambda: _crop_from_phase('ANAEROBIC/f01', {'Sprint'}))
    return C


def _constant(f):
    for c, v in zip(SENSORS, (0.0, 1.0, 70.0, 0.85, 0.85, 33.0)):
        f = set_observed(f, c, np.ones(len(f), bool), v)
    return f


def _drop_segment(f, a, b):
    return f.loc[~segment(f, a, b)]


def _nan_segment(f, a, b):
    f.loc[segment(f, a, b), SENSORS] = np.nan
    return f


def _nan_rows(f, frac):
    rows = _rng(2).choice(len(f), int(frac * len(f)), replace=False)
    f.iloc[rows, [f.columns.get_loc(c) for c in SENSORS]] = np.nan
    return f


def _seg(f, col, a, b, value):
    return set_observed(f, col, segment(f, a, b), value)


def _spikes(f, col, frac, value):
    idx = np.flatnonzero(f[col].notna().to_numpy())
    pick = _rng(3).choice(idx, max(1, int(frac * len(idx))), replace=False)
    f.iloc[pick, f.columns.get_loc(col)] = value
    return f


def _clip_bvp(f, pct):
    lim = np.nanpercentile(np.abs(f['BVP'].to_numpy()), pct)
    f['BVP'] = f['BVP'].clip(-lim, lim)
    return f


def _ibi_bad(f):
    idx = np.flatnonzero(f['IBI_duration'].notna().to_numpy())
    rng = _rng(4)
    a = rng.choice(idx, len(idx) // 20, replace=False)
    b = rng.choice(idx, len(idx) // 20, replace=False)
    f.iloc[a, f.columns.get_loc('IBI_duration')] = -1.0
    f.iloc[b, f.columns.get_loc('IBI_duration')] = 50.0
    f.iloc[b, f.columns.get_loc('IBI_dt')] = -3.0
    return f


def _infs(f):
    rng = _rng(5)
    for c in SENSORS:
        idx = np.flatnonzero(f[c].notna().to_numpy())
        pick = rng.choice(idx, max(1, len(idx) // 200), replace=False)
        f.iloc[pick, f.columns.get_loc(c)] = rng.choice([np.inf, -np.inf], len(pick))
    return f


def _dups(f, frac):
    rows = np.sort(_rng(6).choice(len(f), int(frac * len(f)), replace=False))
    return pd.concat([f, f.iloc[rows]]).sort_index(kind='stable')


def _drift(f, k):
    t = f.index.asi8
    f.index = pd.DatetimeIndex(t[0] + ((t - t[0]) * k).astype(np.int64), name=f.index.name)
    return f


def _extra(f):
    f['Phase'] = 'Baseline'
    f['user_id'] = 'X01'
    f['ACC_X'] = np.linspace(-1, 1, len(f))
    f['notes'] = pd.Series([None] * len(f), index=f.index, dtype=object)
    return f[['notes'] + SENSORS[:3] + ['Phase', 'ACC_X'] + SENSORS[3:] + ['user_id']]


def _unit(f, unit):
    f.index = f.index.as_unit(unit)
    return f


def _tz(f):
    f.index = f.index.tz_localize('UTC')
    return f


CASES = _build_cases()


# ----------------------------------------------------------------------------------------------------------------
# contract check
# ----------------------------------------------------------------------------------------------------------------
def check_contract(model, frame: pd.DataFrame):
    """Run the model; return (output, elapsed_ms, list_of_problems, n_warnings)."""
    snapshot = frame.copy(deep=True)
    problems = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t0 = time.perf_counter()
        try:
            out = model.run(frame)
        except Exception as e:  # noqa: BLE001 - any exception is a failure
            return None, (time.perf_counter() - t0) * 1e3, [f'EXCEPTION {type(e).__name__}: {e}'[:300]], len(w)
        ms = (time.perf_counter() - t0) * 1e3
    if not isinstance(out, pd.DataFrame):
        return out, ms, [f'output is {type(out).__name__}, not DataFrame'], len(w)
    if list(out.columns) != ['Activity']:
        problems.append(f'columns {list(out.columns)}')
    if len(out) != len(frame):
        problems.append(f'length {len(out)} != {len(frame)}')
    elif not out.index.equals(frame.index) or out.index.dtype != frame.index.dtype:
        problems.append('index differs from input (values, order or dtype)')
    if 'Activity' in out.columns:
        s = out['Activity']
        if s.isna().any():
            problems.append(f'{int(s.isna().sum())} missing labels')
        bad = set(pd.unique(s.dropna().astype(object))) - VALID
        if bad:
            problems.append(f'invalid labels {sorted(map(str, bad))[:5]}')
    try:
        pd.testing.assert_frame_equal(frame, snapshot, check_exact=True)
        if not frame.index.equals(snapshot.index) or frame.index.dtype != snapshot.index.dtype:
            raise AssertionError('index')
    except AssertionError as e:
        problems.append(f'input modified: {str(e).splitlines()[0][:120]}')
    return out, ms, problems, len(w)


def agreement(out, clean, positional):
    """Share of samples whose label equals the clean prediction (None if not comparable)."""
    if out is None or clean is None or not isinstance(out, pd.DataFrame) or 'Activity' not in out:
        return None
    a, b = out['Activity'], clean['Activity']
    if positional and len(a) == len(b):      # same rows in the same order (values / timestamps perturbed)
        return float(np.mean(a.to_numpy(object) == b.to_numpy(object)))
    if a.index.is_unique and b.index.is_unique:   # rows removed: compare on the surviving timestamps
        common = a.index.intersection(b.index)
        if len(common):
            return float(np.mean(a.loc[common].to_numpy(object) == b.loc[common].to_numpy(object)))
    return None


# ----------------------------------------------------------------------------------------------------------------
# graceful degradation over several recordings and seeds
# ----------------------------------------------------------------------------------------------------------------
DEGRADATION_RECS = ['STRESS/S01', 'STRESS/S08', 'STRESS/f02', 'AEROBIC/S04', 'AEROBIC/f05', 'ANAEROBIC/S07',
                    'ANAEROBIC/f04']
DEGRADATIONS = {
    'nan_20pct_values': lambda f, s: nan_random(f, 0.2, s),
    'nan_20pct_rows': lambda f, s: _nan_rows_seed(f, 0.2, s),
    'jitter_3ms': lambda f, s: jitter(f, 3.0, s),
    'rows_dropped_5pct': lambda f, s: f.iloc[np.sort(_rng(s).choice(len(f), int(0.95 * len(f)), replace=False))],
    'absent_IBI': lambda f, s: f.drop(columns=['IBI_dt', 'IBI_duration']),
    'absent_Temperature': lambda f, s: f.drop(columns=['Temperature']),
}


def _nan_rows_seed(f, frac, seed):
    rows = _rng(100 + seed).choice(len(f), int(frac * len(f)), replace=False)
    f.iloc[rows, [f.columns.get_loc(c) for c in SENSORS]] = np.nan
    return f


def _truth(phase: pd.Series) -> np.ndarray:
    p = phase.astype(str)
    out = np.full(len(p), '', dtype=object)
    out[p.isin(['Baseline', 'Rest']).to_numpy()] = 'Rest'
    out[p.isin(STRESS_PHASES).to_numpy()] = 'Stress'
    out[(p.str.contains('rpm') | p.isin(['Warm-up', 'Sprint', 'Cooldown'])).to_numpy()] = 'Activity'
    return out


def _macro_f1_10s(index, truth, pred):
    """Official-style macro-F1 on 10 s windows (majority label, Undefined unscored); pooled by the caller."""
    t = (index.asi8 - index.asi8[0]) // 10_000_000_000
    df = pd.DataFrame({'w': t, 'y': truth, 'p': pred})
    df = df[df['y'] != '']
    y = df.groupby('w')['y'].agg(lambda s: s.value_counts().index[0])
    p = df.groupby('w')['p'].agg(lambda s: s.value_counts().index[0])
    return y.to_numpy(object), p.to_numpy(object)


def _f1(y, p):
    f = []
    for c in ('Rest', 'Stress', 'Activity'):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def degradation_study(model, seeds=(0, 1, 2)):
    rows = {}
    pooled = {'clean': ([], [])}
    for r in DEGRADATION_RECS:
        full = rec(r, with_phase=True)
        clean_in = full[SENSORS]
        clean = model.run(clean_in)
        truth = _truth(full['Phase'])
        y, p = _macro_f1_10s(clean_in.index, truth, clean['Activity'].to_numpy(object))
        pooled['clean'][0].append(y); pooled['clean'][1].append(p)
        for name, fn in DEGRADATIONS.items():
            for s in seeds if name not in ('absent_IBI', 'absent_Temperature') else (0,):
                f = fn(clean_in.copy(), s)
                out = model.run(f)
                ag = agreement(out, clean, positional=True)
                rows.setdefault(name, []).append(ag)
                tr = pd.Series(truth, index=clean_in.index).reindex(f.index).to_numpy(object) \
                    if f.index.is_unique and name != 'jitter_3ms' else truth
                y2, p2 = _macro_f1_10s(f.index, tr, out['Activity'].to_numpy(object))
                pooled.setdefault(name, ([], []))
                pooled[name][0].append(y2); pooled[name][1].append(p2)
    f1 = {k: _f1(np.concatenate(v[0]), np.concatenate(v[1])) for k, v in pooled.items()}
    res = {}
    for k, v in rows.items():
        v = np.array(v, float)
        res[k] = {'mean_agreement': float(v.mean()), 'min_agreement': float(v.min()), 'n_runs': len(v),
                  'macro_f1_10s': f1[k], 'delta_f1_points': 80 * (f1[k] - f1['clean'])}
    res['clean'] = {'macro_f1_10s': f1['clean']}
    return res


# ----------------------------------------------------------------------------------------------------------------
# pytest entry points
# ----------------------------------------------------------------------------------------------------------------
try:
    import pytest

    @pytest.fixture(scope='module')
    def model():
        return load_package(*default_package())[1]

    @pytest.fixture(scope='module')
    def clean_pred(model):
        return model.run(rec(BASE))

    @pytest.mark.parametrize('case', list(CASES))
    def test_case(model, case):
        group, fn, _ = CASES[case]
        out, ms, problems, _ = check_contract(model, fn())
        assert not problems, f'{case}: {problems}'

    def test_graceful_degradation(model, clean_pred):
        for name in ('nan_random_20pct', 'jitter_3ms_sorted'):
            out, _, problems, _ = check_contract(model, CASES[name][1]())
            assert not problems
            assert agreement(out, clean_pred, True) >= 0.8, name
except ImportError:  # pytest is not required for the script mode
    pass


# ----------------------------------------------------------------------------------------------------------------
# script mode
# ----------------------------------------------------------------------------------------------------------------
def run_all(model, with_degradation=True):
    clean = model.run(rec(BASE))
    results = []
    for name, (group, fn, comparable) in CASES.items():
        frame = fn()
        out, ms, problems, nw = check_contract(model, frame)
        ag = agreement(out, clean, positional=True) if comparable else None
        dist = None
        if isinstance(out, pd.DataFrame) and 'Activity' in out and len(out):
            vc = out['Activity'].astype(object).value_counts(normalize=True)
            dist = {k: round(float(v), 3) for k, v in vc.items()}
        results.append({'case': name, 'group': group, 'rows': len(frame), 'ok': not problems, 'ms': round(ms, 1),
                        'agreement_vs_clean': None if ag is None else round(ag, 4), 'warnings': nw,
                        'label_share': dist, 'problems': problems})
    deg = degradation_study(model) if with_degradation else None
    return results, deg


def to_markdown(results, deg, pkg, module):
    n_ok = sum(r['ok'] for r in results)
    lines = [f'# Robustness test results - `{module}`', '',
             f'Package: `{pkg}`  ', f'Python {sys.version.split()[0]}, pandas {pd.__version__}, numpy {np.__version__}',
             '', f'**{n_ok} / {len(results)} cases pass** (output contract + no exception). '
             'Agreement = share of samples with the same label as the clean prediction of STRESS/S01.', '',
             '| case | group | rows | result | ms | agreement | warnings | problems |',
             '|---|---|---:|---|---:|---:|---:|---|']
    for r in results:
        ag = '' if r['agreement_vs_clean'] is None else f"{100 * r['agreement_vs_clean']:.1f} %"
        lines.append(f"| {r['case']} | {r['group']} | {r['rows']} | {'PASS' if r['ok'] else '**FAIL**'} | "
                     f"{r['ms']} | {ag} | {r['warnings']} | {'; '.join(r['problems'])} |")
    if deg:
        lines += ['', '## Graceful degradation (7 recordings x 3 seeds)', '',
                  f"Clean pooled 10 s macro-F1 on these 7 (training) recordings: {deg['clean']['macro_f1_10s']:.3f}", '',
                  '| corruption | mean agreement | min agreement | runs | 10 s macro-F1 | delta (official points) |',
                  '|---|---:|---:|---:|---:|---:|']
        for k, v in deg.items():
            if k == 'clean':
                continue
            lines.append(f"| {k} | {100 * v['mean_agreement']:.1f} % | {100 * v['min_agreement']:.1f} % | "
                         f"{v['n_runs']} | {v['macro_f1_10s']:.3f} | {v['delta_f1_points']:+.1f} |")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    pkg0, mod0 = default_package()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pkg', default=pkg0)
    ap.add_argument('--module', default=mod0)
    ap.add_argument('--md')
    ap.add_argument('--json')
    ap.add_argument('--no-degradation', action='store_true')
    a = ap.parse_args(argv)
    mod, model = load_package(a.pkg, a.module)
    print(f'module: {mod.__file__}')
    results, deg = run_all(model, not a.no_degradation)
    print(f"\n{'case':32s} {'group':6s} {'rows':>8s} {'result':6s} {'ms':>8s} {'agree':>7s}  problems")
    for r in results:
        ag = '' if r['agreement_vs_clean'] is None else f"{100 * r['agreement_vs_clean']:.1f}%"
        print(f"{r['case']:32s} {r['group']:6s} {r['rows']:8d} {'PASS' if r['ok'] else 'FAIL':6s} {r['ms']:8.1f} "
              f"{ag:>7s}  {'; '.join(r['problems'])}")
    n_ok = sum(r['ok'] for r in results)
    print(f'\n{n_ok}/{len(results)} cases pass')
    if deg:
        print('\nGraceful degradation (agreement with the clean prediction, pooled 10 s macro-F1):')
        for k, v in deg.items():
            if k != 'clean':
                print(f"  {k:22s} mean {100 * v['mean_agreement']:5.1f}%  min {100 * v['min_agreement']:5.1f}%  "
                      f"F1 {v['macro_f1_10s']:.3f} ({v['delta_f1_points']:+.1f} pts)")
        print(f"  clean F1 {deg['clean']['macro_f1_10s']:.3f}")
    if a.md:
        Path(a.md).write_text(to_markdown(results, deg, a.pkg, a.module), encoding='utf-8')
    if a.json:
        Path(a.json).write_text(json.dumps({'results': results, 'degradation': deg}, indent=1), encoding='utf-8')
    return 0 if n_ok == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())

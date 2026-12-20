"""Resource benchmark of a packaged submission: run() time on ONE pinned core, complexity fit, memory, model size.

Usage:
    python tests/benchmark_resources.py [--pkg <dir or .zip>] [--module <name>] [--reps 20] [--rounds 3]
                                          [--core N] [--json out.json] [--md out.md]

What is measured (all on real training recordings; parquet reading is never timed):
  1. MET = mean wall time of run() on one pinned core with every thread pool limited to 1 (ONNX Runtime is set to
     1 intra-op / 1 inter-op thread by the package itself), after 2 warm-up calls, mean of --reps calls, repeated
     --rounds times (the median of the round means is reported), for 5, 10, 15, 25, 35, 60 and 120 min.
     The input is the longest recording (STRESS/f01, 52 min) continued by other recordings on one time axis.
  2. Linear fit MET = a x minutes + b (ms per minute, intercept, R^2) and the log-log exponent (1.0 = O(n)).
  3. Peak memory of one call at 15 / 35 / 120 min: tracemalloc peak (Python + numpy allocations) and process RSS
     peak above the pre-call RSS (sampled every ~1 ms by a background thread; includes ONNX Runtime buffers).
  4. Model: ONNX file size, operator, number of trees, nodes, leaves, depth (read from the ONNX graph), features.
  5. Cold start in fresh processes: import time of the module (numpy/pandas/scipy/onnxruntime included),
     get_model() time, first run() time, RSS after import / after get_model.
  6. Official speed term 20 x max(0, 1 - MET / 300 ms) at 15 / 25 / 35 min.
"""
import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'          # before numpy / scipy are imported

import argparse
import gc
import json
import subprocess
import sys
import threading
import time
import tracemalloc
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_robustness import ADM_BASE, FINAL, MIN, concat_continuous, load_package, rec  # noqa: E402

LENGTHS = (5, 10, 15, 25, 35, 60, 120)
MEM_LENGTHS = (15, 35, 120)
SPEED_LENGTHS = (15, 25, 35)


def pin_one_core(core=None):
    p = psutil.Process()
    cpus = p.cpu_affinity()
    core = cpus[-1] if core is None else core
    p.cpu_affinity([core])
    return core


def long_frame():
    """STRESS/f01 (52.4 min) then f03, f13 (protocol v2) on one continuous 64 Hz time axis: >= 150 min."""
    return concat_continuous([rec('STRESS/f01'), rec('STRESS/f03'), rec('STRESS/f13')])


# ----------------------------------------------------------------------------------------------------------------
def time_run(model, frame, reps):
    model.run(frame)
    model.run(frame)                 # 2 warm-up calls
    ts = np.empty(reps)
    for i in range(reps):
        t0 = time.perf_counter_ns()
        model.run(frame)
        ts[i] = (time.perf_counter_ns() - t0) / 1e6
    return ts


def bench_met(model, frames, reps, rounds):
    res = {m: [] for m in frames}
    for r in range(rounds):
        for m, f in frames.items():
            ts = time_run(model, f, reps)
            res[m].append({'mean': ts.mean(), 'median': float(np.median(ts)), 'min': ts.min(), 'p95':
                           float(np.percentile(ts, 95)), 'std': ts.std()})
        print(f'  round {r + 1}: ' + ', '.join(f"{m} min {res[m][-1]['mean']:.1f}" for m in frames), flush=True)
    out = {}
    for m, rs in res.items():
        means = np.array([x['mean'] for x in rs])
        out[m] = {'met_ms': float(np.median(means)), 'round_means_ms': [round(float(x), 2) for x in means],
                  'median_ms': float(np.median([x['median'] for x in rs])), 'min_ms': float(min(x['min'] for x in rs)),
                  'p95_ms': float(np.median([x['p95'] for x in rs])), 'rows': len(frames[m])}
    return out


def linear_fit(met):
    x = np.array(list(met), float)
    y = np.array([met[m]['met_ms'] for m in met])
    a, b = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (a * x + b)) ** 2) / np.sum((y - y.mean()) ** 2)
    k = np.polyfit(np.log(x[x >= 15]), np.log(y[x >= 15]), 1)[0]
    return {'ms_per_min': float(a), 'intercept_ms': float(b), 'r2': float(r2), 'loglog_exponent_15_120': float(k)}


# ----------------------------------------------------------------------------------------------------------------
class RssSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.p = psutil.Process()
        self.peak = self.p.memory_info().rss
        self.stop = False

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(0.0005)


def bench_memory(model, frames):
    out = {}
    for m, f in frames.items():
        model.run(f)
        gc.collect()
        tracemalloc.start()
        tracemalloc.reset_peak()
        cur0 = tracemalloc.get_traced_memory()[0]
        model.run(f)
        tm_peak = tracemalloc.get_traced_memory()[1] - cur0
        tracemalloc.stop()
        gc.collect()
        deltas = []
        for _ in range(3):
            rss0 = psutil.Process().memory_info().rss
            s = RssSampler()
            s.start()
            model.run(f)
            s.stop = True
            s.join()
            deltas.append(s.peak - rss0)
            gc.collect()
        out[m] = {'tracemalloc_peak_mb': tm_peak / 2 ** 20, 'rss_peak_delta_mb': max(deltas) / 2 ** 20,
                  'input_frame_mb': f.memory_usage(deep=True).sum() / 2 ** 20,
                  'rss_after_mb': psutil.Process().memory_info().rss / 2 ** 20}
    return out


# ----------------------------------------------------------------------------------------------------------------
def onnx_info(onnx_path):
    import onnx
    m = onnx.load(str(onnx_path))
    info = {'onnx_file_mb': onnx_path.stat().st_size / 2 ** 20,
            'opsets': {o.domain or 'ai.onnx': o.version for o in m.opset_import},
            'operators': [n.op_type for n in m.graph.node]}
    dims = m.graph.input[0].type.tensor_type.shape.dim
    info['n_input_features'] = int(dims[-1].dim_value) if dims else None
    meta = {p.key: p.value for p in m.metadata_props}
    if 'features' in meta:
        info['n_features_metadata'] = len(json.loads(meta['features']))
    info['metadata_keys'] = {k: (v if len(v) < 80 else f'<{len(v)} chars>') for k, v in meta.items()}
    for node in m.graph.node:
        if node.op_type not in ('TreeEnsembleClassifier', 'TreeEnsembleRegressor'):
            continue
        A = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        tree = np.asarray(A['nodes_treeids']); nid = np.asarray(A['nodes_nodeids'])
        modes = np.array([x.decode() if isinstance(x, bytes) else x for x in A['nodes_modes']])
        tru = np.asarray(A['nodes_truenodeids']); fal = np.asarray(A['nodes_falsenodeids'])
        feat = np.asarray(A['nodes_featureids'])
        depths, leaf_depths = [], []
        for t in np.unique(tree):
            sel = np.flatnonzero(tree == t)
            pos = {int(nid[i]): i for i in sel}
            stack, dmax = [(int(nid[sel].min()), 0)], 0
            while stack:
                n, d = stack.pop()
                i = pos[n]
                if modes[i] == 'LEAF':
                    leaf_depths.append(d); dmax = max(dmax, d)
                else:
                    stack += [(int(tru[i]), d + 1), (int(fal[i]), d + 1)]
            depths.append(dmax)
        n_cls = len(A.get('classlabels_int64s', A.get('classlabels_strings', [])))
        info['trees'] = {'operator': node.op_type, 'n_trees': int(len(np.unique(tree))), 'n_classes': n_cls,
                         'n_nodes': int(len(tree)), 'n_leaves': int(np.sum(modes == 'LEAF')),
                         'n_split_nodes': int(np.sum(modes != 'LEAF')), 'max_depth': int(max(depths)),
                         'mean_tree_depth': float(np.mean(depths)), 'mean_leaf_depth': float(np.mean(leaf_depths)),
                         'n_distinct_split_features': int(len(np.unique(feat[modes != 'LEAF'])))}
    return info


def model_only_time(model, mod, frame, reps):
    """Time of the ONNX session alone on the feature matrix (if the module exposes build_matrix)."""
    try:
        X, _ = mod.build_matrix(model._prepare(frame), model.columns)
        sess, name = model.session, model.session.get_inputs()[0].name
        sess.run(None, {name: X})
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter_ns(); sess.run(None, {name: X}); ts.append((time.perf_counter_ns() - t0) / 1e6)
        return {'blocks': int(X.shape[0]), 'features': int(X.shape[1]), 'onnx_ms': float(np.mean(ts))}
    except Exception as e:  # noqa: BLE001 - optional breakdown
        return {'error': f'{type(e).__name__}: {e}'[:200]}


COLD = r'''
import os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import psutil
p = psutil.Process(); p.cpu_affinity([int(sys.argv[4])])
rss0 = p.memory_info().rss
sys.path.insert(0, sys.argv[1]); sys.path.append(sys.argv[5])   # folder of competition_base_class.py (fallback)
t0 = time.perf_counter(); import numpy, pandas, scipy.signal, onnxruntime; t1 = time.perf_counter()
mod = __import__(sys.argv[2]); t2 = time.perf_counter()
rss1 = p.memory_info().rss
model = mod.get_model(); t3 = time.perf_counter()
rss2 = p.memory_info().rss
frame = pandas.read_parquet(sys.argv[3])
t4 = time.perf_counter(); model.run(frame); t5 = time.perf_counter()
print(f"{(t1-t0)*1e3:.1f} {(t2-t1)*1e3:.1f} {(t3-t2)*1e3:.1f} {(t5-t4)*1e3:.1f} {rss0/2**20:.1f} {rss1/2**20:.1f} {rss2/2**20:.1f}")
'''


def cold_start(pkg_dir, name, frame, scratch, core, n=5):
    path = Path(scratch) / 'bench_cold_input.parquet'
    frame.to_parquet(path)
    rows = []
    for _ in range(n):
        r = subprocess.run([sys.executable, '-c', COLD, str(pkg_dir), name, str(path), str(core), str(ADM_BASE.parent)],
                           capture_output=True, text=True, check=True)
        v = list(map(float, r.stdout.split()[-7:]))
        rows.append(dict(zip(['libs_import_ms', 'module_import_ms', 'get_model_ms', 'first_run_ms', 'rss_start_mb',
                              'rss_after_import_mb', 'rss_after_get_model_mb'], v)))
    path.unlink(missing_ok=True)
    return {k: float(np.median([r[k] for r in rows])) for k in rows[0]} | {'n_processes': n}


# ----------------------------------------------------------------------------------------------------------------
def to_markdown(R):
    L = ['| minutes | rows | 10 s blocks | MET (ms) | median | min | p95 | round means |',
         '|---:|---:|---:|---:|---:|---:|---:|---|']
    for m, v in R['met'].items():
        L.append(f"| {m} | {v['rows']} | {int(np.ceil(m * 6))} | **{v['met_ms']:.1f}** | {v['median_ms']:.1f} | "
                 f"{v['min_ms']:.1f} | {v['p95_ms']:.1f} | {', '.join(f'{x:.1f}' for x in v['round_means_ms'])} |")
    f = R['fit']
    L += ['', f"Linear fit: MET = {f['ms_per_min']:.2f} ms/min x minutes + {f['intercept_ms']:.1f} ms "
          f"(R^2 = {f['r2']:.4f}); log-log exponent 15-120 min = {f['loglog_exponent_15_120']:.2f}.", '',
          '| minutes | speed term 20 x (1 - MET/300) |', '|---:|---:|']
    for m, s in R['speed_term'].items():
        L.append(f'| {m} | {s:.2f} / 20 |')
    L += ['', '| minutes | tracemalloc peak (MB) | RSS peak above pre-call (MB) | input frame (MB) |',
          '|---:|---:|---:|---:|']
    for m, v in R['memory'].items():
        L.append(f"| {m} | {v['tracemalloc_peak_mb']:.1f} | {v['rss_peak_delta_mb']:.1f} | {v['input_frame_mb']:.1f} |")
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pkg', default=str(FINAL), help='package folder or zip (default: )')
    ap.add_argument('--module', default='wrist_state_classifier')
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--core', type=int)
    ap.add_argument('--cold', type=int, default=5)
    ap.add_argument('--scratch', default=os.environ.get('TEMP', '.'))
    ap.add_argument('--json'); ap.add_argument('--md')
    a = ap.parse_args()
    core = pin_one_core(a.core)
    mod, model = load_package(a.pkg, a.module)
    pkg_dir = Path(mod.__file__).parent
    onnx_path = Path(mod.__file__).with_suffix('.onnx')
    print(f'module {mod.__file__}, pinned to core {core}', flush=True)
    full = long_frame()
    frames = {m: full.iloc[:m * MIN] for m in LENGTHS}
    R = {'module': mod.__file__, 'core': core, 'python': sys.version.split()[0], 'numpy': np.__version__,
         'pandas': pd.__version__, 'cpu': os.environ.get('PROCESSOR_IDENTIFIER', ''), 'reps': a.reps,
         'rounds': a.rounds}
    with threadpool_limits(limits=1):
        R['met'] = bench_met(model, frames, a.reps, a.rounds)
        R['fit'] = linear_fit(R['met'])
        R['speed_term'] = {m: 20 * max(0.0, 1 - R['met'][m]['met_ms'] / 300) for m in SPEED_LENGTHS}
        R['onnx_only_35min'] = model_only_time(model, mod, frames[35], a.reps)
        R['memory'] = bench_memory(model, {m: frames[m] for m in MEM_LENGTHS})
    R['model'] = onnx_info(onnx_path)
    zips = [p for p in (Path(a.pkg),) if p.suffix.lower() == '.zip'] + sorted(pkg_dir.glob(f'{a.module}.zip'))
    if zips:
        R['model']['zip_mb'] = zips[0].stat().st_size / 2 ** 20
        R['model']['zip_files'] = zipfile.ZipFile(zips[0]).namelist()
    R['model']['py_kb'] = Path(mod.__file__).stat().st_size / 1024
    R['cold_start'] = cold_start(pkg_dir, a.module, frames[35], a.scratch, core, a.cold)
    print(to_markdown(R))
    print(json.dumps({k: R[k] for k in ('fit', 'speed_term', 'onnx_only_35min', 'model', 'cold_start')}, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(R, indent=1, default=float), encoding='utf-8')
    if a.md:
        Path(a.md).write_text(to_markdown(R), encoding='utf-8')


if __name__ == '__main__':
    main()

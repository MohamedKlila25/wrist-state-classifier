"""Online (streaming) use of the final model: a recording is fed in 10 s chunks, as a wearable / phone would
receive it, and every 10 s block gets
  - a PROVISIONAL label at once (lag 0: causal HMM forward filter only),
  - its FINAL label 30 s later (lag 3: fixed-lag backward pass over the next 3 blocks), the submitted setting.

The wrapper imports wrist_state_classifier.py and does not modify it. At every chunk it recomputes the causal features
on its history buffer with wrist_state_classifier.build_features (all features of block b use samples up to the end of b
only, so the newest rows equal the offline rows when the buffer holds the whole past), runs the ONNX model on the
NEW blocks only, and updates the HMM incrementally (O(1) state: alpha + the last 3 probability rows).

History buffer:
  --history 0     whole past kept (exact: labels must equal the offline run() labels 100 %)
  --history 30    only the last 30 min kept (bounded memory); expanding statistics (ranks, P10, min / max since
                  start, EMA warm-up) then see 30 min only -> labels may differ from offline; the script measures it.
The longest FIXED window of the module is 10 min (rolling median of 60 blocks); the expanding references
(percentile ranks, running P10, min / max since start) use the whole past, the 5 min EMAs decay but never end.

Usage (from the repository root):
  .venv/Scripts/python.exe streaming/streaming_demo.py                    # 35 min + 2 h cases, all histories
  .venv/Scripts/python.exe streaming/streaming_demo.py --cases 35 --histories 0
Output: a table on stdout and streaming/results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FINAL = HERE.parent
ROOT = FINAL
sys.path.insert(0, str(FINAL))
sys.path.append(str(ROOT))                      # competition_base_class.py
import wrist_state_classifier as W                        # noqa: E402

BLOCK = W.BLOCK_NS
SENS = W.SENSORS


# ============================================================================ streaming wrapper
class StreamingWristStateClassifier:
    """Online wrapper around the final model. push(chunk, now_ns) -> list of (block, label, kind) events."""

    def __init__(self, model, history_min: float = 0):
        self.session, self.inp, self.out = model.session, model.input_name, model.prob_output
        self.columns, self.lag, self.cw = model.columns, model.lag, np.asarray(model.class_weight)
        T = np.full((3, 3), (1.0 - model.stay) / 2.0)
        np.fill_diagonal(T, model.stay)
        self.T = T
        self.Tl = T.tolist()
        self.hist_blocks = int(round(history_min * 6)) if history_min else 0
        self.ws = W.Workspace()
        self.ticks = np.empty(0, np.int64)
        self.cols = {k: np.empty(0) for k in SENS}
        self.t0 = None
        self.first = 0              # global index of the first block held in the buffer
        self.done = 0               # number of blocks already given a provisional label
        self.alpha = (1 / 3, 1 / 3, 1 / 3)
        self.alpha_hist, self.p_hist, self.hole_hist = {}, {}, {}     # block -> value, last lag + 1 blocks only
        self.final_done = 0
        self.done_upto = 0
        self.last_real = {'prov': 0, 'final': 0}

    # ---------------------------------------------------------------- buffer
    def _append(self, chunk: pd.DataFrame):
        t = chunk.index.as_unit('ns').asi8
        if self.t0 is None:
            self.t0 = int(t[0])
        self.ticks = np.concatenate([self.ticks, t])
        for k in SENS:
            v = chunk[k].to_numpy(np.float64) if k in chunk else np.full(len(chunk), np.nan)
            self.cols[k] = np.concatenate([self.cols[k], v])

    def _trim(self, newest):
        if not self.hist_blocks:
            return
        first = max(0, newest + 1 - self.hist_blocks)
        if first > self.first:
            cut = np.searchsorted(self.ticks, self.t0 + first * BLOCK)
            self.ticks = self.ticks[cut:].copy()
            for k in SENS:
                self.cols[k] = self.cols[k][cut:].copy()
            self.first = first

    def state_bytes(self):
        buf = self.ticks.nbytes + sum(a.nbytes for a in self.cols.values())
        scratch = sum(b.nbytes for b in self.ws._buf.values())
        return buf, scratch

    # ---------------------------------------------------------------- HMM (same arithmetic as wrist_state_classifier.hmm_decide)
    def _forward(self, p):
        (t00, t01, t02), (t10, t11, t12), (t20, t21, t22) = self.Tl
        a0, a1, a2 = self.alpha
        p0, p1, p2 = p
        b0 = (a0 * t00 + a1 * t10 + a2 * t20) * p0
        b1 = (a0 * t01 + a1 * t11 + a2 * t21) * p1
        b2 = (a0 * t02 + a1 * t12 + a2 * t22) * p2
        s = b0 + b1 + b2
        self.alpha = (b0 / s, b1 / s, b2 / s)
        return np.array(self.alpha)

    def _final(self, j):
        """Fixed-lag posterior of block j from alpha_j and the probabilities of blocks j+1 .. j+lag (fewer at the
        end of the stream, exactly like the offline backward pass at the end of a recording)."""
        p = np.array([self.p_hist[b] for b in range(j, min(j + self.lag + 1, self.done_upto))])
        out = self.alpha_hist[j][None, :].copy()
        if self.lag > 0:
            beta = np.ones_like(p)
            for _ in range(self.lag):
                nxt = np.ones_like(p)
                nxt[:-1] = p[1:] * beta[1:]
                beta = nxt @ self.T.T
                beta /= beta.sum(axis=1, keepdims=True)
            out = out * beta[:1]
            out /= out.sum(axis=1, keepdims=True)
        return out[0]

    def _label(self, post, hole, kind):
        if hole:                                     # wrist_state_classifier.fill_empty_blocks
            return self.last_real[kind]
        lab = int(np.argmax(post * self.cw))
        self.last_real[kind] = lab
        return lab

    # ---------------------------------------------------------------- public
    def push(self, chunk: pd.DataFrame | None, now_ns: int | None = None, close: bool = False):
        """Add a chunk (rows in time order). Blocks ending at or before now_ns are complete (close=True: all)."""
        if chunk is not None and len(chunk):
            self._append(chunk)
        if self.t0 is None or not len(self.ticks):
            return []
        last_data_block = int((self.ticks[-1] - self.t0) // BLOCK)
        newest = last_data_block if close else min(last_data_block, int((now_ns - self.t0) // BLOCK) - 1)
        events = []
        if newest >= self.done:
            self._trim(newest)
            m = np.searchsorted(self.ticks, self.t0 + (newest + 1) * BLOCK)     # rows of complete blocks only
            ticks = self.ticks[:m]
            grid = W.Grid(ticks, self.ws)
            sensors = {k: self.cols[k][:m] for k in SENS}
            X, n_fin = W.build_features(sensors, grid, self.columns, self.ws)
            a = self.done - self.first
            prob = np.asarray(self.session.run([self.out], {self.inp: X[a:]})[0], dtype=np.float64)
            prob = np.clip(prob, 1e-6, 1.0)
            for i, p in enumerate(prob):
                b = self.done + i
                hole = bool(n_fin[a + i] == 0 and grid.counts[a + i] >= 64)
                alpha = self._forward(p.tolist())
                self.alpha_hist[b], self.p_hist[b], self.hole_hist[b] = alpha, p, hole
                self.done_upto = b + 1
                events.append((b, self._label(alpha, hole, 'prov'), 'provisional'))
                while self.final_done + self.lag <= b:
                    events.append(self._emit_final())
            self.done = newest + 1
        if close:
            while self.final_done < self.done:
                events.append(self._emit_final())
        return events

    def _emit_final(self):
        j = self.final_done
        lab = self._label(self._final(j), self.hole_hist[j], 'final')
        self.final_done += 1
        for d in (self.alpha_hist, self.p_hist, self.hole_hist):    # O(1) state: only the last lag + 1 blocks
            d.pop(j, None)
        return (j, lab, 'final')


# ============================================================================ data
def rec(rel):
    return pd.read_parquet(ROOT / 'data' / f'{rel}.parquet')


def concat(frames):
    out, t_end = [], None
    for f in frames:
        f = f.copy()
        if t_end is not None:
            f.index = f.index - f.index[0] + t_end + pd.Timedelta(seconds=1 / 64)
        t_end = f.index[-1]
        out.append(f)
    return pd.concat(out)


def true_blocks(frame, t0, size):
    sys.path.insert(0, str(FINAL / 'train'))
    phase = frame['Phase'].astype('string').str.strip()
    y = np.full(len(phase), -1)
    y[phase.isin(['Baseline', 'Rest']).to_numpy()] = 0
    y[phase.isin(['Stroop', 'TMCT', 'Real opinion', 'Opposite opinion', 'Subtraction']).to_numpy()] = 1
    act = phase.isin(['Warm-up', 'Sprint', 'Cooldown']) | phase.str.contains('rpm', case=False, na=False)
    y[act.fillna(False).to_numpy()] = 2
    rb = (frame.index.as_unit('ns').asi8 - t0) // BLOCK
    votes = np.column_stack([np.bincount(rb[y == c], minlength=size) for c in range(3)])
    lab = votes.argmax(axis=1)                       # ties -> lower id (first-seen rule ignored: rare)
    lab[votes.sum(axis=1) == 0] = -1
    return lab


def macro_f1(y, p):
    from sklearn.metrics import f1_score
    m = y >= 0                                       # macro over the classes present in the truth; + accuracy
    return (float(f1_score(y[m], p[m], labels=np.unique(y[m]), average='macro', zero_division=0)),
            float((y[m] == p[m]).mean()))


def offline_blocks(model, frame):
    out = model.run(frame)['Activity'].to_numpy()
    t = frame.index.as_unit('ns').asi8
    rb = (t - t[0]) // BLOCK
    first = np.r_[0, np.flatnonzero(np.diff(rb)) + 1]
    lab = pd.Series(out[first]).map({'Rest': 0, 'Stress': 1, 'Activity': 2}).to_numpy()
    full = np.zeros(rb[-1] + 1, int)
    full[rb[first]] = lab
    return full


# ============================================================================ experiment
def stream(model, frame, history_min, memory=False):
    sw = StreamingWristStateClassifier(model, history_min)
    t = frame.index.as_unit('ns').asi8
    t0 = t[0]
    rb = (t - t0) // BLOCK
    bounds = np.r_[0, np.flatnonzero(np.diff(rb)) + 1, len(t)]
    sens = frame[[c for c in SENS if c in frame]]
    prov, fin, lat, peaks, delays = {}, {}, [], [], []
    for i in range(len(bounds) - 1):
        chunk = sens.iloc[bounds[i]:bounds[i + 1]]
        now = t0 + (int(rb[bounds[i]]) + 1) * BLOCK
        last = i == len(bounds) - 2
        if memory:
            tracemalloc.start()
            tracemalloc.reset_peak()
        s = time.perf_counter()
        ev = sw.push(chunk, now, close=last)
        lat.append((time.perf_counter() - s) * 1e3)
        if memory:
            peaks.append(tracemalloc.get_traced_memory()[1] / 2 ** 20)
            tracemalloc.stop()
        newest = int(rb[bounds[i]])
        for b, lab, kind in ev:
            (prov if kind == 'provisional' else fin)[b] = lab
            if kind == 'final' and not last:
                delays.append((newest - b) * 10)
    size = max(fin) + 1
    P = np.array([prov[b] for b in range(size)])
    F = np.array([fin[b] for b in range(size)])
    buf, scratch = sw.state_bytes()
    return dict(prov=P, final=F, lat=np.array(lat), peak=np.array(peaks) if memory else None,
                buf_mb=buf / 2 ** 20, scratch_mb=scratch / 2 ** 20, delays=np.array(delays))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', default='35,120')
    ap.add_argument('--histories', default='0,60,30')
    ap.add_argument('--no-memory', action='store_true')
    a = ap.parse_args()
    try:
        import psutil
        psutil.Process().cpu_affinity([psutil.cpu_count() - 1])
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    model = W.get_model()
    model0 = W.get_model()
    model0.lag = 0
    cases = {'35': ('AEROBIC/f13 (34.8 min)', lambda: rec('AEROBIC/f13')),
             '120': ('STRESS+AEROBIC+ANAEROBIC/f01 concatenated, first 120 min',
                     lambda: (lambda f: f[f.index < f.index[0] + pd.Timedelta(minutes=120)])(
                         concat([rec('STRESS/f01'), rec('AEROBIC/f01'), rec('ANAEROBIC/f01')])))}
    results = []
    for c in a.cases.split(','):
        name, load = cases[c]
        frame = load()
        sens = frame[[k for k in SENS if k in frame]]
        off3 = offline_blocks(model, sens)
        off0 = offline_blocks(model0, sens)
        s = time.perf_counter()
        for _ in range(3):
            model.run(sens)
        off_ms = (time.perf_counter() - s) / 3 * 1e3
        y = true_blocks(frame, frame.index.as_unit('ns').asi8[0], len(off3))
        for h in (int(x) for x in a.histories.split(',')):
            if h and h * 6 >= len(off3):
                continue
            r = stream(model, frame, h)
            rm = stream(model, frame, h, memory=True) if not a.no_memory else None
            row = dict(case=name, minutes=round(len(sens) / 64 / 60, 1), blocks=len(off3),
                       history_min=h or 'all', offline_run_ms=round(off_ms, 1),
                       lat_median_ms=round(float(np.median(r['lat'])), 2),
                       lat_p95_ms=round(float(np.percentile(r['lat'], 95)), 2),
                       lat_max_ms=round(float(r['lat'].max()), 2),
                       lat_last10min_median_ms=round(float(np.median(r['lat'][-60:])), 2),
                       final_delay_s=sorted(set(r['delays'].tolist())),
                       agree_final_vs_offline_lag3=round(float((r['final'] == off3).mean()) * 100, 2),
                       agree_prov_vs_offline_lag0=round(float((r['prov'] == off0).mean()) * 100, 2),
                       agree_prov_vs_final=round(float((r['prov'] == r['final']).mean()) * 100, 2),
                       f1_acc_offline_lag3=[round(v, 4) for v in macro_f1(y, off3)],
                       f1_acc_offline_lag0=[round(v, 4) for v in macro_f1(y, off0)],
                       f1_acc_stream_final=[round(v, 4) for v in macro_f1(y, r['final'])],
                       f1_acc_stream_prov=[round(v, 4) for v in macro_f1(y, r['prov'])],
                       buffer_mb=round(r['buf_mb'], 2), scratch_mb=round(r['scratch_mb'], 2))
            if rm is not None:
                row.update(tracemalloc_peak_median_mb=round(float(np.median(rm['peak'])), 2),
                           tracemalloc_peak_max_mb=round(float(rm['peak'].max()), 2),
                           agree_final_memory_run=round(float((rm['final'] == off3).mean()) * 100, 2))
            results.append(row)
            print(json.dumps(row), flush=True)
    (HERE / 'results.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()

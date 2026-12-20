"""Compare a retrained package with the submitted one on the 85 training recordings.

    python train/compare_with_submitted_model.py [--data <dir with STRESS/ AEROBIC/ ANAEROBIC/>] [--ref wrist_state_classifier.zip]
                                     [--new build/wrist_state_classifier.zip] [--json out.json]

Both packages are submission zips (or folders) holding wrist_state_classifier.py + wrist_state_classifier.onnx. Reported: identical tree
ensemble (ONNX attributes) or not, metadata differences, max |dP| over every 10 s block, the label agreement of the
full run() (row level and 10 s block level) and the in-sample block macro-F1 of both packages (block label =
majority phase class of its rows, ties -> first class seen, blocks with <= 50 % labelled rows not scored). The
in-sample F1 measures fit, NOT generalisation: the model has seen these recordings.
"""
from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FINAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINAL / 'train'))
sys.path.insert(0, str(FINAL))
import train_model as TR                                                  # noqa: E402  labels, block helpers, F1
from tools.paths import ADM_BASE, BUILD, MODULE, SENSORS, data_dir, recordings  # noqa: E402

LABEL_ID = {'Rest': 0, 'Stress': 1, 'Activity': 2}


def load_pkg(pkg: Path, tmp: str, tag: str):
    """Import <MODULE> from a zip or a folder in its own temporary copy; return (module, model, onnx bytes)."""
    d = Path(tmp) / tag
    if Path(pkg).suffix.lower() == '.zip':
        d.mkdir()
        with zipfile.ZipFile(pkg) as z:
            z.extractall(d)
    else:
        shutil.copytree(pkg, d, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(ADM_BASE, d / 'competition_base_class.py')
    sys.path.insert(0, str(d))
    try:
        sys.modules.pop(MODULE, None)
        mod = importlib.import_module(MODULE)
        model = mod.get_model()
    finally:
        sys.path.remove(str(d))
        sys.modules.pop(MODULE, None)
    return mod, model, (d / f'{MODULE}.onnx').read_bytes()


def tree_attrs(onx_bytes: bytes) -> tuple[dict, dict]:
    """Attributes of the TreeEnsembleClassifier node and the metadata map of an ONNX model."""
    import onnx
    m = onnx.load_from_string(onx_bytes)
    node = [n for n in m.graph.node if n.op_type == 'TreeEnsembleClassifier'][0]
    out = {}
    for a in node.attribute:
        v = onnx.helper.get_attribute_value(a)
        out[a.name] = np.asarray(v) if isinstance(v, (list, tuple)) else v
    return out, {p.key: p.value for p in m.metadata_props}


def probabilities(mod, model, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Model probabilities per block (features computed as in run()) and the block of every row."""
    ws = mod.Workspace()
    grid = mod.Grid(frame.index.as_unit('ns').asi8, ws)
    X, _ = mod.build_features(mod.read_sensors(frame), grid, model.columns, ws)
    p = np.asarray(model.session.run([model.prob_output], {model.input_name: X})[0], float)
    return p, grid.rb.copy()


def compare(data: Path, ref_pkg: Path, new_pkg: Path) -> dict:
    """All comparison numbers of the module docstring."""
    with tempfile.TemporaryDirectory() as tmp:
        mod_r, ref, onx_r = load_pkg(ref_pkg, tmp, 'ref')
        mod_n, new, onx_n = load_pkg(new_pkg, tmp, 'new')
        ta_r, meta_r = tree_attrs(onx_r)
        ta_n, meta_n = tree_attrs(onx_n)
        same = {k: (np.array_equal(ta_r[k], ta_n[k]) if isinstance(ta_r[k], np.ndarray) else ta_r[k] == ta_n[k])
                for k in ta_r}
        meta_diff = {k: (meta_r.get(k), meta_n.get(k)) for k in sorted(set(meta_r) | set(meta_n))
                     if meta_r.get(k) != meta_n.get(k) and k != 'description'}
        files = recordings(data)
        dmax, n_blocks, rows_same, rows_tot, blk_same = 0.0, 0, 0, 0, 0
        Y, PR, PN = [], [], []
        t0 = time.perf_counter()
        for f in files:
            df = pd.read_parquet(f)
            frame = df[SENSORS]
            pr, rb = probabilities(mod_r, ref, frame)
            pn, _ = probabilities(mod_n, new, frame)
            dmax = max(dmax, float(np.abs(pr - pn).max()))
            n_blocks += len(pr)
            lr, ln = ref.run(frame)['Activity'].to_numpy(object), new.run(frame)['Activity'].to_numpy(object)
            rows_same += int((lr == ln).sum())
            rows_tot += len(lr)
            br, bn = np.full(len(pr), -1), np.full(len(pr), -1)
            br[rb] = pd.Series(lr).map(LABEL_ID).to_numpy()        # every row of a block carries the block's label
            bn[rb] = pd.Series(ln).map(LABEL_ID).to_numpy()
            blk_same += int((br == bn).sum())
            maj, scored, count, _ = TR.block_labels(rb, TR.target_ids(df['Phase']), len(pr))
            ok = (count > 0) & (scored / np.maximum(count, 1) > 0.5)
            Y.append(maj[ok])
            PR.append(br[ok])
            PN.append(bn[ok])
        Y, PR, PN = map(np.concatenate, (Y, PR, PN))
        f_r, c_r = TR.macro_f1(Y, PR)
        f_n, c_n = TR.macro_f1(Y, PN)
        res = {'recordings': len(files), 'blocks': n_blocks, 'trees_identical': bool(all(same.values())),
               'metadata_differences': meta_diff, 'max_abs_dp': dmax,
               'run_label_agreement_rows': rows_same / rows_tot, 'run_label_agreement_blocks': blk_same / n_blocks,
               'in_sample_macro_f1_ref': f_r, 'in_sample_f1_per_class_ref': c_r.tolist(),
               'in_sample_macro_f1_new': f_n, 'in_sample_f1_per_class_new': c_n.tolist(),
               'scored_blocks': int(len(Y)), 'seconds': time.perf_counter() - t0}
        del ref, new
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=None, help='training data folder (default: $WRIST_DATA, else <repository>/data)')
    ap.add_argument('--ref', type=Path, default=FINAL / f'{MODULE}.zip', help='submitted package (zip or folder)')
    ap.add_argument('--new', type=Path, default=BUILD / f'{MODULE}.zip', help='retrained package (zip or folder)')
    ap.add_argument('--json', default=None, help='write the result to this JSON file')
    a = ap.parse_args(argv)
    res = compare(data_dir(a.data), a.ref, a.new)
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())

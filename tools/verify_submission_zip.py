"""Official-style check of the submission zip (logic of scripts/lab18.py verify_zip, module wrist_state_classifier).

    python tools/verify_submission_zip.py [zip] [--data <dir with STRESS/ AEROBIC/ ANAEROBIC/>]

The zip must hold exactly wrist_state_classifier.py + wrist_state_classifier.onnx. It is extracted to a temporary folder with the
organisers' competition_base_class.py, then a child process where the training libraries cannot be imported (xgboost,
lightgbm, catboost, sklearn, onnxmltools, skl2onnx, joblib, threadpoolctl) runs get_model().run() on every
recording of data/ and checks the output contract (DataFrame, single 'Activity' column, same index, no missing
value, labels in {Rest, Stress, Activity}, input not modified); then it times 50 run() calls on the recordings
closest to 15 / 25 / 35 min on one core.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import ADM_BASE, FINAL, MODULE, data_dir  # noqa: E402

CHILD = r'''
import os, sys, json, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
for name in ('xgboost', 'lightgbm', 'catboost', 'sklearn', 'onnxmltools', 'skl2onnx', 'joblib', 'threadpoolctl'):
    sys.modules[name] = None
pkg, module, data_dir, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
sys.path.insert(0, pkg)
from pathlib import Path
import importlib
import numpy as np, pandas as pd
from competition_base_class import ADM_Base
mod = importlib.import_module(module)
assert Path(mod.__file__).parent == Path(pkg), mod.__file__
model = mod.get_model()
assert isinstance(model, ADM_Base)
SENSORS = ['BVP', 'EDA', 'HR', 'IBI_dt', 'IBI_duration', 'Temperature']
files = sorted(Path(data_dir).glob('*/*.parquet'))
lengths, counts = {}, {}
for path in files:
    frame = pd.read_parquet(path, columns=SENSORS)
    before = frame.copy(deep=True)
    res = model.run(frame)
    key = path.parent.name + '/' + path.stem
    assert isinstance(res, pd.DataFrame) and list(res.columns) == ['Activity'], key
    assert res.index.equals(frame.index) and len(res) == len(frame), key
    assert res['Activity'].notna().all(), key
    assert set(res['Activity'].unique()) <= {'Rest', 'Stress', 'Activity'}, key
    pd.testing.assert_frame_equal(frame, before)
    lengths[str(path)] = (frame.index[-1] - frame.index[0]).total_seconds() / 60
    for k, v in res['Activity'].value_counts().items():
        counts[k] = counts.get(k, 0) + int(v)
try:
    os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
except Exception:
    pass
met = {}
for target in (15, 25, 35):
    path = min(lengths, key=lambda p: abs(lengths[p] - target))
    frame = pd.read_parquet(path, columns=SENSORS)
    model.run(frame)
    t = time.perf_counter()
    for _ in range(50):
        model.run(frame)
    met[target] = (time.perf_counter() - t) / 50 * 1000
json.dump({'n': len(files), 'met_ms': met, 'dtype': str(res['Activity'].dtype), 'label_rows': counts,
           'blocked_imports_ok': all(sys.modules.get(n) is None for n in ('xgboost', 'lightgbm', 'catboost', 'sklearn'))},
          open(out, 'w'))
'''


def verify_zip(zip_path: Path, adm_base_path: Path = ADM_BASE, data_root: Path | None = None) -> dict:
    """Extract the zip next to competition_base_class.py, run the CHILD check in a fresh interpreter; return its report."""
    data_root = data_dir(data_root)
    with tempfile.TemporaryDirectory() as tmp:
        pkg = Path(tmp) / 'pkg'
        pkg.mkdir()
        with zipfile.ZipFile(zip_path) as z:
            assert sorted(z.namelist()) == [f'{MODULE}.onnx', f'{MODULE}.py'], z.namelist()
            z.extractall(pkg)
        shutil.copy(adm_base_path, pkg / 'competition_base_class.py')
        out = Path(tmp) / 'out.json'
        r = subprocess.run([sys.executable, '-c', CHILD, str(pkg), MODULE, str(data_root), str(out)],
                           capture_output=True, text=True, cwd=tmp)
        if r.returncode:
            raise RuntimeError(f'zip verification FAILED\n{r.stdout}\n{r.stderr[-3000:]}')
        return json.loads(out.read_text())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('zip', nargs='?', type=Path, default=FINAL / f'{MODULE}.zip', help='submission zip')
    ap.add_argument('--data', default=None, help='training data folder (default: $WRIST_DATA, else <repository>/data)')
    a = ap.parse_args(argv)
    print(json.dumps(verify_zip(a.zip, data_root=a.data), indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())

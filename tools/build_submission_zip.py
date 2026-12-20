"""Build the submission zip: exactly <module>.py + <module>.onnx at the root of the archive.

    python tools/build_submission_zip.py [--py wrist_state_classifier.py] [--onnx wrist_state_classifier.onnx]
                                  [--out build/wrist_state_classifier.zip]

The two files are stored under the submission module name whatever their source file names are, so a retrained
model (train/train_model.py output) can be packaged with the final runtime. The size limit of the competition is
50 MB; the final package is about 0.78 MB.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import BUILD, FINAL, MODULE  # noqa: E402

SIZE_LIMIT = 50 * 2 ** 20


def build_zip(py: Path, onnx: Path, out: Path, module: str = MODULE) -> Path:
    """Write the zip `out` holding `py` as <module>.py and `onnx` as <module>.onnx; return its path."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.write(py, f'{module}.py')
        z.write(onnx, f'{module}.onnx')
    size = out.stat().st_size
    if size > SIZE_LIMIT:
        raise ValueError(f'{out} is {size / 2 ** 20:.1f} MB, above the 50 MB limit')
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--py', type=Path, default=FINAL / f'{MODULE}.py', help='runtime module')
    ap.add_argument('--onnx', type=Path, default=FINAL / f'{MODULE}.onnx', help='model with its metadata')
    ap.add_argument('--out', type=Path, default=BUILD / f'{MODULE}.zip', help='zip to write')
    a = ap.parse_args(argv)
    out = build_zip(a.py, a.onnx, a.out)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    print(f'{out}: {names}, {out.stat().st_size / 1e6:.3f} MB')
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""One entry point for every task of the final project (run from anywhere; paths are relative to this file).

    python cli.py test     [--pytest] [extra args]   robustness tests (65 cases + degradation study)
    python cli.py bench    [extra args]              speed / memory / complexity on one pinned core
    python cli.py verify   [zip] [extra args]        official-style check of the submission zip
    python cli.py package  [extra args]              build build/wrist_state_classifier.zip from the runtime + ONNX
    python cli.py train    [extra args]              rebuild the model from the raw data -> build/
    python cli.py compare  [extra args]              retrained package (build/) vs submitted zip

Extra arguments are passed unchanged to the underlying script (see its --help):
    test    -> tests/test_robustness.py   (--pkg, --module, --md, --json, --no-degradation)
    bench   -> tests/benchmark_resources.py   (--pkg, --reps, --rounds, --core, --json, --md)
    verify  -> tools/verify_submission_zip.py        (zip, --data)
    package -> tools/build_submission_zip.py           (--py, --onnx, --out)
    train   -> train/train_model.py         (--data, --out, --device, --nthread, --tune-post, --v20-features, ...)
    compare -> train/compare_with_submitted_model.py        (--data, --ref, --new, --json)
The training data folder is --data, else $WRIST_DATA, else <repository>/data.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

FINAL = Path(__file__).resolve().parent
SCRIPTS = {
    'test': FINAL / 'tests' / 'test_robustness.py',
    'bench': FINAL / 'tests' / 'benchmark_resources.py',
    'verify': FINAL / 'tools' / 'verify_submission_zip.py',
    'package': FINAL / 'tools' / 'build_submission_zip.py',
    'train': FINAL / 'train' / 'train_model.py',
    'compare': FINAL / 'train' / 'compare_with_submitted_model.py',
}


def main(argv: list[str] | None = None) -> int:
    """Dispatch `<command> [args]` to its script in a child interpreter; return its exit code."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in SCRIPTS:
        print(__doc__)
        return 0 if argv[:1] in ([], ['-h'], ['--help']) else 2
    command, rest = argv[0], argv[1:]
    if command == 'test' and '--pytest' in rest:
        rest.remove('--pytest')
        if importlib.util.find_spec('pytest') is None:
            print('pytest is not installed: running the tests as a plain script instead')
        else:
            return subprocess.call([sys.executable, '-m', 'pytest', str(SCRIPTS['test']), '-q', *rest])
    return subprocess.call([sys.executable, str(SCRIPTS[command]), *rest])


if __name__ == '__main__':
    sys.exit(main())

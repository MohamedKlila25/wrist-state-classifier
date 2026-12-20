"""Paths and names shared by the scripts of the final project.

Nothing here is specific to one machine: every location is derived from this file or given by the caller
(command-line argument or the WRIST_DATA environment variable).
"""
from __future__ import annotations

import os
from pathlib import Path

FINAL = Path(__file__).resolve().parents[1]          # the  folder (this project)
MODULE = 'wrist_state_classifier'                              # submission module name: <MODULE>.py + <MODULE>.onnx
ADM_BASE = FINAL / 'competition_base_class.py'               # organisers' ADM_Base (starter kit), never shipped in the zip
BUILD = FINAL / 'build'                              # default output folder of train / package (generated files)
SENSORS = ['BVP', 'EDA', 'HR', 'IBI_dt', 'IBI_duration', 'Temperature']
SESSIONS = ('STRESS', 'AEROBIC', 'ANAEROBIC')


def data_dir(path: str | os.PathLike | None = None) -> Path:
    """Folder holding STRESS/, AEROBIC/ and ANAEROBIC/ parquet files: the argument, else $WRIST_DATA, else the
    competition layout `<repository>/data`"""
    p = Path(path or os.environ.get('WRIST_DATA') or FINAL / 'data')
    if not any((p / s).is_dir() for s in SESSIONS):
        raise FileNotFoundError(f'no STRESS/ AEROBIC/ ANAEROBIC/ folder under {p} (use --data or WRIST_DATA)')
    return p


def recordings(root: Path) -> list[Path]:
    """Every training recording <session>/<subject>.parquet under root, sorted."""
    return sorted(p for p in Path(root).glob('*/*.parquet') if p.parent.name in SESSIONS)

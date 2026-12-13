"""Separate course input datasets from generated artifacts and service state.

COURSE_DATASETS_DIR defaults to <project>/course_datasets.
DATA_DIR defaults to <project>/data (models, caches, logs, and service state).
Explicit paths supplied to a CLI always take precedence over these defaults.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def course_datasets_dir() -> Path:
    return Path(os.environ.get('COURSE_DATASETS_DIR', PROJECT_ROOT / 'course_datasets')).expanduser()


def artifacts_dir() -> Path:
    return Path(os.environ.get('DATA_DIR', PROJECT_ROOT / 'data')).expanduser()

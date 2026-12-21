"""Standalone Part C entry point. Loads saved artefacts only; no training code."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.test_model import run_part_c


if __name__ == "__main__":
    run_part_c(project_root=ROOT)

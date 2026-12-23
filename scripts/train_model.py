"""CLI entry point for Part B: mining comparison + Siamese triplet training."""
import os
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.train import run_part_b


if __name__ == "__main__":
    run_part_b(project_root=ROOT)

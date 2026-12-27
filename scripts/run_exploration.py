"""Part A — Real-time LFW data exploration script.

Scans data/raw/lfw-deepfunneled/lfw-deepfunneled/, verifies image readability
and dimensions, computes class-imbalance statistics, writes
reports/exploration_report.json, and generates the 3 Part A plots.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def explore_lfw(data_root: Path, reports_dir: Path, seed: int = 42) -> dict:
    if not data_root.exists():
        raise FileNotFoundError(f"LFW directory not found: {data_root}")

    identity_dirs = sorted(d for d in data_root.iterdir() if d.is_dir())
    counts_per_id: dict[str, int] = {}
    dim_counter: Counter[str] = Counter()
    bad_files: list[str] = []
    sample_pool: list[tuple[str, Path]] = []

    for ident_dir in identity_dirs:
        imgs = sorted(
            p for p in ident_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        counts_per_id[ident_dir.name] = len(imgs)
        for p in imgs:
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w, h = im.size
                dim_counter[f"{w}x{h}"] += 1
                sample_pool.append((ident_dir.name, p))
            except Exception:
                bad_files.append(str(p))

    total_images = sum(counts_per_id.values())
    total_identities = len(counts_per_id)
    single_image_ids = sum(1 for c in counts_per_id.values() if c == 1)
    eligible_ids = sum(1 for c in counts_per_id.values() if c >= 2)
    hist_counts = Counter(counts_per_id.values())

    bands = {
        "1": sum(1 for c in counts_per_id.values() if c == 1),
        "2": sum(1 for c in counts_per_id.values() if c == 2),
        "3-4": sum(1 for c in counts_per_id.values() if 3 <= c <= 4),
        "5-9": sum(1 for c in counts_per_id.values() if 5 <= c <= 9),
        "10+": sum(1 for c in counts_per_id.values() if c >= 10),
    }

    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Images per identity histogram
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(list(counts_per_id.values()), bins=40, color="#2f81f7", edgecolor="#0d1117")
    ax.set_yscale("log")
    ax.set_xlabel("Images per Identity")
    ax.set_ylabel("Number of Identities (log scale)")
    ax.set_title(f"LFW Class Imbalance ({total_identities} identities, {total_images} images)")
    fig.tight_layout()
    fig.savefig(figures_dir / "images_per_identity.png", dpi=150)
    plt.close(fig)

    # 2. Identity count bands
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(list(bands.keys()), list(bands.values()), color="#2ea043")
    for idx, val in enumerate(bands.values()):
        ax.text(idx, val + 40, str(val), ha="center", fontsize=9)
    ax.set_xlabel("Images per Identity Band")
    ax.set_ylabel("Identities")
    ax.set_title("Identities by Image-Count Band")
    fig.tight_layout()
    fig.savefig(figures_dir / "identity_count_bands.png", dpi=150)
    plt.close(fig)

    # 3. Sample image grid
    rng = random.Random(seed)
    chosen = rng.sample(sample_pool, min(16, len(sample_pool)))
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, (ident, path) in zip(axes.flat, chosen):
        with Image.open(path) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(ident.replace("_", " "), fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Sample LFW DeepFunneled Images", fontsize=11)
    fig.tight_layout()
    fig.savefig(figures_dir / "sample_image_grid.png", dpi=150)
    plt.close(fig)

    report = {
        "images": total_images,
        "identities": total_identities,
        "dimensions": dict(dim_counter),
        "unreadable_images": len(bad_files),
        "bad_files": bad_files,
        "single_image_identities": single_image_ids,
        "triplet_eligible_identities": eligible_ids,
        "identity_count_bands": bands,
        "identity_count_distribution": {str(k): hist_counts[k] for k in sorted(hist_counts)},
        "random_seed": seed,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "exploration_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(f"LFW Exploration Complete: {total_images} images | {total_identities} identities | "
          f"Singletons={single_image_ids} | Eligible={eligible_ids} | Bad={len(bad_files)}")
    return report


if __name__ == "__main__":
    data_cfg_path = ROOT / "configs" / "data_config.json"
    data_cfg = json.loads(data_cfg_path.read_text(encoding="utf-8")) if data_cfg_path.exists() else {}
    rel_root = data_cfg.get("expected_archive_root", "lfw-deepfunneled/lfw-deepfunneled/").strip("/")
    seed = int(data_cfg.get("random_seed", 42))
    explore_lfw(
        data_root=ROOT / "data" / "raw" / rel_root,
        reports_dir=ROOT / "reports",
        seed=seed,
    )

"""Smoke-test the custom Dataset against the extracted LFW directory."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader
from src.data.triplet_dataset import LFWTripletDataset


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(root / "data" / "raw" / "lfw-deepfunneled" / "lfw-deepfunneled"),
        help="Path containing one folder per identity",
    )
    parser.add_argument(
        "--manifest",
        default=str(root / "data" / "manifests" / "train_identities.txt"),
    )
    args = parser.parse_args()

    dataset = LFWTripletDataset(
        data_root=args.data_root,
        identity_manifest=args.manifest,
        image_size=(128, 128),
        triplets_per_epoch=32,
        seed=42,
    )
    dataset.set_epoch(0)
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert batch["anchor"].shape == (4, 3, 128, 128)
    assert batch["positive"].shape == (4, 3, 128, 128)
    assert batch["negative"].shape == (4, 3, 128, 128)
    assert batch["anchor"].dtype == torch.float32
    assert 0.0 <= batch["anchor"].min().item()
    assert batch["anchor"].max().item() <= 1.0
    assert all(a != n for a, n in zip(
        batch["anchor_identity"], batch["negative_identity"]))
    assert all(a != p for a, p in zip(
        batch["anchor_path"], batch["positive_path"]))

    print("PASS: full-path Dataset/DataLoader smoke test.")
    print("Batch shape:", tuple(batch["anchor"].shape))


if __name__ == "__main__":
    main()

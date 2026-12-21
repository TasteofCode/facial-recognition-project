"""Custom LFW triplet dataset for Part A.

Expected data root:
    data/raw/lfw-deepfunneled/lfw-deepfunneled/<identity>/<image>.jpg

The manifest files contain identity names only. The dataset discovers image paths
under the selected split identities. It deliberately excludes identities with
fewer than two distinct images from triplet generation.
"""
from pathlib import Path
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np


class LFWTripletDataset(Dataset):
    def __init__(self, data_root, identity_manifest, image_size=(128, 128),
                 triplets_per_epoch=None, seed=42):
        self.data_root = Path(data_root)
        self.image_size = tuple(image_size)
        self.seed = int(seed)
        self.epoch = 0

        ids = [line.strip() for line in Path(identity_manifest).read_text(
            encoding="utf-8").splitlines() if line.strip()]
        self.identity_to_paths = {}
        for identity in ids:
            folder = self.data_root / identity
            paths = sorted(
                p for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ) if folder.exists() else []
            if len(paths) >= 2:
                self.identity_to_paths[identity] = paths

        self.identities = sorted(self.identity_to_paths)
        if len(self.identities) < 2:
            raise ValueError("Triplet generation needs at least two eligible identities.")

        total_images = sum(len(v) for v in self.identity_to_paths.values())
        self.triplets_per_epoch = int(
            triplets_per_epoch if triplets_per_epoch is not None else total_images
        )
        if self.triplets_per_epoch < 1:
            raise ValueError("triplets_per_epoch must be positive.")

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.triplets_per_epoch

    def _load_tensor(self, path):
        with Image.open(path) as image:
            image = image.convert("RGB")
            image = image.resize(self.image_size, Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def __getitem__(self, index):
        # Per-index RNG makes sample choice repeatable for a fixed seed and epoch.
        rng = random.Random(self.seed + self.epoch * len(self) + int(index))
        anchor_identity = rng.choice(self.identities)
        positive_paths = self.identity_to_paths[anchor_identity]
        anchor_path, positive_path = rng.sample(positive_paths, 2)

        negative_identity = rng.choice(self.identities)
        while negative_identity == anchor_identity:
            negative_identity = rng.choice(self.identities)
        negative_path = rng.choice(self.identity_to_paths[negative_identity])

        return {
            "anchor": self._load_tensor(anchor_path),
            "positive": self._load_tensor(positive_path),
            "negative": self._load_tensor(negative_path),
            "anchor_identity": anchor_identity,
            "negative_identity": negative_identity,
            "anchor_path": str(anchor_path),
            "positive_path": str(positive_path),
            "negative_path": str(negative_path),
        }

"""Shared inference interface for Part C evaluation and Part D FastAPI serving.

Contract:
    face crop (PIL Image or RGB/BGR numpy array)
    -> exact frozen preprocessing (RGB, resize, float32 CHW in [0, 1])
    -> FaceEmbeddingNet (eval mode) -> 128-D L2-normalised embedding
    -> GalleryManager.match -> {identity (or "Unknown"), distance, matched}
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from src.gallery.gallery_manager import GalleryManager
from src.model.embedding_network import FaceEmbeddingNet


class FaceRecognizer:
    """Loads saved Part B/C artefacts once and serves inference + gallery matching."""

    def __init__(self, config_path: Path, project_root: Path | None = None):
        self.project_root = project_root or config_path.resolve().parents[1]
        self.config = json.loads(config_path.read_text(encoding="utf-8"))

        pre = self.config["preprocessing"]
        self.image_size = (int(pre["resize"][0]), int(pre["resize"][1]))
        self.embedding_dim = int(self.config["embedding_dim"])
        self.distance_metric = self.config["distance_metric"]
        self.threshold = self.config.get("verification_threshold")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = FaceEmbeddingNet(
            embedding_dim=self.embedding_dim,
            dropout=float(self.config.get("dropout", 0.2)),
        ).to(self.device)

        ckpt_rel = self.config["checkpoint_path"]
        ckpt_path = (self.project_root / ckpt_rel) if not Path(ckpt_rel).is_absolute() else Path(ckpt_rel)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def preprocess_pil(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB").resize(self.image_size, Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def preprocess_rgb_array(self, rgb_crop: np.ndarray) -> torch.Tensor:
        return self.preprocess_pil(Image.fromarray(rgb_crop))

    @torch.no_grad()
    def embed_tensor(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        if batch_tensor.ndim == 3:
            batch_tensor = batch_tensor.unsqueeze(0)
        return self.model(batch_tensor.to(self.device)).cpu()

    @torch.no_grad()
    def embed_pil(self, image: Image.Image) -> torch.Tensor:
        tensor = self.preprocess_pil(image).unsqueeze(0)
        return self.model(tensor.to(self.device)).squeeze(0).cpu()

    @torch.no_grad()
    def predict_crop(self, rgb_crop: np.ndarray, gallery: GalleryManager) -> dict:
        tensor = self.preprocess_rgb_array(rgb_crop).unsqueeze(0)
        emb = self.model(tensor.to(self.device)).squeeze(0).cpu()
        return gallery.match(emb)

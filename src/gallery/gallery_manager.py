"""Gallery management and Unknown-rejection matching for Part C and Part D.

Representation: L2-normalised identity centroid (mean of reference embeddings,
then L2-normalised). Matching uses squared Euclidean distance against the
frozen verification threshold; queries above the threshold return "Unknown".
"""
from __future__ import annotations

import json
from pathlib import Path
import torch
import torch.nn.functional as F


class GalleryManager:
    """Stores enrolled identity embeddings and performs nearest-centroid matching."""

    def __init__(self, threshold: float, distance_metric: str = "squared_euclidean"):
        self.threshold = float(threshold)
        self.distance_metric = distance_metric
        self.records: dict[str, list[list[float]]] = {}
        self.centroids: dict[str, torch.Tensor] = {}

    def _recompute_centroid(self, identity: str) -> None:
        embs = torch.tensor(self.records[identity], dtype=torch.float32)
        mean_emb = embs.mean(dim=0, keepdim=True)
        self.centroids[identity] = F.normalize(mean_emb, p=2, dim=1, eps=1e-12).squeeze(0)

    def enrol(self, identity: str, embeddings: list[torch.Tensor] | torch.Tensor) -> int:
        clean_name = identity.strip()
        if not clean_name:
            raise ValueError("Identity name must not be empty.")

        if isinstance(embeddings, torch.Tensor):
            if embeddings.ndim == 1:
                emb_list = [embeddings.detach().cpu().tolist()]
            else:
                emb_list = [row.detach().cpu().tolist() for row in embeddings]
        else:
            emb_list = [e.detach().cpu().reshape(-1).tolist() for e in embeddings]

        if not emb_list:
            raise ValueError("At least one embedding is required for enrolment.")

        existing = self.records.get(clean_name, [])
        existing.extend(emb_list)
        self.records[clean_name] = existing
        self._recompute_centroid(clean_name)
        return len(self.records[clean_name])

    def remove(self, identity: str) -> bool:
        if identity in self.records:
            del self.records[identity]
            self.centroids.pop(identity, None)
            return True
        return False

    def list_identities(self) -> list[dict[str, int | str]]:
        return [
            {"identity": name, "sample_count": len(embs)}
            for name, embs in sorted(self.records.items())
        ]

    def match(self, query_embedding: torch.Tensor) -> dict[str, str | float | bool]:
        if not self.centroids:
            return {
                "identity": "Unknown",
                "distance": -1.0,
                "matched": False,
                "best_candidate": None,
            }

        q = query_embedding.detach().cpu().reshape(-1)
        best_name = None
        best_dist = float("inf")

        for name, centroid in self.centroids.items():
            diff = q - centroid
            dist = float(torch.sum(diff * diff).item())
            if dist < best_dist:
                best_dist = dist
                best_name = name

        matched = best_dist <= self.threshold
        return {
            "identity": best_name if matched else "Unknown",
            "distance": round(best_dist, 6),
            "matched": matched,
            "best_candidate": best_name,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "threshold": self.threshold,
            "distance_metric": self.distance_metric,
            "representation": "l2_normalized_centroid",
            "identities": self.records,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, threshold: float | None = None) -> "GalleryManager":
        payload = json.loads(path.read_text(encoding="utf-8"))
        used_threshold = float(threshold) if threshold is not None else float(payload["threshold"])
        manager = cls(
            threshold=used_threshold,
            distance_metric=payload.get("distance_metric", "squared_euclidean"),
        )
        for name, emb_list in payload.get("identities", {}).items():
            if emb_list:
                manager.records[name] = emb_list
                manager._recompute_centroid(name)
        return manager

"""Custom PyTorch Triplet Loss using squared Euclidean distance.

Formula for a single triplet (a, p, n) with margin m:
    d(a, p) = ||a - p||_2^2
    d(a, n) = ||a - n||_2^2
    L(a, p, n) = max(0, d(a, p) - d(a, n) + m)

Squared Euclidean distance matches Part A's pairwise_squared_distances().
For L2-normalised embeddings, distances lie in [0.0, 4.0].
"""
import torch
import torch.nn as nn


def squared_euclidean_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute element-wise squared Euclidean distance between paired embeddings."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError(f"Expected matching 2D tensors, got {tuple(x.shape)} and {tuple(y.shape)}")
    diff = x - y
    return torch.sum(diff * diff, dim=1)


class CustomTripletLoss(nn.Module):
    """Student-implemented triplet margin loss (no library triplet loss wrapper)."""

    def __init__(self, margin: float = 0.4, reduction: str = "mean"):
        super().__init__()
        if margin <= 0:
            raise ValueError("margin must be positive.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be 'mean', 'sum', or 'none'.")
        self.margin = float(margin)
        self.reduction = reduction

    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> torch.Tensor:
        d_ap = squared_euclidean_distance(anchor, positive)
        d_an = squared_euclidean_distance(anchor, negative)
        losses = torch.clamp(d_ap - d_an + self.margin, min=0.0)

        if self.reduction == "mean":
            return losses.mean()
        if self.reduction == "sum":
            return losses.sum()
        return losses

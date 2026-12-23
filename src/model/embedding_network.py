"""Student-designed fast CPU-friendly CNN embedding network (~35 MB checkpoint).

Built strictly from ordinary PyTorch layers (Conv2d, BatchNorm2d, ReLU, MaxPool2d,
AdaptiveAvgPool2d, Linear, BatchNorm1d, Dropout) with no pretrained face-recognition weights.

Design rationale:
    Keeping the 3x3 convolutional backbone compact (3 -> 32 -> 64 -> 128 -> 256)
    minimises spatial FLOPs on CPU (~4-5x faster per batch), while placing the
    high-capacity ~9M parameters in the projection head (9216 -> 960 -> 128)
    so the model can complete 700+ gradient steps in ~25-35 minutes on CPU.

Input tensor shape:  (B, 3, 128, 128), float32 RGB in [0, 1].
Spatial progression:
    Block 1: (B,   3, 128, 128) -> (B,  32, 64, 64)
    Block 2: (B,  32,  64,  64) -> (B,  64, 32, 32)
    Block 3: (B,  64,  32,  32) -> (B, 128, 16, 16)
    Block 4: (B, 128,  16,  16) -> (B, 256,  6,  6) via AdaptiveAvgPool2d((6, 6))
    Head:    (B, 9216) -> Linear(960) -> BN1d -> ReLU -> Dropout -> Linear(embedding_dim)
Output tensor shape: (B, embedding_dim), L2-normalised along dim=1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceEmbeddingNet(nn.Module):
    """Shared-weight convolutional encoder producing L2-normalised face embeddings."""

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        if embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2.")
        self.embedding_dim = int(embedding_dim)
        self.dropout_rate = float(dropout)

        self.features = nn.Sequential(
            # Block 1: (B, 3, 128, 128) -> (B, 32, 64, 64)
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: (B, 32, 64, 64) -> (B, 64, 32, 32)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: (B, 64, 32, 32) -> (B, 128, 16, 16)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4: (B, 128, 16, 16) -> (B, 256, 6, 6)
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
        )

        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 960, bias=False),
            nn.BatchNorm1d(960),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(960, self.embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected input shape (B, 3, H, W), got {tuple(x.shape)}")
        feat = self.features(x)
        emb = self.projector(feat)
        return F.normalize(emb, p=2, dim=1, eps=1e-12)

    def forward_triplet(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode anchor, positive, and negative through the exact same weights."""
        return self.forward(anchor), self.forward(positive), self.forward(negative)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

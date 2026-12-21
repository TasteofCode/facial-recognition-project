"""Student-designed residual CNN embedding network for Siamese/Triplet training.

Built strictly from ordinary PyTorch layers (Conv2d, BatchNorm2d, ReLU, MaxPool2d,
AdaptiveAvgPool2d, Linear, Dropout) with no pretrained face-recognition weights.

Input tensor shape:  (B, 3, 128, 128), float32 RGB in [0, 1].
Spatial progression:
    Stem:    (B,   3, 128, 128) -> (B,  64, 128, 128)
    Stage 1: (B,  64, 128, 128) -> (B,  64,  64,  64)  [1x ResidualBlock + MaxPool2d]
    Stage 2: (B,  64,  64,  64) -> (B, 128,  32,  32)  [2x ResidualBlock + MaxPool2d]
    Stage 3: (B, 128,  32,  32) -> (B, 256,  16,  16)  [2x ResidualBlock + MaxPool2d]
    Stage 4: (B, 256,  16,  16) -> (B, 512,   4,   4)  [1x ResidualBlock + AdaptiveAvgPool2d((4, 4))]
    Head:    (B, 8192) -> Linear(320) -> BN1d -> ReLU -> Dropout -> Linear(embedding_dim)
Output tensor shape: (B, embedding_dim), L2-normalised along dim=1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualFaceBlock(nn.Module):
    """Two-layer 3x3 convolutional residual block with optional channel/stride projection."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class FaceEmbeddingNet(nn.Module):
    """Shared-weight residual CNN encoder producing L2-normalised face embeddings."""

    def __init__(self, embedding_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        if embedding_dim < 2:
            raise ValueError("embedding_dim must be at least 2.")
        self.embedding_dim = int(embedding_dim)
        self.dropout_rate = float(dropout)

        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.stage1 = nn.Sequential(
            ResidualFaceBlock(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage2 = nn.Sequential(
            ResidualFaceBlock(64, 128),
            ResidualFaceBlock(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage3 = nn.Sequential(
            ResidualFaceBlock(128, 256),
            ResidualFaceBlock(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.stage4 = nn.Sequential(
            ResidualFaceBlock(256, 512),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.projector = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, 320, bias=False),
            nn.BatchNorm1d(320),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(320, self.embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected input shape (B, 3, H, W), got {tuple(x.shape)}")
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        emb = self.projector(x)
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

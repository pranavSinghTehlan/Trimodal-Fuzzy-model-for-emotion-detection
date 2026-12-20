"""GhostNet-based Facial Emotion Recognition Model (PyTorch CUDA Port of Untitled0.ipynb).

Implements Ghost Modules, Depthwise Convolutions, and Ghost Bottlenecks for lightweight,
high-accuracy visual feature extraction from 48x48 facial emotion crops.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Union


class GhostModule(nn.Module):
    """
    Ghost Module: Primary 1x1 convolution generates intrinsic features,
    while cheap depthwise convolutions generate 'ghost' feature maps.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        relu: bool = True
    ):
        super().__init__()
        self.out_channels = out_channels
        init_channels = math.ceil(out_channels / ratio)
        new_channels = init_channels * (ratio - 1)

        # Primary convolution
        self.primary_conv = nn.Sequential(
            nn.Conv2d(in_channels, init_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity()
        )

        # Cheap depthwise operation
        self.cheap_op = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, stride=1, padding=dw_size // 2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True) if relu else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_op(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.out_channels, :, :]


class GhostBottleneck(nn.Module):
    """
    Ghost Bottleneck:
    - Expansion GhostModule
    - Depthwise conv for spatial downsampling (when stride > 1)
    - Projection GhostModule
    - Residual shortcut with dimension matching
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        stride: int = 1,
        dropout: float = 0.2
    ):
        super().__init__()
        self.stride = stride

        # 1. First Ghost Module (expands features)
        self.ghost1 = GhostModule(in_channels, hidden_channels, kernel_size=1, relu=True)
        self.drop1 = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        # 2. Spatial Downsampling if stride > 1
        if stride > 1:
            self.dw_conv = nn.Sequential(
                nn.Conv2d(hidden_channels, hidden_channels, 3, stride=stride, padding=1, groups=hidden_channels, bias=False),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.dw_conv = nn.Identity()

        # 3. Second Ghost Module (projects features)
        self.ghost2 = GhostModule(hidden_channels, out_channels, kernel_size=1, relu=False)
        self.drop2 = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        # 4. Residual shortcut
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.drop1(self.ghost1(x))
        out = self.dw_conv(out)
        out = self.drop2(self.ghost2(out))
        return F.relu(out + res, inplace=True)


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation channel attention block.
    Recalibrates channel-wise feature responses by learning per-channel importance weights.
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, _, _ = x.size()
        y = x.view(b, c, -1).mean(dim=2)  # (B, C)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y




class FaceReconstructionDecoder(nn.Module):
    """
    Transposed Convolutional Decoder for Facial Image Reconstruction.
    Reconstructs 48x48 facial emotion images from 256-dimensional latent representations.
    """
    def __init__(self, feature_dim: int = 256, out_channels: int = 1):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(feature_dim, 128 * 6 * 6),
            nn.BatchNorm1d(128 * 6 * 6),
            nn.ReLU(inplace=True)
        )
        self.deconv = nn.Sequential(
            # 6x6 -> 12x12
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 12x12 -> 24x24
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # 24x24 -> 48x48
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            # Output projection to [0, 1]
            nn.Conv2d(16, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid()
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        b = features.size(0)
        h = self.fc(features)
        h = h.view(b, 128, 6, 6)
        return self.deconv(h)


class FaceGhostNet(nn.Module):
    """
    Facial Emotion Recognition Network based on Improved GhostNet.
    Extracts rich 256-dim feature representation from (B, 1, 48, 48) grayscale faces.
    Enhanced with Squeeze-and-Excitation attention and Face Reconstruction Decoder.
    """
    def __init__(
        self,
        in_channels: int = 1,
        feature_dim: int = 256,
        num_classes: int = 5,
        dropout: float = 0.3
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes

        # Stem convolution (48x48 -> 48x48)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        # Ghost Bottleneck stages matching notebook architecture
        # Stage 1: 48x48 -> 48x48
        self.b1 = GhostBottleneck(16, 24, 24, stride=1, dropout=0.15)
        # Stage 2: 48x48 -> 24x24
        self.b2 = GhostBottleneck(24, 32, 32, stride=2, dropout=0.20)
        # Stage 3: 24x24 -> 12x12
        self.b3 = GhostBottleneck(32, 48, 48, stride=2, dropout=0.20)
        # Stage 4: 12x12 -> 6x6
        self.b4 = GhostBottleneck(48, 64, 64, stride=2, dropout=0.25)
        # Stage 5: 6x6 -> 3x3
        self.b5 = GhostBottleneck(64, 96, 96, stride=2, dropout=0.25)
        # Stage 6: 3x3 -> 3x3 (additional depth for finer-grained features)
        self.b6 = GhostBottleneck(96, 128, 128, stride=1, dropout=0.25)

        # Squeeze-and-Excitation attention for channel recalibration
        self.se = SqueezeExcitation(128, reduction=4)

        # Global Average Pooling (3x3 -> 1x1)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        # Latent Feature Projection (128 -> 256)
        self.feature_head = nn.Sequential(
            nn.Linear(128, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # Emotion Classification Head
        self.classifier = nn.Linear(feature_dim, num_classes)

        # Facial Image Reconstruction Decoder
        self.decoder = FaceReconstructionDecoder(feature_dim=feature_dim, out_channels=in_channels)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 256-dim feature representation for multimodal fusion."""
        if x.ndim == 3:
            x = x.unsqueeze(1)
        out = self.stem(x)
        out = self.b1(out)
        out = self.b2(out)
        out = self.b3(out)
        out = self.b4(out)
        out = self.b5(out)
        out = self.b6(out)
        out = self.se(out)
        out = self.gap(out)
        out = out.view(out.size(0), -1)
        feat = self.feature_head(out)
        return feat

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct 48x48 facial image from input image tensor."""
        features = self.extract_features(x)
        return self.decoder(features)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """Decode 48x48 facial image from latent feature representation."""
        return self.decoder(features)

    def forward(self, x: torch.Tensor, return_recon: bool = False) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (B, 1, 48, 48) face tensor
            return_recon: Whether to also compute and return reconstructed face image
        Returns:
            logits: (B, num_classes)
            features: (B, 256)
            reconstruction: (B, 1, 48, 48) [only if return_recon is True]
        """
        features = self.extract_features(x)
        logits = self.classifier(features)
        if return_recon:
            recon = self.decoder(features)
            return logits, features, recon
        return logits, features



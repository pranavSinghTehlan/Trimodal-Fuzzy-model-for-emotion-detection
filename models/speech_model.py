"""Speech Emotion Recognition Model: ResNet-style Spatio-Temporal CNN-BiLSTM with Attention Pooling."""

import torch
import torch.nn as nn
from typing import Tuple


class ResidualConvBlock(nn.Module):
    """Conv2D -> BatchNorm -> ReLU -> Conv2D -> BatchNorm -> Add Residual -> MaxPool2D."""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        pool_size: Tuple[int, int] = (2, 2)
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut for dimension matching
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
            
        self.pool = nn.MaxPool2d(kernel_size=pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + res)
        return self.pool(out)


class TemporalAttention(nn.Module):
    """Self-Attention pooling over time steps to focus on peak emotional moments."""
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        weights = torch.softmax(self.query(x), dim=1)  # (B, T, 1)
        pooled = torch.sum(x * weights, dim=1)         # (B, D)
        return pooled


class SpeechCNNBiLSTM(nn.Module):
    """
    Spatio-Temporal Residual CNN-BiLSTM with Multi-Feature (64-dim) inputs and Temporal Attention.
    
    Architecture:
    - Input: (B, 1, 500, 64) rich acoustic representation
    - 4 Residual Conv Blocks downsampling (500, 64) -> (31, 4) with 128 channels
    - Time-Distributed dense projection (128 * 4 = 512 -> 256)
    - 2-layer Bidirectional LSTM (128 units -> 256 output)
    - Temporal Attention Pooling
    - Feature output: (B, 256)
    - 5-class Emotion Classifier
    """
    def __init__(
        self,
        in_channels: int = 1,
        bilstm_hidden: int = 128,
        num_classes: int = 5,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # 4 Residual Conv Blocks
        # (500, 64) -> (250, 32) -> (125, 16) -> (62, 8) -> (31, 4)
        self.block1 = ResidualConvBlock(in_channels, 32, pool_size=(2, 2))
        self.block2 = ResidualConvBlock(32, 64, pool_size=(2, 2))
        self.block3 = ResidualConvBlock(64, 128, pool_size=(2, 2))
        self.block4 = ResidualConvBlock(128, 128, pool_size=(2, 2))
        
        # 128 channels * 4 frequency bins = 512
        self.proj = nn.Sequential(
            nn.Linear(128 * 4, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 2-layer Bidirectional LSTM
        self.bilstm = nn.LSTM(
            input_size=256,
            hidden_size=bilstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        self.attention = TemporalAttention(bilstm_hidden * 2)
        self.norm = nn.LayerNorm(bilstm_hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.feature_dim = bilstm_hidden * 2  # 256
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract 256-dim feature representation.
        Input x: (B, 1, 500, 64)
        Output: (B, 256)
        """
        c1 = self.block1(x)   # (B, 32, 250, 32)
        c2 = self.block2(c1)  # (B, 64, 125, 16)
        c3 = self.block3(c2)  # (B, 128, 62, 8)
        c4 = self.block4(c3)  # (B, 128, 31, 4)
        
        B, C, T, F = c4.shape
        seq_in = c4.permute(0, 2, 1, 3).contiguous().view(B, T, C * F)
        proj_out = self.proj(seq_in)  # (B, 31, 256)
        
        lstm_out, _ = self.bilstm(proj_out)  # (B, 31, 256)
        lstm_out = self.norm(lstm_out)
        
        # Temporal Attention Pooling
        features = self.attention(lstm_out)  # (B, 256)
        features = self.dropout(features)
        return features

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits, features

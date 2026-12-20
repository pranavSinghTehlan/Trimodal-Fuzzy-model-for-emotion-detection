"""EEG Emotion Recognition Model for Muse 2,548-dim Statistical and FFT Features."""

import torch
import torch.nn as nn
from typing import Tuple


class EEGStackedBiGRU(nn.Module):
    """
    EEG Feature Network with Stacked BiGRU processing for Muse Headband data.
    
    Paper specifications:
    - Processes statistical and frequency domain features (2,548 dimensions)
    - Stacked recurrent/dense projections with LayerNorm & Dropout
    - Softmax classification head (3 categories: Neutral, Positive, Negative) / Feature output
    """
    def __init__(
        self,
        input_dim: int = 2548,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_classes: int = 3,
        dropout: float = 0.3
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.feature_dim = hidden_dim * 2  # 256
        
        # Dense feature projection
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        
        # 3 stacked BiGRU layers over projected sequence chunks
        # Chunk 512 into sequence of (16 steps, 32 dims) for BiGRU processing
        self.bigru1 = nn.GRU(input_size=32, hidden_size=hidden_dim, batch_first=True, bidirectional=True)
        self.norm1 = nn.LayerNorm(hidden_dim * 2)
        self.drop1 = nn.Dropout(dropout)
        
        self.bigru2 = nn.GRU(input_size=hidden_dim * 2, hidden_size=hidden_dim, batch_first=True, bidirectional=True)
        self.norm2 = nn.LayerNorm(hidden_dim * 2)
        self.drop2 = nn.Dropout(dropout)
        
        self.bigru3 = nn.GRU(input_size=hidden_dim * 2, hidden_size=hidden_dim, batch_first=True, bidirectional=True)
        self.norm3 = nn.LayerNorm(hidden_dim * 2)
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract 256-dim feature representation for multimodal fusion.
        Input x: (B, 2548) or (B, seq_len, 4)
        Output: (B, 256)
        """
        if x.ndim == 3:
            # Flatten to 2D
            x = x.view(x.size(0), -1)
            
        if x.size(1) != self.input_dim:
            # Dynamic linear adaptation if shape differs
            if not hasattr(self, '_adapt_linear'):
                self._adapt_linear = nn.Linear(x.size(1), self.input_dim).to(x.device)
            x = self._adapt_linear(x)

        proj = self.encoder(x)  # (B, 512)
        
        # Reshape into sequence (B, 16, 32)
        B = proj.size(0)
        seq_in = proj.view(B, 16, 32)
        
        out1, _ = self.bigru1(seq_in)
        out1 = self.drop1(self.norm1(out1))
        
        out2, _ = self.bigru2(out1)
        out2 = self.drop2(self.norm2(out2))
        
        out3, _ = self.bigru3(out2)
        out3 = self.norm3(out3)
        
        # Mean pooling across sequence
        features = torch.mean(out3, dim=1)  # (B, 256)
        return features

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Returns:
            logits: (B, num_classes)
            features: (B, feature_dim)
        """
        features = self.extract_features(x)
        logits = self.classifier(features)
        return logits, features

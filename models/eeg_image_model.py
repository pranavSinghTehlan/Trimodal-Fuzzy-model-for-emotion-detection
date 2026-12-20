"""Separate EEG + Image Multimodal Emotion Recognition Architecture (EEG+Facial Model).

Combines:
- EEG Branch: Stacked BiGRU feature network for 2,548-dim Muse headband features
- Image Branch: GhostNet feature extractor for 48x48 facial emotion images
- Modality Gating: Learned per-sample modality importance weights
- Fusion: Bidirectional Cross-Modal Attention + Transformer Encoder + Classifier
- Decision-Level Fusion method from Untitled0.ipynb
"""

import os
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
import numpy as np

from .eeg_model import EEGStackedBiGRU
from .image_model import FaceGhostNet
from .transformer_fusion import CrossModalAttention


class ModalityGating(nn.Module):
    """
    Learned per-sample modality importance gating.
    Produces soft attention weights for each modality based on feature content,
    allowing the model to dynamically emphasize the more informative modality.

    min_weight keeps each modality's weight in [min_weight, 1 - min_weight], so the gate can never switch one off
    completely (a fully closed gate gets no gradient to reopen). Defaults to the GATE_FLOOR environment variable, else 0.2.
    """
    def __init__(self, feature_dim: int = 256, min_weight: Optional[float] = None):
        super().__init__()
        self.min_weight = float(os.environ.get("GATE_FLOOR", 0.2)) if min_weight is None else min_weight
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, 2),
            nn.Softmax(dim=-1)
        )

    def forward(self, feat_a: torch.Tensor, feat_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            feat_a: (B, D) modality A features
            feat_b: (B, D) modality B features
        Returns:
            gated_a: (B, D) gated modality A features
            gated_b: (B, D) gated modality B features
        """
        combined = torch.cat([feat_a, feat_b], dim=-1)  # (B, 2D)
        weights = self.gate(combined)  # (B, 2)
        weights = self.min_weight + (1 - 2 * self.min_weight) * weights
        w_a = weights[:, 0:1]  # (B, 1)
        w_b = weights[:, 1:2]  # (B, 1)
        return feat_a * w_a, feat_b * w_b


class EEGFacialModel(nn.Module):
    """
    Modular EEG + Facial Image Multimodal Network.
    
    Cross-attends neural sentiment signals with visual facial expression markers.
    Enhanced with modality gating for dynamic per-sample modality weighting.
    """
    def __init__(
        self,
        eeg_input_dim: int = 2548,
        eeg_hidden_dim: int = 128,
        image_in_channels: int = 1,
        image_feature_dim: int = 256,
        d_model: int = 512,
        nhead: int = 8,
        num_classes: int = 5,
        dropout: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model

        # 1. Unimodal Feature Extractors
        self.eeg_model = EEGStackedBiGRU(
            input_dim=eeg_input_dim,
            hidden_dim=eeg_hidden_dim,
            num_layers=3,
            num_classes=3,  # valence only
            dropout=dropout
        )
        
        self.image_model = FaceGhostNet(
            in_channels=image_in_channels,
            feature_dim=image_feature_dim,
            num_classes=num_classes,
            dropout=dropout
        )

        # 1.5 Modality Gating (learns per-sample importance of EEG vs Image)
        half_dim = d_model // 2  # 256
        self.modality_gate = ModalityGating(feature_dim=half_dim)

        # 2. Bidirectional Cross-Modal Attention
        self.eeg_to_image = CrossModalAttention(d_model=half_dim, nhead=4, dropout=dropout)
        self.image_to_eeg = CrossModalAttention(d_model=half_dim, nhead=4, dropout=dropout)

        # 3. Transformer Self-Attention Fusion Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=1024,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        # 4. Joint Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        eeg_x: torch.Tensor,
        image_x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward Pass for EEG + Image.
        Args:
            eeg_x: (B, 2548)
            image_x: (B, 1, 48, 48)
        Returns:
            dict with multimodal_logits, eeg_logits, image_logits, fused_features, etc.
        """
        # Unimodal features and predictions
        eeg_logits, eeg_feat = self.eeg_model(eeg_x)          # (B, 256)
        img_logits, img_feat = self.image_model(image_x)      # (B, 256)

        # Modality gating: learn per-sample importance weights
        gated_eeg, gated_img = self.modality_gate(eeg_feat, img_feat)

        ee_seq = gated_eeg.unsqueeze(1)    # (B, 1, 256)
        im_seq = gated_img.unsqueeze(1)    # (B, 1, 256)

        # Cross-Attention interaction
        ee_cross = self.eeg_to_image(ee_seq, im_seq)  # (B, 1, 256)
        im_cross = self.image_to_eeg(im_seq, ee_seq)  # (B, 1, 256)

        # Joint Concatenation & Residual Connection
        joint_h = torch.cat([ee_cross, im_cross], dim=-1)  # (B, 1, 512)
        raw_concat = torch.cat([ee_seq, im_seq], dim=-1)   # (B, 1, 512)

        # Transformer Self-Attention
        encoded = self.transformer(joint_h)                # (B, 1, 512)
        fused = self.norm(encoded + raw_concat).squeeze(1) # (B, 512)

        mm_logits = self.classifier(fused)

        return {
            "multimodal_logits": mm_logits,
            "eeg_logits": eeg_logits,
            "image_logits": img_logits,
            "fused_features": fused,
            "eeg_features": eeg_feat,
            "image_features": img_feat
        }

    @staticmethod
    def decision_level_fusion(
        eeg_probs: np.ndarray,
        image_probs: np.ndarray,
        eeg_weight: float = 0.69
    ) -> np.ndarray:
        """
        Decision-level late fusion from notebook cells 65-74.
        P_fused = eeg_weight * P_EEG + (1 - eeg_weight) * P_Image
        """
        image_weight = 1.0 - eeg_weight
        return (eeg_weight * eeg_probs) + (image_weight * image_probs)

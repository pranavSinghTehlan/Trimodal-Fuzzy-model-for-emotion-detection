"""Full TMNet: Transformer-fused multimodal framework for emotion recognition via EEG and speech."""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional

from .speech_model import SpeechCNNBiLSTM
from .eeg_model import EEGStackedBiGRU
from .transformer_fusion import TransformerFusionEncoder


class EEGSpeechModel(nn.Module):
    """
    EEG+Speech Model Multimodal Architecture.
    
    Combines:
      - Speech Branch: CNN-BiLSTM (MFCC 500x40 -> 256)
      - EEG Branch: 3-layer stacked BiGRU (EEG 500x4 -> 256)
      - Fusion Branch: Multi-Head Transformer Encoder (512 -> 5 classes)
    """
    def __init__(
        self,
        speech_in_channels: int = 1,
        speech_bilstm_hidden: int = 128,
        eeg_input_dim: int = 2548,
        eeg_hidden_dim: int = 128,
        transformer_d_model: int = 512,
        transformer_heads: int = 8,
        transformer_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Unimodal Feature Extractors
        self.speech_model = SpeechCNNBiLSTM(
            in_channels=speech_in_channels,
            bilstm_hidden=speech_bilstm_hidden,
            num_classes=num_classes,
            dropout=dropout
        )
        
        self.eeg_model = EEGStackedBiGRU(
            input_dim=eeg_input_dim,
            hidden_dim=eeg_hidden_dim,
            num_layers=3,
            num_classes=3,
            dropout=dropout
        )
        
        # Transformer Fusion Module
        self.fusion = TransformerFusionEncoder(
            d_model=transformer_d_model,
            nhead=transformer_heads,
            dim_feedforward=1024,
            num_layers=transformer_layers,
            dropout=dropout,
            num_classes=num_classes
        )

    def count_parameters(self) -> int:
        """Count total trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        speech_x: torch.Tensor,
        eeg_x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        End-to-End Forward Pass.
        
        Args:
            speech_x: (B, 1, 500, 40)
            eeg_x: (B, 500, 4)
            
        Returns:
            dict containing:
              - 'multimodal_logits': (B, num_classes)
              - 'speech_logits': (B, num_classes)
              - 'eeg_logits': (B, 3)
              - 'speech_features': (B, 256)
              - 'eeg_features': (B, 256)
              - 'fused_features': (B, 512)
        """
        # Extract features and unimodal auxiliary predictions
        speech_logits, speech_feat = self.speech_model(speech_x)
        eeg_logits, eeg_feat = self.eeg_model(eeg_x)
        
        # Transformer cross-modal fusion
        mm_logits, fused_feat = self.fusion(speech_feat, eeg_feat)
        
        return {
            "multimodal_logits": mm_logits,
            "speech_logits": speech_logits,
            "eeg_logits": eeg_logits,
            "speech_features": speech_feat,
            "eeg_features": eeg_feat,
            "fused_features": fused_feat
        }

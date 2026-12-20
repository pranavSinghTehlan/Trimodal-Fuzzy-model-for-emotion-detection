"""Multimodal Transformer Fusion Module with Cross-Modal Attention and Residual Skips."""

import torch
import torch.nn as nn
from typing import Tuple


class CrossModalAttention(nn.Module):
    """Cross-Attention: Modality A queries Modality B to extract mutual information."""
    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.2):
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        # query: (B, 1, D), key_value: (B, 1, D)
        attn_out, _ = self.mha(query, key_value, key_value)
        out = self.norm(query + self.dropout(attn_out))
        return out


class TransformerFusionEncoder(nn.Module):
    """
    Advanced Cross-Modal + Self-Attention Transformer Encoder for Multimodal Fusion.
    
    Architecture:
    1. Cross-Modal Attention:
       - Speech queries EEG (incorporates neural sentiment state)
       - EEG queries Speech (incorporates acoustic inflection)
    2. Joint Concatenation H = [H_speech_cross, H_EEG_cross] (512-dim)
    3. Multi-Head Self-Attention Transformer with Residual Skip
    4. 5-class Multimodal Classification Head
    """
    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_classes: int = 5
    ):
        super().__init__()
        self.d_model = d_model
        half_dim = d_model // 2  # 256
        
        # Cross-Attention modules
        self.speech_to_eeg = CrossModalAttention(d_model=half_dim, nhead=4, dropout=dropout)
        self.eeg_to_speech = CrossModalAttention(d_model=half_dim, nhead=4, dropout=dropout)
        
        # Transformer Self-Attention Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        
        # Classification Head with LayerNorm and Residual Connection
        self.fc1 = nn.Linear(d_model, 256)
        self.bn1 = nn.LayerNorm(256)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.LayerNorm(128)
        self.out = nn.Linear(128, num_classes)

    def forward(self, speech_feat: torch.Tensor, eeg_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward fusion pass.
        Args:
            speech_feat: (B, 256)
            eeg_feat: (B, 256)
        Returns:
            logits: (B, num_classes)
            fused_representation: (B, 512)
        """
        sp_seq = speech_feat.unsqueeze(1)  # (B, 1, 256)
        ee_seq = eeg_feat.unsqueeze(1)     # (B, 1, 256)
        
        # 1. Bidirectional Cross-Modal Interaction
        sp_cross = self.speech_to_eeg(sp_seq, ee_seq)  # (B, 1, 256)
        ee_cross = self.eeg_to_speech(ee_seq, sp_seq)  # (B, 1, 256)
        
        # 2. Joint Representation with Residual connection
        joint_h = torch.cat([sp_cross, ee_cross], dim=-1)  # (B, 1, 512)
        raw_concat = torch.cat([sp_seq, ee_seq], dim=-1)   # (B, 1, 512)
        
        # 3. Transformer Self-Attention
        encoded = self.transformer_encoder(joint_h)        # (B, 1, 512)
        fused = self.norm(encoded + raw_concat).squeeze(1) # (B, 512)
        
        # 4. Dense Classification
        h1 = self.drop(self.relu(self.bn1(self.fc1(fused))))
        h2 = self.drop(self.relu(self.bn2(self.fc2(h1))))
        logits = self.out(h2)
        
        return logits, fused

"""Multimodal Reliability Matrix Module for Emotion Recognition.

Calculates dynamic sample-level reliability weights [R_EEGSpeech, R_EEGFacial] for the two multimodal models:
1. EEG+Speech Model
2. EEG+Facial Model

Reliability is based on:
1. Preprocessing required:
   - EEG+Speech Model: Audio SNR, VAD non-speech ratio, EEG ICA artifact score
   - EEG+Facial Model: Face blur/contrast penalty, EEG ICA artifact score
2. Classification uncertainty error (Normalized Shannon Entropy + Top-1/Top-2 Confidence Margin):
   E = 0.5 * H_norm + 0.5 * (1 - Margin)

Maintains a persistent class-level Reliability Matrix M_rel (2 x K) tracked across training.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalReliabilityMatrix(nn.Module):
    """Computes and maintains Reliability Matrix between the 2 Multimodal Models (EEG+Speech Model and EEG+Facial Model)."""

    def __init__(
        self,
        num_classes: int = 5,
        alpha_error: float = 1.5,
        beta_preproc: float = 1.0,
        smoothing_factor: float = 0.95,
        min_reliability: float = 0.05
    ):
        super().__init__()
        self.num_classes = num_classes
        self.alpha_error = alpha_error
        self.beta_preproc = beta_preproc
        self.smoothing_factor = smoothing_factor
        self.min_reliability = min_reliability

        # Persistent class-level Reliability Matrix of shape (2, num_classes)
        # Row 0: EEG+Speech Model reliability, Row 1: EEG+Facial Model reliability
        self.register_buffer("class_reliability_matrix", torch.full((2, num_classes), 0.5))
        self.register_buffer("class_update_counts", torch.zeros(num_classes))

    def compute_uncertainty_error(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute normalized classification uncertainty error E in [0, 1].

        E = 0.5 * (Entropy / ln(K)) + 0.5 * (1 - Margin)
        """
        eps = 1e-9
        k = probs.size(-1)
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=-1)
        max_entropy = torch.log(torch.tensor(float(k), device=probs.device))
        norm_entropy = entropy / (max_entropy + eps)

        top2 = torch.topk(probs, k=min(2, k), dim=-1).values
        if top2.size(-1) >= 2:
            margin = top2[:, 0] - top2[:, 1]
        else:
            margin = top2[:, 0]
        margin_error = 1.0 - margin

        error = 0.5 * norm_entropy + 0.5 * margin_error
        return torch.clamp(error, 0.0, 1.0)

    def forward(
        self,
        p_tmnet: torch.Tensor,
        p_eeg_image: torch.Tensor,
        tmnet_preproc_score: Optional[torch.Tensor] = None,
        eeg_image_preproc_score: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute sample reliability weights and update the persistent matrix.

        Args:
            p_tmnet: (B, num_classes) Softmax probabilities from EEG+Speech Model
            p_eeg_image: (B, num_classes) Softmax probabilities from EEG+Facial Model
            tmnet_preproc_score: Optional (B,) scalar preprocessing penalty for EEG+Speech Model
            eeg_image_preproc_score: Optional (B,) scalar preprocessing penalty for EEG+Facial Model
            labels: Optional (B,) true labels for updating class reliability matrix

        Returns:
            sample_reliability: (B, 2) normalized weights [R_EEGSpeech, R_EEGFacial]
            class_matrix: (2, num_classes) persistent class reliability matrix
        """
        b = p_tmnet.size(0)
        device = p_tmnet.device

        def _get_score(score_in):
            if score_in is None:
                return torch.full((b,), 0.1, device=device)
            if not isinstance(score_in, torch.Tensor):
                return torch.full((b,), float(score_in), device=device)
            return score_in.to(device)

        q_tmnet = _get_score(tmnet_preproc_score)
        q_ei = _get_score(eeg_image_preproc_score)

        # 1. Compute uncertainty errors
        err_tmnet = self.compute_uncertainty_error(p_tmnet)
        err_ei = self.compute_uncertainty_error(p_eeg_image)

        # 2. Compute raw reliability scores: S = 1 / (1 + alpha * Error + beta * Preproc)
        raw_r_tmnet = 1.0 / (1.0 + self.alpha_error * err_tmnet + self.beta_preproc * q_tmnet)
        raw_r_ei = 1.0 / (1.0 + self.alpha_error * err_ei + self.beta_preproc * q_ei)

        # 3. Normalize into modal reliability weights (sum to 1.0)
        sum_r = raw_r_tmnet + raw_r_ei + 1e-8
        r_tmnet = torch.clamp(raw_r_tmnet / sum_r, min=self.min_reliability, max=1.0 - self.min_reliability)
        r_ei = 1.0 - r_tmnet

        sample_reliability = torch.stack([r_tmnet, r_ei], dim=-1)  # (B, 2)

        # 4. Update persistent class reliability matrix
        if self.training and labels is not None:
            with torch.no_grad():
                for cls_idx in range(self.num_classes):
                    mask = (labels == cls_idx)
                    if mask.sum() > 0:
                        avg_tmnet = r_tmnet[mask].mean()
                        avg_ei = r_ei[mask].mean()
                        gamma = self.smoothing_factor

                        self.class_reliability_matrix[0, cls_idx] = (
                            gamma * self.class_reliability_matrix[0, cls_idx] + (1 - gamma) * avg_tmnet
                        )
                        self.class_reliability_matrix[1, cls_idx] = (
                            gamma * self.class_reliability_matrix[1, cls_idx] + (1 - gamma) * avg_ei
                        )
                        self.class_update_counts[cls_idx] += mask.sum()

        return sample_reliability, self.class_reliability_matrix.clone()

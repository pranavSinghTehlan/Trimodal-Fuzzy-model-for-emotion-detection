"""Unified Multimodal Framework Merging the Two Multimodal Models (EEG+Speech Model & EEG+Facial Model).

Combines:
1. Multimodal Model 1: EEG+Speech Model -> produces P_EEGSpeech
2. Multimodal Model 2: EEG+Facial Model -> produces P_EEGFacial
3. Preprocessing Reliability Matrix:
   - Calculates [R_EEGSpeech, R_EEGFacial] based on preprocessing penalties and classification uncertainty.
4. Decision-Level Fusion:
   - Fuses the two multimodal models at the decision level:
     P_fused = R_EEGSpeech * P_EEGSpeech + R_EEGFacial * P_EEGFacial
5. Mamdani Min-Max Fuzzy Inference System (Applied AFTER Decision-Level Fusion):
   - Triangular Membership Functions (trimf)
   - Min T-norm Rule Evaluation (Firing Strengths)
   - Min Implication (Consequent Triangular Clipping)
   - Dual Defuzzifications:
     a) Center of Gravity (COG / Centroid) on Max-Aggregated Fuzzy Sets -> P_COG, Pred_COG
     b) Center of Sums (COS) on Algebraic Sum of Consequents -> P_COS, Pred_COS
6. Facial Image Reconstruction:
   - FaceReconstructionDecoder within EEG+Facial Model decodes 48x48 facial images.
"""

import os
from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tmnet import EEGSpeechModel
from .eeg_image_model import EEGFacialModel
from .reliability_matrix import MultimodalReliabilityMatrix
from .mamdani_fuzzy import MamdaniFuzzyInferenceEngine
from .quality import SignalQualityEstimator


class MultimodalDecisionFusion(nn.Module):
    """
    Decision-Level Fusion Module merging the two multimodal models (EEG+Speech Model and EEG+Facial Model).
    Combines decision probability distributions weighted by the Preprocessing Reliability Matrix:
        P_fused = R_EEGSpeech * P_EEGSpeech + R_EEGFacial * P_EEGFacial
    """
    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes

    def forward(
        self,
        p_tmnet: torch.Tensor,
        p_eeg_image: torch.Tensor,
        reliability: torch.Tensor
    ) -> torch.Tensor:
        r_tm = reliability[:, 0:1]  # (B, 1)
        r_ei = reliability[:, 1:2]  # (B, 1)
        fused = (r_tm * p_tmnet) + (r_ei * p_eeg_image)
        return fused / (torch.sum(fused, dim=-1, keepdim=True) + 1e-8)


DecisionLevelFusion = MultimodalDecisionFusion



class TriModalEmotionNet(nn.Module):

    """
    Combined Multimodal Framework Merging the Two Pre-existing Multimodal Models:
    1. EEG+Speech Model
    2. EEG+Facial Model
    
    Fused at the Decision Level via the Preprocessing Reliability Matrix,
    followed by the Mamdani Min-Max Fuzzy Inference System (COG & COS).
    """
    def __init__(
        self,
        speech_in_channels: int = 1,
        speech_bilstm_hidden: int = 128,
        eeg_input_dim: int = 2548,
        eeg_hidden_dim: int = 128,
        image_in_channels: int = 1,
        feature_dim: int = 256,
        num_classes: int = 5,
        dropout: float = 0.3,
        mamdani_resolution: int = 361,
        alpha_error: float = 1.5,
        beta_preproc: float = 1.0,
        smoothing_factor: float = 0.95,
        load_pretrained: bool = True
    ):
        super().__init__()
        self.num_classes = num_classes

        # 1. Multimodal Model 1: EEG+Speech Model
        self.tmnet = EEGSpeechModel(
            speech_in_channels=speech_in_channels,
            speech_bilstm_hidden=speech_bilstm_hidden,
            eeg_input_dim=eeg_input_dim,
            eeg_hidden_dim=eeg_hidden_dim,
            num_classes=num_classes,
            dropout=dropout
        )

        # 2. Multimodal Model 2: EEG+Facial Model
        self.eeg_image_net = EEGFacialModel(
            eeg_input_dim=eeg_input_dim,
            eeg_hidden_dim=eeg_hidden_dim,
            image_in_channels=image_in_channels,
            image_feature_dim=feature_dim,
            num_classes=num_classes,
            dropout=dropout
        )

        # 3. Preprocessing Reliability Matrix between the 2 Multimodal Models
        self.reliability_matrix = MultimodalReliabilityMatrix(
            num_classes=num_classes,
            alpha_error=alpha_error,
            beta_preproc=beta_preproc,
            smoothing_factor=smoothing_factor
        )

        # 3b. Per-sample signal-quality estimator (fitted on clean training data) feeding the reliability matrix
        self.quality = SignalQualityEstimator()

        # 4. Decision-Level Fusion Engine
        self.decision_fusion = MultimodalDecisionFusion(num_classes=num_classes)

        # 5. Mamdani Min-Max Fuzzy Inference System (Triangular MFs, Dual COG & COS)
        self.mamdani_engine = MamdaniFuzzyInferenceEngine(
            num_classes=num_classes,
            resolution=mamdani_resolution,
            scaling_tau=6.0
        )

        # Load pre-trained weights into the 2 multimodal models if available
        if load_pretrained:
            self._load_pretrained_multimodal_models()

    def _load_pretrained_multimodal_models(self):
        """Load pre-trained checkpoints for EEG+Speech Model and EEG+Facial Model if available."""
        # 1. EEG+Speech Model checkpoint
        tmnet_paths = ["checkpoints/best_tmnet_model.pt", "checkpoints/best_eeg_speech_model.pt"]
        for p in tmnet_paths:
            if os.path.exists(p):
                try:
                    ckpt = torch.load(p, map_location="cpu", weights_only=True)
                    state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
                    self.tmnet.load_state_dict(state, strict=False)
                    print(f"Loaded pre-trained EEG+Speech Model weights from {p}")
                    break
                except Exception as e:
                    print(f"Notice loading EEG+Speech Model checkpoint: {e}")

        # 2. EEG+Facial Model checkpoint
        ei_path = "checkpoints/best_eeg_image_model.pt"
        if os.path.exists(ei_path):
            try:
                ckpt = torch.load(ei_path, map_location="cpu", weights_only=True)
                state = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
                self.eeg_image_net.load_state_dict(state, strict=False)
                print(f"Loaded pre-trained EEG+Facial Model weights from {ei_path}")
            except Exception as e:
                print(f"Notice loading EEG+Facial Model checkpoint: {e}")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reconstruct_faces(self, image_x: torch.Tensor) -> torch.Tensor:
        """Reconstruct 48x48 facial emotion crops via FaceReconstructionDecoder."""
        return self.eeg_image_net.image_model.reconstruct(image_x)

    def forward(
        self,
        speech_x: torch.Tensor,
        eeg_x: torch.Tensor,
        image_x: torch.Tensor,
        speech_preproc_score: Optional[torch.Tensor] = None,
        eeg_preproc_score: Optional[torch.Tensor] = None,
        face_preproc_score: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_reconstructions: bool = False
    ) -> Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Forward pass merging the 2 multimodal models at decision level followed by Mamdani FIS.

        Args:
            speech_x: (B, 1, 500, 64)
            eeg_x: (B, 2548)
            image_x: (B, 1, 48, 48)
            speech_preproc_score: Optional (B,) scalar preprocessing penalty
            eeg_preproc_score: Optional (B,) scalar ICA artifact penalty
            face_preproc_score: Optional (B,) scalar blur/contrast penalty
            labels: Optional (B,) true labels for updating persistent reliability matrix
            return_reconstructions: Whether to reconstruct facial images

        Returns:
            dict containing:
              - 'defuzzified_cog': (B, num_classes) probabilities via Center of Gravity
              - 'predictions_cog': (B,) predicted emotion indices via COG
              - 'logits_cog': (B, num_classes) log-probabilities via COG
              - 'defuzzified_cos': (B, num_classes) probabilities via Center of Sums
              - 'predictions_cos': (B,) predicted emotion indices via COS
              - 'logits_cos': (B, num_classes) log-probabilities via COS
              - 'multimodal_logits': (B, num_classes) composite logits for optimization
              - 'predictions': (B,) primary prediction (COG)
              - 'fused_probs': (B, num_classes) decision-level fused probabilities
              - 'reliability': (B, 2) [R_EEGSpeech, R_EEGFacial]
              - 'class_reliability_matrix': (2, num_classes) persistent matrix
              - 'p_tmnet': (B, num_classes) EEG+Speech Model probabilities
              - 'p_eeg_image': (B, num_classes) EEG+Facial Model probabilities
              - 'speech_logits': (B, num_classes)
              - 'eeg_logits': (B, 3) valence logits
              - 'image_logits': (B, num_classes)
              - 'fuzzy_details': Diagnostic dictionary with MFs, firing strengths, COG & COS sets
              - 'reconstructed_images': (B, 1, 48, 48) [if requested]
        """
        # Step 1: Forward pass through Multimodal Model 1: EEG+Speech Model
        out_tmnet = self.tmnet(speech_x, eeg_x)
        logits_tmnet = out_tmnet["multimodal_logits"]
        p_tmnet = F.softmax(logits_tmnet, dim=-1)

        # Step 2: Forward pass through Multimodal Model 2: EEG+Facial Model
        out_eeg_image = self.eeg_image_net(eeg_x, image_x)
        logits_eeg_image = out_eeg_image["multimodal_logits"]
        p_eeg_image = F.softmax(logits_eeg_image, dim=-1)

        # Step 3: Multimodal Reliability Matrix across the two models.
        # Quality scores are estimated from the inputs unless supplied explicitly.
        if speech_preproc_score is None and face_preproc_score is None and bool(self.quality.fitted):
            speech_preproc_score, face_preproc_score = self.quality(speech_x, eeg_x, image_x)
        sample_reliability, class_matrix = self.reliability_matrix(
            p_tmnet=p_tmnet,
            p_eeg_image=p_eeg_image,
            tmnet_preproc_score=speech_preproc_score,
            eeg_image_preproc_score=face_preproc_score,
            labels=labels
        )

        # Step 4: Decision-Level Fusion of the 2 Multimodal Models
        fused_probs = self.decision_fusion(
            p_tmnet=p_tmnet,
            p_eeg_image=p_eeg_image,
            reliability=sample_reliability
        )

        # Step 5: Mamdani Min-Max Fuzzy Inference System (Applied AFTER Decision-Level Fusion)
        defuzz_cog, pred_cog, defuzz_cos, pred_cos, fuzzy_details = self.mamdani_engine(
            fused_probs=fused_probs,
            p_tmnet=p_tmnet,
            p_eeg_image=p_eeg_image,
            reliability=sample_reliability
        )

        # Crisp logits derived from defuzzified outputs
        logits_cog = torch.log(defuzz_cog + 1e-8)
        logits_cos = torch.log(defuzz_cos + 1e-8)
        multimodal_logits = 0.5 * (logits_cog + logits_cos)

        result: Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor]]] = {
            "multimodal_logits": multimodal_logits,
            "defuzzified_cog": defuzz_cog,
            "predictions_cog": pred_cog,
            "logits_cog": logits_cog,
            "defuzzified_cos": defuzz_cos,
            "predictions_cos": pred_cos,
            "logits_cos": logits_cos,
            "predictions": pred_cog,
            "fused_probs": fused_probs,
            "reliability": sample_reliability,
            "class_reliability_matrix": class_matrix,
            "p_tmnet": p_tmnet,
            "p_eeg_image": p_eeg_image,
            "tmnet_logits": logits_tmnet,
            "eeg_image_logits": logits_eeg_image,
            "speech_logits": out_tmnet.get("speech_logits", logits_tmnet),
            "eeg_logits": out_eeg_image.get("eeg_logits", logits_eeg_image),
            "image_logits": out_eeg_image.get("image_logits", logits_eeg_image),
            "fuzzy_details": fuzzy_details
        }

        # Step 6: Optional Facial Image Reconstruction
        if return_reconstructions:
            result["reconstructed_images"] = self.eeg_image_net.image_model.reconstruct(image_x)

        return result

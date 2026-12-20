"""Mamdani Fuzzy Inference System (FIS) with Triangular Membership Functions,
Min-Max Inference, and Dual Defuzzification (COG and COS).

Pipeline:
Decision-Level Fused Probabilities (Weighted by Reliability Matrix)
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│     Triangular Fuzzification (trimf Antecedents)       │ (Low, Medium, High)
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│             Mamdani Min T-Norm RuleBase                │ (Firing Strengths α_r)
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼
┌────────────────────────────────────────────────────────┐
│         Min Implication (Consequent Clipping)          │ (μ'_r(y) = min(α_r, μ_C(y)))
└────────────┬─────────────────────────────┬─────────────┘
             │                             │
             ▼                             ▼
┌──────────────────────────┐  ┌──────────────────────────┐
│   Max-Aggregation (S-norm│  │  Algebraic Sum of Conseq │
│   μ_agg(y) = max_r μ'_r  │  │  μ_sum(y) = Σ_r μ'_r     │
└────────────┬─────────────┘  └────────────┬─────────────┘
             │                             │
             ▼                             ▼
┌──────────────────────────┐  ┌──────────────────────────┐
│  Center of Gravity (COG) │  │   Center of Sums (COS)   │
│       Defuzzifier        │  │       Defuzzifier        │
└────────────┬─────────────┘  └────────────┬─────────────┘
             │                             │
             ▼                             ▼
      P_COG, Pred_COG               P_COS, Pred_COS
"""

from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class TriangularMembership(nn.Module):
    """Piecewise Linear Triangular Fuzzy Membership Function: trimf(x; a, b, c).
    
    mu(x; a, b, c) = max(0, min((x - a) / (b - a), (c - x) / (c - b)))
    
    Supports:
    - Left-shoulder (is_left_shoulder=True): For boundary terms handling extreme low values.
    - Right-shoulder (is_right_shoulder=True): For boundary terms handling extreme high values.
    - Symmetric triangle: For all interior terms, where b - a == c - b (isosceles triangle).
    """

    def __init__(
        self,
        a: float,
        b: float,
        c: float,
        is_left_shoulder: bool = False,
        is_right_shoulder: bool = False
    ):
        super().__init__()
        self.is_left_shoulder = is_left_shoulder
        self.is_right_shoulder = is_right_shoulder
        self.is_extreme = is_left_shoulder or is_right_shoulder

        # If it is an interior membership function (does not handle extreme boundary values),
        # enforce that it is strictly symmetric: (b - a) == (c - b)
        if not self.is_extreme:
            left_w = float(b - a)
            right_w = float(c - b)
            if abs(left_w - right_w) > 1e-4:
                # Harmonize to symmetric bounds around center b
                c = b + left_w
            assert abs((b - a) - (c - b)) < 1e-4, (
                f"Interior triangular membership function must be symmetric! "
                f"Got trimf(a={a}, b={b}, c={c}) with left width {b - a:.4f} != right width {c - b:.4f}"
            )

        self.register_buffer("a", torch.tensor(float(a), dtype=torch.float32))
        self.register_buffer("b", torch.tensor(float(b), dtype=torch.float32))
        self.register_buffer("c", torch.tensor(float(c), dtype=torch.float32))

    @classmethod
    def symmetric(cls, center: float, half_width: float) -> "TriangularMembership":
        """Factory method to construct a strictly symmetric triangular membership function:
        trimf(center - half_width, center, center + half_width), where (b - a) == (c - b) == half_width.
        """
        return cls(
            a=float(center - half_width),
            b=float(center),
            c=float(center + half_width),
            is_left_shoulder=False,
            is_right_shoulder=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        # Left slope: (x - a) / (b - a)
        left = (x - self.a) / (self.b - self.a + eps)
        # Right slope: (c - x) / (c - b)
        right = (self.c - x) / (self.c - self.b + eps)

        if self.is_left_shoulder:
            # Flat at 1 for x <= b, ramps down to c (extreme low values)
            mu = torch.where(x <= self.b, torch.ones_like(x), right)
        elif self.is_right_shoulder:
            # Ramps up from a to b, flat at 1 for x >= b (extreme high values)
            mu = torch.where(x >= self.b, torch.ones_like(x), left)
        else:
            # Strictly symmetric triangular peak at center b
            mu = torch.min(left, right)

        return torch.clamp(mu, min=0.0, max=1.0)


class TriangularAntecedentFuzzifier(nn.Module):
    """Converts crisp decision-level probabilities in [0, 1] into linguistic fuzzy sets:
    {Low, Medium, High} using Triangular Membership Functions (trimf).
    
    Equally spaced peaks at 0.25, 0.5, 0.75; shoulders at both ends, symmetric triangle in the middle:
    - Low:    left shoulder, 1 up to 0.25, falling to 0 at 0.5
    - Medium: symmetric triangle, trimf(x, [0.25, 0.5, 0.75])
    - High:   right shoulder, 0 up to 0.5, rising to 1 at 0.75
    """

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.num_classes = num_classes

        self.mu_low = TriangularMembership(a=0.0, b=0.25, c=0.5, is_left_shoulder=True)
        self.mu_med = TriangularMembership.symmetric(center=0.5, half_width=0.25)
        self.mu_high = TriangularMembership(a=0.5, b=0.75, c=1.0, is_right_shoulder=True)

    def forward(self, probs: torch.Tensor) -> torch.Tensor:
        """Fuzzify decision probability tensor into triangular membership sets.

        Args:
            probs: (B, num_classes) probabilities in [0, 1]

        Returns:
            memberships: (B, num_classes, 3) where last dim is [Low, Medium, High]
        """
        low = self.mu_low(probs)
        med = self.mu_med(probs)
        high = self.mu_high(probs)
        return torch.stack([low, med, high], dim=-1)


class MamdaniFuzzyInferenceEngine(nn.Module):
    """Canonical Mamdani Fuzzy Inference System featuring:
    1. Triangular Membership Functions (trimf) for Antecedents and Consequents:
       - Boundary terms handle extreme values (left/right shoulders)
       - Interior terms are strictly symmetric (isosceles triangles)
    2. Min T-norm Rule Evaluation (Firing Strengths).
    3. Min Implication (Clipping Consequent Fuzzy Sets).
    4. Max Aggregation for Center of Gravity (COG).
    5. Algebraic Sum Aggregation for Center of Sums (COS).
    6. Dual Defuzzification outputs: separate COG and COS predictions.
    """

    def __init__(
        self,
        num_classes: int = 5,
        resolution: int = 361,
        scaling_tau: float = 6.0
    ):
        super().__init__()
        self.num_classes = num_classes
        self.resolution = resolution
        self.scaling_tau = scaling_tau
        self.num_rules = 8

        # 1. Triangular Fuzzifier for Antecedent Probabilities
        self.fuzzifier = TriangularAntecedentFuzzifier(num_classes=num_classes)

        # Reliability antecedents on r in [0, 1] (0.5 = both models equally trusted): mirror-image shoulders
        self.mu_rel_low = TriangularMembership(a=0.0, b=0.25, c=0.5, is_left_shoulder=True)
        self.mu_rel_high = TriangularMembership(a=0.5, b=0.75, c=1.0, is_right_shoulder=True)

        # 2. Discretized Universe of Discourse for Consequent Fuzzy Sets: y in [0.0, 1.0]
        universe = torch.linspace(0.0, 1.0, resolution, dtype=torch.float32)
        self.register_buffer("universe", universe)  # (resolution,)

        # 3. One consequent per rule. Peaks are equally spaced at level / 9 and each set reaches 0 at its
        # neighbours' peaks, so adjacent rules overlap by half. Levels 2-7 are symmetric triangles;
        # Levels 1 and 8 are shoulders that stay at 1 out to the ends of the output axis.
        # Ordered by how strongly a rule supports the emotion, from rejecting it to full consensus.
        rule_level = {4: 1, 8: 2, 3: 3, 6: 4, 7: 5, 2: 6, 1: 7, 5: 8}  # rule number -> output level
        self.rule_level = rule_level
        step = 1.0 / 9.0
        sets = []
        for rule in range(1, self.num_rules + 1):
            level = rule_level[rule]
            if level == 1:
                mf = TriangularMembership(a=0.0, b=step, c=2 * step, is_left_shoulder=True)
            elif level == 8:
                mf = TriangularMembership(a=7 * step, b=8 * step, c=1.0, is_right_shoulder=True)
            else:
                mf = TriangularMembership.symmetric(center=level * step, half_width=step)
            sets.append(mf(universe))
        consequents = torch.stack(sets, dim=0)  # (num_rules, resolution)
        self.register_buffer("consequents", consequents)

    def evaluate_rules(
        self,
        fused_probs: torch.Tensor,
        mu_fused: torch.Tensor,
        p_tmnet: Optional[torch.Tensor] = None,
        p_eeg_image: Optional[torch.Tensor] = None,
        speech_probs: Optional[torch.Tensor] = None,
        eeg_probs: Optional[torch.Tensor] = None,
        image_probs: Optional[torch.Tensor] = None,
        reliability: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute Mamdani rule firing strengths using Min T-norm.

        Args:
            fused_probs: (B, num_classes) fused decision probabilities
            mu_fused: (B, num_classes, 3) [Low, Med, High]
            p_tmnet: (B, num_classes) probabilities from EEG+Speech Model
            p_eeg_image: (B, num_classes) probabilities from EEG+Facial Model
            speech_probs: Optional (B, num_classes)
            eeg_probs: Optional (B, num_classes)
            image_probs: Optional (B, num_classes)
            reliability: Optional (B, 2) [R_EEGSpeech, R_EEGFacial]; rules 6-8 fire only when given

        Returns:
            w: (B, num_rules, num_classes) rule firing strengths
        """
        low_k = mu_fused[..., 0]   # (B, K)
        med_k = mu_fused[..., 1]   # (B, K)
        high_k = mu_fused[..., 2]  # (B, K)

        # Competing evidence: the strongest other class (the runner-up for the top class, the top class for the rest)
        top2 = torch.topk(fused_probs, k=2, dim=-1).values
        competing_p = torch.where(fused_probs >= top2[:, :1], top2[:, 1:2], top2[:, :1])
        mu_competing_low = self.fuzzifier.mu_low(competing_p)

        # Min T-norm rule evaluations:
        # Rule 1 (Confident Detection): IF fused_k is High AND competing is Low
        w1 = torch.min(high_k, mu_competing_low)

        # Rule 2 (Dominant Evidence): IF fused_k is High
        w2 = high_k

        # Rule 3 (Moderate Evidence): IF fused_k is Med
        w3 = med_k

        # Rule 4 (Low Evidence): IF fused_k is Low
        w4 = low_k

        # Rule 5 (Multimodal Consensus): IF both EEG+Speech Model and EEG+Facial Model models have High support
        if p_tmnet is not None and p_eeg_image is not None:
            tmnet_high = self.fuzzifier.mu_high(p_tmnet)
            ei_high = self.fuzzifier.mu_high(p_eeg_image)
            w5 = torch.min(tmnet_high, ei_high)
        elif speech_probs is not None and eeg_probs is not None and image_probs is not None:
            sp_high = self.fuzzifier.mu_high(speech_probs)
            ee_high = self.fuzzifier.mu_high(eeg_probs)
            fa_high = self.fuzzifier.mu_high(image_probs)
            w5 = torch.min(torch.min(sp_high, ee_high), fa_high)
        else:
            w5 = torch.clamp(high_k * 0.8, min=0.0)

        # Reliability-aware rules (need both model outputs and reliability)
        if reliability is not None and p_tmnet is not None and p_eeg_image is not None:
            r_sp, r_fa = reliability[:, 0:1], reliability[:, 1:2]           # (B, 1)
            sp_high, fa_high = self.fuzzifier.mu_high(p_tmnet), self.fuzzifier.mu_high(p_eeg_image)
            sp_low, fa_low = self.fuzzifier.mu_low(p_tmnet), self.fuzzifier.mu_low(p_eeg_image)
            # Rule 6: IF EEG+Speech_k is High AND R_EEGSpeech is High THEN High
            w6 = torch.min(sp_high, self.mu_rel_high(r_sp))
            # Rule 7: IF EEG+Facial_k is High AND R_EEGFacial is High THEN High
            w7 = torch.min(fa_high, self.mu_rel_high(r_fa))
            # Rule 8: IF one model says High, the other Low, AND the claiming model is unreliable THEN Low
            w8 = torch.max(torch.min(torch.min(sp_high, fa_low), self.mu_rel_low(r_sp)),
                           torch.min(torch.min(fa_high, sp_low), self.mu_rel_low(r_fa)))
        else:
            w6 = w7 = w8 = torch.zeros_like(w1)

        # Stack: (B, num_rules, num_classes)
        return torch.stack([w1, w2, w3, w4, w5, w6, w7, w8], dim=1)


    def min_implication(self, w: torch.Tensor) -> torch.Tensor:
        """Apply Mamdani Min-Implication to clip consequent triangular sets.

        mu'_{r, k}(y) = min(w_{r, k}, mu_{C_r}(y))

        Args:
            w: (B, num_rules, num_classes) firing strengths

        Returns:
            clipped: (B, num_rules, num_classes, resolution)
        """
        w_exp = w.unsqueeze(-1)                          # (B, num_rules, num_classes, 1)
        c_exp = self.consequents.unsqueeze(0).unsqueeze(2)  # (1, num_rules, 1, resolution)
        return torch.min(w_exp, c_exp)

    def defuzzify_cog(self, clipped_consequents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Center of Gravity (COG / Centroid) Defuzzification.

        Defuzzifies the Max-aggregated union fuzzy set:
            mu_agg(y) = max_r mu'_{r, k}(y)
            y*_COG = sum(y * mu_agg(y)) / sum(mu_agg(y) + eps)

        Args:
            clipped_consequents: (B, num_rules, num_classes, resolution)

        Returns:
            y_star_cog: (B, num_classes) crisp scores in [0, 1]
            aggregated_set: (B, num_classes, resolution) Max-aggregated set
        """
        aggregated_set, _ = torch.max(clipped_consequents, dim=1)  # (B, num_classes, resolution)
        u = self.universe.view(1, 1, -1)                           # (1, 1, resolution)

        numerator = torch.sum(u * aggregated_set, dim=-1)
        denominator = torch.sum(aggregated_set, dim=-1) + 1e-7
        y_star_cog = numerator / denominator
        return y_star_cog, aggregated_set

    def defuzzify_cos(self, clipped_consequents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Center of Sums (COS) Defuzzification.

        Defuzzifies the algebraic sum of individual rule consequents:
            mu_sum(y) = sum_r mu'_{r, k}(y)
            y*_COS = sum(y * mu_sum(y)) / sum(mu_sum(y) + eps)

        Unlike COG which suppresses overlapping firing regions via max,
        COS weights overlapping consequent regions proportionally to rule consensus.

        Args:
            clipped_consequents: (B, num_rules, num_classes, resolution)

        Returns:
            y_star_cos: (B, num_classes) crisp scores in [0, 1]
            summed_set: (B, num_classes, resolution) Algebraic sum set
        """
        summed_set = torch.sum(clipped_consequents, dim=1)         # (B, num_classes, resolution)
        u = self.universe.view(1, 1, -1)                           # (1, 1, resolution)

        numerator = torch.sum(u * summed_set, dim=-1)
        denominator = torch.sum(summed_set, dim=-1) + 1e-7
        y_star_cos = numerator / denominator
        return y_star_cos, summed_set

    def forward(
        self,
        fused_probs: torch.Tensor,
        p_tmnet: Optional[torch.Tensor] = None,
        p_eeg_image: Optional[torch.Tensor] = None,
        speech_probs: Optional[torch.Tensor] = None,
        eeg_probs: Optional[torch.Tensor] = None,
        image_probs: Optional[torch.Tensor] = None,
        reliability: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute complete Mamdani Min-Max Fuzzy Inference pipeline with Dual Defuzzifications.

        Args:
            fused_probs: (B, num_classes) Decision-level fused class probabilities
            p_tmnet: Optional (B, num_classes) probabilities from EEG+Speech Model
            p_eeg_image: Optional (B, num_classes) probabilities from EEG+Facial Model
            speech_probs: Optional (B, num_classes)
            eeg_probs: Optional (B, num_classes)
            image_probs: Optional (B, num_classes)

        Returns:
            defuzzified_cog: (B, num_classes) Posterior probabilities via COG
            pred_cog: (B,) Predicted class indices via COG
            defuzzified_cos: (B, num_classes) Posterior probabilities via COS
            pred_cos: (B,) Predicted class indices via COS
            details: Dict containing diagnostic fuzzy sets, firing strengths, and crisp scores
        """
        # 1. Triangular Fuzzification of fused decision probabilities
        mu_fused = self.fuzzifier(fused_probs)  # (B, num_classes, 3)

        # 2. Min T-norm Rule Evaluation
        w = self.evaluate_rules(
            fused_probs=fused_probs,
            mu_fused=mu_fused,
            p_tmnet=p_tmnet,
            p_eeg_image=p_eeg_image,
            speech_probs=speech_probs,
            eeg_probs=eeg_probs,
            image_probs=image_probs,
            reliability=reliability
        )  # (B, num_rules, num_classes)


        # 3. Min Implication (Clipping Consequent Triangular Sets)
        clipped = self.min_implication(w)       # (B, num_rules, num_classes, resolution)

        # 4A. Center of Gravity (COG) Defuzzification
        y_star_cog, agg_cog = self.defuzzify_cog(clipped)
        defuzzified_cog = F.softmax(y_star_cog * self.scaling_tau, dim=-1)
        pred_cog = torch.argmax(defuzzified_cog, dim=-1)

        # 4B. Center of Sums (COS) Defuzzification
        y_star_cos, sum_cos = self.defuzzify_cos(clipped)
        defuzzified_cos = F.softmax(y_star_cos * self.scaling_tau, dim=-1)
        pred_cos = torch.argmax(defuzzified_cos, dim=-1)

        details = {
            "mu_fused": mu_fused,
            "firing_strengths": w,
            "clipped_consequents": clipped,
            "aggregated_cog": agg_cog,
            "summed_cos": sum_cos,
            "crisp_cog": y_star_cog,
            "crisp_cos": y_star_cos,
            "universe": self.universe
        }

        return defuzzified_cog, pred_cog, defuzzified_cos, pred_cos, details

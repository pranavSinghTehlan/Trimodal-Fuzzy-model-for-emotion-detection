"""Per-sample signal-quality scores feeding the Preprocessing Reliability Matrix.

Each modality gets a cheap statistic that shifts when the input is degraded:
  - Speech (MFCC/feature map): temporal roughness, mean |x[t+1] - x[t]| / mean |x|  (noise raises it)
  - Face (48x48):              Laplacian energy (blur lowers it, noise raises it)
  - EEG (feature vector):      mean squared amplitude (additive artifacts raise it)

The score is the deviation of log(statistic) from its clean training-set median, in units of
k * MAD, clipped to [0, 1]:  q = clip(|log s - median| / (k * MAD), 0, 1).
q = 0 means "looks like clean training data", q = 1 means "strongly atypical / degraded".
Reference statistics are fitted once on the training set and stored as buffers (saved in checkpoints).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _speech_stat(x: torch.Tensor) -> torch.Tensor:
    x = x.flatten(1, -2) if x.dim() == 4 else x            # (B, T, F)
    rough = (x[:, 1:] - x[:, :-1]).abs().mean(dim=(1, 2))
    return rough / (x.abs().mean(dim=(1, 2)) + 1e-6)


_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)


def _face_stat(x: torch.Tensor) -> torch.Tensor:
    lap = F.conv2d(x[:, :1], _LAPLACIAN.to(x.device, x.dtype), padding=1)
    return lap.pow(2).mean(dim=(1, 2, 3))


def _eeg_stat(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).pow(2).mean(dim=1)


class SignalQualityEstimator(nn.Module):
    STATS = {"speech": _speech_stat, "face": _face_stat, "eeg": _eeg_stat}

    def __init__(self, k: float = 6.0):
        super().__init__()
        self.k = k
        for m in self.STATS:
            self.register_buffer(f"{m}_median", torch.tensor(0.0))
            self.register_buffer(f"{m}_mad", torch.tensor(1.0))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, loader, device) -> None:
        """Fit clean reference statistics on a (speech, eeg, image, label) loader."""
        logs = {m: [] for m in self.STATS}
        for sp, ee, im, _ in loader:
            for m, x in (("speech", sp), ("eeg", ee), ("face", im)):
                logs[m].append(torch.log(self.STATS[m](x.to(device).float()) + 1e-12))
        for m, v in logs.items():
            v = torch.cat(v)
            med = v.median()
            getattr(self, f"{m}_median").copy_(med)
            getattr(self, f"{m}_mad").copy_((v - med).abs().median().clamp_min(1e-3))
        self.fitted.fill_(True)

    def score(self, modality: str, x: torch.Tensor) -> torch.Tensor:
        s = torch.log(self.STATS[modality](x.float()) + 1e-12)
        med, mad = getattr(self, f"{modality}_median"), getattr(self, f"{modality}_mad")
        return ((s - med).abs() / (self.k * mad)).clamp(0.0, 1.0)

    def forward(self, speech_x, eeg_x, image_x):
        """Returns per-sample degradation scores for the two multimodal models (B,), (B,)."""
        q_sp, q_ee, q_fa = self.score("speech", speech_x), self.score("eeg", eeg_x), self.score("face", image_x)
        return 0.5 * (q_sp + q_ee), 0.5 * (q_fa + q_ee)

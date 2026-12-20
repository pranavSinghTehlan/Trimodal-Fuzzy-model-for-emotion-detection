"""Noise / artifact robustness study (cf. TMNet Fig. 6), extended to test what the reliability
matrix and the Mamdani FIS contribute when one modality is degraded.

For each corrupted modality (speech, face, EEG) and severity (none / low / medium / high) the trained
tri-modal model is evaluated with four decision rules on the same corrupted inputs:
  1. EEG+Speech Model alone          4. Equal-weight fusion   (0.5 * P_speech + 0.5 * P_facial)
  2. EEG+Facial Model alone          5. Reliability-weighted fusion (no fuzzy)
                                     6. Reliability-weighted fusion + Mamdani FIS (COG)
Corruptions (inputs are standardised features / [0,1] images):
  speech: additive Gaussian noise, sigma = {0.5, 1.0, 2.0} x feature std
  face:   Gaussian blur (sigma = {1, 2, 3} px) + pixel noise {0.05, 0.10, 0.20}
  EEG:    additive Gaussian noise, sigma = {0.5, 1.0, 2.0} (features are z-scored)
Each setting is repeated over 5 noise seeds (mean +/- std).

Outputs: results/robustness_study.png, results/robustness_results.json
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from src.models import TriModalEmotionNet
from src.data.dataset import load_disjoint_dataloaders
from src.utils.device_utils import get_device, set_seed

LEVELS = ["none", "low", "medium", "high"]
SPEECH_SIGMA = [0.0, 0.5, 1.0, 2.0]
EEG_SIGMA = [0.0, 0.5, 1.0, 2.0]
FACE_BLUR = [0.0, 1.0, 2.0, 3.0]
FACE_NOISE = [0.0, 0.05, 0.10, 0.20]
METHODS = ["EEG+Speech only", "EEG+Facial only", "Equal-weight fusion",
           "Reliability fusion", "Reliability fusion + Mamdani FIS"]


def _blur(img, sigma):
    if sigma <= 0:
        return img
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, device=img.device, dtype=img.dtype) ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def corrupt(modality, level, sp, ee, im, gen):
    if modality == "speech" and level:
        sp = sp + SPEECH_SIGMA[level] * sp.std() * torch.randn(sp.shape, generator=gen, device=sp.device)
    elif modality == "eeg" and level:
        ee = ee + EEG_SIGMA[level] * torch.randn(ee.shape, generator=gen, device=ee.device)
    elif modality == "face" and level:
        im = _blur(im, FACE_BLUR[level])
        im = (im + FACE_NOISE[level] * torch.randn(im.shape, generator=gen, device=im.device)).clamp(0, 1)
    return sp, ee, im


@torch.no_grad()
def evaluate_setting(model, loader, device, modality, level, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    correct = {m: 0 for m in METHODS}
    n = 0
    rel_sp = []
    for sp, ee, im, y in loader:
        sp, ee, im, y = sp.to(device), ee.to(device), im.to(device), y.to(device)
        sp, ee, im = corrupt(modality, level, sp, ee, im, gen)
        out = model(sp, ee, im)
        p_sp, p_fa = out["p_tmnet"], out["p_eeg_image"]
        preds = {
            "EEG+Speech only": p_sp.argmax(1),
            "EEG+Facial only": p_fa.argmax(1),
            "Equal-weight fusion": (p_sp + p_fa).argmax(1),
            "Reliability fusion": out["fused_probs"].argmax(1),
            "Reliability fusion + Mamdani FIS": out["predictions_cog"],
        }
        for m, p in preds.items():
            correct[m] += (p == y).sum().item()
        rel_sp.append(out["reliability"][:, 0].mean().item() * len(y))
        n += len(y)
    return {m: 100 * c / n for m, c in correct.items()}, sum(rel_sp) / n


def run(seeds=5, batch_size=64, ckpt="checkpoints/best_tri_modal_model.pt"):
    set_seed(42)
    device = get_device("cuda")
    loader = load_disjoint_dataloaders(modality="tri_modal", batch_size=batch_size)["test"]
    model = TriModalEmotionNet(num_classes=5, load_pretrained=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()

    results = {}
    for modality in ("speech", "face", "eeg"):
        for li, level in enumerate(LEVELS):
            runs, rels = [], []
            for s in range(seeds if li else 1):
                acc, rel = evaluate_setting(model, loader, device, modality, li, 1000 + s)
                runs.append(acc); rels.append(rel)
            results[f"{modality}|{level}"] = {
                m: {"mean": float(np.mean([r[m] for r in runs])), "std": float(np.std([r[m] for r in runs]))}
                for m in METHODS}
            results[f"{modality}|{level}"]["mean_R_EEGSpeech"] = float(np.mean(rels))
            print(f"{modality:>6} {level:>6} | " + " | ".join(
                f"{m.split(' ')[0][:10]} {results[f'{modality}|{level}'][m]['mean']:.1f}" for m in METHODS)
                + f" | R_speech {np.mean(rels):.2f}")

    os.makedirs("results", exist_ok=True)
    with open("results/robustness_results.json", "w") as f:
        json.dump(results, f, indent=2)
    plot(results)


def plot(results):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), sharey=True)
    styles = {"EEG+Speech only": ("#3498db", "o", ":"), "EEG+Facial only": ("#9b59b6", "s", ":"),
              "Equal-weight fusion": ("#7f8c8d", "^", "--"), "Reliability fusion": ("#e67e22", "D", "-"),
              "Reliability fusion + Mamdani FIS": ("#27ae60", "*", "-")}
    titles = {"speech": "Speech corrupted (additive noise)", "face": "Face corrupted (blur + noise)",
              "eeg": "EEG corrupted (additive noise / artifacts)"}
    x = np.arange(len(LEVELS))
    for ax, modality in zip(axes, ("speech", "face", "eeg")):
        for m, (c, mk, ls) in styles.items():
            mean = [results[f"{modality}|{l}"][m]["mean"] for l in LEVELS]
            std = [results[f"{modality}|{l}"][m]["std"] for l in LEVELS]
            ax.errorbar(x, mean, yerr=std, color=c, marker=mk, linestyle=ls, capsize=3, label=m, lw=2, ms=7)
        ax.set_xticks(x); ax.set_xticklabels([l.capitalize() for l in LEVELS])
        ax.set_title(titles[modality], fontweight="bold"); ax.set_xlabel("Corruption severity")
        ax.grid(True, linestyle=":", alpha=0.6)
    axes[0].set_ylabel("Test accuracy (%)", fontweight="bold")
    axes[0].legend(fontsize=9, loc="lower left")
    fig.suptitle("Robustness to single-modality degradation (mean ± std over 5 noise seeds)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/robustness_study.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved results/robustness_study.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--ckpt", default="checkpoints/best_tri_modal_model.pt")
    a = ap.parse_args()
    run(a.seeds, ckpt=a.ckpt)

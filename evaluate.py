"""Evaluation of the three architectures on the held-out test split and the EmoDB cross-corpus split.

Models:
1. EEG+Speech Model
2. EEG+Facial Model
3. Combined Tri-Modal (reliability-weighted decision fusion + Mamdani FIS, COG and COS)

Outputs (all measured, nothing hardcoded):
  results/metrics_summary.json        accuracy / precision / recall / weighted F1 / macro F1 / per-class F1,
                                      for test and cross-corpus, plus parameters and inference time
  results/*_confusion_matrix.png      test-set confusion matrices
  results/multimodal_comparison_chart.png
"""

import os
import json
import time
import argparse
import numpy as np
import torch

from src.models import EEGSpeechModel, EEGFacialModel, TriModalEmotionNet
from src.data.dataset import load_disjoint_dataloaders
from src.utils.device_utils import get_device, print_gpu_info
from src.utils.metrics import (
    calculate_metrics,
    plot_confusion_matrix,
    print_metrics_summary,
    plot_model_comparison_bar
)

EMOTIONS = ["Calmness", "Happiness", "Neutral", "Sadness", "Anger"]


def _load(model, path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint {path} not found - train the model first.")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    return model.to(device).eval()


@torch.no_grad()
def _predict(name, model, loader, device):
    """Returns {variant: preds} and targets. Tri-modal yields COG and COS variants."""
    preds, targets = {}, []
    for sp, ee, im, y in loader:
        sp, ee, im = sp.to(device), ee.to(device), im.to(device)
        if name == "EEG+Speech Model":
            out = {"": model(sp, ee)["multimodal_logits"].argmax(1)}
        elif name == "EEG+Facial Model":
            out = {"": model(ee, im)["multimodal_logits"].argmax(1)}
        else:
            o = model(sp, ee, im)
            out = {" (COG)": o["predictions_cog"], " (COS)": o["predictions_cos"]}
        for k, v in out.items():
            preds.setdefault(k, []).extend(v.cpu().numpy())
        targets.extend(y.numpy())
    return {k: np.array(v) for k, v in preds.items()}, np.array(targets)


@torch.no_grad()
def _inference_ms(name, model, loader, device, n_batches=10):
    sp, ee, im, _ = next(iter(loader))
    sp, ee, im = sp.to(device), ee.to(device), im.to(device)
    call = {"EEG+Speech Model": lambda: model(sp, ee),
            "EEG+Facial Model": lambda: model(ee, im)}.get(name, lambda: model(sp, ee, im))
    for _ in range(3):
        call()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n_batches):
        call()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / (n_batches * len(sp))


def evaluate_multimodal_suite(
    eeg_speech_ckpt: str = "checkpoints/best_eeg_speech_model.pt",
    eeg_image_ckpt: str = "checkpoints/best_eeg_image_model.pt",
    tri_modal_ckpt: str = "checkpoints/best_tri_modal_model.pt",
    batch_size: int = 64
):
    device = get_device("cuda")
    print_gpu_info()
    loaders = load_disjoint_dataloaders(modality="tri_modal", batch_size=batch_size)
    os.makedirs("results", exist_ok=True)

    models = {
        "EEG+Speech Model": _load(EEGSpeechModel(speech_in_channels=1, num_classes=5), eeg_speech_ckpt, device),
        "EEG+Facial Model": _load(EEGFacialModel(num_classes=5), eeg_image_ckpt, device),
        "Tri-Modal": _load(TriModalEmotionNet(num_classes=5, load_pretrained=False), tri_modal_ckpt, device),
    }

    summary = {}
    for name, model in models.items():
        n_params = sum(p.numel() for p in model.parameters())
        ms = _inference_ms(name, model, loaders["test"], device)
        for split in ("test", "xcorpus"):
            preds, y = _predict(name, model, loaders[split], device)
            for variant, p in preds.items():
                key = name + variant
                m = calculate_metrics(y, p)
                summary.setdefault(key, {"parameters": n_params, "inference_ms_per_sample": round(ms, 3)})[split] = m
                if split == "test":
                    print_metrics_summary(f"{key} - test", m)
                    slug = key.lower().replace("+", "_").replace(" ", "_").replace("(", "").replace(")", "")
                    plot_confusion_matrix(y_true=y, y_pred=p, classes=EMOTIONS, title=f"{key} Confusion Matrix (test)",
                                          save_path=f"results/{slug}_confusion_matrix.png")

    with open("results/metrics_summary.json", "w") as f:
        json.dump({"_note": "test = speaker/face-subject-independent split, EEG cluster-grouped; "
                            "xcorpus = held-out EmoDB (German) speakers, no Calmness class",
                   **summary}, f, indent=2)

    print("\n" + "=" * 112)
    print(f"{'Model':<22} | {'Test Acc':>8} | {'Macro F1':>8} | {'Per-class F1 (Calm/Happy/Neut/Sad/Ang)':<38} | "
          f"{'X-corpus Acc':>12} | {'Params':>8} | {'ms/sample':>9}")
    print("-" * 112)
    for k, v in summary.items():
        t, x = v["test"], v["xcorpus"]
        pcs = "/".join(f"{c:.0f}" for c in t["per_class_f1"])
        print(f"{k:<22} | {t['accuracy']:>8.2f} | {t['macro_f1']:>8.2f} | {pcs:<38} | {x['accuracy']:>12.2f} | "
              f"{v['parameters'] / 1e6:>7.2f}M | {v['inference_ms_per_sample']:>9.3f}")
    print("=" * 112)

    plot_model_comparison_bar(
        models_metrics={k: v["test"] for k, v in summary.items()},
        title="Measured Test Performance across Multimodal Architectures",
        save_path="results/multimodal_comparison_chart.png"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multimodal emotion recognition architectures.")
    parser.add_argument("--eeg_speech_ckpt", type=str, default="checkpoints/best_eeg_speech_model.pt")
    parser.add_argument("--eeg_image_ckpt", type=str, default="checkpoints/best_eeg_image_model.pt")
    parser.add_argument("--tri_modal_ckpt", type=str, default="checkpoints/best_tri_modal_model.pt")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    evaluate_multimodal_suite(
        eeg_speech_ckpt=args.eeg_speech_ckpt,
        eeg_image_ckpt=args.eeg_image_ckpt,
        tri_modal_ckpt=args.tri_modal_ckpt,
        batch_size=args.batch_size
    )

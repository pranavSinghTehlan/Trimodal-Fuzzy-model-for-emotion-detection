"""Fuzzy-logic ablation study and Mamdani rule firing-rate figure.

Ablation conditions (all evaluated on the strict subject-independent test split):
  A. EEG+Speech+Facial (reliability fusion):  without fuzzy vs with Mamdani FIS
  B. EEG+Speech Model only:                   without fuzzy vs with Mamdani FIS
  C. EEG+Facial Model only:                   without fuzzy vs with Mamdani FIS

"Without fuzzy" = argmax of the (fused) probabilities.
"With fuzzy"    = Mamdani FIS (COG defuzzification) applied to those probabilities.
Network outputs are deterministic, so the 50 iterations are 50 bootstrap resamples of the test
set (mean +/- std), which captures test-set sampling variability.

Outputs: results/fuzzy_ablation_study.png, results/fuzzy_ablation_results.json,
         results/mamdani_rule_firing_rates.png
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
from sklearn.metrics import f1_score

from src.models import TriModalEmotionNet
from src.data.dataset import load_disjoint_dataloaders
from src.utils.device_utils import get_device, set_seed

EMOTIONS = ["Calmness", "Happiness", "Neutral", "Sadness", "Anger"]
RULES = ["R1: High & competing Low", "R2: High", "R3: Medium", "R4: Low", "R5: Multimodal consensus",
         "R6: Trusted EEG+Speech", "R7: Trusted EEG+Facial", "R8: Unreliable lone claim"]


@torch.no_grad()
def collect_outputs(model, loader, device):
    """Run the trained model once and gather per-sample probabilities, fuzzy outputs and firing strengths."""
    eng = model.mamdani_engine
    cols = {k: [] for k in ["y", "p_sp", "p_fa", "fused", "full_fz", "sp_fz", "fa_fz", "w_full", "w_sp", "w_fa"]}
    for sp, ee, im, y in loader:
        sp, ee, im = sp.to(device), ee.to(device), im.to(device)
        out = model(sp, ee, im)
        p_sp, p_fa, fused = out["p_tmnet"], out["p_eeg_image"], out["fused_probs"]

        # Fuzzy applied to each single model: its own probabilities are the FIS input
        _, pred_sp, _, _, d_sp = eng(fused_probs=p_sp, p_tmnet=p_sp)
        _, pred_fa, _, _, d_fa = eng(fused_probs=p_fa, p_eeg_image=p_fa)

        cols["y"].append(y.numpy())
        cols["p_sp"].append(p_sp.cpu().numpy())
        cols["p_fa"].append(p_fa.cpu().numpy())
        cols["fused"].append(fused.cpu().numpy())
        cols["full_fz"].append(out["predictions_cog"].cpu().numpy())
        cols["sp_fz"].append(pred_sp.cpu().numpy())
        cols["fa_fz"].append(pred_fa.cpu().numpy())
        cols["w_full"].append(out["fuzzy_details"]["firing_strengths"].cpu().numpy())
        cols["w_sp"].append(d_sp["firing_strengths"].cpu().numpy())
        cols["w_fa"].append(d_fa["firing_strengths"].cpu().numpy())
    return {k: np.concatenate(v) for k, v in cols.items()}


def run(n_iter=50, batch_size=32, ckpt="checkpoints/best_tri_modal_model.pt"):
    set_seed(42)
    device = get_device("cuda")
    loaders = load_disjoint_dataloaders(modality="tri_modal", batch_size=batch_size)

    model = TriModalEmotionNet(num_classes=5, load_pretrained=False).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()

    d = collect_outputs(model, loaders["test"], device)
    y = d["y"]
    preds = {
        ("Full", False): d["fused"].argmax(1), ("Full", True): d["full_fz"],
        ("EEG+Speech", False): d["p_sp"].argmax(1), ("EEG+Speech", True): d["sp_fz"],
        ("EEG+Facial", False): d["p_fa"].argmax(1), ("EEG+Facial", True): d["fa_fz"],
    }

    rng = np.random.default_rng(42)
    n = len(y)
    stats = {}
    for key, p in preds.items():
        accs, f1s = [], []
        for _ in range(n_iter):
            idx = rng.integers(0, n, n)
            accs.append(100 * np.mean(p[idx] == y[idx]))
            f1s.append(100 * f1_score(y[idx], p[idx], average="macro", zero_division=0))
        stats[key] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
                          f1_mean=float(np.mean(f1s)), f1_std=float(np.std(f1s)),
                          acc_full_test=float(100 * np.mean(p == y)))

    os.makedirs("results", exist_ok=True)
    with open("results/fuzzy_ablation_results.json", "w") as f:
        json.dump({f"{m} | {'fuzzy' if fz else 'no fuzzy'}": v for (m, fz), v in stats.items()}
                  | {"_n_test": int(n), "_n_iterations": n_iter}, f, indent=2)

    plot_ablation(stats, n_iter, n)
    plot_firing_rates(d)
    for (m, fz), v in stats.items():
        print(f"{m:<11} {'fuzzy   ' if fz else 'no fuzzy'}  acc {v['acc_mean']:.2f} +/- {v['acc_std']:.2f}  "
              f"F1 {v['f1_mean']:.2f} +/- {v['f1_std']:.2f}")


def plot_ablation(stats, n_iter, n_test):
    groups = [("Full", "EEG+Speech+Facial\n(reliability fusion)"),
              ("EEG+Speech", "EEG+Speech Model\nonly"),
              ("EEG+Facial", "EEG+Facial Model\nonly")]
    fig = plt.figure(figsize=(14, 7.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.1], hspace=0.28)

    # Top: schematic of the pipelines being compared
    ax = fig.add_subplot(gs[0]); ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, 3)
    def box(x, y, w, h, t, c):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black", lw=1.2))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.5, fontweight="bold")
    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))
    rows = [(2.0, "EEG+Speech+Facial"), (1.0, "EEG+Speech only"), (0.0, "EEG+Facial only")]
    for y0, name in rows:
        ax.text(0.0, y0 + 0.4, name, fontsize=9, fontweight="bold", va="center")
        full = name.startswith("EEG+Speech+")
        x = 2.4
        if full or "Speech" in name:
            box(x, y0 + 0.05, 2.2, 0.7, "EEG+Speech\nModel", "#aed6f1")
        if full:
            box(x + 2.5, y0 + 0.05, 2.2, 0.7, "EEG+Facial\nModel", "#d7bde2")
            box(x + 5.0, y0 + 0.05, 2.0, 0.7, "Reliability\nfusion", "#fad7a0")
            arrow(x + 2.2, y0 + 0.4, x + 2.5, y0 + 0.4); arrow(x + 4.7, y0 + 0.4, x + 5.0, y0 + 0.4)
            nx = x + 7.0
        else:
            if "Facial" in name:
                box(x, y0 + 0.05, 2.2, 0.7, "EEG+Facial\nModel", "#d7bde2")
            nx = x + 2.2
        arrow(nx, y0 + 0.4, nx + 0.4, y0 + 0.4)
        box(nx + 0.4, y0 + 0.05, 2.0, 0.7, "Mamdani FIS\n(with fuzzy)", "#abebc6")
        ax.text(nx + 2.6, y0 + 0.4, "vs.  argmax directly (no fuzzy)", fontsize=8.5, style="italic", va="center")

    # Bottom: grouped bars
    ax = fig.add_subplot(gs[1])
    x = np.arange(len(groups)); w = 0.34
    for off, fz, color, label in [(-w / 2, False, "#95a5a6", "Without fuzzy logic"),
                                  (w / 2, True, "#27ae60", "With Mamdani fuzzy logic")]:
        m = [stats[(g, fz)]["acc_mean"] for g, _ in groups]
        s = [stats[(g, fz)]["acc_std"] for g, _ in groups]
        bars = ax.bar(x + off, m, w, yerr=s, capsize=5, color=color, edgecolor="black", label=label)
        for b, mv, sv in zip(bars, m, s):
            ax.text(b.get_x() + b.get_width() / 2, mv + sv + 0.8, f"{mv:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([g[1] for g in groups], fontsize=10)
    ax.set_ylabel("Test accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylim(70, 100); ax.grid(axis="y", linestyle="--", alpha=0.5); ax.legend(loc="lower right")
    ax.text(0.01, 0.02, "y-axis truncated at 70%", transform=ax.transAxes, fontsize=8, style="italic")
    ax.set_title(f"Ablation: effect of fuzzy logic (mean ± std over {n_iter} bootstrap iterations, "
                 f"test n={n_test})", fontsize=12, fontweight="bold")
    plt.savefig("results/fuzzy_ablation_study.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved results/fuzzy_ablation_study.png")


def plot_firing_rates(d):
    """Mamdani rule firing strengths: overall distribution, and mean per rule x true class."""
    w = d["w_full"]            # (N, rules, classes)
    y = d["y"]
    n = len(y)
    own = w[np.arange(n), :, y]                     # firing for the true class  (N, rules)
    mask = np.ones_like(w, dtype=bool); mask[np.arange(n), :, y] = False
    other = np.stack([(w[:, r, :] * mask[:, r, :]).sum(1) / mask[:, r, :].sum(1) for r in range(w.shape[1])], 1)

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5), gridspec_kw={"width_ratios": [1.1, 1, 1.2]})
    fig.suptitle("Mamdani FIS rule firing rates (EEG+Speech+Facial, test set)", fontsize=14, fontweight="bold")
    colors = ["#e74c3c", "#e67e22", "#2ecc71", "#3498db", "#9b59b6", "#16a085", "#c0392b", "#7f8c8d"]
    nr = w.shape[1]

    ax = axes[0]
    xs = np.arange(nr); bw = 0.38
    ax.bar(xs - bw / 2, own.mean(0), bw, yerr=[np.minimum(own.std(0), own.mean(0)), np.minimum(own.std(0), 1 - own.mean(0))], capsize=3, color=colors, edgecolor="black", label="True class")
    ax.bar(xs + bw / 2, other.mean(0), bw, yerr=[np.minimum(other.std(0), other.mean(0)), np.minimum(other.std(0), 1 - other.mean(0))], capsize=3, color=colors, edgecolor="black",
           hatch="//", alpha=0.55, label="Other classes (mean)")
    ax.set_xticks(xs); ax.set_xticklabels([f"R{i + 1}" for i in range(nr)])
    ax.set_ylabel("Mean firing strength α"); ax.set_ylim(0, 1.25); ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_title("Mean firing rate per rule", fontweight="bold"); ax.legend(fontsize=9, loc="upper center", ncol=2)

    ax = axes[1]
    data = [own[:, r] for r in range(nr)]
    bp = ax.boxplot(data, patch_artist=True, tick_labels=[f"R{i + 1}" for i in range(nr)], showfliers=False)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.8)
    ax.set_ylabel("Firing strength α (true class)"); ax.set_ylim(-0.02, 1.05); ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.set_title("Firing-strength distribution", fontweight="bold")

    ax = axes[2]
    heat = np.stack([own[y == c].mean(0) if np.any(y == c) else np.zeros(nr) for c in range(5)], 0).T  # rules x classes
    im = ax.imshow(heat, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels(EMOTIONS, rotation=30, ha="right")
    ax.set_yticks(range(nr)); ax.set_yticklabels(RULES[:nr], fontsize=8)
    for i in range(nr):
        for j in range(5):
            ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if heat[i, j] > 0.6 else "black")
    ax.set_title("Mean firing by rule × true emotion", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig("results/mamdani_rule_firing_rates.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved results/mamdani_rule_firing_rates.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--ckpt", default="checkpoints/best_tri_modal_model.pt")
    a = ap.parse_args()
    run(a.iterations, a.batch_size, a.ckpt)

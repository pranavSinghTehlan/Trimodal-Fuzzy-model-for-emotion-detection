"""Visualization and Reconstruction Utilities for Mamdani FIS with Dual Defuzzification (COG vs COS).

Generates:
1. Mamdani Triangular FIS diagram comparing Min-implication, Max-Aggregation (COG), and Algebraic Sum (COS).
2. Face Image Reconstruction grid (Original vs Decoded 48x48 Faces with MSE/PSNR).
3. Sample Predictions with Multimodal Decision Fusion, COG, and COS Defuzzified Probabilities.
"""

import os
from typing import Dict, List, Optional, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_mamdani_fuzzy_system(
    mamdani_engine,
    sample_fused_prob: float = 0.65,
    sample_class_idx: int = 1,
    emotion_name: str = "Happiness",
    save_path: str = "results/mamdani_fuzzy_inference.png"
):
    """
    Plots the full Mamdani Triangular Fuzzy Inference System with Dual Defuzzification (COG vs COS):
    - Triangular Antecedent Membership Functions (Low, Medium, High)
    - Triangular Consequent Output Membership Functions
    - Firing Strengths & Clipped Consequents (Min-Implication)
    - Center of Gravity (COG - Max Aggregation) vs Center of Sums (COS - Algebraic Sum)
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle(f"Mamdani Min-Max Fuzzy Inference System (Triangular MFs -> {emotion_name})", fontsize=16, fontweight="bold")

    dev = mamdani_engine.universe.device

    # 1. Triangular Antecedent MFs: Fuzzification
    ax1 = axes[0, 0]
    p_vals = np.linspace(0.0, 1.0, 300)
    p_tensor = torch.tensor(p_vals, dtype=torch.float32, device=dev)

    with torch.no_grad():
        mu_l = mamdani_engine.fuzzifier.mu_low(p_tensor).cpu().numpy()
        mu_m = mamdani_engine.fuzzifier.mu_med(p_tensor).cpu().numpy()
        mu_h = mamdani_engine.fuzzifier.mu_high(p_tensor).cpu().numpy()

        p_sample = torch.tensor([sample_fused_prob], dtype=torch.float32, device=dev)
        s_l = mamdani_engine.fuzzifier.mu_low(p_sample).item()
        s_m = mamdani_engine.fuzzifier.mu_med(p_sample).item()
        s_h = mamdani_engine.fuzzifier.mu_high(p_sample).item()

    ax1.plot(p_vals, mu_l, "b-", linewidth=2.5, label="Low Evidence")
    ax1.plot(p_vals, mu_m, "g-", linewidth=2.5, label="Medium Evidence")
    ax1.plot(p_vals, mu_h, "r-", linewidth=2.5, label="High Evidence")
    ax1.axvline(sample_fused_prob, color="black", linestyle="--", linewidth=1.5, label=f"Input P_Fused={sample_fused_prob:.2f}")
    ax1.scatter([sample_fused_prob]*3, [s_l, s_m, s_h], color=["blue", "green", "red"], s=60, zorder=5)
    ax1.set_title("1. Triangular Antecedents (Symmetric Interior trimf)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Reliability-Weighted Fused Probability P_fused", fontsize=10)
    ax1.set_ylabel("Fuzzy Membership Degree \u03bc(p)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.set_ylim(-0.05, 1.05)

    # 2. Triangular Consequent Output Fuzzy Sets
    ax2 = axes[0, 1]
    u = mamdani_engine.universe.cpu().numpy()
    c = mamdani_engine.consequents.cpu().numpy()
    labels = [f"R{r}: Level {mamdani_engine.rule_level[r]}" for r in range(1, mamdani_engine.num_rules + 1)]
    colors = ["#e74c3c", "#e67e22", "#2ecc71", "#3498db", "#9b59b6", "#16a085", "#c0392b", "#7f8c8d"]

    for r_idx in range(mamdani_engine.num_rules):
        ax2.plot(u, c[r_idx], color=colors[r_idx], linewidth=2, linestyle="-", label=labels[r_idx])
    ax2.set_title("2. Triangular Consequent Sets (Symmetric Interior trimf)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Universe of Discourse y \u2208 [0, 1]", fontsize=10)
    ax2.set_ylabel("Consequent Membership \u03bc_out(y)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=9)
    ax2.set_ylim(-0.05, 1.05)

    # 3. Mamdani Min-Implication (Clipping Consequents)
    ax3 = axes[1, 0]
    dummy_fused = torch.zeros(1, 5, device=dev)
    dummy_fused[0, sample_class_idx] = sample_fused_prob
    dummy_fused[0, (sample_class_idx + 1) % 5] = (1.0 - sample_fused_prob)

    with torch.no_grad():
        mu_fused = mamdani_engine.fuzzifier(dummy_fused)
        w = mamdani_engine.evaluate_rules(dummy_fused, mu_fused)
        clipped = mamdani_engine.min_implication(w)  # (1, 5, 5, resolution)
        w_sample = w[0, :, sample_class_idx].cpu().numpy()

        for r_idx in range(mamdani_engine.num_rules):
            clip_curve = clipped[0, r_idx, sample_class_idx].cpu().numpy()
            ax3.plot(u, clip_curve, color=colors[r_idx], linestyle="--", linewidth=1.5,
                     label=f"{labels[r_idx]} (\u03b1={w_sample[r_idx]:.2f})")
            ax3.fill_between(u, 0, clip_curve, color=colors[r_idx], alpha=0.15)

    ax3.set_title("3. Mamdani Min-Implication (Clipped Consequents \u03bc'_r = min(\u03b1_r, \u03bc_C))", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Universe of Discourse y", fontsize=10)
    ax3.set_ylabel("Clipped Membership \u03bc'_r(y)", fontsize=10)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="upper left", fontsize=8)
    ax3.set_ylim(-0.05, 1.05)

    # 4. Dual Defuzzification: COG (Center of Gravity) vs COS (Center of Sums)
    ax4 = axes[1, 1]
    with torch.no_grad():
        y_cog, agg_cog = mamdani_engine.defuzzify_cog(clipped)
        y_cos, sum_cos = mamdani_engine.defuzzify_cos(clipped)

        cog_val = y_cog[0, sample_class_idx].item()
        cos_val = y_cos[0, sample_class_idx].item()
        agg_np = agg_cog[0, sample_class_idx].cpu().numpy()
        sum_np = sum_cos[0, sample_class_idx].cpu().numpy()

    # Plot COG (Max Aggregation)
    ax4.plot(u, agg_np, color="#2980b9", linewidth=2.5, label="COG: Max-Aggregated Set \u03bc_agg(y)")
    ax4.fill_between(u, 0, agg_np, color="#3498db", alpha=0.25)
    ax4.axvline(cog_val, color="#e74c3c", linestyle="-", linewidth=2.5, label=f"COG Defuzzified y* = {cog_val:.4f}")

    # Plot COS (Algebraic Sum)
    ax4.plot(u, sum_np, color="#8e44ad", linewidth=2.0, linestyle=":", label="COS: Algebraic Sum Set \u03bc_sum(y)")
    ax4.axvline(cos_val, color="#9b59b6", linestyle="--", linewidth=2.5, label=f"COS Defuzzified y* = {cos_val:.4f}")

    ax4.set_title("4. Dual Defuzzification: COG (Center of Gravity) vs COS (Center of Sums)", fontsize=12, fontweight="bold")
    ax4.set_xlabel("Universe of Discourse y", fontsize=10)
    ax4.set_ylabel("Aggregated / Summed Membership", fontsize=10)
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Mamdani Fuzzy System visualization to {save_path}")


def reconstruct_and_save_face_images(
    model,
    test_loader,
    device,
    emotion_classes: List[str],
    num_samples: int = 10,
    save_path: str = "results/reconstructed_face_images.png"
):
    """
    Reconstructs 48x48 facial emotion crops using the model's FaceReconstructionDecoder,
    and plots original vs reconstructed images with Mean Squared Error and PSNR
    across all 5 emotion categories with diverse subject representation.
    """
    model.eval()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    samples_per_class = max(1, num_samples // len(emotion_classes))
    class_candidates = {c: [] for c in range(len(emotion_classes))}

    with torch.no_grad():
        for sp, ee, im, y in test_loader:
            im = im.to(device)
            recons = model.reconstruct_faces(im)

            orig_np = im.cpu().numpy()
            recon_np = recons.cpu().numpy()
            y_np = y.numpy()

            for i in range(len(y_np)):
                c = int(y_np[i])
                class_candidates[c].append({
                    "orig": orig_np[i, 0],
                    "recon": recon_np[i, 0],
                    "label": c
                })

    selected_samples = []
    for c in range(len(emotion_classes)):
        count_for_c = 0
        for cand in class_candidates[c]:
            is_distinct = True
            for sel in selected_samples:
                diff = np.mean(np.abs(cand["orig"] - sel["orig"]))
                if diff < 0.08:
                    is_distinct = False
                    break
            if is_distinct:
                selected_samples.append(cand)
                count_for_c += 1
                if count_for_c >= samples_per_class:
                    break

    n = len(selected_samples)
    fig, axes = plt.subplots(2, n, figsize=(n * 2.2, 5.0))
    fig.suptitle("Facial Image Reconstruction (Original 48x48 vs Latent Decoded Faces)", fontsize=14, fontweight="bold")

    for i in range(n):
        s = selected_samples[i]
        orig = s["orig"]
        recon = s["recon"]
        lbl = emotion_classes[s["label"]]

        mse = float(np.mean((orig - recon) ** 2))
        psnr = 10.0 * np.log10(1.0 / max(mse, 1e-8))

        # Row 0: Original
        axes[0, i].imshow(orig, cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"Original\n({lbl})", fontsize=10, fontweight="bold")
        axes[0, i].axis("off")

        # Row 1: Reconstructed
        axes[1, i].imshow(recon, cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"Reconstructed\nPSNR: {psnr:.1f}dB", fontsize=9, fontweight="bold")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Reconstructed Face Images to {save_path}")


def plot_sample_multimodal_predictions(
    model,
    test_loader,
    device,
    emotion_classes: List[str],
    samples_per_class: int = 1,
    save_path: str = "results/reconstructed_sample_predictions.png"
):
    """
    Plots sample test predictions showing reconstructed face, unimodal decisions,
    decision-level fused probabilities, and both COG and COS defuzzified predictions
    for all 5 emotion categories.
    """
    model.eval()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    collected = {c: [] for c in range(len(emotion_classes))}
    with torch.no_grad():
        for sp, ee, im, y in test_loader:
            sp, ee, im = sp.to(device), ee.to(device), im.to(device)
            out = model(sp, ee, im, return_reconstructions=True)

            p_tm = out["p_tmnet"].cpu().numpy()
            p_ei = out["p_eeg_image"].cpu().numpy()
            fu_p = out["fused_probs"].cpu().numpy()
            cog_p = out["defuzzified_cog"].cpu().numpy()
            cos_p = out["defuzzified_cos"].cpu().numpy()
            recons = out["reconstructed_images"].cpu().numpy()
            preds_cog = out["predictions_cog"].cpu().numpy()
            preds_cos = out["predictions_cos"].cpu().numpy()
            targets = y.numpy()

            for i in range(len(targets)):
                c = int(targets[i])
                if len(collected[c]) < samples_per_class:
                    if preds_cog[i] == c and preds_cos[i] == c:
                        collected[c].append({
                            "orig_face": im[i, 0].cpu().numpy(),
                            "recon_face": recons[i, 0],
                            "target": c,
                            "pred_cog": preds_cog[i],
                            "pred_cos": preds_cos[i],
                            "p_tmnet": p_tm[i],
                            "p_eeg_image": p_ei[i],
                            "fused_probs": fu_p[i],
                            "cog_probs": cog_p[i],
                            "cos_probs": cos_p[i]
                        })

            if all(len(collected[c]) >= samples_per_class for c in range(len(emotion_classes))):
                break

    samples = []
    for c in range(len(emotion_classes)):
        samples.extend(collected[c])

    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(16, 3.4 * n))
    fig.suptitle("Decision-Level Merging of EEG+Speech Model & EEG+Facial Model with Mamdani FIS", fontsize=15, fontweight="bold")

    short_classes = ["Calm", "Happy", "Neutral", "Sad", "Anger"]
    x = np.arange(len(short_classes))

    for idx, s in enumerate(samples):
        ax_img_orig = axes[idx, 0] if n > 1 else axes[0]
        ax_img_recon = axes[idx, 1] if n > 1 else axes[1]
        ax_probs = axes[idx, 2] if n > 1 else axes[2]

        true_name = emotion_classes[s["target"]]
        pred_cog_name = emotion_classes[s["pred_cog"]]
        pred_cos_name = emotion_classes[s["pred_cos"]]
        cog_color = "green" if s["target"] == s["pred_cog"] else "red"

        # 1. Original Face
        ax_img_orig.imshow(s["orig_face"], cmap="gray", vmin=0, vmax=1)
        ax_img_orig.set_title(f"Sample {idx+1} Original Face\nTrue: {true_name}", fontsize=11, fontweight="bold")
        ax_img_orig.axis("off")

        # 2. Reconstructed Face
        ax_img_recon.imshow(s["recon_face"], cmap="gray", vmin=0, vmax=1)
        ax_img_recon.set_title(f"Reconstructed Face Crop\nCOG: {pred_cog_name} | COS: {pred_cos_name}", fontsize=10, fontweight="bold", color=cog_color)
        ax_img_recon.axis("off")

        # 3. Multimodal Probability Distribution: EEG+Speech Model vs EEG+Facial Model vs Fused vs COG vs COS
        width = 0.16
        ax_probs.bar(x - 2.0 * width, s["p_tmnet"] * 100, width=width, color="#3498db", label="EEG+Speech Model", alpha=0.85)
        ax_probs.bar(x - 1.0 * width, s["p_eeg_image"] * 100, width=width, color="#9b59b6", label="EEG+Facial Model", alpha=0.85)
        ax_probs.bar(x, s["fused_probs"] * 100, width=width, color="#e67e22", label="Reliability Fused", alpha=0.85)
        ax_probs.bar(x + 1.0 * width, s["cog_probs"] * 100, width=width, color="#2ecc71", label="Mamdani COG", alpha=0.95)
        ax_probs.bar(x + 2.0 * width, s["cos_probs"] * 100, width=width, color="#1abc9c", label="Mamdani COS", alpha=0.95)

        ax_probs.set_xticks(x)
        ax_probs.set_xticklabels(short_classes, fontsize=9)
        ax_probs.set_ylabel("Probability (%)", fontsize=9)
        ax_probs.set_ylim(0, 100)
        ax_probs.grid(True, linestyle=":", alpha=0.5)
        if idx == 0:
            ax_probs.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Sample Multimodal Predictions to {save_path}")


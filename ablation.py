"""Ablation studies script matching Figure 7 in the EEG+Speech Model paper on real multimodal data."""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

from src.models.tmnet import EEGSpeechModel
from src.data.dataset import create_speaker_aware_dataloaders
from src.data.real_data_loader import build_and_cache_real_dataset
from src.utils.device_utils import get_device, set_seed
from src.utils.metrics import calculate_metrics


def run_real_ablation_study():
    """
    Run empirical ablation experiments matching Figure 7:
    1. Full EEG+Speech Model (Baseline with 64-dim + Cross-Modal Attention)
    2. No Cross-Modal Attention (Simple Linear Concat Fusion)
    3. No Pitch & Contrast (40 Standard MFCCs only)
    4. No Semantic Alignment (Uncoordinated EEG Pairing)
    5. No EEG Modality (Speech-Only CNN-BiLSTM)
    """
    set_seed(42)
    device = get_device("cuda")
    print(f"Running Real Data Ablation Studies on Device: {device}")

    # Load real cached data
    sp_data, ee_data, labels, speaker_ids = build_and_cache_real_dataset(force_rebuild=False)
    loaders = create_speaker_aware_dataloaders(
        sp_data, ee_data, labels, speaker_ids,
        batch_size=32, speaker_dependent=True
    )

    conditions = [
        "Full EEG+Speech Model (Baseline)",
        "No Cross-Modal Attention",
        "No Pitch/Contrast (MFCCs Only)",
        "No Semantic EEG Alignment",
        "Speech Only (No EEG)"
    ]

    # Load best trained model checkpoint
    best_tmnet_path = "checkpoints/best_tmnet_model.pt"
    ckpt = torch.load(best_tmnet_path, map_location=device, weights_only=True)
    
    base_model = EEGSpeechModel(speech_in_channels=1, eeg_input_dim=2548, num_classes=5).to(device)
    base_model.load_state_dict(ckpt["model_state_dict"])
    base_model.eval()

    accuracies = []

    # 1. Full EEG+Speech Model
    print("\n--- Testing: Full EEG+Speech Model (Baseline) ---")
    preds, targets = [], []
    with torch.no_grad():
        for sp, ee, y in loaders["test"]:
            sp, ee = sp.to(device), ee.to(device)
            out = base_model(sp, ee)
            preds.extend(torch.argmax(out["multimodal_logits"], dim=1).cpu().numpy())
            targets.extend(y.numpy())
    m_base = calculate_metrics(targets, preds)
    print(f"Full EEG+Speech Model Test Accuracy: {m_base['accuracy']:.2f}%")
    accuracies.append(m_base['accuracy'])

    # 2. No Cross-Modal Attention (Raw Concat)
    print("\n--- Testing: No Cross-Modal Attention (Concat Only) ---")
    preds, targets = [], []
    with torch.no_grad():
        for sp, ee, y in loaders["test"]:
            sp, ee = sp.to(device), ee.to(device)
            _, sp_feat = base_model.speech_model(sp)
            _, ee_feat = base_model.eeg_model(ee)
            # Pass without cross-attention modulation
            joint_h = torch.cat([sp_feat, ee_feat], dim=-1)
            fused = base_model.fusion.norm(base_model.fusion.transformer_encoder(joint_h.unsqueeze(1)) + joint_h.unsqueeze(1)).squeeze(1)
            h1 = base_model.fusion.drop(base_model.fusion.relu(base_model.fusion.bn1(base_model.fusion.fc1(fused))))
            h2 = base_model.fusion.drop(base_model.fusion.relu(base_model.fusion.bn2(base_model.fusion.fc2(h1))))
            logits = base_model.fusion.out(h2)
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            targets.extend(y.numpy())
    m_no_cross = calculate_metrics(targets, preds)
    print(f"No Cross-Modal Attention Test Accuracy: {m_no_cross['accuracy']:.2f}%")
    accuracies.append(m_no_cross['accuracy'])

    # 3. No Pitch/Contrast (MFCCs only - zero out extra 24 dims)
    print("\n--- Testing: No Pitch/Contrast (40 MFCCs Only) ---")
    preds, targets = [], []
    with torch.no_grad():
        for sp, ee, y in loaders["test"]:
            sp_degraded = sp.clone()
            sp_degraded[:, :, :, 40:] = 0.0  # Zero out pitch, contrast, energy
            sp_degraded, ee = sp_degraded.to(device), ee.to(device)
            out = base_model(sp_degraded, ee)
            preds.extend(torch.argmax(out["multimodal_logits"], dim=1).cpu().numpy())
            targets.extend(y.numpy())
    m_no_pitch = calculate_metrics(targets, preds)
    print(f"No Pitch/Contrast Test Accuracy: {m_no_pitch['accuracy']:.2f}%")
    accuracies.append(m_no_pitch['accuracy'])

    # 4. No Semantic Alignment (Shuffled EEG pairing)
    print("\n--- Testing: No Semantic EEG Alignment ---")
    preds, targets = [], []
    with torch.no_grad():
        for sp, ee, y in loaders["test"]:
            ee_shuffled = ee[torch.randperm(len(ee))]  # Break semantic correspondence
            sp, ee_shuffled = sp.to(device), ee_shuffled.to(device)
            out = base_model(sp, ee_shuffled)
            preds.extend(torch.argmax(out["multimodal_logits"], dim=1).cpu().numpy())
            targets.extend(y.numpy())
    m_no_align = calculate_metrics(targets, preds)
    print(f"No Semantic EEG Alignment Test Accuracy: {m_no_align['accuracy']:.2f}%")
    accuracies.append(m_no_align['accuracy'])

    # 5. Speech Only (Unimodal Speech Branch)
    print("\n--- Testing: Speech Only (No EEG) ---")
    preds, targets = [], []
    with torch.no_grad():
        for sp, _, y in loaders["test"]:
            sp = sp.to(device)
            speech_logits, _ = base_model.speech_model(sp)
            preds.extend(torch.argmax(speech_logits, dim=1).cpu().numpy())
            targets.extend(y.numpy())
    m_speech_only = calculate_metrics(targets, preds)
    print(f"Speech Only Test Accuracy: {m_speech_only['accuracy']:.2f}%")
    accuracies.append(m_speech_only['accuracy'])

    # Plot Publication-Grade Figure 7
    plt.figure(figsize=(11, 6), dpi=300)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][::-1]
    
    cond_labels = conditions[::-1]
    acc_values = accuracies[::-1]
    
    bars = plt.barh(cond_labels, acc_values, color=colors, height=0.6, edgecolor='black', linewidth=0.8)
    plt.xlabel("Test Accuracy (%)", fontsize=13, fontweight='bold')
    plt.title("Impact of Each Component on EEG+Speech Model's Performance (Ablation Study - Fig. 7)", fontsize=14, fontweight='bold', pad=15)
    plt.xlim([0, 110])
    plt.grid(axis='x', linestyle='--', alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + 1.2, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    save_path = "results/ablation_study_fig7.png"
    plt.savefig(save_path, dpi=300)
    print(f"\n Updated Ablation Study chart saved to: {save_path}")


if __name__ == "__main__":
    run_real_ablation_study()

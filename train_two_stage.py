"""Two-stage training pipeline matching Alam et al. (ICT Express 2025).

State-of-the-Art Upgrades:
1. 64-dimensional acoustic representations (40 MFCCs + Deltas + Spectral Contrast + Pitch + Energy)
2. Semantic Sentiment EEG Alignment (Positive -> Happy/Calm, Neutral -> Neutral, Negative -> Sad/Angry)
3. ResNet-style ConvBlocks + 2-layer BiLSTM + Temporal Attention Pooling
4. Bidirectional Cross-Modal Attention in Transformer Fusion + Residual Skips
5. Label smoothing (0.1) and Cosine Annealing with Warmup
"""

import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

from src.models.speech_model import SpeechCNNBiLSTM
from src.models.eeg_model import EEGStackedBiGRU
from src.models.tmnet import EEGSpeechModel
from src.data.dataset import create_speaker_aware_dataloaders
from src.data.real_data_loader import build_and_cache_real_dataset
from src.utils.device_utils import get_device, print_gpu_info, set_seed
from src.utils.metrics import calculate_metrics, print_metrics_summary, plot_confusion_matrix


def compute_loss_weights(labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    """Compute balanced class weights to handle dataset imbalance."""
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=labels)
    full_weights = np.ones(num_classes, dtype=np.float32)
    for c, w in zip(classes, weights):
        full_weights[c] = w
    return torch.tensor(full_weights, dtype=torch.float32).to(device)


def pretrain_speech_model(
    sp_data: np.ndarray,
    ee_data: np.ndarray,
    labels: np.ndarray,
    speaker_ids: np.ndarray,
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 0.001,
    device: torch.device = None
) -> SpeechCNNBiLSTM:
    """Stage 1A: Pre-train Speech ResNet-CNN-BiLSTM with 64-dim acoustic features."""
    print("\n" + "=" * 65)
    print("  STAGE 1A: SPEECH RESNET-CNN-BiLSTM (64 ACOUSTIC DIMS + ATTENTION)")
    print("=" * 65)
    
    loaders = create_speaker_aware_dataloaders(
        sp_data, ee_data, labels, speaker_ids,
        batch_size=batch_size, speaker_dependent=True
    )
    model = SpeechCNNBiLSTM(in_channels=1, bilstm_hidden=128, num_classes=5, dropout=0.3).to(device)
    
    class_weights = compute_loss_weights(labels, 5, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    best_acc = 0.0
    best_path = "checkpoints/best_speech_pretrained.pt"
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_preds, train_targets = [], []

        for sp, _, y in loaders["train"]:
            sp, y = sp.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast(device_type="cuda"):
                    logits, _ = model(sp)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, _ = model(sp)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

            train_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            train_targets.extend(y.cpu().numpy())

        scheduler.step()

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for sp, _, y in loaders["val"]:
                sp, y = sp.to(device), y.to(device)
                logits, _ = model(sp)
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                val_targets.extend(y.cpu().numpy())

        train_m = calculate_metrics(train_targets, train_preds)
        val_m = calculate_metrics(val_targets, val_preds)

        if val_m["accuracy"] > best_acc:
            best_acc = val_m["accuracy"]
            torch.save(model.state_dict(), best_path)
            flag = " * [Saved Best]"
        else:
            flag = ""

        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] "
                  f"Train Acc: {train_m['accuracy']:.2f}% | Val Acc: {val_m['accuracy']:.2f}% | "
                  f"Val F1: {val_m['f1_score']:.2f}%{flag}")

    print(f"Speech pre-training complete. Best Val Accuracy: {best_acc:.2f}%\n")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    return model


def pretrain_eeg_model(
    eeg_csv_path: str = "data/raw/eeg/emotions.csv",
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 0.001,
    device: torch.device = None
) -> EEGStackedBiGRU:
    """Stage 1B: Pre-train EEG Feature Network on Muse emotions ground truth dataset."""
    print("\n" + "=" * 65)
    print("      STAGE 1B: PRE-TRAINING EEG FEATURE BiGRU BACKBONE")
    print("=" * 65)
    
    df = pd.read_csv(eeg_csv_path)
    label_map = {'NEGATIVE': 0, 'NEUTRAL': 1, 'POSITIVE': 2}
    y = df['label'].map(label_map).values
    feature_cols = [c for c in df.columns if c.lower() != 'label']
    X = df[feature_cols].values.astype(np.float32)
    
    # Standardize
    mean = np.mean(X, axis=0, keepdims=True)
    std = np.std(X, axis=0, keepdims=True) + 1e-8
    X = (X - mean) / std

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    
    train_ds = torch.utils.data.TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = torch.utils.data.TensorDataset(torch.tensor(X_val), torch.tensor(y_val))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size)

    model = EEGStackedBiGRU(input_dim=2548, num_classes=3, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    best_acc = 0.0
    best_path = "checkpoints/best_eeg_pretrained.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_preds, train_targets = [], []

        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad()

            if scaler is not None:
                with torch.amp.autocast(device_type="cuda"):
                    logits, _ = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, _ = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            train_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
            train_targets.extend(yb.cpu().numpy())

        scheduler.step()

        # Validation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits, _ = model(xb)
                val_preds.extend(torch.argmax(logits, dim=1).cpu().numpy())
                val_targets.extend(yb.cpu().numpy())

        train_m = calculate_metrics(train_targets, train_preds)
        val_m = calculate_metrics(val_targets, val_preds)

        if val_m["accuracy"] > best_acc:
            best_acc = val_m["accuracy"]
            torch.save(model.state_dict(), best_path)
            flag = " * [Saved Best]"
        else:
            flag = ""

        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] "
                  f"Train Acc: {train_m['accuracy']:.2f}% | Val Acc: {val_m['accuracy']:.2f}% | "
                  f"Val F1: {val_m['f1_score']:.2f}%{flag}")

    print(f"EEG pre-training complete. Best Val Accuracy: {best_acc:.2f}%\n")
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    return model


def train_stage2_transformer_fusion(
    sp_data: np.ndarray,
    ee_data: np.ndarray,
    labels: np.ndarray,
    speaker_ids: np.ndarray,
    speech_model: SpeechCNNBiLSTM,
    eeg_model: EEGStackedBiGRU,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 0.0004,
    device: torch.device = None
):
    """Stage 2: Cross-Modal Attention Transformer Fusion with Semantic Alignment."""
    print("\n" + "=" * 65)
    print("   STAGE 2: CROSS-MODAL TRANSFORMER FUSION (SEMANTIC ALIGNMENT)")
    print("=" * 65)
    
    loaders = create_speaker_aware_dataloaders(
        sp_data, ee_data, labels, speaker_ids,
        batch_size=batch_size, speaker_dependent=True
    )
    eeg_dim = ee_data.shape[1] if ee_data.ndim == 2 else 2548
    tmnet = EEGSpeechModel(speech_in_channels=1, eeg_input_dim=eeg_dim, num_classes=5, dropout=0.2).to(device)
    
    # Load pre-trained weights
    tmnet.speech_model.load_state_dict(speech_model.state_dict())
    tmnet.eeg_model.load_state_dict(eeg_model.state_dict())
    print(" Loaded pre-trained Speech ResNet-CNN-BiLSTM and EEG BiGRU weights into EEG+Speech Model.")

    class_weights = compute_loss_weights(labels, 5, device)
    criterion_mm = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)
    criterion_sp = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.08)
    criterion_ee = nn.CrossEntropyLoss()
    
    # Differential learning rates
    optimizer = AdamW([
        {"params": tmnet.speech_model.parameters(), "lr": lr * 0.15},
        {"params": tmnet.eeg_model.parameters(), "lr": lr * 0.15},
        {"params": tmnet.fusion.parameters(), "lr": lr}
    ], weight_decay=1e-4)
    
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    best_val_acc = 0.0
    best_tmnet_path = "checkpoints/best_tmnet_model.pt"

    for epoch in range(1, epochs + 1):
        tmnet.train()
        train_preds, train_targets = [], []

        for sp, ee, y in loaders["train"]:
            sp, ee, y = sp.to(device, non_blocking=True), ee.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            
            # Map 5-class target to 3-class EEG sentiment:
            # 0 (Calm), 1 (Happy) -> 2 (Positive)
            # 2 (Neutral)         -> 1 (Neutral)
            # 3 (Sad), 4 (Anger)  -> 0 (Negative)
            y_eeg_target = torch.where(y <= 1, 2, torch.where(y == 2, 1, 0))

            if scaler is not None:
                with torch.amp.autocast(device_type="cuda"):
                    out = tmnet(sp, ee)
                    loss_mm = criterion_mm(out["multimodal_logits"], y)
                    loss_sp = criterion_sp(out["speech_logits"], y)
                    loss_ee = criterion_ee(out["eeg_logits"], y_eeg_target)
                    loss = loss_mm + 0.4 * loss_sp + 0.2 * loss_ee
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out = tmnet(sp, ee)
                loss_mm = criterion_mm(out["multimodal_logits"], y)
                loss_sp = criterion_sp(out["speech_logits"], y)
                loss_ee = criterion_ee(out["eeg_logits"], y_eeg_target)
                loss = loss_mm + 0.4 * loss_sp + 0.2 * loss_ee
                loss.backward()
                optimizer.step()

            train_preds.extend(torch.argmax(out["multimodal_logits"], dim=1).cpu().numpy())
            train_targets.extend(y.cpu().numpy())

        scheduler.step()

        # Validation
        tmnet.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for sp, ee, y in loaders["val"]:
                sp, ee, y = sp.to(device), ee.to(device), y.to(device)
                out = tmnet(sp, ee)
                val_preds.extend(torch.argmax(out["multimodal_logits"], dim=1).cpu().numpy())
                val_targets.extend(y.cpu().numpy())

        train_m = calculate_metrics(train_targets, train_preds)
        val_m = calculate_metrics(val_targets, val_preds)

        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": tmnet.state_dict(),
                "val_accuracy": best_val_acc,
            }, best_tmnet_path)
            flag = " * [Saved Best EEG+Speech Model]"
        else:
            flag = ""

        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] "
                  f"Train Acc: {train_m['accuracy']:.2f}% | Val Acc: {val_m['accuracy']:.2f}% | "
                  f"Val F1: {val_m['f1_score']:.2f}%{flag}")

    # Final Test Evaluation
    print(f"\nEvaluating Best EEG+Speech Model Checkpoint on Test Set...")
    ckpt = torch.load(best_tmnet_path, map_location=device, weights_only=True)
    tmnet.load_state_dict(ckpt["model_state_dict"])
    tmnet.eval()

    test_preds, test_targets = [], []
    with torch.no_grad():
        for sp, ee, y in loaders["test"]:
            sp, ee, y = sp.to(device), ee.to(device), y.to(device)
            out = tmnet(sp, ee)
            test_preds.extend(torch.argmax(out["multimodal_logits"], dim=1).cpu().numpy())
            test_targets.extend(y.cpu().numpy())

    test_metrics = calculate_metrics(test_targets, test_preds)
    print_metrics_summary("EEG+Speech Model Final Test Performance (64-dim Features + Cross-Modal Attention)", test_metrics)

    classes = ["Calmness", "Happiness", "Neutral", "Sadness", "Anger"]
    plot_confusion_matrix(
        y_true=np.array(test_targets),
        y_pred=np.array(test_preds),
        classes=classes,
        title="EEG+Speech Model Multimodal Emotion Recognition Confusion Matrix",
        save_path="results/tmnet_confusion_matrix.png"
    )
    return test_metrics


def run_full_pipeline():
    set_seed(42)
    device = get_device("cuda")
    print_gpu_info()

    # Load 64-dim dataset
    sp_data, ee_data, labels, speaker_ids = build_and_cache_real_dataset(force_rebuild=False)

    # Stage 1A: Pre-train Speech ResNet-CNN-BiLSTM
    speech_model = pretrain_speech_model(
        sp_data, ee_data, labels, speaker_ids,
        epochs=40, batch_size=32, device=device
    )
    
    # Stage 1B: Pre-train EEG Model
    eeg_model = pretrain_eeg_model(epochs=35, batch_size=32, device=device)

    # Stage 2: Cross-Modal Transformer Fusion
    train_stage2_transformer_fusion(
        sp_data, ee_data, labels, speaker_ids,
        speech_model=speech_model,
        eeg_model=eeg_model,
        epochs=50,
        batch_size=32,
        device=device
    )


if __name__ == "__main__":
    run_full_pipeline()

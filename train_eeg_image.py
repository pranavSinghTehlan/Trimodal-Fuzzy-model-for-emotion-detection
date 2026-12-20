"""Training script for EEG + Facial Image Multimodal Network (EEG+Facial Model) on CUDA GPU."""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.models.eeg_image_model import EEGFacialModel
from src.data.dataset import create_eeg_image_dataloaders
from src.data.image_preprocessing import build_and_cache_image_dataset
from src.data.real_data_loader import build_and_cache_real_dataset
from src.utils.device_utils import get_device, print_gpu_info, set_seed, log_memory_usage
from src.utils.metrics import to_valence, calculate_metrics, print_metrics_summary, plot_confusion_matrix, plot_training_curves


def train_epoch_eeg_image(model, loader, criterion, optimizer, device, scaler=None):
    criterion_eeg = nn.CrossEntropyLoss(label_smoothing=0.05)
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for eeg_x, image_x, labels in loader:
        eeg_x = eeg_x.to(device, non_blocking=True)
        image_x = image_x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(eeg_x, image_x)
                loss_mm = criterion(outputs["multimodal_logits"], labels)
                loss_ee = criterion_eeg(outputs["eeg_logits"], to_valence(labels))
                loss_im = criterion(outputs["image_logits"], labels)
                # Deep multi-task auxiliary supervision (higher aux weights for branch convergence)
                loss = loss_mm + 0.3 * loss_ee + 0.3 * loss_im

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(eeg_x, image_x)
            loss_mm = criterion(outputs["multimodal_logits"], labels)
            loss_ee = criterion_eeg(outputs["eeg_logits"], to_valence(labels))
            loss_im = criterion(outputs["image_logits"], labels)
            loss = loss_mm + 0.3 * loss_ee + 0.3 * loss_im
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(outputs["multimodal_logits"], dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(labels.detach().cpu().numpy())

    metrics = calculate_metrics(all_targets, all_preds)
    metrics["loss"] = total_loss / len(loader)
    return metrics


def evaluate_eeg_image(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for eeg_x, image_x, labels in loader:
            eeg_x = eeg_x.to(device, non_blocking=True)
            image_x = image_x.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(eeg_x, image_x)
            loss = criterion(outputs["multimodal_logits"], labels)

            total_loss += loss.item()
            preds = torch.argmax(outputs["multimodal_logits"], dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.detach().cpu().numpy())

    metrics = calculate_metrics(all_targets, all_preds)
    metrics["loss"] = total_loss / len(loader)
    return metrics, all_preds, all_targets


def _compute_class_weights(labels, num_classes=5, device=None):
    """Compute inverse-frequency class weights for imbalanced datasets."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)  # avoid div by zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes  # normalize so mean weight = 1
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_eeg_image(
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 0.0005,
    save_dir: str = "checkpoints"
):
    set_seed(42)
    device_info = print_gpu_info()
    device = get_device("cuda")
    print(f"Training EEG + Image on Device: {device}\n")

    # Load subject-independent dataset (EEG: cluster-grouped split)
    print("Loading subject-independent dataset (EEG: cluster-grouped split)...")
    from src.data.dataset import load_disjoint_dataloaders
    loaders = load_disjoint_dataloaders(modality="eeg_image", batch_size=batch_size)

    # Compute class weights from training labels for imbalanced dataset
    train_labels = loaders["train"].dataset.labels
    class_weights = _compute_class_weights(train_labels, num_classes=5, device=device)
    print(f"Class weights: {class_weights.cpu().numpy()}")

    # Initialize EEG+Facial Model
    model = EEGFacialModel(num_classes=5).to(device)
    print(f"Initialized EEG+Facial Model | Trainable Parameters: {model.count_parameters():,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-8)
    # Cosine annealing with linear warmup
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    warmup_epochs = min(5, epochs // 4)
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    best_val_acc = 0.0
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_eeg_image_model.pt")

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print("\n--- Commencing EEG+Facial Model GPU Training ---")
    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch_eeg_image(model, loaders["train"], criterion, optimizer, device, scaler)
        val_metrics, _, _ = evaluate_eeg_image(model, loaders["val"], criterion, device)

        # Linear warmup for first warmup_epochs, then cosine annealing
        if epoch <= warmup_epochs:
            warmup_factor = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = lr * warmup_factor
        else:
            cosine_scheduler.step()


        train_losses.append(train_metrics["loss"])
        val_losses.append(val_metrics["loss"])
        train_accs.append(train_metrics["accuracy"])
        val_accs.append(val_metrics["accuracy"])

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": best_val_acc,
            }, best_model_path)
            best_flag = " * [Best Saved]"
        else:
            best_flag = ""

        if epoch % 5 == 0 or epoch == epochs or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] "
                  f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}% | "
                  f"Val Acc: {val_metrics['accuracy']:.2f}% | Val F1: {val_metrics['f1_score']:.2f}%"
                  f"{best_flag}")

    # Plot and save training and validation curves
    os.makedirs("results", exist_ok=True)
    plot_training_curves(
        train_losses=train_losses,
        val_losses=val_losses,
        train_accs=train_accs,
        val_accs=val_accs,
        title="EEG+Facial Model Training Dynamics",
        save_path="results/eeg_image_training_curves.png"
    )

    # Load best checkpoint and evaluate on test set
    print(f"\nLoading best checkpoint from {best_model_path} for Test Set Evaluation...")
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics, test_preds, test_targets = evaluate_eeg_image(model, loaders["test"], criterion, device)
    print_metrics_summary("EEG+Facial Model Test Performance", test_metrics)

    # Plot and save confusion matrix
    emotion_classes = ["Calmness", "Happiness", "Neutral", "Sadness", "Anger"]
    plot_confusion_matrix(
        y_true=test_targets,
        y_pred=test_preds,
        classes=emotion_classes,
        title="EEG + Image Confusion Matrix",
        save_path="results/eeg_image_confusion_matrix.png"
    )
    log_memory_usage()
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EEG + Image multimodal model on CUDA GPU.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0005)
    args = parser.parse_args()

    train_eeg_image(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

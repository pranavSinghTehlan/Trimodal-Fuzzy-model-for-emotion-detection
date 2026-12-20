"""Training and Evaluation Pipeline for Tri-Modal Emotion Recognition with Reliability Matrix & Mamdani FIS (COG & COS).

Trains the renewed TriModalEmotionNet on CUDA GPU for 50 epochs, saving checkpoints and reconstructing all figures,
diagnostics, and facial images.
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.models.tri_modal_net import TriModalEmotionNet
from src.data.dataset import load_disjoint_dataloaders
from src.utils.device_utils import get_device, print_gpu_info, set_seed, log_memory_usage
from src.utils.metrics import (
    calculate_metrics,
    print_metrics_summary,
    plot_confusion_matrix,
    plot_training_curves,
    plot_model_comparison_bar
)
from src.utils.fuzzy_visualization import (
    plot_mamdani_fuzzy_system,
    reconstruct_and_save_face_images,
    plot_sample_multimodal_predictions
)


def train_epoch_tri_modal(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    all_preds_cog, all_preds_cos, all_targets = [], [], []

    for speech_x, eeg_x, image_x, labels in loader:
        speech_x = speech_x.to(device, non_blocking=True)
        eeg_x = eeg_x.to(device, non_blocking=True)
        image_x = image_x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                outputs = model(speech_x, eeg_x, image_x, labels=labels, return_reconstructions=True)
                loss_cog = criterion(outputs["logits_cog"], labels)
                loss_cos = criterion(outputs["logits_cos"], labels)
                loss_tm = criterion(outputs["tmnet_logits"], labels)
                loss_ei = criterion(outputs["eeg_image_logits"], labels)
                loss_recon = F.mse_loss(outputs["reconstructed_images"], image_x)

                loss_fused = F.nll_loss(torch.log(outputs["fused_probs"] + 1e-8), labels, weight=criterion.weight)
                # Fused decision + Mamdani (COG, COS) + both sub-models + reconstruction
                loss = loss_fused + 0.25 * (loss_cog + loss_cos) + 0.25 * (loss_tm + loss_ei) + 0.10 * loss_recon

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(speech_x, eeg_x, image_x, labels=labels, return_reconstructions=True)
            loss_cog = criterion(outputs["logits_cog"], labels)
            loss_cos = criterion(outputs["logits_cos"], labels)
            loss_tm = criterion(outputs["tmnet_logits"], labels)
            loss_ei = criterion(outputs["eeg_image_logits"], labels)
            loss_recon = F.mse_loss(outputs["reconstructed_images"], image_x)
            loss_fused = F.nll_loss(torch.log(outputs["fused_probs"] + 1e-8), labels, weight=criterion.weight)
            loss = loss_fused + 0.25 * (loss_cog + loss_cos) + 0.25 * (loss_tm + loss_ei) + 0.10 * loss_recon

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item()
        preds_cog = outputs["predictions_cog"].detach().cpu().numpy()
        preds_cos = outputs["predictions_cos"].detach().cpu().numpy()
        all_preds_cog.extend(preds_cog)
        all_preds_cos.extend(preds_cos)
        all_targets.extend(labels.detach().cpu().numpy())

    metrics_cog = calculate_metrics(all_targets, all_preds_cog)
    metrics_cos = calculate_metrics(all_targets, all_preds_cos)
    metrics_cog["loss"] = total_loss / len(loader)
    metrics_cog["accuracy_cos"] = metrics_cos["accuracy"]
    return metrics_cog


def evaluate_tri_modal(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds_cog, all_preds_cos, all_targets = [], [], []

    with torch.no_grad():
        for speech_x, eeg_x, image_x, labels in loader:
            speech_x = speech_x.to(device, non_blocking=True)
            eeg_x = eeg_x.to(device, non_blocking=True)
            image_x = image_x.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(speech_x, eeg_x, image_x, return_reconstructions=False)
            loss_cog = criterion(outputs["logits_cog"], labels)
            loss_cos = criterion(outputs["logits_cos"], labels)
            loss = 0.50 * loss_cog + 0.50 * loss_cos

            total_loss += loss.item()
            preds_cog = outputs["predictions_cog"].detach().cpu().numpy()
            preds_cos = outputs["predictions_cos"].detach().cpu().numpy()
            all_preds_cog.extend(preds_cog)
            all_preds_cos.extend(preds_cos)
            all_targets.extend(labels.detach().cpu().numpy())

    metrics_cog = calculate_metrics(all_targets, all_preds_cog)
    metrics_cos = calculate_metrics(all_targets, all_preds_cos)
    metrics_cog["loss"] = total_loss / len(loader)
    metrics_cog["accuracy_cos"] = metrics_cos["accuracy"]
    metrics_cog["f1_cos"] = metrics_cos["f1_score"]

    return metrics_cog, metrics_cos, all_preds_cog, all_preds_cos, all_targets


def _compute_class_weights(labels, num_classes=5, device=None):
    """Compute balanced inverse-frequency class weights."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_tri_modal(
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.0001,
    save_dir: str = "checkpoints"
):
    set_seed(42)
    device_info = print_gpu_info()
    device = get_device("cuda")
    print(f"Training Combined Tri-Modal (Reliability Matrix + Mamdani Dual FIS) on Device: {device}\n")

    # Load speaker/subject-independent dataset
    print("Loading speaker/subject-independent dataset (EEG: cluster-grouped split)...")
    loaders = load_disjoint_dataloaders(modality="tri_modal", batch_size=batch_size)

    # Compute class weights from training labels
    train_labels = loaders["train"].dataset.labels
    class_weights = _compute_class_weights(train_labels, num_classes=5, device=device)
    print(f"Class weights: {class_weights.cpu().numpy().round(3)}")

    # Initialize renewed TriModalEmotionNet with Reliability Matrix & Dual Mamdani FIS
    model = TriModalEmotionNet(
        speech_in_channels=1,
        eeg_input_dim=2548,
        image_in_channels=1,
        num_classes=5
    ).to(device)
    print(f"Initialized TriModalEmotionNet (Reliability Matrix + Mamdani Dual FIS) | Parameters: {model.count_parameters():,}")

    # Fit clean-data reference statistics for the signal-quality scores (unaugmented training set)
    from torch.utils.data import DataLoader
    from src.data.dataset import TriModalDataset
    tr = loaders["train"].dataset
    clean_train = TriModalDataset(tr.speech_features, tr.eeg_features, tr.image_features, tr.labels, augment=False)
    model.quality.fit(DataLoader(clean_train, batch_size=256), device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2, eps=1e-8)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    warmup_epochs = min(5, epochs // 4)
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    best_val_acc = 0.0
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_tri_modal_model.pt")

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    print(f"\n--- Commencing Combined Tri-Modal GPU Training for {epochs} Epochs ---")
    for epoch in range(1, epochs + 1):
        train_metrics = train_epoch_tri_modal(model, loaders["train"], criterion, optimizer, device, scaler)
        val_metrics_cog, val_metrics_cos, _, _, _ = evaluate_tri_modal(model, loaders["val"], criterion, device)

        # Warmup + Cosine Annealing
        if epoch <= warmup_epochs:
            warmup_factor = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = lr * warmup_factor
        else:
            cosine_scheduler.step()

        train_losses.append(train_metrics["loss"])
        val_losses.append(val_metrics_cog["loss"])
        train_accs.append(train_metrics["accuracy"])
        val_accs.append(val_metrics_cog["accuracy"])

        if val_metrics_cog["accuracy"] > best_val_acc:
            best_val_acc = val_metrics_cog["accuracy"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_accuracy": best_val_acc,
                "val_accuracy_cos": val_metrics_cos["accuracy"]
            }, best_model_path)
            best_flag = " * [Best Saved]"
        else:
            best_flag = ""

        print(f"Epoch [{epoch:02d}/{epochs:02d}] "
              f"Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.2f}% | "
              f"Val Acc (COG): {val_metrics_cog['accuracy']:.2f}% | Val Acc (COS): {val_metrics_cos['accuracy']:.2f}%"
              f"{best_flag}", flush=True)

    # =========================================================================
    # RECONSTRUCT ALL IMAGES AND PLOTS
    # =========================================================================
    print("\n" + "=" * 75)
    print("           RECONSTRUCTING ALL FIGURES, DIAGNOSTICS & FACIAL IMAGES")
    print("=" * 75)
    os.makedirs("results", exist_ok=True)
    emotion_classes = ["Calmness", "Happiness", "Neutral", "Sadness", "Anger"]

    # 1. Reconstruct Training & Validation Curves
    plot_training_curves(
        train_losses=train_losses,
        val_losses=val_losses,
        train_accs=train_accs,
        val_accs=val_accs,
        title="Tri-Modal (Reliability Matrix + Mamdani Dual FIS) 50-Epoch Dynamics",
        save_path="results/tri_modal_training_curves.png"
    )

    # 2. Load best checkpoint for Test Set Evaluation
    print(f"\nLoading best checkpoint from {best_model_path} for Test Set Evaluation...")
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_cog, test_cos, test_preds_cog, test_preds_cos, test_targets = evaluate_tri_modal(model, loaders["test"], criterion, device)
    print_metrics_summary("Mamdani COG (Center of Gravity) Final Test Performance", test_cog)
    print_metrics_summary("Mamdani COS (Center of Sums) Final Test Performance", test_cos)

    # 3. Reconstruct Confusion Matrices (COG and COS)
    plot_confusion_matrix(
        y_true=test_targets,
        y_pred=test_preds_cog,
        classes=emotion_classes,
        title="Mamdani COG (Center of Gravity) Confusion Matrix",
        save_path="results/tri_modal_confusion_matrix_cog.png"
    )
    plot_confusion_matrix(
        y_true=test_targets,
        y_pred=test_preds_cos,
        classes=emotion_classes,
        title="Mamdani COS (Center of Sums) Confusion Matrix",
        save_path="results/tri_modal_confusion_matrix_cos.png"
    )
    # Default confusion matrix
    plot_confusion_matrix(
        y_true=test_targets,
        y_pred=test_preds_cog,
        classes=emotion_classes,
        title="Combined Tri-Modal (Reliability Matrix + Mamdani FIS) Confusion Matrix",
        save_path="results/tri_modal_confusion_matrix.png"
    )

    # 4. Reconstruct Mamdani Fuzzy Inference System Architecture Diagram (Triangular MFs, COG vs COS)
    print("\nGenerating Mamdani Fuzzy Inference System Diagram (Triangular MFs & COG vs COS)...")
    plot_mamdani_fuzzy_system(
        mamdani_engine=model.mamdani_engine,
        sample_fused_prob=0.72,
        sample_class_idx=1,
        emotion_name="Happiness",
        save_path="results/mamdani_fuzzy_inference.png"
    )

    # 5. Reconstruct Facial Images (Original 48x48 vs Latent Decoded Faces)
    print("\nReconstructing Test Facial Images from Latent Feature Representations...")
    reconstruct_and_save_face_images(
        model=model,
        test_loader=loaders["test"],
        device=device,
        emotion_classes=emotion_classes,
        num_samples=10,
        save_path="results/reconstructed_face_images.png"
    )

    # 6. Reconstruct Sample Multimodal Predictions with Faces & Decision Fusion Bars
    print("\nGenerating Sample Multimodal Predictions with Reconstructed Faces (COG vs COS)...")
    plot_sample_multimodal_predictions(
        model=model,
        test_loader=loaders["test"],
        device=device,
        emotion_classes=emotion_classes,
        samples_per_class=1,
        save_path="results/reconstructed_sample_predictions.png"
    )

    # 7. The model comparison chart is produced from measured results by `python -m src.evaluate`

    print("\nAll images and diagnostic figures successfully reconstructed in results/ directory!")
    log_memory_usage()
    return test_cog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Combined Tri-Modal model with Reliability Matrix & Mamdani Dual FIS.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0001)
    args = parser.parse_args()

    train_tri_modal(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

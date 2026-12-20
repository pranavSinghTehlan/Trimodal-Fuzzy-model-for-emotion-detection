"""Training script for unimodal models (Speech CNN-BiLSTM and EEG BiGRU)."""

import os
import argparse
import yaml
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.models.speech_model import SpeechCNNBiLSTM
from src.models.eeg_model import EEGStackedBiGRU
from src.data.dataset import create_synthetic_multimodal_data, create_dataloaders
from src.utils.device_utils import get_device, print_gpu_info, set_seed
from src.utils.metrics import calculate_metrics, print_metrics_summary


def train_epoch_speech(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss = 0.0
    all_preds, all_targets = [], []
    
    for speech_x, _, labels in loader:
        speech_x, labels = speech_x.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        
        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda"):
                logits, _ = model(speech_x)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(speech_x)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(labels.detach().cpu().numpy())
        
    metrics = calculate_metrics(all_targets, all_preds)
    metrics["loss"] = total_loss / len(loader)
    return metrics


def eval_speech(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    
    with torch.no_grad():
        for speech_x, _, labels in loader:
            speech_x, labels = speech_x.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            logits, _ = model(speech_x)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.detach().cpu().numpy())
            
    metrics = calculate_metrics(all_targets, all_preds)
    metrics["loss"] = total_loss / len(loader)
    return metrics, all_preds, all_targets


def main():
    parser = argparse.ArgumentParser(description="Train unimodal baseline models.")
    parser.add_argument("--modality", type=str, default="speech", choices=["speech", "eeg"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    set_seed(42)
    print_gpu_info()
    device = get_device("cuda")
    print(f"Active Device: {device}")

    # Generate or load dataset
    print(f"\n--- Loading Real Data for {args.modality.upper()} Unimodal Training ---")
    from src.data.real_data_loader import build_and_cache_real_dataset
    sp_data, ee_data, labels = build_and_cache_real_dataset()
    if sp_data is None:
        sp_data, ee_data, labels = create_synthetic_multimodal_data(num_samples=1200)

    loaders = create_dataloaders(sp_data, ee_data, labels, batch_size=args.batch_size)

    if args.modality == "speech":
        model = SpeechCNNBiLSTM(num_classes=5).to(device)
    else:
        model = EEGStackedBiGRU(num_classes=5).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch_speech(model, loaders["train"], criterion, optimizer, device, scaler)
        val_metrics, _, _ = eval_speech(model, loaders["val"], criterion, device)
        scheduler.step(val_metrics["accuracy"])
        
        if val_metrics["accuracy"] > best_acc:
            best_acc = val_metrics["accuracy"]
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), f"checkpoints/best_{args.modality}_model.pt")
            
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch [{epoch:02d}/{args.epochs:02d}] "
                  f"Train Acc: {train_metrics['accuracy']:.2f}% | Val Acc: {val_metrics['accuracy']:.2f}% | "
                  f"Val F1: {val_metrics['f1_score']:.2f}% | Best Val: {best_acc:.2f}%")

    # Final test evaluation
    test_metrics, _, _ = eval_speech(model, loaders["test"], criterion, device)
    print_metrics_summary(f"Final Test Evaluation: {args.modality.upper()} Model", test_metrics)


if __name__ == "__main__":
    main()

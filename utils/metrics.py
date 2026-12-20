"""Evaluation metrics and confusion matrix plotting utilities."""

import os
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import torch
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


# EEG carries valence only: Calmness, Happiness -> POSITIVE | Neutral -> NEUTRAL | Sadness, Anger -> NEGATIVE
VALENCE_MAP = torch.tensor([0, 0, 1, 2, 2])


def to_valence(labels: torch.Tensor) -> torch.Tensor:
    return VALENCE_MAP.to(labels.device)[labels]

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "weighted"
) -> Dict[str, float]:
    """
    Calculate classification metrics: Accuracy, Precision, Recall, and F1-score.
    
    Args:
        y_true: Ground truth labels (1D array)
        y_pred: Predicted labels (1D array)
        average: Averaging method ('weighted', 'macro', 'micro')
        
    Returns:
        Dict containing accuracy, precision, recall, and f1_score in percentage (%)
    """
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, average=average, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, average=average, zero_division=0) * 100.0
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0) * 100.0
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0
    per_class = f1_score(y_true, y_pred, labels=list(range(5)), average=None, zero_division=0) * 100.0

    return {
        "accuracy": round(acc, 2),
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1_score": round(f1, 2),
        "macro_f1": round(macro_f1, 2),
        "per_class_f1": [round(float(v), 2) for v in per_class]
    }


def print_metrics_summary(title: str, metrics: Dict[str, float]) -> None:
    """Print nicely formatted metric summary table."""
    print("\n" + "=" * 50)
    print(f"  {title}")
    print("=" * 50)
    print(f"  Accuracy:   {metrics['accuracy']:.2f}%")
    print(f"  Precision:  {metrics['precision']:.2f}%")
    print(f"  Recall:     {metrics['recall']:.2f}%")
    print(f"  F1 Score:   {metrics['f1_score']:.2f}%")
    print("=" * 50 + "\n")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    normalize: bool = True
) -> np.ndarray:
    """
    Generate and optionally save a confusion matrix plot.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        classes: List of class names
        title: Plot title
        save_path: Filepath to save the plot image
        normalize: If True, values are percentages
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm_display = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9) * 100.0
        fmt = ".1f"
    else:
        cm_display = cm
        fmt = "d"

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True
    )
    plt.title(title, fontsize=14, pad=15)
    plt.ylabel("True Emotion", fontsize=12)
    plt.xlabel("Predicted Emotion", fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Confusion matrix saved to {save_path}")
        plt.close()
    else:
        plt.show()

    return cm


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    train_accs: List[float],
    val_accs: List[float],
    title: str = "Training and Validation Curves",
    save_path: Optional[str] = None
) -> None:
    """
    Plot training and validation Loss and Accuracy over epochs.
    
    Args:
        train_losses: List of training loss per epoch
        val_losses: List of validation loss per epoch
        train_accs: List of training accuracy (%) per epoch
        val_accs: List of validation accuracy (%) per epoch
        title: Overall figure title
        save_path: Destination path to save the plot image
    """
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Loss Curve
    ax1.plot(epochs, train_losses, 'o-', color='#1f77b4', linewidth=2, label='Train Loss')
    ax1.plot(epochs, val_losses, 's--', color='#ff7f0e', linewidth=2, label='Val Loss')
    ax1.set_title(f"{title} - Loss", fontsize=13, fontweight='bold')
    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Cross Entropy Loss", fontsize=11)
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # 2. Accuracy Curve
    ax2.plot(epochs, train_accs, 'o-', color='#2ca02c', linewidth=2, label='Train Accuracy (%)')
    ax2.plot(epochs, val_accs, 's--', color='#d62728', linewidth=2, label='Val Accuracy (%)')
    ax2.set_title(f"{title} - Accuracy", fontsize=13, fontweight='bold')
    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.legend(loc='lower right', frameon=True)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"Training curves saved to {save_path}")
        plt.close()
    else:
        plt.show()


def plot_model_comparison_bar(
    models_metrics: Dict[str, Dict[str, float]],
    title: str = "Multimodal Architecture Performance Comparison",
    save_path: Optional[str] = "results/multimodal_comparison_chart.png"
) -> None:
    """
    Generate grouped bar chart comparing Accuracy, Precision, Recall, and F1 across models.
    Places the legend horizontally above the plot area to prevent overlap with bars.
    
    Args:
        models_metrics: Dict mapping model_name -> metrics_dict
        title: Figure title
        save_path: Filepath to save plot
    """
    model_names = list(models_metrics.keys())
    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]
    
    x = np.arange(len(model_names))
    width = 0.18
    palette = ['#2563eb', '#0284c7', '#059669', '#ea580c']
    
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_axisbelow(True)
    
    for i, (m_key, m_label) in enumerate(zip(metric_keys, metric_labels)):
        values = [models_metrics[m].get(m_key, 0.0) for m in model_names]
        bars = ax.bar(x + (i - 1.5) * width, values, width, label=m_label, 
                      color=palette[i % len(palette)], edgecolor='white', linewidth=0.8)
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f"{height:.1f}%",
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 4),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=8.5, fontweight='bold',
                            color='#1e293b')
                            
    ax.set_ylabel("Score (%)", fontsize=12, fontweight='semibold')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=32)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11, fontweight='semibold')
    ax.set_ylim(0, 106)
    
    # Place legend horizontally outside/above the plot area to completely avoid overlapping the bars
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01),
              ncol=4, frameon=True, facecolor='#f8fafc', edgecolor='#cbd5e1',
              fontsize=10, framealpha=0.95, columnspacing=1.8, handletextpad=0.5)
              
    ax.grid(axis='y', linestyle='--', alpha=0.5, color='#cbd5e1')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#94a3b8')
    ax.spines['bottom'].set_color('#94a3b8')
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison chart saved to {save_path}")
        plt.close()
    else:
        plt.show()


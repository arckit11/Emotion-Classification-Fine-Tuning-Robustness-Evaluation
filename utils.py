"""
Shared utility functions for metrics computation, plotting, and I/O.
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

import config


def compute_metrics_from_predictions(y_true, y_pred):
    """Compute comprehensive metrics from true and predicted labels."""
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(config.NUM_LABELS))
    )

    per_class = {}
    for i, name in enumerate(config.LABEL_NAMES):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1_per_class[i]),
            "support": int(support[i]),
        }

    return {
        "accuracy": float(accuracy),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
    }


def compute_metrics_for_trainer(eval_pred):
    """Metric computation function for HuggingFace Trainer."""
    predictions, labels = eval_pred
    preds = np.argmax(predictions, axis=-1)
    accuracy = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    f1_weighted = f1_score(labels, preds, average="weighted")
    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_LABELS)))
    cm_normalized = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Raw counts
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=config.LABEL_NAMES,
        yticklabels=config.LABEL_NAMES,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    # Normalized
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=config.LABEL_NAMES,
        yticklabels=config.LABEL_NAMES,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} (Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Utils] Saved confusion matrix → {save_path}")
    plt.close()


def plot_training_history(log_history, save_path=None):
    """Plot training and validation loss/metrics over epochs."""
    train_loss = []
    eval_loss = []
    eval_f1 = []
    epochs_train = []
    epochs_eval = []

    for entry in log_history:
        if "loss" in entry and "epoch" in entry:
            train_loss.append(entry["loss"])
            epochs_train.append(entry["epoch"])
        if "eval_loss" in entry and "epoch" in entry:
            eval_loss.append(entry["eval_loss"])
            eval_f1.append(entry.get("eval_f1_macro", 0))
            epochs_eval.append(entry["epoch"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    if train_loss:
        axes[0].plot(epochs_train, train_loss, "b-o", label="Train Loss", markersize=3)
    if eval_loss:
        axes[0].plot(epochs_eval, eval_loss, "r-s", label="Val Loss", markersize=4)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # F1
    if eval_f1:
        axes[1].plot(epochs_eval, eval_f1, "g-^", label="Val F1 (Macro)", markersize=5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("Validation F1 (Macro)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Utils] Saved training history → {save_path}")
    plt.close()


def save_json(data, path):
    """Save dictionary as formatted JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[Utils] Saved → {path}")


def load_json(path):
    """Load JSON file."""
    with open(path, "r") as f:
        return json.load(f)


def print_metrics(metrics, title="Evaluation Results"):
    """Pretty-print metrics dictionary."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"  Accuracy:    {metrics['accuracy']:.4f}")
    print(f"  F1 (Macro):  {metrics['f1_macro']:.4f}")
    print(f"  F1 (Weight): {metrics['f1_weighted']:.4f}")
    print(f"\n  Per-Class Breakdown:")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print(f"  {'-'*52}")
    for name, vals in metrics["per_class"].items():
        print(
            f"  {name:<12} {vals['precision']:>10.4f} {vals['recall']:>10.4f} "
            f"{vals['f1']:>10.4f} {vals['support']:>10d}"
        )
    print(f"{'='*60}\n")

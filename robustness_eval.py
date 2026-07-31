"""
Robustness evaluation harness.
Applies each perturbation type to the test set and measures
accuracy degradation vs. clean performance.
"""

import os
import time
import numpy as np
from transformers import AutoTokenizer

import config
import utils
from evaluate import load_finetuned_model, predict_texts
from data_loader import get_raw_texts_and_labels
from perturbations import apply_perturbation, PERTURBATION_REGISTRY


def run_robustness_evaluation():
    """
    Full robustness evaluation pipeline:
    1. Load fine-tuned model
    2. Get clean test accuracy as reference
    3. Apply each perturbation to test set
    4. Measure accuracy/F1 drop for each perturbation
    5. Generate comparison plots and reports
    """
    print("=" * 60)
    print("  ROBUSTNESS EVALUATION HARNESS")
    print("=" * 60)

    # Load model and tokenizer
    model = load_finetuned_model()
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)

    # Load raw test texts and labels
    texts, labels = get_raw_texts_and_labels(split="test")
    labels = np.array(labels)

    # First: get clean baseline on raw texts
    print(f"\n[Robustness] Evaluating on clean test set ({len(texts)} samples)...")
    clean_preds = predict_texts(model, tokenizer, texts)
    clean_metrics = utils.compute_metrics_from_predictions(labels, clean_preds)
    utils.print_metrics(clean_metrics, title="Clean Test (Reference)")

    # Evaluate each perturbation
    all_results = {
        "clean": {
            "metrics": clean_metrics,
            "accuracy_drop": 0.0,
            "f1_drop": 0.0,
        }
    }

    for perturb_name in config.PERTURBATION_TYPES:
        print(f"\n{'─'*50}")
        print(f"[Robustness] Applying perturbation: {perturb_name}")
        print(f"{'─'*50}")

        # Apply perturbation
        start_time = time.time()
        perturbed_texts = apply_perturbation(
            texts,
            perturb_name,
            intensity=config.PERTURBATION_INTENSITY,
            seed=config.SEED,
        )
        perturb_time = time.time() - start_time

        # Show examples
        print(f"  Time to perturb: {perturb_time:.1f}s")
        print(f"  Examples:")
        for i in range(min(3, len(texts))):
            print(f"    Original:  {texts[i][:80]}")
            print(f"    Perturbed: {perturbed_texts[i][:80]}")
            print()

        # Run inference on perturbed texts
        perturbed_preds = predict_texts(model, tokenizer, perturbed_texts)
        perturbed_metrics = utils.compute_metrics_from_predictions(labels, perturbed_preds)

        # Calculate degradation
        acc_drop = clean_metrics["accuracy"] - perturbed_metrics["accuracy"]
        f1_drop = clean_metrics["f1_macro"] - perturbed_metrics["f1_macro"]

        all_results[perturb_name] = {
            "metrics": perturbed_metrics,
            "accuracy_drop": float(acc_drop),
            "f1_drop": float(f1_drop),
            "perturb_time_seconds": float(perturb_time),
        }

        print(f"  Accuracy: {perturbed_metrics['accuracy']:.4f} "
              f"(Δ = {acc_drop:+.4f})")
        print(f"  F1 Macro: {perturbed_metrics['f1_macro']:.4f} "
              f"(Δ = {f1_drop:+.4f})")

    # ─── Generate Plots ───
    _plot_robustness_comparison(all_results)
    _plot_robustness_heatmap(all_results)
    _plot_accuracy_drop_waterfall(all_results)

    # Save full results
    save_path = os.path.join(config.REPORTS_DIR, "robustness_results.json")
    utils.save_json(all_results, save_path)

    # Print summary table
    _print_summary_table(all_results)

    return all_results


def _plot_robustness_comparison(results):
    """Bar chart comparing accuracy and F1 across perturbation types."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    names = list(results.keys())
    accuracies = [results[n]["metrics"]["accuracy"] for n in names]
    f1_scores = [results[n]["metrics"]["f1_macro"] for n in names]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy",
                   color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width / 2, f1_scores, width, label="F1 (Macro)",
                   color="#DD8452", alpha=0.85)

    # Add value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Perturbation Type")
    ax.set_ylabel("Score")
    ax.set_title("Model Robustness: Accuracy & F1 Under Perturbations")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "robustness_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[Robustness] Saved comparison plot → {save_path}")


def _plot_robustness_heatmap(results):
    """Heatmap of per-class F1 under each perturbation."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    data = {}
    for perturb_name, res in results.items():
        data[perturb_name] = {
            cls: res["metrics"]["per_class"][cls]["f1"]
            for cls in config.LABEL_NAMES
        }

    df = pd.DataFrame(data).T
    df.columns = config.LABEL_NAMES

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        df, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
        linewidths=0.5, ax=ax,
    )
    ax.set_title("Per-Class F1 Score Under Each Perturbation")
    ax.set_xlabel("Emotion Class")
    ax.set_ylabel("Perturbation Type")

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "robustness_heatmap.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Robustness] Saved heatmap → {save_path}")


def _plot_accuracy_drop_waterfall(results):
    """Waterfall chart showing accuracy drop per perturbation."""
    import matplotlib.pyplot as plt

    # Exclude 'clean' from drops
    perturb_names = [n for n in results.keys() if n != "clean"]
    drops = [results[n]["accuracy_drop"] for n in perturb_names]

    # Sort by drop magnitude
    sorted_pairs = sorted(zip(perturb_names, drops), key=lambda x: x[1], reverse=True)
    names_sorted = [p[0] for p in sorted_pairs]
    drops_sorted = [p[1] for p in sorted_pairs]

    colors = ["#e74c3c" if d > 0.05 else "#f39c12" if d > 0.02 else "#2ecc71"
              for d in drops_sorted]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names_sorted, drops_sorted, color=colors, edgecolor="white")

    for bar, drop in zip(bars, drops_sorted):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{drop:+.4f}", va="center", fontsize=9)

    ax.set_xlabel("Accuracy Drop (Clean − Perturbed)")
    ax.set_title("Accuracy Degradation by Perturbation Type")
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "accuracy_drop_waterfall.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Robustness] Saved waterfall → {save_path}")


def _print_summary_table(results):
    """Print a formatted summary table."""
    print(f"\n{'='*70}")
    print(f"  ROBUSTNESS EVALUATION SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Perturbation':<20} {'Accuracy':>10} {'F1 Macro':>10} "
          f"{'Acc Drop':>10} {'F1 Drop':>10}")
    print(f"  {'─'*60}")

    for name, res in results.items():
        m = res["metrics"]
        print(f"  {name:<20} {m['accuracy']:>10.4f} {m['f1_macro']:>10.4f} "
              f"{res['accuracy_drop']:>+10.4f} {res['f1_drop']:>+10.4f}")

    print(f"{'='*70}")

    # Identify worst perturbation
    worst = max(
        [(n, r) for n, r in results.items() if n != "clean"],
        key=lambda x: x[1]["accuracy_drop"],
    )
    print(f"\n  ⚠ Worst perturbation: {worst[0]} "
          f"(accuracy drop: {worst[1]['accuracy_drop']:+.4f})")


if __name__ == "__main__":
    run_robustness_evaluation()

"""
Comparative analysis: Original vs Robust model.
Generates side-by-side visualizations that demonstrate the
diagnose → hypothesize → fix → re-measure loop.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd

import config
import utils


def load_comparison_data():
    """Load results for both original and robust models."""
    data = {}

    # Original model results
    orig_clean_path = os.path.join(config.REPORTS_DIR, "clean_eval_results.json")
    orig_robust_path = os.path.join(config.REPORTS_DIR, "robustness_results.json")

    if os.path.exists(orig_clean_path):
        data["original_clean"] = utils.load_json(orig_clean_path)
    if os.path.exists(orig_robust_path):
        data["original_robustness"] = utils.load_json(orig_robust_path)

    # Robust model results
    robust_clean_path = os.path.join(config.REPORTS_DIR, "robust_clean_eval_results.json")
    robust_robust_path = os.path.join(config.REPORTS_DIR, "robust_robustness_results.json")

    if os.path.exists(robust_clean_path):
        data["robust_clean"] = utils.load_json(robust_clean_path)
    if os.path.exists(robust_robust_path):
        data["robust_robustness"] = utils.load_json(robust_robust_path)

    return data


def plot_side_by_side_robustness(data):
    """
    Side-by-side grouped bar chart: Original vs Robust accuracy
    under each perturbation type.
    """
    orig = data["original_robustness"]
    robust = data["robust_robustness"]

    perturb_names = ["clean"] + config.PERTURBATION_TYPES
    orig_accs = [orig[n]["metrics"]["accuracy"] for n in perturb_names]
    robust_accs = [robust[n]["metrics"]["accuracy"] for n in perturb_names]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(perturb_names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, orig_accs, width, label="Original Model",
                   color="#e74c3c", alpha=0.8, edgecolor="white")
    bars2 = ax.bar(x + width / 2, robust_accs, width, label="Robust Model",
                   color="#2ecc71", alpha=0.8, edgecolor="white")

    # Value labels
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7,
                color="#c0392b", fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7,
                color="#27ae60", fontweight="bold")

    ax.set_xlabel("Perturbation Type", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Original vs Robust Model: Accuracy Under Perturbations", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(perturb_names, rotation=30, ha="right", fontsize=9)
    ax.legend(fontsize=11, loc="lower left")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "original_vs_robust_accuracy.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Compare] Saved side-by-side → {save_path}")


def plot_improvement_waterfall(data):
    """
    Waterfall chart showing how much accuracy drop shrank
    for each perturbation type (improvement = original_drop − robust_drop).
    """
    orig = data["original_robustness"]
    robust = data["robust_robustness"]

    perturb_names = [n for n in config.PERTURBATION_TYPES if n != "clean"]

    improvements = []
    orig_drops = []
    robust_drops = []
    for name in perturb_names:
        od = orig[name]["accuracy_drop"]
        rd = robust[name]["accuracy_drop"]
        improvements.append(od - rd)  # Positive = improvement
        orig_drops.append(od)
        robust_drops.append(rd)

    # Sort by improvement (biggest first)
    sorted_data = sorted(
        zip(perturb_names, improvements, orig_drops, robust_drops),
        key=lambda x: x[1], reverse=True
    )

    names_s = [d[0] for d in sorted_data]
    impr_s = [d[1] for d in sorted_data]
    orig_d_s = [d[2] for d in sorted_data]
    robust_d_s = [d[3] for d in sorted_data]

    colors = ["#27ae60" if i > 0.01 else "#f39c12" if i > 0 else "#e74c3c"
              for i in impr_s]

    fig, ax = plt.subplots(figsize=(12, 5))

    # Plot original drops as light background bars
    bars_bg = ax.barh(names_s, orig_d_s, color="#e74c3c", alpha=0.25,
                       edgecolor="none", label="Original Drop")
    # Plot robust drops as foreground bars
    bars_fg = ax.barh(names_s, robust_d_s, color="#2ecc71", alpha=0.7,
                       edgecolor="white", label="Robust Drop")

    # Annotate improvements
    for i, (name, impr, od, rd) in enumerate(zip(names_s, impr_s, orig_d_s, robust_d_s)):
        if impr > 0.001:
            ax.annotate(
                f"↓{impr:.3f}",
                xy=(od, i), xytext=(od + 0.01, i),
                fontsize=9, fontweight="bold", color="#27ae60",
                va="center",
            )
        ax.text(rd / 2, i, f"{rd:.3f}", ha="center", va="center",
                fontsize=8, color="white", fontweight="bold")

    ax.set_xlabel("Accuracy Drop (lower is better)", fontsize=11)
    ax.set_title("Accuracy Drop Reduction: Original → Robust Model", fontsize=13)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "improvement_waterfall.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Compare] Saved improvement waterfall → {save_path}")


def plot_clean_accuracy_comparison(data):
    """Compare clean accuracy between original and robust models."""
    orig = data["original_clean"]["metrics"]
    robust = data["robust_clean"]["metrics"]

    categories = ["Accuracy", "F1 (Macro)", "F1 (Weighted)"]
    orig_vals = [orig["accuracy"], orig["f1_macro"], orig["f1_weighted"]]
    robust_vals = [robust["accuracy"], robust["f1_macro"], robust["f1_weighted"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(x - width / 2, orig_vals, width, label="Original Model",
                   color="#3498db", alpha=0.8)
    bars2 = ax.bar(x + width / 2, robust_vals, width, label="Robust Model",
                   color="#2ecc71", alpha=0.8)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", fontsize=10, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", fontsize=10, fontweight="bold")

    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Clean Test Performance: Original vs Robust Model", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "clean_accuracy_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Compare] Saved clean comparison → {save_path}")


def plot_dual_heatmap(data):
    """Two-panel heatmap: per-class F1 for original vs robust under all perturbations."""
    orig = data["original_robustness"]
    robust = data["robust_robustness"]

    perturb_names = ["clean"] + config.PERTURBATION_TYPES

    # Build DataFrames
    orig_data = {}
    robust_data = {}
    for pname in perturb_names:
        orig_data[pname] = {cls: orig[pname]["metrics"]["per_class"][cls]["f1"]
                            for cls in config.LABEL_NAMES}
        robust_data[pname] = {cls: robust[pname]["metrics"]["per_class"][cls]["f1"]
                              for cls in config.LABEL_NAMES}

    df_orig = pd.DataFrame(orig_data).T
    df_robust = pd.DataFrame(robust_data).T

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

    sns.heatmap(df_orig, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
                linewidths=0.5, ax=axes[0])
    axes[0].set_title("Original Model — Per-Class F1", fontsize=12)
    axes[0].set_xlabel("Emotion Class")
    axes[0].set_ylabel("Perturbation Type")

    sns.heatmap(df_robust, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
                linewidths=0.5, ax=axes[1])
    axes[1].set_title("Robust Model — Per-Class F1", fontsize=12)
    axes[1].set_xlabel("Emotion Class")

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "dual_heatmap_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Compare] Saved dual heatmap → {save_path}")


def print_comparison_table(data):
    """Print a comprehensive comparison table."""
    orig = data["original_robustness"]
    robust = data["robust_robustness"]

    perturb_names = ["clean"] + config.PERTURBATION_TYPES

    print(f"\n{'='*90}")
    print(f"  ORIGINAL vs ROBUST MODEL — FULL COMPARISON")
    print(f"{'='*90}")
    print(f"  {'Perturbation':<20} {'Orig Acc':>10} {'Robust Acc':>10} "
          f"{'Orig Drop':>10} {'Robust Drop':>10} {'Improvement':>12}")
    print(f"  {'─'*72}")

    for name in perturb_names:
        oa = orig[name]["metrics"]["accuracy"]
        ra = robust[name]["metrics"]["accuracy"]
        od = orig[name]["accuracy_drop"]
        rd = robust[name]["accuracy_drop"]
        improvement = od - rd

        indicator = ""
        if name != "clean":
            if improvement > 0.03:
                indicator = " ✅"
            elif improvement > 0.01:
                indicator = " 🟡"
            elif improvement < -0.01:
                indicator = " ⚠️"

        print(f"  {name:<20} {oa:>10.4f} {ra:>10.4f} "
              f"{od:>+10.4f} {rd:>+10.4f} {improvement:>+12.4f}{indicator}")

    print(f"{'='*90}")

    # Summary stats
    targeted = config.AUGMENTATION_PERTURBATIONS
    orig_avg_drop = np.mean([orig[n]["accuracy_drop"] for n in targeted])
    robust_avg_drop = np.mean([robust[n]["accuracy_drop"] for n in targeted])
    relative_improvement = (orig_avg_drop - robust_avg_drop) / orig_avg_drop * 100

    print(f"\n  📊 Targeted perturbations ({', '.join(targeted)}):")
    print(f"     Original avg accuracy drop: {orig_avg_drop:+.4f}")
    print(f"     Robust avg accuracy drop:   {robust_avg_drop:+.4f}")
    print(f"     Relative improvement:       {relative_improvement:.1f}%")

    # Clean accuracy delta
    orig_clean = orig["clean"]["metrics"]["accuracy"]
    robust_clean = robust["clean"]["metrics"]["accuracy"]
    delta = robust_clean - orig_clean
    print(f"\n  🎯 Clean accuracy: Original {orig_clean:.4f} → Robust {robust_clean:.4f} "
          f"(Δ = {delta:+.4f})")


def generate_comparison_report(data):
    """Generate and save a comprehensive JSON comparison report."""
    orig = data["original_robustness"]
    robust = data["robust_robustness"]

    report = {
        "clean_accuracy": {
            "original": orig["clean"]["metrics"]["accuracy"],
            "robust": robust["clean"]["metrics"]["accuracy"],
            "delta": robust["clean"]["metrics"]["accuracy"] - orig["clean"]["metrics"]["accuracy"],
        },
        "clean_f1_macro": {
            "original": orig["clean"]["metrics"]["f1_macro"],
            "robust": robust["clean"]["metrics"]["f1_macro"],
            "delta": robust["clean"]["metrics"]["f1_macro"] - orig["clean"]["metrics"]["f1_macro"],
        },
        "perturbation_comparison": {},
    }

    for name in config.PERTURBATION_TYPES:
        od = orig[name]["accuracy_drop"]
        rd = robust[name]["accuracy_drop"]
        report["perturbation_comparison"][name] = {
            "original_accuracy": orig[name]["metrics"]["accuracy"],
            "robust_accuracy": robust[name]["metrics"]["accuracy"],
            "original_accuracy_drop": od,
            "robust_accuracy_drop": rd,
            "drop_reduction": od - rd,
            "targeted": name in config.AUGMENTATION_PERTURBATIONS,
        }

    # Summary
    targeted = config.AUGMENTATION_PERTURBATIONS
    orig_avg = np.mean([orig[n]["accuracy_drop"] for n in targeted])
    robust_avg = np.mean([robust[n]["accuracy_drop"] for n in targeted])

    report["summary"] = {
        "targeted_perturbations": targeted,
        "original_avg_drop": float(orig_avg),
        "robust_avg_drop": float(robust_avg),
        "relative_improvement_pct": float((orig_avg - robust_avg) / orig_avg * 100) if orig_avg > 0 else 0,
        "clean_accuracy_preserved": abs(report["clean_accuracy"]["delta"]) < 0.03,
    }

    save_path = os.path.join(config.REPORTS_DIR, "comparison_report.json")
    utils.save_json(report, save_path)

    return report


def run_comparison():
    """Run the full comparative analysis."""
    print("=" * 60)
    print("  COMPARATIVE ANALYSIS: ORIGINAL vs ROBUST")
    print("=" * 60)

    data = load_comparison_data()

    required = ["original_robustness", "robust_robustness",
                 "original_clean", "robust_clean"]
    missing = [k for k in required if k not in data]
    if missing:
        print(f"[Compare] Missing results: {missing}")
        print("[Compare] Run the original and robust pipelines first.")
        return

    plot_side_by_side_robustness(data)
    plot_improvement_waterfall(data)
    plot_clean_accuracy_comparison(data)
    plot_dual_heatmap(data)
    print_comparison_table(data)
    report = generate_comparison_report(data)

    print(f"\n[Compare] All comparison plots saved to: {config.PLOTS_DIR}")
    print(f"[Compare] Comparison report saved to: {config.REPORTS_DIR}")

    return data, report


if __name__ == "__main__":
    run_comparison()

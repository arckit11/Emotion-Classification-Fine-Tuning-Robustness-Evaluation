"""
Analysis script: loads all results and generates final comparison
plots, failure analysis, and the project summary.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd

import config
import utils


def load_all_results():
    """Load baseline, clean eval, and robustness results."""
    results = {}

    # Baseline
    baseline_path = os.path.join(config.REPORTS_DIR, "baseline_results.json")
    if os.path.exists(baseline_path):
        results["baseline"] = utils.load_json(baseline_path)

    # Clean eval
    clean_path = os.path.join(config.REPORTS_DIR, "clean_eval_results.json")
    if os.path.exists(clean_path):
        results["clean_eval"] = utils.load_json(clean_path)

    # Robustness
    robust_path = os.path.join(config.REPORTS_DIR, "robustness_results.json")
    if os.path.exists(robust_path):
        results["robustness"] = utils.load_json(robust_path)

    # Training meta
    meta_path = os.path.join(config.REPORTS_DIR, "training_meta.json")
    if os.path.exists(meta_path):
        results["training_meta"] = utils.load_json(meta_path)

    return results


def plot_base_vs_finetuned(results):
    """Compare baseline (random head) vs fine-tuned model."""
    if "baseline" not in results or "clean_eval" not in results:
        print("[Analysis] Missing baseline or clean eval results, skipping comparison.")
        return

    baseline = results["baseline"]["metrics"]
    finetuned = results["clean_eval"]["metrics"]

    categories = ["Accuracy", "F1 (Macro)", "F1 (Weighted)"]
    base_vals = [baseline["accuracy"], baseline["f1_macro"], baseline["f1_weighted"]]
    ft_vals = [finetuned["accuracy"], finetuned["f1_macro"], finetuned["f1_weighted"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(x - width / 2, base_vals, width, label="Baseline (Random Head)",
                   color="#e74c3c", alpha=0.8)
    bars2 = ax.bar(x + width / 2, ft_vals, width, label="LoRA Fine-Tuned",
                   color="#2ecc71", alpha=0.8)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=11, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=11, fontweight="bold")

    ax.set_ylabel("Score")
    ax.set_title("Baseline vs LoRA Fine-Tuned: Performance Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "base_vs_finetuned.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Saved base vs fine-tuned → {save_path}")


def plot_per_class_comparison(results):
    """Per-class F1 comparison: baseline vs fine-tuned."""
    if "baseline" not in results or "clean_eval" not in results:
        return

    baseline_pc = results["baseline"]["metrics"]["per_class"]
    finetuned_pc = results["clean_eval"]["metrics"]["per_class"]

    classes = config.LABEL_NAMES
    base_f1 = [baseline_pc[c]["f1"] for c in classes]
    ft_f1 = [finetuned_pc[c]["f1"] for c in classes]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(classes))
    width = 0.35

    ax.bar(x - width / 2, base_f1, width, label="Baseline", color="#e74c3c", alpha=0.8)
    ax.bar(x + width / 2, ft_f1, width, label="LoRA Fine-Tuned", color="#2ecc71", alpha=0.8)

    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1: Baseline vs Fine-Tuned")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in classes], fontsize=11)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "per_class_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Saved per-class comparison → {save_path}")


def plot_full_robustness_overview(results):
    """
    Comprehensive overview: clean accuracy as reference line,
    with bars for each perturbation type.
    """
    if "robustness" not in results:
        print("[Analysis] No robustness results found, skipping.")
        return

    robust = results["robustness"]
    clean_acc = robust["clean"]["metrics"]["accuracy"]

    # Get perturbation results (exclude 'clean')
    perturb_names = [n for n in robust.keys() if n != "clean"]
    accs = [robust[n]["metrics"]["accuracy"] for n in perturb_names]
    drops = [robust[n]["accuracy_drop"] for n in perturb_names]

    # Sort by accuracy (worst first)
    sorted_data = sorted(zip(perturb_names, accs, drops), key=lambda x: x[1])
    names_s = [d[0] for d in sorted_data]
    accs_s = [d[1] for d in sorted_data]
    drops_s = [d[2] for d in sorted_data]

    # Color by severity
    colors = []
    for d in drops_s:
        if d > 0.10:
            colors.append("#c0392b")  # Severe
        elif d > 0.05:
            colors.append("#e74c3c")  # High
        elif d > 0.02:
            colors.append("#f39c12")  # Moderate
        else:
            colors.append("#27ae60")  # Low

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(names_s)), accs_s, color=colors, edgecolor="white",
                  linewidth=1.2, alpha=0.85)

    # Reference line
    ax.axhline(y=clean_acc, color="#3498db", linestyle="--", linewidth=2,
               label=f"Clean Accuracy ({clean_acc:.3f})")

    # Annotate drops
    for i, (bar, drop) in enumerate(zip(bars, drops_s)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.015,
                f"↓{drop:.3f}", ha="center", va="top", fontsize=8,
                fontweight="bold", color="white")

    ax.set_xticks(range(len(names_s)))
    ax.set_xticklabels(names_s, rotation=35, ha="right", fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Robustness Overview: Model Accuracy Under Perturbations", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)

    # Legend with severity colors
    legend_patches = [
        mpatches.Patch(color="#c0392b", label="Severe (>10% drop)"),
        mpatches.Patch(color="#e74c3c", label="High (5-10% drop)"),
        mpatches.Patch(color="#f39c12", label="Moderate (2-5% drop)"),
        mpatches.Patch(color="#27ae60", label="Low (<2% drop)"),
    ]
    ax.legend(handles=[ax.get_lines()[0]] + legend_patches, loc="lower left", fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(config.PLOTS_DIR, "robustness_overview.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Analysis] Saved robustness overview → {save_path}")


def generate_failure_analysis(results):
    """
    Analyze which perturbation types cause the most damage and why.
    Writes a detailed failure analysis report.
    """
    if "robustness" not in results:
        return {}

    robust = results["robustness"]
    clean_metrics = robust["clean"]["metrics"]

    analysis = {
        "clean_accuracy": clean_metrics["accuracy"],
        "clean_f1_macro": clean_metrics["f1_macro"],
        "perturbation_ranking": [],
        "per_class_vulnerabilities": {},
    }

    # Rank perturbations by damage
    perturb_data = []
    for name in config.PERTURBATION_TYPES:
        if name in robust:
            perturb_data.append({
                "name": name,
                "accuracy_drop": robust[name]["accuracy_drop"],
                "f1_drop": robust[name]["f1_drop"],
                "accuracy": robust[name]["metrics"]["accuracy"],
                "f1_macro": robust[name]["metrics"]["f1_macro"],
            })

    perturb_data.sort(key=lambda x: x["accuracy_drop"], reverse=True)
    analysis["perturbation_ranking"] = perturb_data

    # Per-class vulnerability analysis
    for cls in config.LABEL_NAMES:
        clean_f1 = clean_metrics["per_class"][cls]["f1"]
        worst_perturb = None
        worst_drop = 0

        for name in config.PERTURBATION_TYPES:
            if name in robust:
                perturbed_f1 = robust[name]["metrics"]["per_class"][cls]["f1"]
                drop = clean_f1 - perturbed_f1
                if drop > worst_drop:
                    worst_drop = drop
                    worst_perturb = name

        analysis["per_class_vulnerabilities"][cls] = {
            "clean_f1": clean_f1,
            "most_vulnerable_to": worst_perturb,
            "worst_f1_drop": worst_drop,
        }

    # Save
    save_path = os.path.join(config.REPORTS_DIR, "failure_analysis.json")
    utils.save_json(analysis, save_path)

    # Print summary
    print(f"\n{'='*60}")
    print(f"  FAILURE ANALYSIS")
    print(f"{'='*60}")
    print(f"\n  Perturbation Ranking (by accuracy drop):")
    for i, p in enumerate(analysis["perturbation_ranking"], 1):
        severity = "🔴" if p["accuracy_drop"] > 0.05 else "🟡" if p["accuracy_drop"] > 0.02 else "🟢"
        print(f"    {i}. {severity} {p['name']:<20} Δacc={p['accuracy_drop']:+.4f}  "
              f"Δf1={p['f1_drop']:+.4f}")

    print(f"\n  Per-Class Vulnerabilities:")
    for cls, info in analysis["per_class_vulnerabilities"].items():
        print(f"    {cls:<12} → most vulnerable to: {info['most_vulnerable_to']} "
              f"(F1 drop: {info['worst_f1_drop']:+.4f})")

    return analysis


def run_analysis():
    """Run the full analysis pipeline."""
    print("=" * 60)
    print("  FINAL ANALYSIS")
    print("=" * 60)

    results = load_all_results()

    if not results:
        print("[Analysis] No results found. Run baseline, train, evaluate, "
              "and robustness_eval first.")
        return

    plot_base_vs_finetuned(results)
    plot_per_class_comparison(results)
    plot_full_robustness_overview(results)
    analysis = generate_failure_analysis(results)

    print(f"\n[Analysis] All plots saved to: {config.PLOTS_DIR}")
    print(f"[Analysis] All reports saved to: {config.REPORTS_DIR}")

    return results, analysis


if __name__ == "__main__":
    run_analysis()

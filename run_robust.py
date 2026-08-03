#!/usr/bin/env python3
"""
Robustness-aware training pipeline:
    1. Augment training data with perturbations
    2. Train robust LoRA model on augmented data
    3. Evaluate robust model (clean + robustness harness)
    4. Compare original vs robust model
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    start = time.time()

    print("\n" + "█" * 60)
    print("  ROBUSTNESS-AWARE FINE-TUNING PIPELINE")
    print("  Diagnose → Hypothesize → Fix → Re-Measure")
    print("█" * 60)

    # Step 1: Train robust model on augmented data
    print("\n\n" + "▶" * 30 + " STEP 1: ROBUST TRAINING")
    from train_robust import train_robust
    model, trainer = train_robust()

    # Step 2: Evaluate robust model
    print("\n\n" + "▶" * 30 + " STEP 2: ROBUST EVALUATION")
    from evaluate_robust import run_full_robust_evaluation
    clean_metrics, robustness_results = run_full_robust_evaluation()

    # Step 3: Compare models
    print("\n\n" + "▶" * 30 + " STEP 3: COMPARATIVE ANALYSIS")
    from compare_models import run_comparison
    run_comparison()

    elapsed = time.time() - start
    print(f"\n\n{'█'*60}")
    print(f"  ROBUST PIPELINE COMPLETE — Total time: {elapsed/60:.1f} minutes")
    print(f"{'█'*60}")
    print(f"\n  New outputs:")
    print(f"    Robust Model:    outputs/robust_lora_model/")
    print(f"    New Plots:       outputs/plots/ (comparison charts)")
    print(f"    New Reports:     outputs/reports/ (comparison report)")


if __name__ == "__main__":
    main()

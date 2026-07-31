#!/usr/bin/env python3
"""
Master script: runs the complete pipeline end-to-end.
    1. Data exploration
    2. Baseline evaluation
    3. LoRA fine-tuning
    4. Clean test evaluation
    5. Robustness evaluation
    6. Analysis & report generation
"""

import os
import sys
import time

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    start = time.time()

    print("\n" + "█" * 60)
    print("  EMOTION CLASSIFIER — FULL PIPELINE")
    print("█" * 60)

    # Download NLTK data for synonym perturbations
    print("\n[Setup] Downloading NLTK WordNet data...")
    import nltk
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    nltk.download("averaged_perceptron_tagger", quiet=True)

    # Step 1: Data exploration
    print("\n\n" + "▶" * 30 + " STEP 1: DATA LOADING")
    from data_loader import load_and_tokenize
    tokenized_ds, tokenizer = load_and_tokenize()

    # Step 2: Baseline
    print("\n\n" + "▶" * 30 + " STEP 2: BASELINE EVALUATION")
    from baseline import run_baseline
    baseline_metrics = run_baseline()

    # Step 3: LoRA fine-tuning
    print("\n\n" + "▶" * 30 + " STEP 3: LoRA FINE-TUNING")
    from train import train
    model, trainer = train()

    # Step 4: Clean evaluation
    print("\n\n" + "▶" * 30 + " STEP 4: CLEAN EVALUATION")
    from evaluate import run_clean_evaluation
    clean_metrics = run_clean_evaluation()

    # Step 5: Robustness evaluation
    print("\n\n" + "▶" * 30 + " STEP 5: ROBUSTNESS EVALUATION")
    from robustness_eval import run_robustness_evaluation
    robustness_results = run_robustness_evaluation()

    # Step 6: Analysis
    print("\n\n" + "▶" * 30 + " STEP 6: ANALYSIS & REPORT")
    from analysis import run_analysis
    run_analysis()

    elapsed = time.time() - start
    print(f"\n\n{'█'*60}")
    print(f"  PIPELINE COMPLETE — Total time: {elapsed/60:.1f} minutes")
    print(f"{'█'*60}")
    print(f"\n  Outputs:")
    print(f"    Model:   outputs/lora_model/")
    print(f"    Plots:   outputs/plots/")
    print(f"    Reports: outputs/reports/")


if __name__ == "__main__":
    main()

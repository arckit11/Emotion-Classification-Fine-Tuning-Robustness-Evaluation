"""
Evaluate the robustness-aware fine-tuned model.
Runs both clean evaluation and full robustness harness,
saving results separately for comparison with the original model.
"""

import os
import time
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

import config
import utils
from evaluate import predict_texts
from data_loader import load_and_tokenize, get_raw_texts_and_labels
from perturbations import apply_perturbation
from torch.utils.data import DataLoader
import torch


def load_robust_model():
    """Load the base DistilBERT model with robust LoRA adapters."""
    print(f"[RobustEval] Loading base model: {config.MODEL_NAME}")
    base_model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )

    print(f"[RobustEval] Loading robust LoRA adapters from: {config.ROBUST_MODEL_DIR}")
    model = PeftModel.from_pretrained(base_model, config.ROBUST_MODEL_DIR)
    model.to(config.DEVICE)
    model.eval()

    return model


def run_robust_clean_evaluation():
    """Evaluate robust model on the clean test set."""
    print("=" * 60)
    print("  CLEAN TEST SET EVALUATION (Robust LoRA)")
    print("=" * 60)

    model = load_robust_model()
    tokenized_ds, tokenizer = load_and_tokenize()
    test_ds = tokenized_ds["test"]

    print(f"\n[RobustEval] Running inference on {len(test_ds)} clean test samples...")

    all_preds = []
    all_labels = []
    dataloader = DataLoader(test_ds, batch_size=config.BATCH_SIZE)

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(config.DEVICE)
            attention_mask = batch["attention_mask"].to(config.DEVICE)
            labels = batch["label"]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    metrics = utils.compute_metrics_from_predictions(all_labels, all_preds)
    utils.print_metrics(metrics, title="Robust LoRA (Clean Test)")

    results = {
        "model": config.MODEL_NAME,
        "type": "robust_lora_finetuned_clean",
        "metrics": metrics,
    }
    utils.save_json(results, os.path.join(config.REPORTS_DIR, "robust_clean_eval_results.json"))

    cm_path = os.path.join(config.PLOTS_DIR, "confusion_matrix_robust.png")
    utils.plot_confusion_matrix(
        all_labels, all_preds,
        title="Robust LoRA (Clean Test)",
        save_path=cm_path,
    )

    return metrics


def run_robust_robustness_evaluation():
    """Run the full robustness harness on the robust model."""
    print("=" * 60)
    print("  ROBUSTNESS EVALUATION (Robust Model)")
    print("=" * 60)

    model = load_robust_model()
    tokenizer = AutoTokenizer.from_pretrained(config.ROBUST_MODEL_DIR)

    texts, labels = get_raw_texts_and_labels(split="test")
    labels = np.array(labels)

    # Clean baseline
    print(f"\n[RobustEval] Evaluating on clean test set ({len(texts)} samples)...")
    clean_preds = predict_texts(model, tokenizer, texts)
    clean_metrics = utils.compute_metrics_from_predictions(labels, clean_preds)
    utils.print_metrics(clean_metrics, title="Robust Model — Clean Test")

    all_results = {
        "clean": {
            "metrics": clean_metrics,
            "accuracy_drop": 0.0,
            "f1_drop": 0.0,
        }
    }

    # Evaluate each perturbation
    for perturb_name in config.PERTURBATION_TYPES:
        print(f"\n{'─'*50}")
        print(f"[RobustEval] Perturbation: {perturb_name}")
        print(f"{'─'*50}")

        start_time = time.time()
        perturbed_texts = apply_perturbation(
            texts, perturb_name,
            intensity=config.PERTURBATION_INTENSITY,
            seed=config.SEED,
        )
        perturb_time = time.time() - start_time

        perturbed_preds = predict_texts(model, tokenizer, perturbed_texts)
        perturbed_metrics = utils.compute_metrics_from_predictions(labels, perturbed_preds)

        acc_drop = clean_metrics["accuracy"] - perturbed_metrics["accuracy"]
        f1_drop = clean_metrics["f1_macro"] - perturbed_metrics["f1_macro"]

        all_results[perturb_name] = {
            "metrics": perturbed_metrics,
            "accuracy_drop": float(acc_drop),
            "f1_drop": float(f1_drop),
            "perturb_time_seconds": float(perturb_time),
        }

        print(f"  Accuracy: {perturbed_metrics['accuracy']:.4f} (Δ = {acc_drop:+.4f})")
        print(f"  F1 Macro: {perturbed_metrics['f1_macro']:.4f} (Δ = {f1_drop:+.4f})")

    # Save
    utils.save_json(all_results, os.path.join(config.REPORTS_DIR, "robust_robustness_results.json"))

    # Print summary
    print(f"\n{'='*70}")
    print(f"  ROBUST MODEL — ROBUSTNESS SUMMARY")
    print(f"{'='*70}")
    print(f"  {'Perturbation':<20} {'Accuracy':>10} {'F1 Macro':>10} "
          f"{'Acc Drop':>10} {'F1 Drop':>10}")
    print(f"  {'─'*60}")
    for name, res in all_results.items():
        m = res["metrics"]
        print(f"  {name:<20} {m['accuracy']:>10.4f} {m['f1_macro']:>10.4f} "
              f"{res['accuracy_drop']:>+10.4f} {res['f1_drop']:>+10.4f}")
    print(f"{'='*70}")

    return all_results


def run_full_robust_evaluation():
    """Run both clean and robustness evaluation for the robust model."""
    clean_metrics = run_robust_clean_evaluation()
    robustness_results = run_robust_robustness_evaluation()
    return clean_metrics, robustness_results


if __name__ == "__main__":
    run_full_robust_evaluation()

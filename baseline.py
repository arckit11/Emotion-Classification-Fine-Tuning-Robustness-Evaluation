"""
Baseline evaluation: run DistilBERT with an untrained classification head
on the test set to establish a lower-bound performance.
"""

import os
import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.utils.data import DataLoader

import config
import utils
from data_loader import load_and_tokenize


def run_baseline():
    """
    Evaluate the base DistilBERT model (random classification head, no fine-tuning)
    on the test set. This establishes a meaningful lower bound.
    """
    print("=" * 60)
    print("  BASELINE EVALUATION (No Fine-Tuning)")
    print("=" * 60)

    # Load model with random classification head
    print(f"\n[Baseline] Loading {config.MODEL_NAME} with random classification head...")
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )
    model.to(config.DEVICE)
    model.eval()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[Baseline] Total parameters: {total_params:,}")

    # Load tokenized data
    tokenized_ds, tokenizer = load_and_tokenize()
    test_ds = tokenized_ds["test"]

    # Run inference
    print(f"\n[Baseline] Running inference on {len(test_ds)} test samples...")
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

    # Compute metrics
    metrics = utils.compute_metrics_from_predictions(all_labels, all_preds)
    utils.print_metrics(metrics, title="Baseline (Random Head)")

    # Save results
    results = {
        "model": config.MODEL_NAME,
        "type": "baseline_random_head",
        "total_params": total_params,
        "metrics": metrics,
    }
    save_path = os.path.join(config.REPORTS_DIR, "baseline_results.json")
    utils.save_json(results, save_path)

    # Save confusion matrix
    cm_path = os.path.join(config.PLOTS_DIR, "baseline_confusion_matrix.png")
    utils.plot_confusion_matrix(
        all_labels, all_preds,
        title="Baseline (Random Head)",
        save_path=cm_path,
    )

    return metrics


if __name__ == "__main__":
    run_baseline()

"""
Clean test-set evaluation for the fine-tuned LoRA model.
Computes accuracy, F1, per-class metrics, and confusion matrix.
"""

import os
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from torch.utils.data import DataLoader

import config
import utils
from data_loader import load_and_tokenize


def load_finetuned_model():
    """Load the base DistilBERT model with saved LoRA adapters."""
    print(f"[Eval] Loading base model: {config.MODEL_NAME}")
    base_model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )

    print(f"[Eval] Loading LoRA adapters from: {config.MODEL_DIR}")
    model = PeftModel.from_pretrained(base_model, config.MODEL_DIR)
    model.to(config.DEVICE)
    model.eval()

    return model


def evaluate_on_dataset(model, dataset, desc="Test"):
    """
    Run model inference on a tokenized dataset and return predictions + labels.
    """
    all_preds = []
    all_labels = []

    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE)

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(config.DEVICE)
            attention_mask = batch["attention_mask"].to(config.DEVICE)
            labels = batch["label"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    return np.array(all_labels), np.array(all_preds)


def run_clean_evaluation():
    """Evaluate fine-tuned model on the clean test set."""
    print("=" * 60)
    print("  CLEAN TEST SET EVALUATION (Fine-Tuned LoRA)")
    print("=" * 60)

    # Load model
    model = load_finetuned_model()

    # Load data
    tokenized_ds, tokenizer = load_and_tokenize()
    test_ds = tokenized_ds["test"]

    print(f"\n[Eval] Running inference on {len(test_ds)} clean test samples...")
    labels, preds = evaluate_on_dataset(model, test_ds)

    # Compute metrics
    metrics = utils.compute_metrics_from_predictions(labels, preds)
    utils.print_metrics(metrics, title="Fine-Tuned LoRA (Clean Test)")

    # Save results
    results = {
        "model": config.MODEL_NAME,
        "type": "lora_finetuned_clean",
        "metrics": metrics,
    }
    save_path = os.path.join(config.REPORTS_DIR, "clean_eval_results.json")
    utils.save_json(results, save_path)

    # Confusion matrix
    cm_path = os.path.join(config.PLOTS_DIR, "confusion_matrix_finetuned.png")
    utils.plot_confusion_matrix(
        labels, preds,
        title="Fine-Tuned LoRA (Clean Test)",
        save_path=cm_path,
    )

    return metrics


def predict_texts(model, tokenizer, texts):
    """
    Run inference on a list of raw text strings.
    Returns predicted label indices.
    """
    all_preds = []

    # Process in batches
    for i in range(0, len(texts), config.BATCH_SIZE):
        batch_texts = texts[i : i + config.BATCH_SIZE]
        encodings = tokenizer(
            batch_texts,
            padding="max_length",
            truncation=True,
            max_length=config.MAX_LENGTH,
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].to(config.DEVICE)
        attention_mask = encodings["attention_mask"].to(config.DEVICE)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)

    return np.array(all_preds)


if __name__ == "__main__":
    run_clean_evaluation()

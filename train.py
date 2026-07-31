"""
LoRA fine-tuning script for DistilBERT on tweet_eval emotion.
Uses PEFT library for parameter-efficient fine-tuning with HuggingFace Trainer.
"""

import os
import torch
import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType

import config
import utils
from data_loader import load_and_tokenize


def setup_lora_model():
    """Load base model and apply LoRA adapters."""
    print(f"[Train] Loading base model: {config.MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )

    # LoRA configuration
    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        target_modules=config.LORA_TARGET_MODULES,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type=TaskType.SEQ_CLS,
    )

    print(f"[Train] LoRA config: r={config.LORA_R}, alpha={config.LORA_ALPHA}, "
          f"targets={config.LORA_TARGET_MODULES}")

    # Apply LoRA
    model = get_peft_model(model, lora_config)

    # Report parameter counts
    trainable, total = model.get_nb_trainable_parameters()
    pct = trainable / total * 100
    print(f"[Train] Trainable parameters: {trainable:,} / {total:,} ({pct:.2f}%)")

    return model


def train():
    """Run the full LoRA fine-tuning pipeline."""
    print("=" * 60)
    print("  LoRA FINE-TUNING")
    print("=" * 60)

    # Set seed
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    # Load data
    tokenized_ds, tokenizer = load_and_tokenize()

    # Setup model
    model = setup_lora_model()

    # Training arguments
    training_args = TrainingArguments(
        output_dir=os.path.join(config.OUTPUT_DIR, "checkpoints"),
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_ratio=config.WARMUP_RATIO,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=config.METRIC_FOR_BEST_MODEL,
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=20,
        report_to="none",  # Disable wandb/tensorboard
        seed=config.SEED,
        fp16=torch.cuda.is_available(),  # Use mixed precision on GPU
        remove_unused_columns=False,
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        compute_metrics=utils.compute_metrics_for_trainer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.EARLY_STOPPING_PATIENCE)],
    )

    # Train
    print(f"\n[Train] Starting training for up to {config.NUM_EPOCHS} epochs...")
    print(f"[Train] Device: {config.DEVICE}")
    train_result = trainer.train()

    # Log training results
    print(f"\n[Train] Training complete!")
    print(f"  Total steps: {train_result.global_step}")
    print(f"  Final train loss: {train_result.training_loss:.4f}")

    # Save the LoRA model
    print(f"\n[Train] Saving LoRA adapter to {config.MODEL_DIR}")
    model.save_pretrained(config.MODEL_DIR)
    tokenizer.save_pretrained(config.MODEL_DIR)

    # Save training history plot
    history_path = os.path.join(config.PLOTS_DIR, "training_history.png")
    utils.plot_training_history(trainer.state.log_history, save_path=history_path)

    # Save training metadata
    training_meta = {
        "model": config.MODEL_NAME,
        "lora_r": config.LORA_R,
        "lora_alpha": config.LORA_ALPHA,
        "lora_targets": config.LORA_TARGET_MODULES,
        "learning_rate": config.LEARNING_RATE,
        "num_epochs_configured": config.NUM_EPOCHS,
        "num_epochs_actual": train_result.global_step / len(trainer.get_train_dataloader()),
        "batch_size": config.BATCH_SIZE,
        "final_train_loss": float(train_result.training_loss),
        "trainable_params": model.get_nb_trainable_parameters()[0],
        "total_params": model.get_nb_trainable_parameters()[1],
    }
    utils.save_json(training_meta, os.path.join(config.REPORTS_DIR, "training_meta.json"))

    print("[Train] Done! Model saved.")
    return model, trainer


if __name__ == "__main__":
    train()

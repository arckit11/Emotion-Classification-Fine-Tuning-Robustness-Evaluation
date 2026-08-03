"""
Robustness-aware LoRA fine-tuning.
Trains a fresh LoRA model on the augmented dataset (clean + perturbed),
validated against the clean validation set.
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
from augment_data import load_augmented_and_tokenize


def setup_lora_model():
    """Load a fresh base model and apply LoRA adapters."""
    print(f"[RobustTrain] Loading base model: {config.MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL,
        label2id=config.LABEL2ID,
    )

    lora_config = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        target_modules=config.LORA_TARGET_MODULES,
        lora_dropout=config.LORA_DROPOUT,
        bias="none",
        task_type=TaskType.SEQ_CLS,
    )

    print(f"[RobustTrain] LoRA config: r={config.LORA_R}, alpha={config.LORA_ALPHA}, "
          f"targets={config.LORA_TARGET_MODULES}")

    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    pct = trainable / total * 100
    print(f"[RobustTrain] Trainable parameters: {trainable:,} / {total:,} ({pct:.2f}%)")

    return model


def train_robust():
    """Run the full robustness-aware LoRA fine-tuning pipeline."""
    print("=" * 60)
    print("  ROBUSTNESS-AWARE LoRA FINE-TUNING")
    print("=" * 60)

    # Set seed
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    # Load augmented data
    tokenized_ds, tokenizer, aug_stats = load_augmented_and_tokenize()

    # Setup fresh model
    model = setup_lora_model()

    # Training arguments — same hyperparameters as original for fair comparison
    training_args = TrainingArguments(
        output_dir=os.path.join(config.OUTPUT_DIR, "robust_checkpoints"),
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
        report_to="none",
        seed=config.SEED,
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
    )

    # Trainer — validate on CLEAN validation set
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],       # Augmented
        eval_dataset=tokenized_ds["validation"],    # Clean
        compute_metrics=utils.compute_metrics_for_trainer,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=config.EARLY_STOPPING_PATIENCE)],
    )

    print(f"\n[RobustTrain] Training on {len(tokenized_ds['train']):,} samples "
          f"(augmented) for up to {config.NUM_EPOCHS} epochs...")
    print(f"[RobustTrain] Validating on {len(tokenized_ds['validation']):,} samples (clean)")
    print(f"[RobustTrain] Device: {config.DEVICE}")

    train_result = trainer.train()

    print(f"\n[RobustTrain] Training complete!")
    print(f"  Total steps: {train_result.global_step}")
    print(f"  Final train loss: {train_result.training_loss:.4f}")

    # Save the robust LoRA model
    print(f"\n[RobustTrain] Saving robust LoRA adapter to {config.ROBUST_MODEL_DIR}")
    model.save_pretrained(config.ROBUST_MODEL_DIR)
    tokenizer.save_pretrained(config.ROBUST_MODEL_DIR)

    # Save training history plot
    history_path = os.path.join(config.PLOTS_DIR, "training_history_robust.png")
    utils.plot_training_history(trainer.state.log_history, save_path=history_path)

    # Save training metadata
    training_meta = {
        "model": config.MODEL_NAME,
        "type": "robust_lora_finetuned",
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
        "augmentation": aug_stats,
    }
    utils.save_json(training_meta, os.path.join(config.REPORTS_DIR, "robust_training_meta.json"))

    print("[RobustTrain] Done! Robust model saved.")
    return model, trainer


if __name__ == "__main__":
    train_robust()

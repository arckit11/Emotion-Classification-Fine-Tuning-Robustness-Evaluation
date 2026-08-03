"""
Data augmentation module for robustness-aware fine-tuning.
Generates perturbed copies of training data and combines them with
the original clean training set.
"""

import random
from collections import Counter

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

import config
from perturbations import PERTURBATION_REGISTRY


def create_augmented_dataset():
    """
    Generate an augmented training set by mixing original clean samples
    with perturbed copies.

    Strategy:
    - For each original training sample, generate 1 perturbed copy
    - Randomly select one of the 4 damaging perturbation types per sample
    - Use variable intensity ∈ [0.1, 0.3] for each sample
    - Preserve original labels (perturbations don't change emotion)

    Returns:
        augmented_texts: list of strings (original + perturbed)
        augmented_labels: list of ints
        augmentation_stats: dict with counts per perturbation type
    """
    print("=" * 60)
    print("  DATA AUGMENTATION")
    print("=" * 60)

    # Load raw training data
    ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG)
    train_texts = ds["train"]["text"]
    train_labels = ds["train"]["label"]

    n_original = len(train_texts)
    n_augmented = int(n_original * config.AUGMENTATION_RATIO)

    print(f"[Augment] Original training samples: {n_original}")
    print(f"[Augment] Perturbed copies to generate: {n_augmented}")
    print(f"[Augment] Perturbation types: {config.AUGMENTATION_PERTURBATIONS}")
    print(f"[Augment] Intensity range: {config.AUGMENTATION_INTENSITY_RANGE}")

    # Set seed for reproducibility
    random.seed(config.SEED)

    # Generate perturbed copies
    perturbed_texts = []
    perturbed_labels = []
    perturbation_counts = Counter()

    intensity_min, intensity_max = config.AUGMENTATION_INTENSITY_RANGE

    for i in range(n_augmented):
        # Pick source sample (cycle through training data)
        src_idx = i % n_original
        text = train_texts[src_idx]
        label = train_labels[src_idx]

        # Random perturbation type
        perturb_type = random.choice(config.AUGMENTATION_PERTURBATIONS)
        perturbation_counts[perturb_type] += 1

        # Random intensity
        intensity = random.uniform(intensity_min, intensity_max)

        # Apply perturbation
        perturb_fn = PERTURBATION_REGISTRY[perturb_type]
        try:
            perturbed = perturb_fn(text, intensity=intensity)
        except Exception:
            perturbed = text  # Fallback to original on error

        perturbed_texts.append(perturbed)
        perturbed_labels.append(label)

    # Combine original + perturbed
    augmented_texts = list(train_texts) + perturbed_texts
    augmented_labels = list(train_labels) + perturbed_labels

    # Print statistics
    print(f"\n[Augment] Augmentation statistics:")
    print(f"  Total training samples: {len(augmented_texts)} "
          f"({n_original} original + {n_augmented} perturbed)")
    print(f"  Perturbation distribution:")
    for ptype in config.AUGMENTATION_PERTURBATIONS:
        count = perturbation_counts[ptype]
        pct = count / n_augmented * 100
        print(f"    {ptype:<20} {count:>5} ({pct:.1f}%)")

    # Print examples
    print(f"\n[Augment] Sample augmented pairs:")
    random.seed(config.SEED)
    sample_indices = random.sample(range(n_augmented), min(3, n_augmented))
    for idx in sample_indices:
        src_idx = idx % n_original
        print(f"  Original:  {train_texts[src_idx][:80]}")
        print(f"  Perturbed: {perturbed_texts[idx][:80]}")
        print(f"  Label: {config.LABEL_NAMES[perturbed_labels[idx]]}")
        print()

    stats = {
        "n_original": n_original,
        "n_perturbed": n_augmented,
        "n_total": len(augmented_texts),
        "perturbation_counts": dict(perturbation_counts),
        "augmentation_ratio": config.AUGMENTATION_RATIO,
        "intensity_range": list(config.AUGMENTATION_INTENSITY_RANGE),
    }

    return augmented_texts, augmented_labels, stats


def load_augmented_and_tokenize():
    """
    Create augmented training set, tokenize all splits, and return
    a DatasetDict ready for training.

    Returns:
        tokenized_ds: DatasetDict with augmented 'train', original 'validation', 'test'
        tokenizer: The tokenizer instance
        augmentation_stats: dict with augmentation statistics
    """
    # Generate augmented training data
    aug_texts, aug_labels, stats = create_augmented_dataset()

    # Load original validation and test sets
    ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG)

    # Create new DatasetDict with augmented training set
    augmented_train = Dataset.from_dict({
        "text": aug_texts,
        "label": aug_labels,
    })

    augmented_ds = DatasetDict({
        "train": augmented_train,
        "validation": ds["validation"],
        "test": ds["test"],
    })

    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=config.MAX_LENGTH,
        )

    print("\n[Augment] Tokenizing augmented dataset...")
    tokenized_ds = augmented_ds.map(tokenize_fn, batched=True, desc="Tokenizing")
    tokenized_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    print(f"[Augment] Tokenization complete.")
    print(f"  Train:      {len(tokenized_ds['train']):,} samples (augmented)")
    print(f"  Validation: {len(tokenized_ds['validation']):,} samples (clean)")
    print(f"  Test:       {len(tokenized_ds['test']):,} samples (clean)")

    return tokenized_ds, tokenizer, stats


if __name__ == "__main__":
    tokenized_ds, tokenizer, stats = load_augmented_and_tokenize()
    print(f"\nAugmentation stats: {stats}")

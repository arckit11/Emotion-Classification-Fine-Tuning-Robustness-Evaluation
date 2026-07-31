"""
Data loading and preprocessing for tweet_eval emotion dataset.
Handles downloading, tokenizing, and class distribution analysis.
"""

from datasets import load_dataset
from transformers import AutoTokenizer
import config


def load_and_tokenize():
    """
    Load the tweet_eval emotion dataset and tokenize with DistilBERT tokenizer.
    
    Returns:
        tokenized_ds: DatasetDict with 'train', 'validation', 'test' splits
        tokenizer: The tokenizer instance
    """
    print(f"[Data] Loading dataset: {config.DATASET_NAME}/{config.DATASET_CONFIG}")
    ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG)
    
    print(f"[Data] Splits: {list(ds.keys())}")
    for split_name, split_data in ds.items():
        print(f"  {split_name}: {len(split_data)} samples")
    
    # Class distribution
    print("\n[Data] Class distribution (train):")
    train_labels = ds["train"]["label"]
    for label_id, label_name in enumerate(config.LABEL_NAMES):
        count = train_labels.count(label_id)
        pct = count / len(train_labels) * 100
        print(f"  {label_name}: {count} ({pct:.1f}%)")
    
    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=config.MAX_LENGTH,
        )
    
    print("\n[Data] Tokenizing...")
    tokenized_ds = ds.map(tokenize_fn, batched=True, desc="Tokenizing")
    
    # Set format for PyTorch
    tokenized_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
    
    print("[Data] Tokenization complete.")
    return tokenized_ds, tokenizer


def get_raw_texts_and_labels(split="test"):
    """
    Load raw (untokenized) texts and labels for a given split.
    Used by perturbation evaluation to manipulate raw text.
    
    Returns:
        texts: list of strings
        labels: list of ints
    """
    ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG)
    texts = ds[split]["text"]
    labels = ds[split]["label"]
    print(f"[Data] Loaded {len(texts)} raw texts from '{split}' split")
    return texts, labels


if __name__ == "__main__":
    tokenized_ds, tokenizer = load_and_tokenize()
    print(f"\nSample tokenized entry:")
    print(tokenized_ds["train"][0])

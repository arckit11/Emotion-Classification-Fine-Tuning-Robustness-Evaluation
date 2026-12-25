"""
Compare TF-IDF, LoRA and full fine-tuning, each trained with several data recipes.

Protocol
  * Hyperparameters and recipes are chosen on the validation split only.
  * Every configuration runs with several seeds; results are mean ± std.
  * The test split is perturbed once (seed 42) and shared by all models.

Usage
    python experiments.py --stage tune    # pick learning rates on validation
    python experiments.py --stage run     # all families x recipes x seeds
Both stages resume from outputs/reports/experiments.json if interrupted.
"""

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)
from peft import LoraConfig, TaskType, get_peft_model

import config
from perturbations import PERTURBATION_REGISTRY, apply_perturbation

RESULTS_PATH = os.path.join(config.REPORTS_DIR, "experiments.json")
MODELS_DIR = os.path.join(config.OUTPUT_DIR, "experiments")

SEEDS = [42, 43, 44, 45, 46]
TUNE_SEEDS = [42, 43]
LR_GRID = {"lora": [1e-4, 2e-4, 5e-4, 1e-3, 2e-3], "full": [1e-5, 2e-5, 3e-5, 5e-5, 1e-4]}
FAMILIES = ["tfidf", "lora", "full"]
# "trunc_only" is a reference for how much is recoverable, not a candidate.
CANDIDATE_RECIPES = ["clean", "mix", "trunc", "trunc_mix"]
RECIPES = CANDIDATE_RECIPES + ["trunc_only"]


# ── Data ──────────────────────────────────────
def cut_words(text, frac, from_front=False):
    """Drop a fraction of the words from the end (or the front)."""
    words = text.split()
    if len(words) <= 1:
        return text
    keep = max(1, int(len(words) * (1 - frac)))
    return " ".join(words[-keep:] if from_front else words[:keep])


def build_train(texts, labels, recipe, seed):
    """Return the training texts and labels for one recipe."""
    rng = random.Random(seed)
    random.seed(seed)  # the perturbation functions use the global RNG
    texts, labels = list(texts), list(labels)

    if recipe == "clean":
        return texts, labels
    if recipe == "mix":  # the recipe the repository already used
        extra = [
            PERTURBATION_REGISTRY[rng.choice(config.AUGMENTATION_PERTURBATIONS)](
                t, intensity=rng.uniform(*config.AUGMENTATION_INTENSITY_RANGE))
            for t in texts
        ]
        return texts + extra, labels * 2
    if recipe == "trunc":  # two copies, each cut by a random 10-60%
        extra = [cut_words(t, rng.uniform(0.1, 0.6)) for _ in range(2) for t in texts]
        return texts + extra, labels * 3
    if recipe == "trunc_mix":  # one truncated copy, one character-noise copy
        cut = [cut_words(t, rng.uniform(0.1, 0.6)) for t in texts]
        noisy = [
            PERTURBATION_REGISTRY[rng.choice(["typos", "keyboard_noise", "repetition_noise"])](
                t, intensity=rng.uniform(*config.AUGMENTATION_INTENSITY_RANGE))
            for t in texts
        ]
        return texts + cut + noisy, labels * 3
    if recipe == "trunc_only":  # trained exactly on the test-time truncation
        return apply_perturbation(texts, "truncation", config.PERTURBATION_INTENSITY, seed), labels
    raise ValueError(recipe)


def load_data():
    """Load the splits and build the fixed validation and test conditions."""
    ds = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG)
    splits = {k: (list(ds[k]["text"]), list(ds[k]["label"])) for k in ds}

    def perturbed(split, name):
        return apply_perturbation(splits[split][0], name, config.PERTURBATION_INTENSITY, config.SEED)

    val = {"clean": splits["validation"][0], "truncation": perturbed("validation", "truncation")}

    test = {"clean": splits["test"][0]}
    for name in config.PERTURBATION_TYPES:
        test[name] = perturbed("test", name)
    # Truncation variants that no training recipe reproduces exactly.
    rng = random.Random(config.SEED)
    test["cut_50pct"] = [cut_words(t, 0.5) for t in splits["test"][0]]
    test["cut_front"] = [cut_words(t, 0.29, from_front=True) for t in splits["test"][0]]
    test["cut_midword"] = [t[: max(1, int(len(t) * rng.uniform(0.6, 0.8)))] for t in splits["test"][0]]

    return splits["train"], val, splits["validation"][1], test, splits["test"][1]


def score(labels, preds):
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
    }


def selection_score(val_scores, recipe):
    """Validation criterion used for early stopping and recipe selection."""
    if recipe == "clean":
        return val_scores["clean"]["f1_macro"]
    if recipe == "trunc_only":
        return val_scores["truncation"]["f1_macro"]
    return (val_scores["clean"]["f1_macro"] + val_scores["truncation"]["f1_macro"]) / 2


# ── TF-IDF + logistic regression ──────────────
def make_tfidf(c, class_weight):
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])
    return Pipeline([
        ("tfidf", features),
        ("clf", LogisticRegression(C=c, class_weight=class_weight, max_iter=5000)),
    ])


def train_tfidf(train_texts, train_labels, val, val_labels, recipe):
    best = None
    for c in [0.3, 1, 3, 10, 30]:
        for class_weight in [None, "balanced"]:
            model = make_tfidf(c, class_weight).fit(train_texts, train_labels)
            val_scores = {k: score(val_labels, model.predict(v)) for k, v in val.items()}
            criterion = selection_score(val_scores, recipe)
            if best is None or criterion > best[0]:
                best = (criterion, model, val_scores, {"C": c, "class_weight": class_weight})
    _, model, val_scores, params = best
    return model, model.predict, val_scores, params


# ── DistilBERT (LoRA or full fine-tuning) ─────
def build_network(family):
    model = AutoModelForSequenceClassification.from_pretrained(
        config.MODEL_NAME, num_labels=config.NUM_LABELS,
        id2label=config.ID2LABEL, label2id=config.LABEL2ID,
    )
    if family == "lora":
        model = get_peft_model(model, LoraConfig(
            r=config.LORA_R, lora_alpha=config.LORA_ALPHA, lora_dropout=config.LORA_DROPOUT,
            target_modules=config.LORA_TARGET_MODULES, bias="none", task_type=TaskType.SEQ_CLS,
        ))
    return model.to(config.DEVICE)


def encode(tokenizer, texts):
    return tokenizer(texts, truncation=True, max_length=config.MAX_LENGTH)["input_ids"]


def make_batch(ids, indices, pad_id):
    longest = max(len(ids[i]) for i in indices)
    input_ids = torch.full((len(indices), longest), pad_id)
    mask = torch.zeros_like(input_ids)
    for row, i in enumerate(indices):
        input_ids[row, : len(ids[i])] = torch.tensor(ids[i])
        mask[row, : len(ids[i])] = 1
    return input_ids.to(config.DEVICE), mask.to(config.DEVICE)


@torch.no_grad()
def predict(model, ids, pad_id, batch_size=64):
    model.eval()
    preds = []
    for start in range(0, len(ids), batch_size):
        input_ids, mask = make_batch(ids, range(start, min(start + batch_size, len(ids))), pad_id)
        preds += model(input_ids=input_ids, attention_mask=mask).logits.argmax(-1).tolist()
    return np.array(preds)


def train_network(family, lr, train_texts, train_labels, val, val_labels, recipe, seed, tokenizer):
    """Train with early stopping and return the best-epoch model."""
    set_seed(seed)
    model = build_network(family)
    pad = tokenizer.pad_token_id
    train_ids = encode(tokenizer, train_texts)
    val_ids = {k: encode(tokenizer, v) for k, v in val.items()}
    targets = torch.tensor(train_labels, device=config.DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=config.WEIGHT_DECAY)
    steps = (len(train_ids) + config.BATCH_SIZE - 1) // config.BATCH_SIZE
    total = steps * config.NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total * config.WARMUP_RATIO), total)
    scaler = torch.amp.GradScaler(enabled=config.DEVICE.type == "cuda")
    shuffle = torch.Generator().manual_seed(seed)

    best, stale = None, 0
    for epoch in range(1, config.NUM_EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train_ids), generator=shuffle).tolist()
        for start in range(0, len(order), config.BATCH_SIZE):
            batch = order[start : start + config.BATCH_SIZE]
            input_ids, mask = make_batch(train_ids, batch, pad)
            with torch.autocast(config.DEVICE.type, enabled=config.DEVICE.type == "cuda"):
                logits = model(input_ids=input_ids, attention_mask=mask).logits
                loss = torch.nn.functional.cross_entropy(logits, targets[batch])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

        val_scores = {k: score(val_labels, predict(model, v, pad)) for k, v in val_ids.items()}
        criterion = selection_score(val_scores, recipe)
        if best is None or criterion > best["criterion"]:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best, stale = {"criterion": criterion, "state": state, "val": val_scores, "epoch": epoch}, 0
        else:
            stale += 1
            if stale >= config.EARLY_STOPPING_PATIENCE:
                break

    model.load_state_dict(best["state"])
    predict_fn = lambda texts: predict(model, encode(tokenizer, texts), pad)
    trainable = sum(p.numel() for p in params)
    return model, predict_fn, best["val"], {"lr": lr, "best_epoch": best["epoch"], "trainable_params": trainable}


# ── Orchestration ─────────────────────────────
def load_results():
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {"tune": {}, "best_lr": {}, "runs": {}}


def save_results(results):
    with open(RESULTS_PATH + ".tmp", "w") as f:
        json.dump(results, f, indent=1)
    os.replace(RESULTS_PATH + ".tmp", RESULTS_PATH)


def tune(results, tokenizer):
    """Choose a learning rate per family on clean validation macro-F1."""
    train, val, val_labels, _, _ = load_data()
    for family, grid in LR_GRID.items():
        for lr in grid:
            for seed in TUNE_SEEDS:
                key = f"{family}/{lr:g}/{seed}"
                if key in results["tune"]:
                    continue
                texts, labels = build_train(*train, "clean", seed)
                model, _, val_scores, info = train_network(
                    family, lr, texts, labels, val, val_labels, "clean", seed, tokenizer)
                results["tune"][key] = {"val_f1": val_scores["clean"]["f1_macro"], **info}
                save_results(results)
                print(f"[tune] {key}: val F1 {val_scores['clean']['f1_macro']:.4f}", flush=True)
                del model
        means = {lr: np.mean([results["tune"][f"{family}/{lr:g}/{s}"]["val_f1"] for s in TUNE_SEEDS])
                 for lr in grid}
        results["best_lr"][family] = max(means, key=means.get)
        save_results(results)
        print(f"[tune] best {family} lr = {results['best_lr'][family]:g}", flush=True)


def save_model(family, model, tokenizer, directory):
    os.makedirs(directory, exist_ok=True)
    if family == "tfidf":
        import joblib
        joblib.dump(model, os.path.join(directory, "model.joblib"))
        return
    if family == "lora":
        model = copy.deepcopy(model).merge_and_unload()
    model.save_pretrained(directory)
    tokenizer.save_pretrained(directory)


def run(results, tokenizer):
    train, val, val_labels, test, test_labels = load_data()
    for family in FAMILIES:
        for recipe in RECIPES:
            for seed in SEEDS:
                key = f"{family}/{recipe}/{seed}"
                if key in results["runs"]:
                    continue
                started = time.time()
                texts, labels = build_train(*train, recipe, seed)
                if family == "tfidf":
                    model, predict_fn, val_scores, info = train_tfidf(
                        texts, labels, val, val_labels, recipe)
                else:
                    model, predict_fn, val_scores, info = train_network(
                        family, results["best_lr"][family], texts, labels,
                        val, val_labels, recipe, seed, tokenizer)

                criterion = selection_score(val_scores, recipe)
                # Keep the seed with the best validation score for each configuration.
                earlier = [r["selection"] for k, r in results["runs"].items()
                           if k.startswith(f"{family}/{recipe}/")]
                if not earlier or criterion > max(earlier):
                    save_model(family, model, tokenizer, os.path.join(MODELS_DIR, f"{family}_{recipe}"))

                test_scores = {k: score(test_labels, predict_fn(v)) for k, v in test.items()}
                results["runs"][key] = {
                    "val": val_scores, "selection": criterion, "test": test_scores,
                    "info": info, "seconds": round(time.time() - started, 1),
                }
                save_results(results)
                print(f"[run] {key}: test clean {test_scores['clean']['accuracy']:.4f} "
                      f"trunc {test_scores['truncation']['accuracy']:.4f} "
                      f"({results['runs'][key]['seconds']}s)", flush=True)
                del model, predict_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["tune", "run", "all"], default="all")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    results = load_results()
    if args.stage in ("tune", "all"):
        tune(results, tokenizer)
    if args.stage in ("run", "all"):
        run(results, tokenizer)

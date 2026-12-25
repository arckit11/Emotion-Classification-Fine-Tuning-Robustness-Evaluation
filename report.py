"""
Summarise outputs/reports/experiments.json into Markdown tables.

The released configuration is picked by validation score only.
Usage: python report.py
"""

import json
import os

import numpy as np

import config
from experiments import CANDIDATE_RECIPES, FAMILIES, RECIPES, RESULTS_PATH, SEEDS

# The original LoRA checkpoint (outputs/reports/robustness_results.json), whose
# drop from 80.44% to 61.08% under truncation is what we are trying to recover.
ORIGINAL_CLEAN = 0.8043631245601689
ORIGINAL_TRUNCATED = 0.6108374384236454

FAMILY_NAMES = {"tfidf": "TF-IDF + logistic regression", "lora": "DistilBERT + LoRA",
                "full": "DistilBERT full fine-tune"}
RECIPE_NAMES = {"clean": "Clean only", "mix": "Previous noise mix", "trunc": "Truncation",
                "trunc_mix": "Truncation + character noise", "trunc_only": "Truncated text only (reference)"}


def summarise(results):
    """Mean and std across seeds for every family and recipe."""
    table = {}
    for family in FAMILIES:
        for recipe in RECIPES:
            runs = [results["runs"][f"{family}/{recipe}/{s}"] for s in SEEDS]
            entry = {"test": {}}
            for condition in runs[0]["test"]:
                for metric in ("accuracy", "f1_macro"):
                    values = [r["test"][condition][metric] for r in runs]
                    entry["test"].setdefault(condition, {})[metric] = (
                        float(np.mean(values)), float(np.std(values, ddof=1)))
            entry["val"] = float(np.mean(
                [(r["val"]["clean"]["f1_macro"] + r["val"]["truncation"]["f1_macro"]) / 2 for r in runs]))
            table[family, recipe] = entry
    return table


def recovered(truncated_accuracy):
    """Share of the original truncation drop that has been won back."""
    return (truncated_accuracy - ORIGINAL_TRUNCATED) / (ORIGINAL_CLEAN - ORIGINAL_TRUNCATED)


def cell(value):
    mean, std = value
    return f"{mean * 100:.1f} ± {std * 100:.1f}"


def markdown(table, best):
    lines = ["### Truncation recovery", "",
             f"Accuracy (%), mean ± std over {len(SEEDS)} seeds. Recovery is the share of the original "
             f"{(ORIGINAL_CLEAN - ORIGINAL_TRUNCATED) * 100:.1f}-point drop "
             f"({ORIGINAL_CLEAN * 100:.2f} → {ORIGINAL_TRUNCATED * 100:.2f}) won back.", "",
             "| Model | Training data | Clean | Clean macro-F1 | Truncated | Points won back | Recovery |",
             "|---|---|---|---|---|---|---|"]
    for family in FAMILIES:
        for recipe in RECIPES:
            test = table[family, recipe]["test"]
            truncated = test["truncation"]["accuracy"][0]
            row = [FAMILY_NAMES[family], RECIPE_NAMES[recipe], cell(test["clean"]["accuracy"]),
                   cell(test["clean"]["f1_macro"]), cell(test["truncation"]["accuracy"]),
                   f"{(truncated - ORIGINAL_TRUNCATED) * 100:+.1f}", f"{recovered(truncated) * 100:.0f}%"]
            if (family, recipe) == best:
                row = [f"**{x}**" for x in row]
            lines.append("| " + " | ".join(row) + " |")

    conditions = list(table[best]["test"])
    compare = [(f, "clean") for f in FAMILIES] + [best]
    lines += ["", "### All test conditions", "", "Accuracy (%), mean over seeds.", "",
              "| Condition | " + " | ".join(
                  f"{FAMILY_NAMES[f]}, {RECIPE_NAMES[r].lower()}" for f, r in compare) + " |",
              "|---|" + "---|" * len(compare)]
    for condition in conditions:
        lines.append(f"| {condition} | " + " | ".join(
            f"{table[key]['test'][condition]['accuracy'][0] * 100:.1f}" for key in compare) + " |")
    return "\n".join(lines) + "\n"


def main():
    with open(RESULTS_PATH) as f:
        results = json.load(f)
    table = summarise(results)
    # Only the DistilBERT models can be released as a transformers checkpoint.
    best = max(((f, r) for f in ("lora", "full") for r in CANDIDATE_RECIPES),
               key=lambda key: table[key]["val"])
    text = markdown(table, best)
    with open(os.path.join(config.REPORTS_DIR, "comparison.md"), "w") as f:
        f.write(text)
    print(text)
    print("Learning rates chosen on validation:", results["best_lr"])
    print("Validation scores:", {f"{f}/{r}": round(v["val"], 4) for (f, r), v in table.items()})
    print("Chosen by validation:", "/".join(best))


if __name__ == "__main__":
    main()

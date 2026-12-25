---
license: apache-2.0
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: distilbert-base-uncased
datasets:
  - cardiffnlp/tweet_eval
tags:
  - emotion
  - robustness
  - onnx
  - transformers.js
---

# DistilBERT tweet emotion classifier, trained on noisy text

Classifies an English tweet as **anger, joy, optimism or sadness**. It is a full fine-tune of
`distilbert-base-uncased` on the TweetEval emotion set, with cut-off and misspelled copies of
the training tweets added.

[Try it in the browser](https://huggingface.co/spaces/__SPACE_ID__)

```python
from transformers import pipeline

classifier = pipeline("text-classification", model="__MODEL_ID__", top_k=None)
classifier("Cannot wait for the weekend!")
```

## The short version

* Clean test accuracy is **78.2%**. A typical clean-trained DistilBERT reaches about 80%.
* Cutting off the last 29% of each tweet's words lowers this model to **62.6%**.
* Training on noisy text recovers **only a small part** of that loss. It does help more with
  heavier cuts and keyboard noise.

If your text is never truncated or noisy, a clean-trained model is the better choice.

## This checkpoint

One training run (seed 46), chosen by validation score from five. On the test set it has the
lowest clean accuracy of those five, so the five-seed average below (79.6% clean, 63.1%
truncated) is higher than what these weights score. The seed was not swapped after looking at
test results.

| Test condition (1,421 tweets) | Accuracy |
|---|---|
| Clean | 78.2 (macro-F1 74.0) |
| Truncation (last 29% of words removed) | 62.6 |
| Last 50% of words removed | 57.9 |
| First 29% of words removed | 72.1 |
| Cut mid-word (60–80% of characters kept) | 64.4 |
| Typos | 72.8 |
| Keyboard-neighbour errors | 67.7 |
| Repeated characters | 75.0 |
| Synonym swaps | 74.7 |
| Emoji inserted | 76.4 |

The 8-bit ONNX file (`onnx/model_quantized.onnx`, 68 MB), used by the demo, scores 78.3 clean
and 62.5 truncated.

## Model comparison

Accuracy (%), mean ± standard deviation over 5 seeds. Learning rates and data recipes were
chosen on the validation split.

| Model | Training data | Clean | Truncated |
|---|---|---|---|
| TF-IDF + logistic regression | Clean | 69.2 ± 0.0 | 56.2 ± 0.0 |
| TF-IDF + logistic regression | Truncation + character noise | 68.5 ± 0.6 | 54.9 ± 0.4 |
| DistilBERT + LoRA | Clean | 80.5 ± 0.7 | 62.4 ± 1.3 |
| DistilBERT + LoRA | Truncation + character noise | 79.7 ± 0.6 | 62.6 ± 1.2 |
| DistilBERT full fine-tune | Clean | 80.3 ± 0.3 | 61.8 ± 0.7 |
| **DistilBERT full fine-tune** | **Truncation + character noise** | **79.6 ± 0.9** | **63.1 ± 0.8** |
| DistilBERT full fine-tune | Truncated text only (reference) | 77.9 ± 1.1 | 63.8 ± 0.8 |

* **LoRA and full fine-tuning are effectively tied.** LoRA trains about 0.9M parameters,
  full fine-tuning about 67M. Both are about 11 points ahead of TF-IDF.
* **How much of the truncation drop comes back?** The drop being targeted is 19.4 points
  (80.44% → 61.08%), measured on an earlier LoRA checkpoint. This recipe averages 63.1%,
  which is 2.0 points, or 11%, of the drop. Some of that is ordinary run-to-run variation:
  against the same model trained on clean text, the gain is 1.3 points.
* **Most of the loss looks like missing information.** Even a model trained only on truncated
  tweets reaches just 63.8%. This is a reference point, not a proven limit.

## Training

* Data: the 3,257 training tweets, each used three times: unchanged, with the last 10–60% of
  words removed, and with typos, keyboard errors or repeated characters (intensity 0.1–0.3).
* AdamW, learning rate 2e-5, batch size 16, weight decay 0.01, 10% warm-up.
* Early stopping (patience 3) on the average macro-F1 of the clean and truncated validation
  sets. These weights are from epoch 7.

## Limitations

* There is no neutral class. Any text gets one of the four labels, often with high confidence.
* Optimism is the weakest class: F1 0.58 on clean text and 0.42 when truncated (123 test
  tweets). The other classes score 0.76–0.83 on clean text.
* The test set is small, so differences of about 1 point are within noise.
* The truncation used in training removes words from the end, the same kind of cut as the
  main test. The other cut types in the table are not reproduced exactly in training.
* Trained on English tweets only. Do not use it to make decisions about individuals.

## Data

[TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (Barbieri et al., 2020),
emotion task, derived from SemEval-2018 Task 1, *Affect in Tweets* (Mohammad et al., 2018).

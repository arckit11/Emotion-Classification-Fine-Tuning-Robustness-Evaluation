# Tweet Emotion Classification: Fine-Tuning and Robustness Evaluation

Classifies tweets as anger, joy, optimism or sadness (TweetEval). The project compares TF-IDF, LoRA and full fine-tuning of DistilBERT, measures how accuracy degrades on noisy text, and tests how much retraining on noisy text wins back.

**Demo:** [tweet-emotion-classifier](https://huggingface.co/spaces/ArKt026/tweet-emotion-classifier) · **Model:** [distilbert-tweet-emotion-robust](https://huggingface.co/ArKt026/distilbert-tweet-emotion-robust)

---

## 🎯 Findings

All figures are test accuracy, averaged over 5 seeds.

1. **LoRA matches full fine-tuning on clean text** (80.5% and 80.3%) while training 888,580 parameters instead of about 67M. TF-IDF + logistic regression reaches 69.2%.
2. **Truncation is the most damaging noise in the original evaluation.** Cutting the last 29% of words took the original LoRA checkpoint from 80.44% to 61.08%, a 19.4-point drop.
3. **Retraining on noisy text recovers little of it.** The best recipe by validation averages 63.1%, which is 2.0 points (11%) of the drop. Against the same model trained on clean text the gain is 1.3 points, and clean accuracy falls by 0.6.
4. **Noise augmentation costs clean accuracy.** It helps with some kinds of noise, but none of the noisy recipes raised clean accuracy for either DistilBERT variant.

---

## 📊 Model comparison

Each model was trained with five data recipes and five seeds. Learning rates and recipes were chosen on the validation split.

### Truncation recovery

Accuracy (%), mean ± std over 5 seeds. Recovery is the share of the original 19.4-point drop (80.44 → 61.08) won back.

| Model | Training data | Clean | Clean macro-F1 | Truncated | Points won back | Recovery |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | Clean only | 69.2 ± 0.0 | 62.2 ± 0.0 | 56.2 ± 0.0 | -4.9 | -25% |
| TF-IDF + logistic regression | Previous noise mix | 69.7 ± 0.4 | 64.9 ± 0.3 | 55.9 ± 0.4 | -5.2 | -27% |
| TF-IDF + logistic regression | Truncation | 67.1 ± 0.5 | 62.2 ± 0.5 | 54.0 ± 0.3 | -7.1 | -37% |
| TF-IDF + logistic regression | Truncation + character noise | 68.5 ± 0.6 | 64.1 ± 0.3 | 54.9 ± 0.4 | -6.2 | -32% |
| TF-IDF + logistic regression | Truncated text only (reference) | 65.2 ± 0.0 | 60.7 ± 0.0 | 53.9 ± 0.0 | -7.2 | -37% |
| DistilBERT + LoRA | Clean only | 80.5 ± 0.7 | 76.6 ± 0.8 | 62.4 ± 1.3 | +1.3 | 7% |
| DistilBERT + LoRA | Previous noise mix | 79.3 ± 0.6 | 75.5 ± 0.7 | 61.9 ± 0.9 | +0.8 | 4% |
| DistilBERT + LoRA | Truncation | 78.0 ± 1.4 | 73.7 ± 1.6 | 61.9 ± 1.1 | +0.8 | 4% |
| DistilBERT + LoRA | Truncation + character noise | 79.7 ± 0.6 | 75.8 ± 0.8 | 62.6 ± 1.2 | +1.5 | 8% |
| DistilBERT + LoRA | Truncated text only (reference) | 77.8 ± 1.2 | 72.4 ± 2.3 | 63.5 ± 0.8 | +2.4 | 12% |
| DistilBERT full fine-tune | Clean only | 80.3 ± 0.3 | 76.4 ± 0.4 | 61.8 ± 0.7 | +0.7 | 4% |
| DistilBERT full fine-tune | Previous noise mix | 79.7 ± 0.4 | 75.4 ± 0.8 | 62.5 ± 1.2 | +1.5 | 8% |
| DistilBERT full fine-tune | Truncation | 78.0 ± 0.6 | 73.6 ± 0.8 | 62.7 ± 1.1 | +1.6 | 8% |
| **DistilBERT full fine-tune** | **Truncation + character noise** | **79.6 ± 0.9** | **75.6 ± 1.0** | **63.1 ± 0.8** | **+2.0** | **11%** |
| DistilBERT full fine-tune | Truncated text only (reference) | 77.9 ± 1.1 | 73.0 ± 0.9 | 63.8 ± 0.8 | +2.7 | 14% |

### All test conditions

Accuracy (%), mean over seeds.

| Condition | TF-IDF + logistic regression, clean only | DistilBERT + LoRA, clean only | DistilBERT full fine-tune, clean only | DistilBERT full fine-tune, truncation + character noise |
|---|---|---|---|---|
| clean | 69.2 | 80.5 | 80.3 | 79.6 |
| typos | 68.3 | 74.3 | 74.4 | 74.2 |
| case_changes | 69.2 | 80.5 | 80.3 | 79.6 |
| synonym_swap | 65.9 | 76.3 | 76.7 | 75.3 |
| truncation | 56.2 | 62.4 | 61.8 | 63.1 |
| emoji_injection | 69.7 | 77.7 | 78.3 | 77.4 |
| keyboard_noise | 63.7 | 65.2 | 66.1 | 67.8 |
| repetition_noise | 68.5 | 73.9 | 74.6 | 75.3 |
| cut_50pct | 54.0 | 55.6 | 54.8 | 58.0 |
| cut_front | 64.8 | 73.4 | 73.6 | 72.6 |
| cut_midword | 58.5 | 63.7 | 62.9 | 64.9 |

TF-IDF starts below the original checkpoint, so its recovery figures are negative. Noisy retraining did not help it on truncated text.

A model trained only on truncated text reaches 63.8% on truncated tweets, so much of the loss appears to be missing information rather than something augmentation can repair.

**The published checkpoint** is the seed (46) with the best validation score. It scores 78.2% clean and 62.6% truncated (8% recovery), below the five-seed average.

---

## 🔁 The original noise augmentation, re-measured

`train_robust.py` adds one perturbed copy of each training tweet (typos, truncation, keyboard noise or repetition noise). This README used to report that it raised clean accuracy from 80.44% to 80.86% and cut the average drop on those four noise types by 10.1%. Those figures came from one run of each model and did not hold up.

LoRA over 5 seeds, at the validation-chosen learning rate of 5e-4 (`train_robust.py` itself uses 2e-4):

| Test condition | Targeted? | Clean training | With noise mix | Change |
|---|:---:|---|---|---|
| Clean | — | 80.5 | 79.3 | **-1.2** |
| Truncation | ✅ | 62.4 | 61.9 | -0.5 |
| Typos | ✅ | 74.3 | 73.8 | -0.4 |
| Keyboard noise | ✅ | 65.2 | 66.7 | +1.5 |
| Repetition noise | ✅ | 73.9 | 74.8 | +0.8 |
| Synonym swap | ❌ | 76.3 | 76.1 | -0.2 |
| Emoji injection | ❌ | 77.7 | 77.5 | -0.2 |

* Clean accuracy was lower with the noise mix in all five seeds.
* Keyboard and repetition noise improved in all five seeds. Truncation and typos did not improve on average.
* Averaged over the four targeted noise types, accuracy rose by about 0.4 points. The *drop* from clean looks smaller mostly because clean accuracy fell.

Synonym swap was also wrong in the earlier results: a missing NLTK resource left the text unchanged, which showed as a 0.00% drop. That is fixed, and the reports and plots have been regenerated.

---

## 📁 Repository Structure

```
├── config.py              # Central hyperparameters, paths, and augmentation settings
├── data_loader.py         # Dataset downloading & tokenization
├── baseline.py            # Random-head baseline evaluation
├── train.py               # Original LoRA fine-tuning
├── evaluate.py            # Clean test evaluation
├── perturbations.py       # 7 perturbation noise functions
├── robustness_eval.py     # Initial robustness evaluation harness
├── analysis.py            # Initial failure analysis & plots
├── augment_data.py        # Dynamic data augmentation module
├── train_robust.py        # Robust LoRA fine-tuning on augmented data
├── evaluate_robust.py     # Robust model evaluation harness
├── compare_models.py      # Side-by-side comparative analysis & visualizations
├── run_all.py             # Master script for initial baseline + training + eval
├── run_robust.py          # Master script for robustness-aware pipeline
├── experiments.py         # TF-IDF vs LoRA vs full fine-tuning, 5 recipes x 5 seeds
├── report.py              # Result tables from the experiments
├── export_onnx.py         # ONNX export and accuracy check for the browser demo
├── publish_hf.py          # Upload model and demo to Hugging Face
├── model_card.md          # Model card published with the weights
├── space/                 # Static browser demo
├── requirements.txt       # Dependencies
└── outputs/
    ├── reports/           # Result files (committed)
    └── plots/             # Plots from the single-run pipeline (committed)
```

Model weights and checkpoints are written under `outputs/` too but are not committed.

In `outputs/reports/`, `experiments.json` (every run), `comparison.md` (the tables above) and `onnx_parity.json` (the published model) belong to the 5-seed comparison. The other files, and the plots, come from the single-run pipeline.

---

## 🚀 Quick Start

```bash
# 1. Activate environment & install requirements
source venv/bin/activate
pip install -r requirements.txt

# 2. Run the complete original pipeline (baseline, training, clean & robustness eval)
python run_all.py

# 3. Run the single-run augmentation pipeline (augmentation, training, comparative eval)
python run_robust.py

# 4. Compare models and measure truncation recovery (about 2.5 hours on an RTX 4050)
python experiments.py
python report.py

# 5. Export the chosen model and publish it (after `hf auth login`)
pip install onnx onnxruntime
python export_onnx.py outputs/experiments/full_trunc_mix outputs/release
python publish_hf.py
```

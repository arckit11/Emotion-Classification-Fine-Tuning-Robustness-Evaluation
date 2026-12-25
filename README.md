# Fine-Tuned Emotion Classifier with Robustness Evaluation & Robustness-Aware Retraining

A LoRA fine-tuned DistilBERT model for tweet emotion classification, accompanied by a comprehensive adversarial robustness evaluation harness and a **robustness-aware retraining pipeline** that completes the **diagnose → hypothesize → fix → re-measure** loop.

---

## 🎯 Project Highlights

1. **Parameter-Efficient Fine-Tuning**: LoRA (Low-Rank Adaptation) adapting only **1.31% of total parameters** (888,580 / 67.8M).
2. **Robustness Evaluation Harness**: Systematically tests model degradation against 7 real-world noise types.
3. **Robustness-Aware Retraining**: Data augmentation targeting damaging noise types, reducing degradation by **10.1%** while increasing clean test accuracy to **80.86%**.

---

## 🧪 Model comparison and truncation recovery

**Demo:** [tweet-emotion-classifier](https://huggingface.co/spaces/ArKt026/tweet-emotion-classifier) · **Model:** [distilbert-tweet-emotion-robust](https://huggingface.co/ArKt026/distilbert-tweet-emotion-robust)

TF-IDF, LoRA and full fine-tuning, each trained with five data recipes and five seeds. Learning rates and recipes were chosen on the validation split.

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

**What this shows**

* LoRA and full fine-tuning are effectively tied on clean text (80.5% and 80.3%). TF-IDF is about 11 points behind.
* Noisy retraining recovers **2.0 of the 19.4 points (11%)** on average. Against the same model trained on clean text the gain is 1.3 points, at a cost of 0.7 points of clean accuracy.
* A model trained only on truncated text reaches 63.8%, so most of the drop appears to be lost information rather than something augmentation can repair.
* The published checkpoint is the seed chosen on validation (46). It scores 78.2% clean and 62.6% truncated (8% recovery), below the five-seed average.

> The sections below describe the earlier single-run LoRA pipeline. Their synonym-swap row has been corrected: a missing NLTK resource had silently left the text unchanged, which showed as a 0.00% drop. Plots in `outputs/plots/` made before this fix still show the old value.

---

## 🔁 Closed-Loop Engineering Workflow

```
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   1. DIAGNOSE   │ ───> │ 2. HYPOTHESIZE  │ ───> │     3. FIX      │ ───> │  4. RE-MEASURE   │
│ Identified top  │      │ Targeted data   │      │ Retrained LoRA  │      │ Re-eval on noise│
│ 4 noise threats │      │ augmentation    │      │ on clean + noise│      │ harness; +10.1% │
│ (drops up to 19%)      │ will build noise│      │ (1:1 ratio)     │      │ drop reduction  │
└─────────────────┘      └─────────────────┘      └─────────────────┘      └─────────────────┘
```

---

## 📊 Performance Comparison Summary

### 1. Clean Test Performance

| Model Variant | Clean Accuracy | F1 (Macro) | F1 (Weighted) | Trainable Params |
|:--------------|:--------------:|:----------:|:-------------:|:----------------:|
| Baseline (Random Head) | 24.84% | 14.27% | 13.45% | 0 (untrained) |
| Original LoRA | 80.44% | 76.73% | 80.41% | 888,580 (1.31%) |
| **Robust LoRA (Augmented)** | **80.86%** | **77.11%** | **80.84%** | 888,580 (1.31%) |

---

### 2. Robustness Under Noise (Side-by-Side Comparison)

| Noise Perturbation | Targeted? | Original Acc | Robust Acc | Orig Drop | Robust Drop | Net Gain / Drop Reduction |
|:-------------------|:---------:|:------------:|:----------:|:---------:|:-----------:|:-------------------------:|
| **Clean Reference** | — | 80.44% | **80.86%** | 0.00% | 0.00% | **+0.42%** |
| **Repetition Noise** | ✅ | 73.75% | **76.14%** | -6.69% | -4.71% | **+1.97%** (+29.5% rel) |
| **Truncation** | ✅ | 61.08% | **62.63%** | -19.35% | -18.23% | **+1.13%** (+5.8% rel) |
| **Keyboard Noise** | ✅ | 66.36% | **67.77%** | -14.07% | -13.09% | **+0.99%** (+7.0% rel) |
| **Typos** | ✅ | 74.60% | **75.58%** | -5.84% | -5.28% | **+0.56%** (+9.6% rel) |
| **Case Changes** | ❌ | 80.44% | **80.86%** | 0.00% | 0.00% | **+0.42%** |
| **Synonym Swap** | ❌ | 76.64% | 76.57% | -3.80% | -4.29% | -0.07% |
| **Emoji Injection** | ❌ | 79.10% | **78.11%** | -1.34% | -2.74% | -1.41% |

---

## 🔬 Failure Analysis & Insights

1. **Why Clean Accuracy Improved (+0.42%)**: Training on perturbed text acted as a regularizer, preventing overfitting on minor pattern artifacts and yielding better generalization on the clean test set.
2. **Repetition Noise (+1.97% gain)**: Character duplication (`"greeeat"`, `"soooo"`) benefited most from data augmentation because the model learned to map repeated subwords back to core semantic features.
3. **Truncation Resilience (+1.13% gain)**: Exposing the model to cut-off text forced it to rely on early emotional cues rather than strictly relying on trailing clauses.
4. **Keyboard Noise & Typos (+0.99% & +0.56% gain)**: Subword tokenization limits full robustness to out-of-vocabulary character noise, but augmentation still reduced accuracy drops meaningfully.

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
    ├── lora_model/        # Original LoRA adapter weights
    ├── robust_lora_model/ # Robust LoRA adapter weights
    ├── plots/             # Visualizations (confusion matrices, comparison charts, heatmaps)
    └── reports/           # JSON reports (eval metrics, comparison report)
```

---

## 🚀 Quick Start

```bash
# 1. Activate environment & install requirements
source venv/bin/activate
pip install -r requirements.txt

# 2. Run the complete original pipeline (baseline, training, clean & robustness eval)
python run_all.py

# 3. Run the robustness-aware pipeline (augmentation, robust training, comparative eval)
python run_robust.py

# 4. Compare models and measure truncation recovery (about 2.5 hours on an RTX 4050)
python experiments.py
python report.py

# 5. Export the chosen model and publish it (after `hf auth login`)
pip install onnx onnxruntime
python export_onnx.py outputs/experiments/full_trunc_mix outputs/release
python publish_hf.py
```

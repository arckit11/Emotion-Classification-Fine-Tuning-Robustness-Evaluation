# Fine-Tuned Emotion Classifier with Robustness Evaluation & Robustness-Aware Retraining

A LoRA fine-tuned DistilBERT model for tweet emotion classification, accompanied by a comprehensive adversarial robustness evaluation harness and a **robustness-aware retraining pipeline** that completes the **diagnose → hypothesize → fix → re-measure** loop.

---

## 🎯 Project Highlights

1. **Parameter-Efficient Fine-Tuning**: LoRA (Low-Rank Adaptation) adapting only **1.31% of total parameters** (888,580 / 67.8M).
2. **Robustness Evaluation Harness**: Systematically tests model degradation against 7 real-world noise types.
3. **Robustness-Aware Retraining**: Data augmentation targeting damaging noise types, reducing degradation by **10.1%** while increasing clean test accuracy to **80.86%**.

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
| **Synonym Swap** | ❌ | 80.44% | **80.86%** | 0.00% | 0.00% | **+0.42%** |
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
```

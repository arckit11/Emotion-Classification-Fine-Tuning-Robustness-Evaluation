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

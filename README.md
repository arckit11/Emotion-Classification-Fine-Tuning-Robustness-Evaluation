# Fine-Tuned Emotion Classifier with Robustness Evaluation

A LoRA fine-tuned DistilBERT model for tweet emotion classification, accompanied by a comprehensive adversarial robustness evaluation harness that tests model performance against 7 types of real-world noise perturbations.

## Problem Statement

Social media text classification models often perform well on clean test sets but degrade significantly when faced with real-world inputs containing typos, inconsistent formatting, emojis, and truncated text. This project addresses both challenges:

1. **Fine-tuning**: Efficiently adapt DistilBERT for emotion classification using LoRA (Low-Rank Adaptation)
2. **Robustness evaluation**: Build a systematic harness to measure model degradation under noisy/adversarial inputs

## Dataset

**[tweet_eval (emotion)](https://huggingface.co/datasets/cardiffnlp/tweet_eval)** — SemEval 2018 Task 1: Affect in Tweets

| Split | Samples |
|-------|---------|
| Train | 3,257 |
| Validation | 374 |
| Test | 1,421 |

**4 Classes**: anger (43%), joy (22%), optimism (9%), sadness (26%)

> Note: Class imbalance — optimism is severely underrepresented (9% of training data), which affects its classification performance.

## Approach

### Model Architecture
- **Base**: `distilbert-base-uncased` (~66M parameters)
- **Adapter**: LoRA with `r=16, α=32, dropout=0.1`
- **Target modules**: `q_lin`, `v_lin` (attention query and value projections)
- **Trainable parameters**: 888,580 / 67,845,128 (**1.31%**)

### Training Configuration
| Parameter | Value |
|-----------|-------|
| Learning rate | 2e-4 |
| Epochs | 10 (with early stopping, patience=3) |
| Batch size | 16 |
| Weight decay | 0.01 |
| Warmup ratio | 0.1 |
| Mixed precision | FP16 (GPU) |

### Perturbation Types for Robustness Evaluation
| Perturbation | Description | Example |
|:------------|:------------|:--------|
| **Typos** | Random char swap/insert/delete | "happy" → "hpapy" |
| **Case changes** | Random capitalization | "I am happy" → "i AM hApPy" |
| **Synonym swap** | WordNet-based replacement (nlpaug) | "happy" → "glad" |
| **Truncation** | Remove last 30-50% of text | "I feel great today" → "I feel" |
| **Emoji injection** | Insert random emojis | "sad day" → "sad 🎉 day 💀" |
| **Keyboard noise** | Adjacent-key substitutions | "hello" → "hwllo" |
| **Repetition noise** | Duplicate random characters | "great" → "greeeat" |

## Results

### Baseline vs Fine-Tuned Performance

| Metric | Baseline (Random Head) | LoRA Fine-Tuned | Improvement |
|--------|:----------------------:|:---------------:|:-----------:|
| **Accuracy** | 0.2484 | **0.8044** | +0.5560 |
| **F1 (Macro)** | 0.1427 | **0.7673** | +0.6247 |
| **F1 (Weighted)** | 0.1345 | **0.8041** | +0.6696 |

### Per-Class Performance (Fine-Tuned)

| Class | Precision | Recall | F1 | Support |
|-------|:---------:|:------:|:--:|:-------:|
| anger | 0.858 | 0.866 | 0.862 | 558 |
| joy | 0.798 | 0.818 | 0.808 | 358 |
| optimism | 0.626 | 0.626 | 0.626 | 123 |
| sadness | 0.788 | 0.759 | 0.773 | 382 |

### Robustness Evaluation Summary

| Perturbation | Accuracy | F1 Macro | Accuracy Drop | F1 Drop | Severity |
|:------------|:--------:|:--------:|:-------------:|:-------:|:--------:|
| Clean | 0.8044 | 0.7673 | — | — | — |
| **Truncation** | 0.6108 | 0.5704 | **-0.1935** | **-0.1969** | 🔴 Severe |
| **Keyboard noise** | 0.6636 | 0.6006 | **-0.1407** | **-0.1667** | 🔴 Severe |
| Repetition noise | 0.7375 | 0.6724 | -0.0669 | -0.0949 | 🟡 High |
| Typos | 0.7460 | 0.7072 | -0.0584 | -0.0601 | 🟡 High |
| Emoji injection | 0.7910 | 0.7400 | -0.0134 | -0.0273 | 🟢 Low |
| Case changes | 0.8044 | 0.7673 | 0.0000 | 0.0000 | 🟢 None |
| Synonym swap | 0.8044 | 0.7673 | 0.0000 | 0.0000 | 🟢 None |

### Per-Class Vulnerability

| Class | Most Vulnerable To | F1 Drop |
|-------|:------------------:|:-------:|
| anger | truncation | -0.179 |
| joy | truncation | -0.167 |
| optimism | keyboard_noise | **-0.224** |
| sadness | truncation | -0.222 |

## Failure Analysis

### Why Truncation Hurts Most (-19.4% accuracy)
Truncation caused the largest accuracy drop because tweet emotion often depends on sentiment expressed **later in the text** — emotional payoff, conclusions, or qualifiers that appear at the end. Removing the last 30-50% of a tweet strips away the emotional climax while preserving neutral setup text. This is especially damaging for sadness (-22.2% F1 drop), where tweets often start with a factual setup and conclude with the emotional expression.

### Why Keyboard Noise is Severe (-14.1% accuracy)
Adjacent-key character substitutions create tokens that are out-of-vocabulary (OOV) for DistilBERT's WordPiece tokenizer. Unlike simple case changes, keyboard noise produces completely novel subword tokens that the model has never seen, breaking the semantic representation. Optimism class was hit hardest (-22.4% F1 drop) because its already-small training set (9% of data) means the model has fewer examples to build robust representations for optimistic vocabulary.

### Why Case Changes and Synonyms Have Zero Impact
- **Case changes**: DistilBERT uses an **uncased** tokenizer that lowercases all inputs before tokenization. Random capitalization has literally zero effect on model inputs.
- **Synonym swap**: Tweet text is often informal, hashtagged, and mention-heavy. WordNet has limited coverage of social media vocabulary, so the synonym augmenter couldn't find valid replacements for most words, resulting in near-identical perturbed text.

### Why Emoji Injection is Minimal (-1.3% accuracy)
DistilBERT's tokenizer maps unknown Unicode characters (including emojis) to `[UNK]` tokens. A few scattered `[UNK]` tokens don't significantly disrupt the model's understanding of surrounding text because the attention mechanism can learn to ignore uninformative tokens.

## Project Structure

```
├── config.py              # Hyperparameters & constants
├── data_loader.py         # Dataset loading & tokenization
├── baseline.py            # Random-head baseline evaluation
├── train.py               # LoRA fine-tuning with PEFT
├── evaluate.py            # Clean test evaluation
├── perturbations.py       # 7 perturbation functions
├── robustness_eval.py     # Robustness evaluation harness
├── analysis.py            # Comparison plots & failure analysis
├── run_all.py             # End-to-end pipeline orchestrator
├── utils.py               # Shared metrics & plotting utilities
├── requirements.txt       # Dependencies
├── outputs/
│   ├── lora_model/        # Saved LoRA adapter weights
│   ├── plots/             # 9 generated visualizations
│   └── reports/           # JSON results & analysis
└── README.md              # This file
```

## Quick Start

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (baseline → train → eval → robustness → analysis)
python run_all.py

# Or run individual steps:
python baseline.py          # Baseline evaluation
python train.py             # LoRA fine-tuning
python evaluate.py          # Clean test evaluation
python robustness_eval.py   # Adversarial robustness evaluation
python analysis.py          # Generate comparison plots
```

## Key Technologies

- **PyTorch** — Deep learning framework
- **Hugging Face Transformers** — Model architecture & tokenization
- **PEFT** — LoRA adapters for parameter-efficient fine-tuning
- **Hugging Face Datasets** — Dataset loading
- **nlpaug** — WordNet-based synonym perturbations (NLP robustness standard)
- **scikit-learn** — Evaluation metrics
- **matplotlib / seaborn** — Visualization

## Future Work

1. **Adversarial training**: Augment training data with perturbed examples (especially truncation and keyboard noise) and retrain to improve robustness
2. **Larger perturbation sweep**: Vary intensity from 0.1 to 0.9 to map degradation curves
3. **TextAttack integration**: Use standard adversarial attack recipes (TextFooler, DeepWordBug) for comprehensive benchmarking
4. **Cross-dataset evaluation**: Test on out-of-domain emotion datasets to measure generalization
5. **Ensemble methods**: Combine character-level and word-level models for noise resilience

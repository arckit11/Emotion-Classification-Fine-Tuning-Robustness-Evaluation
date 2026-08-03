"""
Centralized configuration for the Emotion Classifier project.
All hyperparameters, paths, and constants in one place.
"""

import os
import torch

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "lora_model")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")

# Create directories
for d in [OUTPUT_DIR, MODEL_DIR, PLOTS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────────────────────────────
# Device
# ──────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print(f"[Config] Using GPU: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("[Config] Using Apple MPS")
else:
    DEVICE = torch.device("cpu")
    print("[Config] Using CPU (training will be slower)")

# ──────────────────────────────────────────────
# Model
# ──────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
NUM_LABELS = 4

# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────
DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "emotion"
LABEL_NAMES = ["anger", "joy", "optimism", "sadness"]
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}

# ──────────────────────────────────────────────
# LoRA Hyperparameters
# ──────────────────────────────────────────────
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
LORA_TARGET_MODULES = ["q_lin", "v_lin"]

# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
LEARNING_RATE = 2e-4
NUM_EPOCHS = 10
BATCH_SIZE = 16
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
EARLY_STOPPING_PATIENCE = 3
METRIC_FOR_BEST_MODEL = "f1_macro"
SEED = 42

# ──────────────────────────────────────────────
# Perturbation Settings
# ──────────────────────────────────────────────
PERTURBATION_INTENSITY = 0.3  # Fraction of words/chars to perturb
PERTURBATION_TYPES = [
    "typos",
    "case_changes",
    "synonym_swap",
    "truncation",
    "emoji_injection",
    "keyboard_noise",
    "repetition_noise",
]

# ──────────────────────────────────────────────
# Robustness-Aware Fine-Tuning Settings
# ──────────────────────────────────────────────
ROBUST_MODEL_DIR = os.path.join(OUTPUT_DIR, "robust_lora_model")
os.makedirs(ROBUST_MODEL_DIR, exist_ok=True)

# Only augment with perturbations that caused measurable damage
AUGMENTATION_PERTURBATIONS = [
    "typos",
    "truncation",
    "keyboard_noise",
    "repetition_noise",
]
AUGMENTATION_RATIO = 1.0  # 1 perturbed copy per original sample
AUGMENTATION_INTENSITY_RANGE = (0.1, 0.3)  # Variable intensity per sample


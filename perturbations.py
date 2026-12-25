"""
Perturbation functions for robustness evaluation.
Each function takes a text string and returns a perturbed version.
These simulate noisy, adversarial, and real-world input degradation.
"""

import random
import string
import re
from functools import lru_cache

# ──────────────────────────────────────────────
# Keyboard layout for adjacent-key noise
# ──────────────────────────────────────────────
KEYBOARD_ADJACENT = {
    "q": "wa", "w": "qeas", "e": "wrds", "r": "etfs", "t": "rygf",
    "y": "tuhg", "u": "yijh", "i": "uokj", "o": "iplk", "p": "ol",
    "a": "qwsz", "s": "wedxza", "d": "erfcxs", "f": "rtgvcd",
    "g": "tyhbvf", "h": "yujnbg", "j": "uikmnh", "k": "iolmj",
    "l": "opk", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb",
    "b": "vghn", "n": "bhjm", "m": "njk",
}

# ──────────────────────────────────────────────
# Emoji pool for injection
# ──────────────────────────────────────────────
EMOJI_POOL = [
    "😀", "😂", "😍", "🤔", "😢", "😡", "🔥", "💀", "👀", "🎉",
    "❤️", "💯", "🙏", "👍", "👎", "🤷", "🚀", "⭐", "💪", "😤",
    "🥺", "😭", "🤣", "😎", "🤯", "💔", "✨", "🙄", "😴", "🤡",
]


def perturb_typos(text, intensity=0.3):
    """
    Introduce random typos: character swaps, insertions, deletions.
    intensity: fraction of words to perturb.
    """
    words = text.split()
    n_perturb = max(1, int(len(words) * intensity))
    indices = random.sample(range(len(words)), min(n_perturb, len(words)))

    for idx in indices:
        word = words[idx]
        if len(word) < 2:
            continue

        op = random.choice(["swap", "insert", "delete", "duplicate"])
        chars = list(word)
        pos = random.randint(0, len(chars) - 1)

        if op == "swap" and len(chars) > 1:
            # Swap two adjacent characters
            swap_pos = min(pos, len(chars) - 2)
            chars[swap_pos], chars[swap_pos + 1] = chars[swap_pos + 1], chars[swap_pos]
        elif op == "insert":
            # Insert a random character
            chars.insert(pos, random.choice(string.ascii_lowercase))
        elif op == "delete" and len(chars) > 1:
            # Delete a character
            chars.pop(pos)
        elif op == "duplicate":
            # Duplicate a character
            chars.insert(pos, chars[pos])

        words[idx] = "".join(chars)

    return " ".join(words)


def perturb_case_changes(text, intensity=0.3):
    """
    Randomly change the case of characters/words.
    Simulates inconsistent capitalization in user-generated text.
    """
    words = text.split()
    n_perturb = max(1, int(len(words) * intensity))
    indices = random.sample(range(len(words)), min(n_perturb, len(words)))

    for idx in indices:
        op = random.choice(["upper", "lower", "title", "random"])
        if op == "upper":
            words[idx] = words[idx].upper()
        elif op == "lower":
            words[idx] = words[idx].lower()
        elif op == "title":
            words[idx] = words[idx].title()
        elif op == "random":
            words[idx] = "".join(
                c.upper() if random.random() > 0.5 else c.lower()
                for c in words[idx]
            )

    return " ".join(words)


def perturb_synonym_swap(text, intensity=0.3):
    """
    Replace words with WordNet synonyms using nlpaug.
    This is the standard approach in NLP robustness research.

    Errors are deliberately not caught: a silent fallback to the original
    text reports a false "0% accuracy drop" when NLTK data is missing.
    """
    import nlpaug.augmenter.word as naw

    _ensure_nltk_data()
    aug = naw.SynonymAug(
        aug_src="wordnet",
        aug_p=intensity,
        aug_min=1,
        aug_max=max(1, int(len(text.split()) * intensity)),
    )
    augmented = aug.augment(text)
    # nlpaug may return a list
    if isinstance(augmented, list):
        return augmented[0] if augmented else text
    return augmented


@lru_cache(maxsize=None)
def _ensure_nltk_data():
    """Download the NLTK resources that synonym swapping needs, once."""
    import nltk

    for resource in ("wordnet", "omw-1.4", "averaged_perceptron_tagger_eng"):
        nltk.download(resource, quiet=True)


def perturb_truncation(text, intensity=0.3):
    """
    Truncate the text by removing the last portion.
    Simulates incomplete inputs, cut-off messages, or character limits.
    intensity: fraction of text to remove (0.2 = remove last 20%).
    """
    words = text.split()
    if len(words) <= 1:
        return text

    # Remove between 20% and 50% of words from the end
    remove_frac = 0.2 + (intensity * 0.3)  # Scale with intensity
    keep_count = max(1, int(len(words) * (1 - remove_frac)))
    return " ".join(words[:keep_count])


def perturb_emoji_injection(text, intensity=0.3):
    """
    Insert random emojis at random positions in the text.
    Simulates emoji-heavy social media content that may confuse models.
    """
    words = text.split()
    n_inject = max(1, int(len(words) * intensity))

    for _ in range(n_inject):
        emoji = random.choice(EMOJI_POOL)
        pos = random.randint(0, len(words))
        words.insert(pos, emoji)

    return " ".join(words)


def perturb_keyboard_noise(text, intensity=0.3):
    """
    Replace characters with adjacent keyboard characters.
    Simulates fat-finger typing errors on a QWERTY keyboard.
    """
    chars = list(text.lower())
    n_perturb = max(1, int(len(chars) * intensity * 0.3))  # More conservative
    positions = random.sample(
        [i for i, c in enumerate(chars) if c in KEYBOARD_ADJACENT],
        min(n_perturb, sum(1 for c in chars if c in KEYBOARD_ADJACENT)),
    )

    for pos in positions:
        char = chars[pos]
        if char in KEYBOARD_ADJACENT:
            chars[pos] = random.choice(KEYBOARD_ADJACENT[char])

    return "".join(chars)


def perturb_repetition_noise(text, intensity=0.3):
    """
    Duplicate random characters to simulate emphasis or typing errors.
    E.g., "great" → "greeeat", "so" → "soooo"
    """
    words = text.split()
    n_perturb = max(1, int(len(words) * intensity))
    indices = random.sample(range(len(words)), min(n_perturb, len(words)))

    for idx in indices:
        word = words[idx]
        if len(word) < 2:
            continue

        # Pick a character to repeat
        pos = random.randint(0, len(word) - 1)
        repeats = random.randint(2, 4)
        words[idx] = word[:pos] + word[pos] * repeats + word[pos + 1 :]

    return " ".join(words)


# ──────────────────────────────────────────────
# Registry: maps perturbation names to functions
# ──────────────────────────────────────────────
PERTURBATION_REGISTRY = {
    "typos": perturb_typos,
    "case_changes": perturb_case_changes,
    "synonym_swap": perturb_synonym_swap,
    "truncation": perturb_truncation,
    "emoji_injection": perturb_emoji_injection,
    "keyboard_noise": perturb_keyboard_noise,
    "repetition_noise": perturb_repetition_noise,
}


def apply_perturbation(texts, perturbation_name, intensity=0.3, seed=42):
    """
    Apply a named perturbation to a list of texts.

    Args:
        texts: list of strings
        perturbation_name: key in PERTURBATION_REGISTRY
        intensity: perturbation strength (0.0 to 1.0)
        seed: random seed for reproducibility

    Returns:
        list of perturbed strings
    """
    random.seed(seed)
    perturb_fn = PERTURBATION_REGISTRY[perturbation_name]

    perturbed = []
    for text in texts:
        perturbed.append(perturb_fn(text, intensity=intensity))

    return perturbed


# ──────────────────────────────────────────────
# Demo / test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    sample = "I am feeling really happy and excited about this wonderful day"

    print(f"Original: {sample}\n")
    for name, fn in PERTURBATION_REGISTRY.items():
        random.seed(42)
        result = fn(sample, intensity=0.3)
        print(f"  {name:20s} → {result}")

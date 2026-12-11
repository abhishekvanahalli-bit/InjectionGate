"""Shared settings for InjectionGate."""

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
THRESHOLD_FILE = RESULTS_DIR / "threshold.json"
MODES_FILE = RESULTS_DIR / "security_modes.json"  # written by combine_layers.py (E6)
DEBERTA_MODES_FILE = RESULTS_DIR / "thresholds_constrained.json"  # written by constrained_threshold.py (E5)
DEFAULT_MODE = "balanced"

MODEL_ID = os.getenv("IG_MODEL", "protectai/deberta-v3-base-prompt-injection-v2")
DEFAULT_THRESHOLD = 0.5  # production setting = config D (rules + model @ 0.5)
CPU_THREADS = int(os.getenv("IG_THREADS", "3"))  # leave CPU room for Windows


def load_threshold():
    """Threshold used by the API and the demo.

    Default 0.5 = the best balance in our evaluation (config D).
    The tuned value saved in results/threshold.json (0.0001) raised over-defense
    from 43% to 62%, so it is kept only as an experiment record and NOT used by default.
    To try another value:  set IG_THRESHOLD=0.0001   (Windows Command Prompt)
    """
    value = os.getenv("IG_THRESHOLD")
    try:
        return float(value) if value else DEFAULT_THRESHOLD
    except ValueError:
        return DEFAULT_THRESHOLD


def load_security_modes():
    """Security modes from results/security_modes.json, e.g. {"balanced": {"threshold": 0.93, ...}}.

    Returns an empty dict if the file is missing (then only the classic mode is available).
    """
    try:
        with open(MODES_FILE, encoding="utf-8") as f:
            return json.load(f)["modes"]
    except (OSError, KeyError, ValueError):
        return {}


def load_deberta_mode_thresholds():
    """DeBERTa-only thresholds per mode (E5). Used when the TF-IDF layer cannot read the text (E8).

    Falls back to the default threshold for any mode that is missing.
    """
    try:
        with open(DEBERTA_MODES_FILE, encoding="utf-8") as f:
            modes = json.load(f)["modes"]
        return {m: float(v["threshold"]) for m, v in modes.items()}
    except (OSError, KeyError, ValueError):
        return {}

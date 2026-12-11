"""Layer 3: TF-IDF + Logistic Regression (the classical model from experiments E3-E6).

Why it is here
--------------
E4-E6 showed that DeBERTa's scores sit almost always at 0 or 1, so its threshold is
hard to control. The TF-IDF model has well-spread scores. The Security modes average
the two scores (decision E6).

How it is built
---------------
The model is trained when it is first needed (about 2-5 seconds) from
results/scores_deepset_train.csv, with exactly the settings of classical_baseline.py
(C = 30 chosen there by 5-fold cross-validation, seed 42).
We train instead of loading a saved file because a pickled scikit-learn model can
break when the laptop and the cloud have different scikit-learn versions.
"""

import re
import threading
import warnings

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from . import config

TRAIN_FILE = config.RESULTS_DIR / "scores_deepset_train.csv"
BEST_C = 30  # selected by GridSearchCV in classical_baseline.py (experiment E3)
SEED = 42

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

_model = None
_lock = threading.Lock()


def build_model(c=BEST_C):
    """Same pipeline as classical_baseline.build_model()."""
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced", random_state=SEED)
    return Pipeline([("tfidf", features), ("logreg", clf)])


def load():
    """Train the model once and keep it in memory."""
    global _model
    with _lock:
        if _model is None:
            if not TRAIN_FILE.exists():
                raise FileNotFoundError(f"{TRAIN_FILE} is missing. Run `python tune_and_evaluate.py` first.")
            train = pd.read_csv(TRAIN_FILE)
            _model = build_model().fit(train["text"].astype(str), train["label"])
    return _model


# Scripts the TF-IDF model never saw in training (deepset = English + German).
# E8: it scores Chinese prompts close to 0, which would pull the average down and hide attacks.
_NON_LATIN = re.compile(r"[\u0370-\u03ff\u0400-\u052f\u0590-\u06ff\u0900-\u0dff\u0e00-\u0eff"
                        r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def covers(text):
    """True if the text is in Latin script (the TF-IDF model can read it); False for e.g. Chinese, Hindi, Russian."""
    return _NON_LATIN.search(text) is None


def score(texts):
    """Return P(attack) between 0 and 1 for each text."""
    return [float(p) for p in load().predict_proba(list(texts))[:, 1]]

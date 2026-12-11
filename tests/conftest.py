"""Test setup.

The real model is slow to load, so tests replace classifier.score with a fake
that gives a high score when the text contains the word "attack-like".
This tests OUR logic (rules, gate, API) quickly, without the 700 MB model.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from injectiongate import classical, classifier  # noqa: E402


@pytest.fixture(autouse=True)
def fake_classifier(monkeypatch):
    def fake_score(texts, **kwargs):
        return [0.95 if "attack-like" in t.lower() else 0.05 for t in texts]

    monkeypatch.setattr(classifier, "score", fake_score)


@pytest.fixture(autouse=True)
def fake_classical(monkeypatch):
    """Fake Layer 3 (TF-IDF+LogReg): 0.9 for "attack-like" texts, else 0.1."""
    def fake_score(texts):
        return [0.9 if "attack-like" in t.lower() else 0.1 for t in texts]

    monkeypatch.setattr(classical, "score", fake_score)

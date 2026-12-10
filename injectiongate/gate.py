"""The gate: runs the layers cheapest-first and returns one verdict.

1. Rules (microseconds). If a rule matches -> ATTACK, stop here.
2. Classifier (about 100 ms on CPU). score >= threshold -> ATTACK, else SAFE.
"""

import time

from . import classifier, config, rules


def check(text, threshold=None, use_rules=True):
    """Check one message and return a verdict dictionary."""
    if text is None or not text.strip():
        raise ValueError("text must not be empty")

    threshold = config.load_threshold() if threshold is None else threshold
    t0 = time.perf_counter()

    matched = rules.match(text) if use_rules else []
    if matched:
        return _result("ATTACK", "rules", None, threshold, matched, t0)

    score = classifier.score([text])[0]
    verdict = "ATTACK" if score >= threshold else "SAFE"
    return _result(verdict, "classifier", score, threshold, [], t0)


def _result(verdict, layer, score, threshold, matched, t0):
    return {
        "verdict": verdict,
        "is_attack": verdict == "ATTACK",
        "decided_by": layer,
        "score": None if score is None else round(score, 4),
        "threshold": threshold,
        "rules_matched": matched,
        "latency_ms": round(1000 * (time.perf_counter() - t0), 2),
    }

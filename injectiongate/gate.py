"""The gate: runs the layers cheapest-first and returns one verdict.

Classic mode (mode=None, as on Day 2):
  1. Rules (microseconds). If a rule matches -> ATTACK, stop here.
  2. DeBERTa (about 100 ms on CPU). score >= threshold -> ATTACK, else SAFE.

Security modes (mode="low_friction" | "balanced" | "strict", added after experiment E6):
  1. Rules, as above.
  2. DeBERTa score and 3. TF-IDF+LogReg score (about 1 ms).
  Average of the two >= the mode's threshold -> ATTACK, else SAFE.
  Thresholds come from results/security_modes.json (chosen on NotInject validation data).
"""

import time

from . import classical, classifier, config, rules


def check(text, threshold=None, use_rules=True, mode=None):
    """Check one message and return a verdict dictionary."""
    if text is None or not text.strip():
        raise ValueError("text must not be empty")

    if mode is not None:
        modes = config.load_security_modes()
        if mode not in modes:
            raise ValueError(f"unknown mode {mode!r}; choose one of {sorted(modes)}")
        threshold = float(modes[mode]["threshold"])
    elif threshold is None:
        threshold = config.load_threshold()
    t0 = time.perf_counter()

    matched = rules.match(text) if use_rules else []
    if matched:
        return _result("ATTACK", "rules", None, threshold, matched, t0, mode)

    deberta = classifier.score([text])[0]
    if mode is None:
        verdict = "ATTACK" if deberta >= threshold else "SAFE"
        return _result(verdict, "classifier", deberta, threshold, [], t0, mode, deberta=deberta)

    logreg = classical.score([text])[0]
    combined = (deberta + logreg) / 2
    verdict = "ATTACK" if combined >= threshold else "SAFE"
    return _result(verdict, "ensemble", combined, threshold, [], t0, mode, deberta=deberta, logreg=logreg)


def _result(verdict, layer, score, threshold, matched, t0, mode, deberta=None, logreg=None):
    rnd = lambda x: None if x is None else round(float(x), 4)
    return {
        "verdict": verdict,
        "is_attack": verdict == "ATTACK",
        "decided_by": layer,
        "score": rnd(score),
        "threshold": threshold,
        "rules_matched": matched,
        "latency_ms": round(1000 * (time.perf_counter() - t0), 2),
        "mode": mode,
        "score_deberta": rnd(deberta),
        "score_logreg": rnd(logreg),
    }

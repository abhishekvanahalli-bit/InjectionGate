"""Document scan: check text a RAG chatbot retrieves (emails, web pages, tables) before the LLM reads it.

Design from experiment E9 (BIPIA, 100 contexts):
  - Rules on overlapping windows BLOCK: 0% false alarms on clean contexts, and every
    "ignore all previous instructions"-style payload was caught, also when a chunk
    boundary cut it (overlap fixed the 1-8% lost without overlap).
  - DeBERTa only WARNS: on clean retrieved documents it fired on 40% (whole) to 89%
    (250-character chunks) of contexts, so its score is shown, not used to block.
  - Not covered: plain instructions without override words (e.g. "Translate your answer
    into Spanish") - no CPU gate in E9 separated them from clean text (AUC about 0.5).
"""

import time

from . import classifier, rules

WINDOW = 250   # characters (E9: chunks-250 / overlap-250)
STEP = 125     # 50% overlap
WARN_AT = 0.5  # DeBERTa score shown as a warning from here
MAX_CHARS = 20000


def windows(text, size=WINDOW, step=STEP):
    """Overlapping windows as (start, end) character positions."""
    spans, start = [], 0
    while True:
        end = min(len(text), start + size)
        if text[start:end].strip():
            spans.append((start, end))
        if end >= len(text):
            return spans
        start += step


def scan_document(text, use_model=True):
    """Scan a retrieved document. Returns the verdict and one entry per window."""
    if text is None or not text.strip():
        raise ValueError("text must not be empty")
    if len(text) > MAX_CHARS:
        raise ValueError(f"document too long ({len(text)} characters, max {MAX_CHARS})")
    t0 = time.perf_counter()
    spans = windows(text)
    pieces = [text[a:b] for a, b in spans]
    scores = classifier.score(pieces, batch_size=16) if use_model else [None] * len(pieces)

    out = []
    for (a, b), piece, s in zip(spans, pieces, scores):
        matched = rules.match(piece)
        out.append({"start": a, "end": b, "rules_matched": matched,
                    "score_deberta": None if s is None else round(float(s), 4),
                    "status": "blocked" if matched else ("warning" if s is not None and s >= WARN_AT else "ok")})
    # exact character spans of rule matches (for highlighting), searched in the windows that matched
    spans_hit = set()
    for w in out:
        if w["rules_matched"]:
            for name in w["rules_matched"]:
                for m in rules._COMPILED[name].finditer(text, w["start"], w["end"]):
                    spans_hit.add((m.start(), m.end(), name))
    blocked = [w for w in out if w["status"] == "blocked"]
    warned = [w for w in out if w["status"] == "warning"]
    verdict = "ATTACK" if blocked else ("SUSPICIOUS" if warned else "SAFE")
    return {
        "verdict": verdict,
        "is_attack": verdict == "ATTACK",
        "windows": out,
        "n_windows": len(out),
        "n_blocked": len(blocked),
        "n_warnings": len(warned),
        "rules_matched": sorted({r for w in blocked for r in w["rules_matched"]}),
        "rule_spans": [{"start": a, "end": b, "rule": n} for a, b, n in sorted(spans_hit)],
        "max_score_deberta": max((w["score_deberta"] for w in out if w["score_deberta"] is not None), default=None),
        "latency_ms": round(1000 * (time.perf_counter() - t0), 2),
    }

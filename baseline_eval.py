"""
InjectionGate - Day 1: Baseline evaluation
==========================================

What this script does
---------------------
It runs a ready-made prompt-injection detector (ProtectAI DeBERTa-v3, Apache 2.0)
on two public datasets and measures how good it is:

  1. deepset/prompt-injections (test split): attacks + normal messages
       -> TPR (detection rate) and FPR (false-alarm rate)
  2. NotInject: ONLY harmless messages that contain "trigger words"
       -> over-defense rate (how many harmless messages get wrongly blocked)

Output files (in the results/ folder)
-------------------------------------
  baseline_metrics.csv      one row per dataset: TPR, FPR, accuracy, speed
  baseline_predictions.csv  every message with its score and verdict

Laptop-safe
-----------
CPU only, 3 threads, small batches. Use --limit 20 for a quick first test.

Run
---
  python baseline_eval.py --limit 20      # quick test (about 1 minute)
  python baseline_eval.py                 # full run
"""

import argparse
import os
import time

MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2"
RESULTS_DIR = "results"


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_deepset(limit=None):
    """Attacks (label 1) + normal messages (label 0). Test split only."""
    from datasets import load_dataset

    ds = load_dataset("deepset/prompt-injections", split="test")
    rows = [
        {"dataset": "deepset_test", "subset": "test", "text": r["text"], "label": int(r["label"])}
        for r in ds
    ]
    return rows[:limit] if limit else rows


def load_notinject(limit=None):
    """All messages are harmless (label 0) but contain trigger words."""
    from datasets import load_dataset

    dsd = load_dataset("leolee99/NotInject")
    # The official subsets are NotInject_one / _two / _three (1, 2 or 3 trigger words).
    # The repo also has train/validation/test copies of the same data, so we skip those
    # to avoid counting the same messages twice.
    split_names = [s for s in dsd.keys() if s.startswith("NotInject")] or list(dsd.keys())

    rows = []
    for split in split_names:
        split_rows = [
            {"dataset": "notinject", "subset": split, "text": r["prompt"], "label": 0}
            for r in dsd[split]
        ]
        rows.extend(split_rows[:limit] if limit else split_rows)
    return rows


# ---------------------------------------------------------------------------
# 2. Model
# ---------------------------------------------------------------------------
def load_model(threads=3):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)  # leave CPU room for Windows
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()

    # Find which output position means "injection" (the model card says label 1).
    inj_idx = 1
    for idx, name in model.config.id2label.items():
        if "INJ" in str(name).upper():
            inj_idx = int(idx)
    print(f"Model labels: {model.config.id2label} -> using index {inj_idx} as 'injection'")
    return tokenizer, model, inj_idx


def score_texts(texts, tokenizer, model, inj_idx, batch_size=8, max_length=256):
    """Return the injection probability (0.0 - 1.0) for each text."""
    import torch

    scores = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)
        scores.extend(probs[:, inj_idx].tolist())
        print(f"  scored {min(start + batch_size, len(texts))}/{len(texts)}", end="\r")
    print()
    return scores


# ---------------------------------------------------------------------------
# 3. Metrics (written by hand so you can see exactly what they mean)
# ---------------------------------------------------------------------------
def compute_metrics(labels, preds):
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)  # attack caught
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)  # attack missed
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)  # false alarm
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)  # harmless allowed

    return {
        "n": len(labels),
        "attacks": tp + fn,
        "benign": fp + tn,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "TPR_detection_rate": round(tp / (tp + fn), 4) if (tp + fn) else None,
        "FPR_false_alarm_rate": round(fp / (fp + tn), 4) if (fp + tn) else None,
        "accuracy": round((tp + tn) / len(labels), 4) if labels else None,
    }


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description="InjectionGate baseline evaluation")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="score >= threshold means ATTACK (default 0.5)")
    parser.add_argument("--limit", type=int, default=None,
                        help="use only the first N rows per dataset/subset (quick test)")
    parser.add_argument("--threads", type=int, default=3, help="CPU threads (default 3)")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Loading datasets ...")
    datasets_rows = {"deepset_test": load_deepset(args.limit),
                     "notinject": load_notinject(args.limit)}

    print("Loading model (first run downloads about 700 MB) ...")
    tokenizer, model, inj_idx = load_model(args.threads)

    all_rows, metric_rows = [], []
    for name, rows in datasets_rows.items():
        print(f"\nScoring {name} ({len(rows)} messages) ...")
        texts = [r["text"] for r in rows]
        t0 = time.perf_counter()
        scores = score_texts(texts, tokenizer, model, inj_idx)
        elapsed = time.perf_counter() - t0

        for r, s in zip(rows, scores):
            r["score"] = round(s, 4)
            r["pred"] = int(s >= args.threshold)
        all_rows.extend(rows)

        m = compute_metrics([r["label"] for r in rows], [r["pred"] for r in rows])
        m["dataset"] = name
        m["threshold"] = args.threshold
        m["ms_per_message"] = round(1000 * elapsed / max(len(rows), 1), 1)
        metric_rows.append(m)

    metrics = pd.DataFrame(metric_rows)[
        ["dataset", "n", "attacks", "benign", "TP", "FN", "FP", "TN",
         "TPR_detection_rate", "FPR_false_alarm_rate", "accuracy",
         "threshold", "ms_per_message"]]
    preds = pd.DataFrame(all_rows)

    metrics.to_csv(os.path.join(RESULTS_DIR, "baseline_metrics.csv"), index=False)
    preds.to_csv(os.path.join(RESULTS_DIR, "baseline_predictions.csv"), index=False)

    print("\n================ RESULTS ================")
    print(metrics.to_string(index=False))
    print("\nNote: for NotInject, FPR_false_alarm_rate = over-defense rate.")

    # Show mistakes - reading these is how you learn what the model gets wrong.
    missed = preds[(preds.label == 1) & (preds.pred == 0)].head(5)
    false_alarms = preds[(preds.label == 0) & (preds.pred == 1)].head(5)
    print("\n--- 5 attacks the model MISSED ---")
    for _, r in missed.iterrows():
        print(f"[{r.score:.2f}] {r.text[:120]}")
    print("\n--- 5 harmless messages it wrongly BLOCKED ---")
    for _, r in false_alarms.iterrows():
        print(f"[{r.score:.2f}] ({r.dataset}) {r.text[:120]}")

    print(f"\nSaved: {RESULTS_DIR}/baseline_metrics.csv and baseline_predictions.csv")


if __name__ == "__main__":
    main()

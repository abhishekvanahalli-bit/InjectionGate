"""
InjectionGate - Day 2: tune the threshold and compare BEFORE vs AFTER
=====================================================================

Steps
-----
1. Score every message once with the classifier and cache the scores in
   results/scores_<dataset>.csv (so later runs take seconds, not minutes).
2. Tune the threshold on the deepset TRAIN split only
   (we never tune on the test data - that would be cheating).
3. Compare 5 configurations on the deepset TEST split and on NotInject:
     A  model @ 0.5          (baseline = BEFORE)
     B  model @ tuned threshold
     C  rules only
     D  rules + model @ 0.5
     E  rules + model @ tuned threshold   (InjectionGate = AFTER)

Output
------
  results/threshold.json        the tuned threshold (experiment record; the API/demo use 0.5)
  results/threshold_curve.csv   TPR / FPR for every threshold on the train split
  results/final_metrics.csv     the BEFORE vs AFTER table for your report

Run
---
  python tune_and_evaluate.py            (uses cached scores if present)
  python tune_and_evaluate.py --rescore  (forces re-scoring)
"""

import argparse
import json

import pandas as pd

from baseline_eval import compute_metrics
from injectiongate import classifier, config, rules


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data():
    from datasets import load_dataset

    data = {}
    for split in ("train", "test"):
        ds = load_dataset("deepset/prompt-injections", split=split)
        data[f"deepset_{split}"] = pd.DataFrame(
            {"text": ds["text"], "label": [int(x) for x in ds["label"]]})

    dsd = load_dataset("leolee99/NotInject")
    splits = [s for s in dsd.keys() if s.startswith("NotInject")] or list(dsd.keys())
    texts = [t for s in splits for t in dsd[s]["prompt"]]
    data["notinject"] = pd.DataFrame({"text": texts, "label": [0] * len(texts)})
    return data


def get_scores(name, df, rescore):
    """Score with the classifier once, then reuse the cached CSV."""
    cache = config.RESULTS_DIR / f"scores_{name}.csv"
    if cache.exists() and not rescore:
        cached = pd.read_csv(cache)
        if len(cached) == len(df):
            print(f"Using cached scores for {name}")
            return cached["score"].tolist()
    print(f"Scoring {name} ({len(df)} messages) ...")
    scores = classifier.score(df["text"].tolist(), show_progress=True)
    out = df.copy()
    out["score"] = scores
    out.to_csv(cache, index=False)
    return scores


# ---------------------------------------------------------------------------
# Threshold tuning (train split only)
# ---------------------------------------------------------------------------
def tune_threshold(labels, scores):
    """Pick the threshold with the best (TPR - FPR) on the train split.

    (TPR - FPR) is called Youden's J: it rewards catching attacks and punishes
    false alarms equally. Ties go to the HIGHER threshold (fewer false alarms).
    """
    candidates = sorted(set(round(s, 4) for s in scores) | {0.5})
    curve = []
    for t in candidates:
        preds = [int(s >= t) for s in scores]
        m = compute_metrics(labels, preds)
        curve.append({"threshold": t, "TPR": m["TPR_detection_rate"],
                      "FPR": m["FPR_false_alarm_rate"]})
    curve_df = pd.DataFrame(curve)
    curve_df["J"] = curve_df["TPR"] - curve_df["FPR"]
    best = curve_df.sort_values(["J", "threshold"], ascending=[False, False]).iloc[0]
    return float(best["threshold"]), best, curve_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rescore", action="store_true", help="ignore cached scores")
    args = parser.parse_args()
    config.RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading datasets ...")
    data = load_data()
    for name, df in data.items():
        df["score"] = get_scores(name, df, args.rescore)
        df["rule_hit"] = [int(bool(rules.match(t))) for t in df["text"]]

    # 1) Tune on TRAIN only
    train = data["deepset_train"]
    thr, best, curve = tune_threshold(train["label"].tolist(), train["score"].tolist())
    curve.to_csv(config.RESULTS_DIR / "threshold_curve.csv", index=False)
    with open(config.THRESHOLD_FILE, "w", encoding="utf-8") as f:
        json.dump({"threshold": thr, "tuned_on": "deepset_train",
                   "train_TPR": float(best["TPR"]), "train_FPR": float(best["FPR"])}, f, indent=2)
    print(f"\nTuned threshold (on train): {thr:.4f}  "
          f"(train TPR={best['TPR']:.3f}, FPR={best['FPR']:.3f})")

    # 2) Compare configurations on the held-out data
    configs = {
        "A model@0.5 (BEFORE)": lambda df: (df["score"] >= 0.5),
        "B model@tuned": lambda df: (df["score"] >= thr),
        "C rules only": lambda df: (df["rule_hit"] == 1),
        "D rules+model@0.5": lambda df: (df["rule_hit"] == 1) | (df["score"] >= 0.5),
        "E rules+model@tuned (AFTER)": lambda df: (df["rule_hit"] == 1) | (df["score"] >= thr),
    }
    rows = []
    for ds_name in ("deepset_test", "notinject"):
        df = data[ds_name]
        for cfg_name, rule in configs.items():
            preds = rule(df).astype(int).tolist()
            m = compute_metrics(df["label"].tolist(), preds)
            rows.append({"dataset": ds_name, "config": cfg_name, **m})
    final = pd.DataFrame(rows)[["dataset", "config", "n", "TP", "FN", "FP", "TN",
                                "TPR_detection_rate", "FPR_false_alarm_rate", "accuracy"]]
    final.to_csv(config.RESULTS_DIR / "final_metrics.csv", index=False)

    print("\n================ BEFORE vs AFTER ================")
    print(final.to_string(index=False))
    print("\nOn notinject, FPR_false_alarm_rate = over-defense rate (lower is better).")

    # 3) Show what the rules got wrong on NotInject (harmless messages they blocked)
    bad = data["notinject"][data["notinject"]["rule_hit"] == 1]
    print(f"\nRules wrongly blocked {len(bad)} NotInject messages:")
    for t in bad["text"].head(5):
        print(f"  - {t[:110]}  -> {rules.match(t)}")
    print("\nSaved: results/threshold.json, threshold_curve.csv, final_metrics.csv")


if __name__ == "__main__":
    main()

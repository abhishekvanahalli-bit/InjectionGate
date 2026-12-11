"""
InjectionGate - Future work #3: constrained threshold  (experiment E5)
=====================================================================

Question we answer
------------------
"If we allow at most X% of harmless trigger-word messages to be blocked,
 how many attacks can we still catch?"   (X = 5%, 10%, 20%)

Why a new method?
-----------------
- Threshold 0.5 was never chosen for our data.
- Youden's J (Day 2) ignored over-defense and picked 0.0001 -> 62% over-defense.
- In E4 we read the 10% point from the TEST curves. That is peeking at the test set.
Here we pick the threshold on VALIDATION data only and look at the test data ONCE.

Data split (seed 42, fixed)
---------------------------
  Attacks for tuning   : deepset train (546; 203 attacks)
                         DeBERTa never saw it; for TF-IDF+LogReg we use 5-fold
                         out-of-fold scores, so no message is scored by a model that trained on it.
  Over-defense tuning  : NotInject VALIDATION half (170)
  Final test (once)    : deepset test (116) + NotInject TEST half (169)

Rule
----
  threshold = the LOWEST value whose over-defense on NotInject-val is <= X
  (lowest threshold = most attacks caught while the limit still holds).
  The system is "rules OR model >= threshold", same as the app (setup D).

Output
------
  results/constrained_metrics.csv       test results for every model, target and baseline 0.5
  results/thresholds_constrained.json   thresholds the app uses for its Security modes

Run (laptop-light, about 20-40 seconds; needs results/scores_*.csv from Day 2)
---
  python constrained_threshold.py
"""

import json
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from classical_baseline import SEED, build_model, load_cached
from injectiongate import config

TARGETS = {"low_friction": 0.05, "balanced": 0.10, "strict": 0.20}  # max over-defense on NotInject-val


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def blocked(df, col, threshold):
    """Final decision of the gate: rule hit OR model score >= threshold."""
    return (df.rule_hit == 1) | (df[col] >= threshold)


def pick_threshold(val_benign, col, max_od):
    """Lowest threshold with over-defense <= max_od on the validation messages."""
    candidates = np.unique(np.concatenate([val_benign[col].values, [1.0 + 1e-9]]))
    for t in candidates:  # ascending: first one that satisfies the limit catches the most attacks
        if blocked(val_benign, col, t).mean() <= max_od:
            return float(t)
    return 1.0 + 1e-9


def rate(mask):
    k, n = int(mask.sum()), int(len(mask))
    lo, hi = wilson(k, n)
    return k, n, k / n if n else float("nan"), lo, hi


def main():
    train, test, notinject = (load_cached(n) for n in ("deepset_train", "deepset_test", "notinject"))
    ni_val, ni_test = train_test_split(notinject, test_size=0.5, random_state=SEED, shuffle=True)
    ni_val, ni_test = ni_val.copy(), ni_test.copy()
    print(f"NotInject split: validation {len(ni_val)} | test {len(ni_test)}  (seed {SEED})")

    # ---- TF-IDF+LogReg: C from CV (as in E3), then out-of-fold scores for train ----
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(build_model(), {"logreg__C": [0.3, 1, 3, 10, 30]}, cv=cv, scoring="roc_auc", n_jobs=1)
    search.fit(train.text, train.label)
    best_c = search.best_params_["logreg__C"]
    oof_model = build_model().set_params(logreg__C=best_c)
    train["lr_score"] = cross_val_predict(oof_model, train.text, train.label, cv=cv, method="predict_proba")[:, 1]
    for df in (test, ni_val, ni_test):
        df["lr_score"] = search.best_estimator_.predict_proba(df.text)[:, 1]
    print(f"TF-IDF+LogReg: best C = {best_c}; train scores are 5-fold out-of-fold.")

    models = {"DeBERTa": "score", "TF-IDF+LogReg": "lr_score"}
    train_attacks = train[train.label == 1]
    test_attacks, test_benign = test[test.label == 1], test[test.label == 0]

    rows, chosen = [], {}
    for model, col in models.items():
        settings = [("baseline_0.5", None, 0.5)] + [(m, od, None) for m, od in TARGETS.items()]
        for mode, max_od, fixed in settings:
            t = fixed if fixed is not None else pick_threshold(ni_val, col, max_od)
            tpr = rate(blocked(test_attacks, col, t))
            fpr = rate(blocked(test_benign, col, t))
            od = rate(blocked(ni_test, col, t))
            rows.append({
                "model": f"rules + {model}", "mode": mode,
                "target_max_over_defense": max_od if max_od is not None else "",
                "threshold": t,
                "val_over_defense": blocked(ni_val, col, t).mean(),
                "train_TPR": blocked(train_attacks, col, t).mean(),
                "test_TPR": tpr[2], "test_TPR_CI": f"{tpr[3]:.3f}-{tpr[4]:.3f}", "attacks_caught": f"{tpr[0]}/{tpr[1]}",
                "test_FPR": fpr[2], "normal_blocked": f"{fpr[0]}/{fpr[1]}",
                "test_over_defense": od[2], "test_OD_CI": f"{od[3]:.3f}-{od[4]:.3f}", "harmless_blocked": f"{od[0]}/{od[1]}",
            })
            if model == "DeBERTa" and max_od is not None:
                chosen[mode] = {"threshold": t, "max_over_defense_target": max_od,
                                "test_attacks_caught": round(tpr[2], 4), "test_over_defense": round(od[2], 4)}

    table = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "constrained_metrics.csv", index=False)
    with open(config.RESULTS_DIR / "thresholds_constrained.json", "w", encoding="utf-8") as f:
        json.dump({"model": config.MODEL_ID, "method": "lowest threshold with over-defense <= target "
                   "on NotInject validation half (seed 42); system = rules OR model",
                   "modes": chosen}, f, indent=2)

    pd.set_option("display.width", 200)
    show = table[["model", "mode", "threshold", "val_over_defense", "train_TPR",
                  "attacks_caught", "test_TPR", "test_TPR_CI", "normal_blocked",
                  "harmless_blocked", "test_over_defense", "test_OD_CI"]].copy()
    show["threshold"] = show.threshold.map(lambda v: f"{v:.6f}")
    for c in ("val_over_defense", "train_TPR", "test_TPR", "test_over_defense"):
        show[c] = show[c].map(lambda v: f"{v:.1%}")
    print("\n================ E5: CONSTRAINED THRESHOLD (test data seen once) ================")
    print(show.to_string(index=False))
    print("\nApp Security modes (rules + DeBERTa) saved to results/thresholds_constrained.json:")
    for mode, v in chosen.items():
        print(f"  {mode:13s} threshold {v['threshold']:.6f} -> catches {v['test_attacks_caught']:.1%} of attacks, "
              f"blocks {v['test_over_defense']:.1%} of harmless trigger-word messages")
    print("\nSaved: results/constrained_metrics.csv, results/thresholds_constrained.json")


if __name__ == "__main__":
    main()

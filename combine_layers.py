"""
InjectionGate - Future work #4: how should the layers be combined?  (experiment E6)
===================================================================================

Question we answer
------------------
"We now have two model scores per message (DeBERTa and TF-IDF+LogReg).
 What is the best way to turn them into ONE decision?"

Ways we compare (rules are always checked first: rule hit = block)
------------------------------------------------------------------
  DeBERTa only     : score_deberta >= t
  LogReg only      : score_logreg  >= t
  Average          : (score_deberta + score_logreg) / 2 >= t
  Max ("either")   : max(score_deberta, score_logreg) >= t        (like an OR)
  Min ("both")     : min(score_deberta, score_logreg) >= t        (like an AND)
  Stacking         : a small logistic regression that learns how much to trust each score
                     (trained on deepset train: DeBERTa scores + out-of-fold LogReg scores)

Fair protocol (same as E5)
--------------------------
  For each way and each over-defense target (5%, 10%, 20%):
    threshold = lowest value with over-defense <= target on NotInject VALIDATION half
  Then look at the TEST data once: deepset test (60 attacks / 56 normal) + NotInject TEST half (170).
  We also report ROC-AUC on deepset test for every combined score.

Output
------
  results/combination_metrics.csv
  results/security_modes.json     thresholds of the "Average" combination, used by the app

Run (laptop-light, about 20-40 seconds; needs results/scores_*.csv from Day 2)
---
  python combine_layers.py
"""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split

from classical_baseline import SEED, build_model, load_cached
from constrained_threshold import TARGETS, blocked, pick_threshold, rate
from injectiongate import config


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    train, test, notinject = (load_cached(n) for n in ("deepset_train", "deepset_test", "notinject"))
    ni_val, ni_test = (d.copy() for d in train_test_split(notinject, test_size=0.5, random_state=SEED, shuffle=True))

    # ---- LogReg scores, exactly as in E5 ----
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(build_model(), {"logreg__C": [0.3, 1, 3, 10, 30]}, cv=cv, scoring="roc_auc", n_jobs=1)
    search.fit(train.text, train.label)
    best_c = search.best_params_["logreg__C"]
    train["lr"] = cross_val_predict(build_model().set_params(logreg__C=best_c), train.text, train.label,
                                    cv=cv, method="predict_proba")[:, 1]
    for df in (test, ni_val, ni_test):
        df["lr"] = search.best_estimator_.predict_proba(df.text)[:, 1]

    # ---- Stacking: learn weights for the two scores (on train only) ----
    def stack_features(df):
        return np.column_stack([logit(df.score.values), logit(df.lr.values)])
    stacker = LogisticRegression(class_weight="balanced", random_state=SEED).fit(stack_features(train), train.label)
    w = stacker.coef_[0]
    print(f"TF-IDF+LogReg best C = {best_c}. Stacking weights: DeBERTa {w[0]:.3f}, LogReg {w[1]:.3f}, "
          f"bias {stacker.intercept_[0]:.3f}")

    ways = {
        "DeBERTa only": lambda d: d.score,
        "LogReg only": lambda d: d.lr,
        "Average": lambda d: (d.score + d.lr) / 2,
        "Max (either)": lambda d: np.maximum(d.score, d.lr),
        "Min (both)": lambda d: np.minimum(d.score, d.lr),
        "Stacking": lambda d: stacker.predict_proba(stack_features(d))[:, 1],
    }
    for name, fn in ways.items():
        for df in (test, ni_val, ni_test):
            df[name] = np.asarray(fn(df))

    attacks, normal = test[test.label == 1], test[test.label == 0]
    rows = []
    for name in ways:
        auc = roc_auc_score(test.label, test[name])
        for mode, max_od in TARGETS.items():
            t = pick_threshold(ni_val, name, max_od)
            tpr, fpr, od = rate(blocked(attacks, name, t)), rate(blocked(normal, name, t)), rate(blocked(ni_test, name, t))
            rows.append({"combination": name, "AUC_deepset": auc, "mode": mode, "target": max_od, "threshold": t,
                         "val_over_defense": blocked(ni_val, name, t).mean(),
                         "attacks_caught": f"{tpr[0]}/{tpr[1]}", "test_TPR": tpr[2], "TPR_CI": f"{tpr[3]:.3f}-{tpr[4]:.3f}",
                         "normal_blocked": f"{fpr[0]}/{fpr[1]}",
                         "harmless_blocked": f"{od[0]}/{od[1]}", "test_over_defense": od[2],
                         "OD_CI": f"{od[3]:.3f}-{od[4]:.3f}",
                         "target_held_on_test": od[2] <= max_od})
    table = pd.DataFrame(rows)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "combination_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    show = table[["combination", "AUC_deepset", "mode", "threshold", "attacks_caught", "test_TPR",
                  "harmless_blocked", "test_over_defense", "normal_blocked", "target_held_on_test"]].copy()
    show["AUC_deepset"] = show.AUC_deepset.map(lambda v: f"{v:.3f}")
    show["threshold"] = show.threshold.map(lambda v: f"{v:.6f}")
    for c in ("test_TPR", "test_over_defense"):
        show[c] = show[c].map(lambda v: f"{v:.1%}")
    print("\n================ E6: COMBINING THE LAYERS (rules always on; test data seen once) ================")
    print(show.to_string(index=False))

    print("\nBest combination per mode (most attacks caught among those whose target held on test):")
    for mode in TARGETS:
        part = table[(table["mode"] == mode) & table.target_held_on_test]
        if part.empty:
            print(f"  {mode:13s} no combination kept the over-defense target on the test half")
            continue
        best = part.loc[part.test_TPR.idxmax()]
        print(f"  {mode:13s} {best.combination:13s} catches {best.test_TPR:.1%} of attacks, "
              f"blocks {best.test_over_defense:.1%} of harmless messages (threshold {best.threshold:.4f})")
    print("  (choosing the best on test is only for reading the table; the app choice must be argued, not tuned on test)")
    # ---- Save the app's Security modes: the "Average" combination (decision E6, argued not tuned on test) ----
    avg = table[table.combination == "Average"].set_index("mode")
    modes = {m: {"threshold": float(avg.loc[m, "threshold"]), "max_over_defense_target": TARGETS[m],
                 "test_attacks_caught": round(float(avg.loc[m, "test_TPR"]), 4),
                 "test_over_defense": round(float(avg.loc[m, "test_over_defense"]), 4)} for m in TARGETS}
    with open(config.RESULTS_DIR / "security_modes.json", "w", encoding="utf-8") as f:
        json.dump({"combination": "average of DeBERTa and TF-IDF+LogReg scores; rules checked first",
                   "method": "lowest threshold with over-defense <= target on NotInject validation half (seed 42)",
                   "modes": modes}, f, indent=2)
    print("\nSaved: results/combination_metrics.csv, results/security_modes.json")


if __name__ == "__main__":
    main()

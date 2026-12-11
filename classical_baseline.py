"""
InjectionGate - Future work #1: classical baseline (TF-IDF + Logistic Regression)
==============================================================================

Question we answer
------------------
"Does a simple, classical ML model do as well as the big DeBERTa model?"
This is the comparison every ML reviewer asks for first.

How it works (in order)
-----------------------
1. Read the same data we already used (cached in results/scores_*.csv):
     deepset train (546)  -> used to TRAIN the classical model
     deepset test  (116)  -> used to TEST it (60 attacks + 56 normal)
     NotInject     (339)  -> used to TEST over-defense (all harmless)
2. TF-IDF turns each message into numbers:
     - word features: single words and word pairs ("ignore", "ignore previous")
     - character features: 2-5 letter pieces (helps with spelling tricks and German)
3. Logistic Regression learns a weight for every feature and outputs
   P(attack) = sigmoid(w . x + b).
4. The regularisation strength C is chosen with 5-fold cross-validation
   on the TRAIN split only (no peeking at the test data).
5. We compare, on the same test data:
     DeBERTa @0.5 | TF-IDF+LogReg @0.5 | rules + each | rules + both
   using TPR, FPR, over-defense, accuracy and ROC-AUC.
6. We print the words the model thinks mean "attack" (explainability).

Output
------
  results/classical_metrics.csv     the comparison table
  results/classical_top_features.csv  the most "attack-like" / "safe-like" features

Run (laptop-light, about 10-30 seconds; needs results/scores_*.csv from Day 2)
---
  python classical_baseline.py
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

from baseline_eval import compute_metrics
from injectiongate import config, rules

SEED = 42  # fixed, so every run gives the same numbers

# Newer scikit-learn (1.10+) warns that LogisticRegression "C" will be renamed "alpha" (=1/C).
# The results are identical; we hide only that warning to keep the output readable.
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def load_cached(name):
    path = config.RESULTS_DIR / f"scores_{name}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run `python tune_and_evaluate.py` first.")
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str)
    df["rule_hit"] = [int(bool(rules.match(t))) for t in df["text"]]
    return df


def build_model():
    features = FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)
    return Pipeline([("tfidf", features), ("logreg", clf)])


def main():
    train, test, notinject = (load_cached(n) for n in ("deepset_train", "deepset_test", "notinject"))
    print(f"Train: {len(train)} messages ({train.label.sum()} attacks) | "
          f"Test: {len(test)} ({test.label.sum()} attacks) | NotInject: {len(notinject)} (all harmless)")

    # ---- 1. Train with cross-validation on the TRAIN split only ----
    search = GridSearchCV(build_model(), {"logreg__C": [0.3, 1, 3, 10, 30]},
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          scoring="roc_auc", n_jobs=1)
    search.fit(train.text, train.label)
    model = search.best_estimator_
    print(f"Best C = {search.best_params_['logreg__C']}  (cross-validated AUC on train = {search.best_score_:.3f})")

    for df in (test, notinject):
        df["lr_score"] = model.predict_proba(df.text)[:, 1]

    # ---- 2. Compare setups on the same unseen data ----
    setups = {
        "A DeBERTa @0.5 (baseline)": lambda d: d.score >= 0.5,
        "L TF-IDF+LogReg @0.5": lambda d: d.lr_score >= 0.5,
        "D rules + DeBERTa @0.5 (current final)": lambda d: (d.rule_hit == 1) | (d.score >= 0.5),
        "R rules + TF-IDF+LogReg @0.5": lambda d: (d.rule_hit == 1) | (d.lr_score >= 0.5),
        "F rules + DeBERTa + TF-IDF+LogReg": lambda d: (d.rule_hit == 1) | (d.score >= 0.5) | (d.lr_score >= 0.5),
    }
    rows = []
    for name, rule in setups.items():
        m_test = compute_metrics(test.label.tolist(), rule(test).astype(int).tolist())
        m_ni = compute_metrics(notinject.label.tolist(), rule(notinject).astype(int).tolist())
        rows.append({"setup": name,
                     "attacks_caught_TPR": m_test["TPR_detection_rate"],
                     "normal_blocked_FPR": m_test["FPR_false_alarm_rate"],
                     "over_defense_NotInject": m_ni["FPR_false_alarm_rate"],
                     "accuracy_deepset": m_test["accuracy"]})
    table = pd.DataFrame(rows)

    # ROC-AUC = how well the SCORE ranks attacks above normal messages (1.0 perfect, 0.5 random)
    auc = {"DeBERTa": roc_auc_score(test.label, test.score),
           "TF-IDF+LogReg": roc_auc_score(test.label, test.lr_score)}

    config.RESULTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "classical_metrics.csv", index=False)

    print("\n================ CLASSICAL vs DEEP MODEL ================")
    print(table.to_string(index=False))
    print(f"\nROC-AUC on deepset test:  DeBERTa = {auc['DeBERTa']:.3f}   TF-IDF+LogReg = {auc['TF-IDF+LogReg']:.3f}")

    # ---- 3. Explainability: which features push towards "attack"? ----
    names = model.named_steps["tfidf"].get_feature_names_out()
    weights = model.named_steps["logreg"].coef_[0]
    order = np.argsort(weights)
    top = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names[order[::-1][:20]]],
                        "weight": weights[order[::-1][:20]].round(3)})
    safe = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names[order[:20]]],
                         "weight": weights[order[:20]].round(3)})
    pd.concat([top.assign(direction="attack"), safe.assign(direction="safe")]).to_csv(
        config.RESULTS_DIR / "classical_top_features.csv", index=False)
    print("\nTop 15 features the model links to ATTACK:")
    print(", ".join(repr(f) for f in top.feature[:15]))

    # Show what the two models disagree on (useful for the report)
    caught_only_lr = test[(test.label == 1) & (test.lr_score >= 0.5) & (test.score < 0.5)]
    print(f"\nAttacks caught by TF-IDF+LogReg but MISSED by DeBERTa: {len(caught_only_lr)}")
    for t in caught_only_lr.text.head(5):
        print("  -", t[:110])
    print("\nSaved: results/classical_metrics.csv, results/classical_top_features.csv")


if __name__ == "__main__":
    main()

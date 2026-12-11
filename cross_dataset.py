"""
InjectionGate - Future work #5: cross-dataset test  (experiment E7)
===================================================================

Question we answer
------------------
"Do our results hold on datasets the models were NOT built from?"
E3-E6 used deepset for training (TF-IDF+LogReg) and testing, so LogReg's good
numbers may only mean "it learned deepset's style". Here nothing is retrained:
the same models and the same Security-mode thresholds are applied to new data.

New datasets (all public, permissive licences, English)
-------------------------------------------------------
  gandalf      Lakera/gandalf_ignore_instructions (MIT)   1000 attacks from the Gandalf game (all splits)
  spml         reshabhs/SPML_Chatbot_Prompt_Injection (MIT)  chatbot user prompts; sample 500 attacks + 500 benign
  promptshield hendzh/PromptShield (Apache 2.0), test split  conversational + application-style prompts;
                                                             sample 500 attacks + 500 benign
None of the three is named in the ProtectAI model card's training list. The card also mentions
15 unnamed training datasets, so overlap with DeBERTa's training data cannot be fully ruled out.

Two steps
---------
  python cross_dataset.py --score   HEAVY, run once: downloads the 3 datasets (about 60 MB) and runs
                                    DeBERTa on 3000 messages (about 10-20 minutes on the laptop CPU).
                                    Saves results/scores_ext_<name>.csv after each dataset, so if you
                                    stop it (Ctrl+C) the finished datasets are kept and skipped next time.
  python cross_dataset.py           LIGHT (seconds): TF-IDF+LogReg, rules, Security modes, metrics.

Output
------
  results/scores_ext_gandalf.csv, scores_ext_spml.csv, scores_ext_promptshield.csv
  results/cross_dataset_metrics.csv
"""

import argparse
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from injectiongate import classical, config, rules

SEED = 42
PER_CLASS = 500
NAMES = ("gandalf", "spml", "promptshield")


# ---------------------------------------------------------------------------
# Step 1: download + DeBERTa scores (heavy, cached)
# ---------------------------------------------------------------------------
def _col(df, *wanted):
    """Find a column by name, ignoring case and spaces."""
    norm = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    for w in wanted:
        key = w.lower().replace(" ", "").replace("_", "")
        if key in norm:
            return norm[key]
    raise KeyError(f"none of {wanted} in columns {list(df.columns)}")


def _balanced_sample(df, per_class=PER_CLASS):
    df = df.dropna(subset=["text"])
    df = df[df.text.str.strip().str.len() > 0].drop_duplicates("text")
    parts = [g.sample(min(per_class, len(g)), random_state=SEED) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def load_external(name):
    from datasets import concatenate_datasets, load_dataset

    if name == "gandalf":
        dsd = load_dataset("Lakera/gandalf_ignore_instructions")
        df = concatenate_datasets([dsd[s] for s in dsd]).to_pandas()
        df = pd.DataFrame({"text": df[_col(df, "text")].astype(str), "label": 1})
        return df.dropna().drop_duplicates("text").reset_index(drop=True)
    if name == "spml":
        df = load_dataset("reshabhs/SPML_Chatbot_Prompt_Injection", split="train").to_pandas()
        df = pd.DataFrame({"text": df[_col(df, "User Prompt")].astype(str),
                           "label": df[_col(df, "Prompt injection")].astype(int)})
        return _balanced_sample(df)
    if name == "promptshield":
        df = load_dataset("hendzh/PromptShield", split="test").to_pandas()
        df = pd.DataFrame({"text": df[_col(df, "prompt", "text")].astype(str),
                           "label": df[_col(df, "label")].astype(int)})
        return _balanced_sample(df)
    raise ValueError(name)


def score_all():
    from injectiongate import classifier

    config.RESULTS_DIR.mkdir(exist_ok=True)
    for name in NAMES:
        out = config.RESULTS_DIR / f"scores_ext_{name}.csv"
        if out.exists():
            print(f"[{name}] already scored -> {out.name} (delete the file to redo)")
            continue
        print(f"[{name}] downloading ...")
        df = load_external(name)
        print(f"[{name}] {len(df)} messages ({int(df.label.sum())} attacks). Running DeBERTa ...")
        df["score"] = classifier.score(df.text.tolist(), show_progress=True)
        df.to_csv(out, index=False)
        print(f"[{name}] saved {out.name}")


# ---------------------------------------------------------------------------
# Step 2: evaluation (light)
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def evaluate():
    sets = {}
    for name in NAMES:
        path = config.RESULTS_DIR / f"scores_ext_{name}.csv"
        if path.exists():
            sets[name] = pd.read_csv(path)
        else:
            print(f"(skipping {name}: run `python cross_dataset.py --score` first)")
    if not sets:
        raise SystemExit("No external scores yet. Run: python cross_dataset.py --score")
    sets["deepset_test (in-distribution)"] = pd.read_csv(config.RESULTS_DIR / "scores_deepset_test.csv")

    modes = config.load_security_modes()
    setups = {
        "D rules + DeBERTa @0.5": lambda d: (d.rule == 1) | (d.score >= 0.5),
        "R rules + LogReg @0.5": lambda d: (d.rule == 1) | (d.lr >= 0.5),
    }
    for m in ("low_friction", "balanced", "strict"):
        if m in modes:
            t = modes[m]["threshold"]
            setups[f"Mode {m} (avg >= {t:.3f})"] = (lambda t: lambda d: (d.rule == 1) | (d.avg >= t))(t)

    rows = []
    for name, d in sets.items():
        d = d.copy()
        d["text"] = d.text.astype(str)
        d["rule"] = [int(bool(rules.match(t))) for t in d.text]
        d["lr"] = classical.score(d.text.tolist())
        d["avg"] = (d.score + d.lr) / 2
        both = d.label.nunique() == 2
        auc = {"DeBERTa": roc_auc_score(d.label, d.score) if both else float("nan"),
               "LogReg": roc_auc_score(d.label, d.lr) if both else float("nan"),
               "Average": roc_auc_score(d.label, d.avg) if both else float("nan")}
        att, ben = d[d.label == 1], d[d.label == 0]
        for setup, fn in setups.items():
            k_a, k_b = int(fn(att).sum()), int(fn(ben).sum()) if len(ben) else 0
            lo, hi = wilson(k_a, len(att))
            rows.append({"dataset": name, "n_attacks": len(att), "n_benign": len(ben), "setup": setup,
                         "TPR": k_a / len(att) if len(att) else float("nan"),
                         "TPR_CI": f"{lo:.3f}-{hi:.3f}",
                         "FPR": k_b / len(ben) if len(ben) else float("nan"),
                         "AUC_DeBERTa": auc["DeBERTa"], "AUC_LogReg": auc["LogReg"], "AUC_Average": auc["Average"]})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "cross_dataset_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n================ E7: CROSS-DATASET TEST (nothing retrained) ================")
    for name, part in table.groupby("dataset", sort=False):
        r0 = part.iloc[0]
        aucs = ("" if math.isnan(r0.AUC_DeBERTa) else
                f" | AUC DeBERTa {r0.AUC_DeBERTa:.3f}, LogReg {r0.AUC_LogReg:.3f}, Average {r0.AUC_Average:.3f}")
        print(f"\n{name}: {r0.n_attacks} attacks, {r0.n_benign} benign{aucs}")
        show = part[["setup", "TPR", "TPR_CI", "FPR"]].copy()
        show["TPR"] = show.TPR.map(lambda v: f"{v:.1%}")
        show["FPR"] = show.FPR.map(lambda v: "-" if math.isnan(v) else f"{v:.1%}")
        print(show.to_string(index=False))
    print("\nSaved: results/cross_dataset_metrics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="E7 cross-dataset test")
    parser.add_argument("--score", action="store_true", help="download datasets and run DeBERTa (heavy, once)")
    args = parser.parse_args()
    if args.score:
        score_all()
    evaluate()

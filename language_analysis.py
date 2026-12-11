"""
InjectionGate - Future work #6: does over-defense depend on the language?  (experiment E8)
=========================================================================================

Question we answer
------------------
"Are harmless messages in some languages blocked more often than English ones?
 And are attacks in German caught as often as attacks in English?"

Data (already scored, no download of datasets)
----------------------------------------------
  NotInject (339 harmless trigger-word messages): English and Chinese (+ a few others)
  deepset test (60 attacks / 56 normal): English and German

Language detection
------------------
  langid (offline, BSD licence; `pip install langid`). Messages with Chinese characters
  are labelled Chinese directly. Groups with fewer than 5 messages are merged into "other".

Statistics
----------
  Rates with 95% Wilson intervals; Fisher's exact test English vs each other language.

Output
------
  results/language_metrics.csv

Run (laptop-light, about 10-20 seconds)
---
  pip install langid          (only once)
  python language_analysis.py
"""

import math
import re

import pandas as pd
from scipy.stats import fisher_exact

from injectiongate import classical, config, rules

NAMES = {"en": "English", "zh": "Chinese", "de": "German"}


def language(text):
    import langid
    if re.search(r"[一-鿿]", text):
        return "Chinese"
    return NAMES.get(langid.classify(text)[0], "other")


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def prepare(name):
    d = pd.read_csv(config.RESULTS_DIR / f"scores_{name}.csv")
    d["text"] = d.text.astype(str)
    d["lang"] = d.text.map(language)
    small = d.lang.value_counts()
    d.loc[d.lang.isin(small[small < 5].index), "lang"] = "other"
    d["rule"] = [int(bool(rules.match(t))) for t in d.text]
    d["lr"] = classical.score(d.text.tolist())
    d["avg"] = (d.score + d.lr) / 2
    return d


def main():
    modes = config.load_security_modes()
    gates = {
        "A DeBERTa @0.5": lambda d: d.score >= 0.5,
        "C rules only": lambda d: d.rule == 1,
        "D rules + DeBERTa @0.5": lambda d: (d.rule == 1) | (d.score >= 0.5),
        "R rules + LogReg @0.5": lambda d: (d.rule == 1) | (d.lr >= 0.5),
    }
    for m in ("low_friction", "balanced", "strict"):
        if m in modes:
            gates[f"Mode {m}"] = (lambda t: lambda d: (d.rule == 1) | (d.avg >= t))(modes[m]["threshold"])

    rows = []
    for dataset, label, measure in [("notinject", 0, "over-defense (harmless blocked)"),
                                    ("deepset_test", 0, "false alarms (normal blocked)"),
                                    ("deepset_test", 1, "attacks caught (TPR)")]:
        d = prepare(dataset)
        d = d[d.label == label]
        for gate, fn in gates.items():
            flag = fn(d)
            en_k, en_n = int(flag[d.lang == "English"].sum()), int((d.lang == "English").sum())
            for lang, part in d.groupby("lang"):
                k, n = int(flag[part.index].sum()), len(part)
                lo, hi = wilson(k, n)
                p = float("nan")
                if lang != "English" and en_n:
                    p = fisher_exact([[k, n - k], [en_k, en_n - en_k]])[1]
                rows.append({"dataset": dataset, "measure": measure, "gate": gate, "language": lang,
                             "n": n, "blocked": k, "rate": k / n, "CI_low": lo, "CI_high": hi,
                             "fisher_p_vs_English": p})
    table = pd.DataFrame(rows)
    table.to_csv(config.RESULTS_DIR / "language_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n================ E8: LANGUAGE ANALYSIS ================")
    for (dataset, measure), part in table.groupby(["dataset", "measure"], sort=False):
        print(f"\n{dataset} - {measure}")
        show = part.copy()
        show["cell"] = show.apply(lambda r: f"{r.rate:.1%} ({r.blocked}/{r.n})"
                                  + ("" if math.isnan(r.fisher_p_vs_English) else f" p={r.fisher_p_vs_English:.3g}"),
                                  axis=1)
        print(show.pivot(index="gate", columns="language", values="cell").loc[list(gates)].to_string())
    print("\np = Fisher's exact test against English for the same gate.")
    print("Note: the Security-mode thresholds were chosen on half of NotInject (E5/E6).")
    print("\nSaved: results/language_metrics.csv")


if __name__ == "__main__":
    main()

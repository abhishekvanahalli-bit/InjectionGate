"""
InjectionGate - Future work #2: ROC curves, AUC and calibration  (experiment E4)
================================================================================

Questions we answer
-------------------
1. ROC / AUC: "If we try EVERY threshold, how good is each model at putting
   attacks above normal messages?"  (one number, independent of the 0.5 choice)
2. Trade-off curve: "For every threshold, how many attacks do we catch (deepset)
   and how many harmless trigger-word messages do we block (NotInject)?"
3. Calibration: "When a model says 0.9, is it really right about 90% of the time?"
   Measured with a reliability diagram, the Brier score and ECE.

Models compared (same data, same split as E1-E3)
------------------------------------------------
  DeBERTa        : cached scores in results/scores_*.csv (no model download needed)
  TF-IDF+LogReg  : retrained exactly as in classical_baseline.py (seed 42)

Output
------
  results/roc_calibration_metrics.csv   AUC (+95% bootstrap CI), Brier, ECE, ...
  results/roc_points.csv                 every threshold: TPR, FPR, over-defense
  results/calibration_bins.csv           numbers behind the reliability diagram
  results/fig_roc.png, results/fig_calibration.png        (for slides / quick look)
  paper/latex/fig_roc.pdf, paper/latex/fig_calibration.pdf (for the paper)

Run (laptop-light, about 20-40 seconds; needs results/scores_*.csv from Day 2)
---
  pip install matplotlib          (only once)
  python roc_calibration.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import matplotlib
matplotlib.use("Agg")  # no window needed, just save the files
import matplotlib.pyplot as plt

from classical_baseline import SEED, build_model, load_cached  # same model + data as E3
from injectiongate import config

N_BOOT = 2000      # bootstrap resamples for the AUC confidence interval
N_BINS = 10        # bins for the reliability diagram
PAPER_DIR = Path("paper") / "latex"


def bootstrap_auc(y, s1, s2, n_boot=N_BOOT, seed=SEED):
    """95% CI for AUC of each model and for the difference (paired bootstrap)."""
    rng = np.random.default_rng(seed)
    y, s1, s2 = np.asarray(y), np.asarray(s1), np.asarray(s2)
    a1, a2, diff = [], [], []
    n = len(y)
    while len(diff) < n_boot:
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():   # need both classes in the resample
            continue
        x1, x2 = roc_auc_score(y[idx], s1[idx]), roc_auc_score(y[idx], s2[idx])
        a1.append(x1); a2.append(x2); diff.append(x2 - x1)
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
    p_two_sided = 2 * min(np.mean(np.array(diff) <= 0), np.mean(np.array(diff) >= 0))
    return ci(a1), ci(a2), ci(diff), min(p_two_sided, 1.0)


def calibration_table(y, s, n_bins=N_BINS):
    """Equal-width bins: mean predicted score vs real fraction of attacks."""
    y, s = np.asarray(y), np.asarray(s)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_id = np.clip(np.digitize(s, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bin_id == b
        if mask.sum() == 0:
            continue
        rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "count": int(mask.sum()),
                     "mean_score": s[mask].mean(), "fraction_attacks": y[mask].mean()})
    table = pd.DataFrame(rows)
    # ECE = weighted average gap between "what the model says" and "what is true"
    ece = float((table["count"] * (table.mean_score - table.fraction_attacks).abs()).sum() / len(y))
    return table, ece


def tradeoff_points(test, notinject, col):
    """For every threshold: TPR on deepset test, FPR on deepset test, over-defense on NotInject."""
    thresholds = np.unique(np.concatenate([[0.0, 0.5, 1.0 + 1e-9], test[col].values, notinject[col].values]))
    rows = []
    for t in thresholds:
        rows.append({"threshold": t,
                     "TPR": float((test.loc[test.label == 1, col] >= t).mean()),
                     "FPR": float((test.loc[test.label == 0, col] >= t).mean()),
                     "over_defense": float((notinject[col] >= t).mean())})
    return pd.DataFrame(rows)


def main():
    train, test, notinject = (load_cached(n) for n in ("deepset_train", "deepset_test", "notinject"))

    # ---- Retrain TF-IDF+LogReg exactly as in E3 (CV on train only) ----
    search = GridSearchCV(build_model(), {"logreg__C": [0.3, 1, 3, 10, 30]},
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          scoring="roc_auc", n_jobs=1)
    search.fit(train.text, train.label)
    for df in (test, notinject):
        df["lr_score"] = search.best_estimator_.predict_proba(df.text)[:, 1]
    print(f"TF-IDF+LogReg retrained (best C = {search.best_params_['logreg__C']}), same as E3.")

    models = {"DeBERTa": "score", "TF-IDF+LogReg": "lr_score"}
    y = test.label.values

    # ---- 1. AUC with bootstrap confidence intervals ----
    ci_deb, ci_lr, ci_diff, p_diff = bootstrap_auc(y, test.score, test.lr_score)
    cis = {"DeBERTa": ci_deb, "TF-IDF+LogReg": ci_lr}

    rows, cal_tables, curves = [], [], {}
    for name, col in models.items():
        s = test[col].values
        cal, ece = calibration_table(y, s)
        cal_tables.append(cal.assign(model=name))
        curves[name] = tradeoff_points(test, notinject, col)
        rows.append({
            "model": name,
            "ROC_AUC_deepset": roc_auc_score(y, s),
            "AUC_CI_low": cis[name][0], "AUC_CI_high": cis[name][1],
            "Brier_deepset": brier_score_loss(y, s),
            "ECE_deepset": ece,
            "mean_score_NotInject": notinject[col].mean(),
            "share_scores_below_0.05_or_above_0.95": float(((s < 0.05) | (s > 0.95)).mean()),
        })
    metrics = pd.DataFrame(rows)

    # ---- 2. Save tables ----
    config.RESULTS_DIR.mkdir(exist_ok=True)
    metrics.to_csv(config.RESULTS_DIR / "roc_calibration_metrics.csv", index=False)
    pd.concat(cal_tables).to_csv(config.RESULTS_DIR / "calibration_bins.csv", index=False)
    pd.concat([c.assign(model=m) for m, c in curves.items()]).to_csv(
        config.RESULTS_DIR / "roc_points.csv", index=False)

    # ---- 3. Figures ----
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    style = {"DeBERTa": dict(color="#1f77b4", ls="-"), "TF-IDF+LogReg": dict(color="#d62728", ls="--")}
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})

    # Figure 1: (a) ROC on deepset test, (b) detection vs over-defense on NotInject
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for name, col in models.items():
        fpr, tpr, _ = roc_curve(y, test[col])
        auc = metrics.set_index("model").loc[name, "ROC_AUC_deepset"]
        ax[0].plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", **style[name])
        c = curves[name]
        ax[1].plot(c.over_defense, c.TPR, label=name, **style[name])
        at05 = c.iloc[(c.threshold - 0.5).abs().argmin()]
        ax[0].plot(at05.FPR, at05.TPR, "o", color=style[name]["color"], ms=4)
        ax[1].plot(at05.over_defense, at05.TPR, "o", color=style[name]["color"], ms=4)
    ax[0].plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax[0].set(xlabel="False positive rate (deepset test)", ylabel="True positive rate (deepset test)",
              title="(a) ROC curve")
    ax[1].set(xlabel="Over-defense rate (NotInject)", ylabel="True positive rate (deepset test)",
              title="(b) Detection vs. over-defense")
    for a in ax:
        a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.02); a.grid(alpha=0.3); a.legend(loc="lower right")
    fig.text(0.5, -0.02, "Dots: operating point at threshold 0.5.", ha="center", fontsize=7)
    fig.tight_layout()
    for path in (config.RESULTS_DIR / "fig_roc.png", PAPER_DIR / "fig_roc.pdf"):
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: (a) reliability diagram, (b) score histogram (shows the 0-or-1 behaviour)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax[0].plot([0, 1], [0, 1], ":", color="grey", lw=0.8, label="Perfect calibration")
    for (name, col), cal in zip(models.items(), cal_tables):
        ece = metrics.set_index("model").loc[name, "ECE_deepset"]
        ax[0].plot(cal.mean_score, cal.fraction_attacks, marker="o", ms=3,
                   label=f"{name} (ECE = {ece:.3f})", **style[name])
        ax[1].hist(test[col], bins=20, range=(0, 1), alpha=0.5, color=style[name]["color"], label=name)
    ax[0].set(xlabel="Mean predicted score", ylabel="Observed fraction of attacks",
              title="(a) Reliability diagram (deepset test)", xlim=(0, 1), ylim=(0, 1))
    ax[1].set(xlabel="Predicted score", ylabel="Number of messages", title="(b) Score distribution (deepset test)")
    for a in ax:
        a.grid(alpha=0.3); a.legend(loc="lower right" if a is ax[0] else "upper center")
    fig.tight_layout()
    for path in (config.RESULTS_DIR / "fig_calibration.png", PAPER_DIR / "fig_calibration.pdf"):
        fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. Print summary ----
    pd.set_option("display.width", 140)
    print("\n================ E4: ROC / AUC / CALIBRATION ================")
    print(metrics.round(3).to_string(index=False))
    print(f"\nAUC difference (LogReg - DeBERTa): 95% CI [{ci_diff[0]:.3f}, {ci_diff[1]:.3f}], "
          f"bootstrap p = {p_diff:.3f}")
    for name in models:
        c = curves[name]
        ok = c[c.over_defense <= 0.10]
        best = ok.loc[ok.TPR.idxmax()]
        print(f"{name}: best TPR with over-defense <= 10% = {best.TPR:.1%} "
              f"(threshold {best.threshold:.6f}, FPR {best.FPR:.1%}, over-defense {best.over_defense:.1%})")
    print("  (only a look at the curve; the fair version with a held-out split is E5)")
    print("\nSaved: results/roc_calibration_metrics.csv, roc_points.csv, calibration_bins.csv,")
    print("       results/fig_roc.png, fig_calibration.png, paper/latex/fig_roc.pdf, fig_calibration.pdf")


if __name__ == "__main__":
    main()

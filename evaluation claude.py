"""Final evaluation. The test set is used here to measure, never to choose.

The XGBoost and Random Forest training curves are diagnostics computed from the
training data only. They do not alter the tuned models.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

if __package__:
    from .eda import LABELS, _save
    from .models import SEED
else:
    from eda import LABELS, _save
    from models import SEED

# name -> (display label, colour, line style)
STYLE = {
    "random_forest": ("Random Forest", "#00b894", "-"),
    "xgboost": ("XGBoost", "#6a4ce2", "--"),
}


def threshold_metrics(y, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "recall": float(recall_score(y, pred)),
        "specificity": float(tn / (tn + fp)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2)),
        "accuracy": float(accuracy_score(y, pred)),
        "flagged_fraction": float(pred.mean()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y, prob, threshold: float, samples: int = 2000, seed: int = SEED) -> dict:
    """95% percentile intervals from resampling the test patients."""
    y, prob = np.asarray(y), np.asarray(prob)
    rng = np.random.default_rng(seed)
    draws = {"pr_auc": [], "recall": [], "specificity": []}
    for _ in range(samples):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        pred = prob[i] >= threshold
        draws["pr_auc"].append(average_precision_score(y[i], prob[i]))
        draws["recall"].append(pred[y[i] == 1].mean())
        draws["specificity"].append((~pred[y[i] == 0]).mean())
    return {k: [float(q) for q in np.percentile(v, [2.5, 97.5])] for k, v in draws.items()}


def test_metrics(model, X_test, y_test, f2_threshold: float) -> dict:
    prob = model.predict_proba(X_test)[:, 1]
    prevalence = float(np.mean(y_test))
    return {
        "pr_auc": float(average_precision_score(y_test, prob)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "brier": float(brier_score_loss(y_test, prob)),
        "brier_no_skill": prevalence * (1 - prevalence),
        "at_0.5": threshold_metrics(y_test, prob, 0.5),
        "at_f2_threshold": threshold_metrics(y_test, prob, f2_threshold),
        "ci95_at_f2_threshold": bootstrap_ci(y_test, prob, f2_threshold),
    }


def plot_pr_roc(probs: dict, y_test, outdir) -> Path:
    fig, (pr, roc) = plt.subplots(1, 2, figsize=(12, 5))
    for name, prob in probs.items():
        label, color, line = STYLE[name]
        precision, recall, _ = precision_recall_curve(y_test, prob)
        pr.step(recall, precision, where="post", color=color, ls=line, lw=2,
                label=f"{label} (AP {average_precision_score(y_test, prob):.3f})")
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc.plot(fpr, tpr, color=color, ls=line, lw=2,
                 label=f"{label} (AUC {roc_auc_score(y_test, prob):.3f})")
    pr.axhline(np.mean(y_test), color="#999999", lw=1, ls=":", label="No skill")
    roc.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":", label="No skill")
    pr.set(title="Precision-recall (test set)", xlabel="Recall", ylabel="Precision",
           ylim=(0, 1.02))
    roc.set(title="ROC (test set)", xlabel="False positive rate",
            ylabel="True positive rate (recall)")
    pr.legend(frameon=False, loc="lower left")
    roc.legend(frameon=False, loc="lower right")
    return _save(fig, outdir, "08_pr_roc")


def plot_confusions(metrics: dict, outdir) -> Path:
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3"])
    fig, axes = plt.subplots(len(metrics), 2, figsize=(9, 4 * len(metrics)), squeeze=False)
    for row, (name, m) in zip(axes, metrics.items()):
        for ax, key in zip(row, ["at_0.5", "at_f2_threshold"]):
            c = m[key]["confusion"]
            sns.heatmap([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], annot=True, fmt="d",
                        cmap=cmap, cbar=False, square=True, linewidths=2, ax=ax,
                        xticklabels=["No diabetes", "Diabetes"],
                        yticklabels=["No diabetes", "Diabetes"])
            ax.set(title=f"{STYLE[name][0]}, threshold {m[key]['threshold']:.2f}",
                   xlabel="Predicted", ylabel="Actual")
    fig.suptitle("Confusion matrices (test set)")
    fig.tight_layout()
    return _save(fig, outdir, "09_confusion_matrices")


def xgboost_loss_curve(model, X_train, y_train, outdir, max_rounds: int = 3000,
                       patience: int = 50, seed: int = SEED) -> dict:
    """Log loss per boosting round, stopping on a validation slice of train."""
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed)
    booster = clone(model.named_steps["clf"]).set_params(
        n_estimators=max_rounds, early_stopping_rounds=patience, eval_metric="logloss")
    booster.fit(X_fit, y_fit, eval_set=[(X_fit, y_fit), (X_val, y_val)], verbose=False)
    history = booster.evals_result()
    train, val = history["validation_0"]["logloss"], history["validation_1"]["logloss"]
    best = int(booster.best_iteration)

    fig, ax = plt.subplots(figsize=(8, 5))
    rounds = np.arange(1, len(train) + 1)
    ax.plot(rounds, train, color="#257de0", lw=2, label="Fitting data")
    ax.plot(rounds, val, color="#f47230", lw=2, ls="--", label="Validation data")
    ax.axvline(best + 1, color="#999999", ls=":", label=f"Best round ({best + 1})")
    ax.set(title="XGBoost loss per boosting round", xlabel="Boosting round",
           ylabel="Log loss")
    ax.legend(frameon=False)
    return {"best_round": best + 1, "rounds_run": len(train),
            "best_validation_logloss": float(val[best]),
            "tuned_model_rounds": int(model.named_steps["clf"].n_estimators),
            "figure": str(_save(fig, outdir, "10_xgboost_loss"))}


def random_forest_tree_curve(model, X_train, y_train, outdir,
                             sizes=(25, 50, 75, 100, 150, 200, 300, 400, 500, 675)) -> dict:
    """Out-of-bag PR-AUC as trees are added (no validation split needed)."""
    X = clone(model.named_steps["impute"]).fit_transform(X_train)
    forest = clone(model.named_steps["clf"]).set_params(warm_start=True, oob_score=True)
    if forest.class_weight == "balanced":  # fixed weights, as warm_start requires
        classes = np.unique(y_train)
        weights = compute_class_weight("balanced", classes=classes, y=y_train)
        forest.set_params(class_weight=dict(zip(classes.tolist(), weights.tolist())))
    scores = []
    for size in sizes:
        forest.set_params(n_estimators=size).fit(X, y_train)
        scores.append(float(average_precision_score(
            y_train, forest.oob_decision_function_[:, 1])))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, scores, marker="o", color=STYLE["random_forest"][1], lw=2)
    ax.set(title="Random Forest score as trees are added", xlabel="Number of trees",
           ylabel="Out-of-bag PR-AUC (training data)",
           ylim=(min(scores) - 0.05, max(scores) + 0.05))  # avoid magnifying noise
    return {"trees": list(sizes), "oob_pr_auc": scores,
            "figure": str(_save(fig, outdir, "11_random_forest_trees"))}


def importance(models: dict, X_test, y_test, outdir, repeats: int = 50,
               seed: int = SEED) -> dict:
    """Drop in test PR-AUC when one column is shuffled."""
    results = {}
    for name, model in models.items():
        r = permutation_importance(model, X_test, y_test, scoring="average_precision",
                                   n_repeats=repeats, random_state=seed, n_jobs=-1)
        results[name] = {col: {"mean": float(m), "std": float(s)} for col, m, s in
                         zip(X_test.columns, r.importances_mean, r.importances_std)}

    columns = sorted(X_test.columns,
                     key=lambda c: -sum(r[c]["mean"] for r in results.values()))
    fig, ax = plt.subplots(figsize=(9, 6))
    height, at = 0.8 / len(models), np.arange(len(columns))
    for i, (name, result) in enumerate(results.items()):
        label, color, _ = STYLE[name]
        ax.barh(at + (i - (len(models) - 1) / 2) * height,
                [result[c]["mean"] for c in columns], height * 0.9, color=color,
                xerr=[result[c]["std"] for c in columns], label=label,
                error_kw={"lw": 1, "ecolor": "#666666"})
    ax.set_yticks(at, [LABELS[c] for c in columns])
    ax.invert_yaxis()
    ax.axvline(0, color="#999999", lw=1)
    ax.set(title="Permutation importance (test set, bars ± 1 std)",
           xlabel="Drop in PR-AUC when shuffled", ylabel="Feature")
    ax.legend(frameon=False, loc="lower right")
    results["figure"] = str(_save(fig, outdir, "12_permutation_importance"))
    return results


def calibration(probs: dict, y_test, outdir, bins: int = 6) -> dict:
    """Reliability curve with equal-sized bins (the test set is small)."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    out = {}
    for name, prob in probs.items():
        label, color, line = STYLE[name]
        observed, predicted = calibration_curve(y_test, prob, n_bins=bins,
                                                strategy="quantile")
        ax.plot(predicted, observed, marker="o", color=color, ls=line, lw=2, label=label)
        out[name] = {"predicted": predicted.tolist(), "observed": observed.tolist(),
                     "mean_predicted": float(np.mean(prob)),
                     "observed_rate": float(np.mean(y_test))}
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":", label="Perfect")
    ax.set(title="Calibration (test set)", xlabel="Mean predicted probability",
           ylabel="Observed fraction with diabetes", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False)
    out["figure"] = str(_save(fig, outdir, "13_calibration"))
    return out
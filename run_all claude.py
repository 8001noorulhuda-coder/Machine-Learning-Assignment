"""Run cleaning, EDA, modelling and evaluation, and write results.json.

usage: python run_all.py <spreadsheet.xlsx> [output_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import sklearn
import xgboost
from sklearn.model_selection import train_test_split

if __package__:
    from . import eda, evaluation, models
    from .cleaning import RANGES, clean
else:
    import eda
    import evaluation
    import models
    from cleaning import RANGES, clean


def run(path: str, outdir: str | Path = "outputs") -> dict:
    outdir = Path(outdir)
    figures = outdir / "figures"

    print("1/5 cleaning and EDA")
    df, log = clean(path)
    eda.run_eda(df, log, figures)

    X, y = df.drop(columns="outcome"), df["outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=models.SEED)

    print("2/5 training-size sweep")
    sweep = (models.training_size_sweep(X, y)
             .groupby(["model", "train_fraction"]).pr_auc.agg(["mean", "std"])
             .reset_index())

    print("3/5 tuning and thresholds")
    fitted, tuning = {}, {}
    for name in models.MODELS:
        search = models.tune(name, X_train, y_train)
        fitted[name] = search.best_estimator_
        tuning[name] = {
            "cv_pr_auc": float(search.best_score_),
            "best_params": search.best_params_,
            "oof_threshold": models.choose_threshold(fitted[name], X_train, y_train),
        }

    print("4/5 corrected t-test")
    ttest = models.corrected_ttest(fitted["random_forest"], fitted["xgboost"],
                                   X_train, y_train)

    print("5/5 evaluation")
    probs = {n: m.predict_proba(X_test)[:, 1] for n, m in fitted.items()}
    test = {n: evaluation.test_metrics(m, X_test, y_test,
                                       tuning[n]["oof_threshold"]["threshold"])
            for n, m in fitted.items()}
    evaluation.plot_pr_roc(probs, y_test, figures)
    evaluation.plot_confusions(test, figures)

    results = {
        "settings": {"seed": models.SEED, "test_fraction": 0.2,
                     "plausible_ranges": RANGES,
                     "versions": {"numpy": np.__version__, "sklearn": sklearn.__version__,
                                  "xgboost": xgboost.__version__}},
        "data": {"raw_rows": log.attrs["raw_rows"],
                 "duplicate_rows": log.attrs["duplicate_rows"],
                 "clean_rows": len(df), "positives": int(y.sum()),
                 "train_rows": len(X_train), "test_rows": len(X_test),
                 "test_positives": int(y_test.sum()),
                 "missing_per_column": X.isna().sum().to_dict(),
                 "cleaning_log": log.to_dict()},
        "training_size_sweep": sweep.to_dict(orient="records"),
        "tuning": tuning,
        "corrected_ttest_rf_minus_xgb": ttest,
        "test": test,
        "xgboost_early_stopping": evaluation.xgboost_loss_curve(
            fitted["xgboost"], X_train, y_train, figures),
        "random_forest_trees": evaluation.random_forest_tree_curve(
            fitted["random_forest"], X_train, y_train, figures),
        "permutation_importance": evaluation.importance(fitted, X_test, y_test, figures),
        "calibration": evaluation.calibration(probs, y_test, figures),
    }
    out = outdir / "results.json"
    out.write_text(json.dumps(results, indent=2, allow_nan=False,
                              default=lambda v: v.item()))
    print(f"wrote {out}")
    return results


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    run(*sys.argv[1:])
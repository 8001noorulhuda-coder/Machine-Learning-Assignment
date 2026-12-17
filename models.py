"""Two classifiers, with training-size sweep, tuning, threshold and comparison.

Pass TRAINING data to tune, choose_threshold and corrected_ttest. Keep the test
set untouched until the final evaluation.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_halving_search_cv, enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import (HalvingRandomSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, StratifiedShuffleSplit,
                                     cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

if __package__:
    from .cleaning import clean
else:
    from cleaning import clean

SEED = 42
SCORING = "average_precision"  # PR-AUC


def make_random_forest(seed: int = SEED) -> Pipeline:
    """Imputer inside the pipeline, so it is refitted on each training fold."""
    return Pipeline([
        ("impute", IterativeImputer(max_iter=30, min_value=0, random_state=seed)),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=seed)),
    ])


def make_xgboost(seed: int = SEED) -> Pipeline:
    """No imputer: XGBoost learns which branch missing values should take."""
    return Pipeline([
        ("clf", XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                              eval_metric="logloss", random_state=seed, n_jobs=1)),
    ])


MODELS = {"random_forest": make_random_forest, "xgboost": make_xgboost}

SEARCH_SPACES = {
    "random_forest": {
        "impute__add_indicator": [False, True],
        "clf__max_depth": [3, 5, 8, 12, None],
        "clf__min_samples_leaf": [1, 3, 5, 10, 20],
        "clf__max_features": ["sqrt", 0.5, 0.8],
        "clf__class_weight": [None, "balanced"],
    },
    "xgboost": {
        "clf__learning_rate": [0.005, 0.01, 0.02, 0.05, 0.1],
        "clf__max_depth": [1, 2, 3, 4, 6],
        "clf__min_child_weight": [1, 3, 5, 10],
        "clf__subsample": [0.6, 0.8, 1.0],
        "clf__colsample_bytree": [0.6, 0.8, 1.0],
        "clf__reg_lambda": [0.5, 1, 5, 10],
    },
}


def training_size_sweep(X, y, fractions=(0.5, 0.6, 0.7, 0.8, 0.9),
                        repeats: int = 20, seed: int = SEED) -> pd.DataFrame:
    """Test PR-AUC of the untuned models over repeated stratified splits.

    Smaller test sets give noisier scores, so read the std with the mean.
    Returns one row per model, fraction and repeat.
    """
    rows = []
    for fraction in fractions:
        splitter = StratifiedShuffleSplit(n_splits=repeats, train_size=fraction,
                                          random_state=seed)
        for repeat, (train, test) in enumerate(splitter.split(X, y)):
            for name, build in MODELS.items():
                model = build(seed).fit(X.iloc[train], y.iloc[train])
                prob = model.predict_proba(X.iloc[test])[:, 1]
                rows.append({"model": name, "train_fraction": fraction,
                             "repeat": repeat,
                             "pr_auc": average_precision_score(y.iloc[test], prob)})
    return pd.DataFrame(rows)


def tune(name: str, X, y, n_candidates: int = 27, seed: int = SEED) -> HalvingRandomSearchCV:
    """Successive halving with the number of trees as the budget.

    Trees are the resource, not rows, because a few hundred rows split into
    small subsets would rank candidates mostly on noise.
    """
    search = HalvingRandomSearchCV(
        MODELS[name](seed), SEARCH_SPACES[name],
        n_candidates=n_candidates, factor=3,
        resource="clf__n_estimators", min_resources=25, max_resources=675,
        scoring=SCORING,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        random_state=seed, n_jobs=-1,
    )
    return search.fit(X, y)


def choose_threshold(model, X, y, folds: int = 10, seed: int = SEED) -> dict:
    """Threshold with the best F2 on out-of-fold probabilities."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y, prob)
    precision, recall = precision[:-1], recall[:-1]  # last point has no threshold
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    best = int(np.argmax(f2))
    return {"threshold": float(thresholds[best]), "f2": float(f2[best]),
            "precision": float(precision[best]), "recall": float(recall[best])}


def corrected_ttest(model_a, model_b, X, y, folds: int = 5, repeats: int = 10,
                    seed: int = SEED) -> dict:
    """Nadeau-Bengio corrected repeated k-fold t-test on PR-AUC (a minus b).

    The ordinary t-test treats the fold scores as independent. They are not,
    because training sets overlap, so the variance is inflated by n_test/n_train.
    """
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    a, b = (cross_val_score(clone(m), X, y, cv=cv, scoring=SCORING, n_jobs=-1)
            for m in (model_a, model_b))
    diff = a - b
    n = len(diff)
    variance = (1 / n + 1 / (folds - 1)) * diff.var(ddof=1)  # n_test/n_train = 1/(k-1)
    t = diff.mean() / np.sqrt(variance) if variance > 0 else 0.0
    half_width = stats.t.ppf(0.975, n - 1) * np.sqrt(variance)
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "difference": float(diff.mean()),
            "ci95": (float(diff.mean() - half_width), float(diff.mean() + half_width)),
            "t": float(t), "p_value": float(2 * stats.t.sf(abs(t), n - 1))}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python models.py <spreadsheet.xlsx>")
    df, _ = clean(sys.argv[1])
    X, y = df.drop(columns="outcome"), df["outcome"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    sweep = training_size_sweep(X, y)
    print(sweep.groupby(["model", "train_fraction"]).pr_auc.agg(["mean", "std"]).round(3))

    best = {}
    for name in MODELS:
        search = tune(name, X_train, y_train)
        best[name] = search.best_estimator_
        print(f"\n{name}: CV PR-AUC {search.best_score_:.3f}\n{search.best_params_}")
        print(choose_threshold(best[name], X_train, y_train))

    print("\nrandom_forest minus xgboost:")
    print(corrected_ttest(best["random_forest"], best["xgboost"], X_train, y_train))
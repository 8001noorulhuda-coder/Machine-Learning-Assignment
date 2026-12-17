"""
models.py
---------
Diabetes classification model development.

Models:
    1. Random Forest with IterativeImputer inside a Pipeline.
    2. XGBoost with native missing-value handling.

Experiments:
    - Repeated stratified training-fraction sweep.
    - Successive-halving hyperparameter optimization.
    - PR-AUC optimization.
    - Out-of-fold threshold optimization using F2.
    - Corrected repeated-CV paired t-test.

Usage:
    from cleaning import clean_diabetes_data
    from models import train_and_tune_models

    df, cleaning_log = clean_diabetes_data("dataset.xlsx")

    results = train_and_tune_models(df)

Dependencies:
    pip install pandas numpy scikit-learn xgboost scipy
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from scipy.stats import t as student_t

from sklearn.experimental import enable_iterative_imputer
from sklearn.experimental import enable_halving_search_cv

from sklearn.impute import IterativeImputer

from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedShuffleSplit,
    RepeatedStratifiedKFold,
    HalvingGridSearchCV,
    cross_val_predict
)

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    fbeta_score
)

from sklearn.base import clone

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TARGET_COLUMN = "Outcome"

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigree",
    "Age"
]

TRAINING_FRACTIONS = [
    0.50,
    0.60,
    0.70,
    0.80,
    0.90
]

N_SPLITS = 5

N_REPEATS = 3

TUNING_FOLDS = 5

THRESHOLD_FOLDS = 5

COMPARISON_FOLDS = 5

COMPARISON_REPEATS = 5

F2_BETA = 2


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data(df):
    """
    Prepare the cleaned DataFrame for model development.

    - Converts features to numeric.
    - Supports common alternative column names.
    - Removes records with missing target values.
    - Validates binary target labels.
    - Does not impute missing feature values.

    Returns:
        X: Clinical feature DataFrame.
        y: Binary target Series.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    aliases = {
        "Pregnancies": ["Pregnancies"],
        "Glucose": [
            "Glucose",
            "glucose_level (mg/dL)",
            "glucose_level"
        ],
        "BloodPressure": [
            "BloodPressure",
            "Blood Pressure",
            "blood_pressure (mmHg)",
            "blood_pressure"
        ],
        "SkinThickness": [
            "SkinThickness",
            "SKIN_THICKNESS",
            "Skin Thickness"
        ],
        "Insulin": ["Insulin"],
        "BMI": ["BMI"],
        "DiabetesPedigree": [
            "DiabetesPedigree",
            "Diabetes_Pedigree_Func",
            "DiabetesPedigreeFunction"
        ],
        "Age": ["Age"]
    }

    normalized = {
        "".join(c.lower() for c in str(col) if c.isalnum()): col
        for col in df.columns
    }

    resolved = {}

    for canonical, possible_names in aliases.items():

        for name in possible_names:

            key = "".join(
                c.lower() for c in name if c.isalnum()
            )

            if key in normalized:
                resolved[canonical] = normalized[key]
                break

        if canonical not in resolved:
            raise ValueError(
                f"Required feature not found: {canonical}"
            )

    target_matches = [
        col for col in df.columns
        if "".join(
            c.lower() for c in str(col) if c.isalnum()
        ) == "outcome"
    ]

    if not target_matches:
        raise ValueError("Outcome column not found.")

    target_name = target_matches[0]

    X = pd.DataFrame(index=df.index)

    for canonical, original in resolved.items():

        X[canonical] = pd.to_numeric(
            df[original],
            errors="coerce"
        )

    y = pd.to_numeric(
        df[target_name],
        errors="coerce"
    )

    # Remove records without valid target labels.
    valid_target = y.isin([0, 1])

    X = X.loc[valid_target].copy()
    y = y.loc[valid_target].astype(int).copy()

    if y.nunique() != 2:
        raise ValueError(
            "Both binary outcome classes must be present."
        )

    if y.value_counts().min() < 2:
        raise ValueError(
            "At least two observations per class are required."
        )

    if not np.isfinite(X.to_numpy(dtype=float)[
        ~np.isnan(X.to_numpy(dtype=float))
    ]).all():
        raise ValueError("Features contain infinite values.")

    if X.isna().all(axis=0).any():
        empty_features = X.columns[
            X.isna().all()
        ].tolist()

        raise ValueError(
            f"Entirely missing features cannot be modeled: {empty_features}"
        )

    return X, y


# ============================================================
# MODEL BUILDERS
# ============================================================

def build_random_forest(random_state=RANDOM_STATE):
    """
    Construct Random Forest pipeline.

    IterativeImputer is fitted only on training data during
    cross-validation and model fitting.

    Missing values are imputed before reaching Random Forest.
    """

    pipeline = Pipeline([
        (
            "imputer",
            IterativeImputer(
                max_iter=10,
                random_state=random_state,
                initial_strategy="median",
                skip_complete=True
            )
        ),
        (
            "classifier",
            RandomForestClassifier(
                random_state=random_state,
                class_weight="balanced",
                bootstrap=True,
                n_jobs=1
            )
        )
    ])

    return pipeline


def build_xgboost(y, random_state=RANDOM_STATE):
    """
    Construct XGBoost classifier.

    XGBoost handles NaN values internally using its
    learned default directions during tree construction.

    No imputation is performed.
    """

    negative_count = int((y == 0).sum())
    positive_count = int((y == 1).sum())

    scale_pos_weight = (
        negative_count / positive_count
    )

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
        n_jobs=1,
        verbosity=0
    )

    return model


def build_models(y, random_state=RANDOM_STATE):
    """Return both model estimators."""

    models = {
        "Random Forest": build_random_forest(random_state),
        "XGBoost": build_xgboost(y, random_state)
    }

    return models


# ============================================================
# HYPERPARAMETER SEARCH SPACES
# ============================================================

RANDOM_FOREST_PARAM_GRID = {
    "classifier__n_estimators": [
        200,
        400,
        600
    ],

    "classifier__max_depth": [
        None,
        10,
        20
    ],

    "classifier__min_samples_split": [
        2,
        5,
        10
    ],

    "classifier__min_samples_leaf": [
        1,
        2,
        4
    ],

    "classifier__max_features": [
        "sqrt",
        0.7
    ]
}


XGBOOST_PARAM_GRID = {
    "n_estimators": [
        150,
        300,
        500
    ],

    "max_depth": [
        2,
        3,
        5
    ],

    "learning_rate": [
        0.01,
        0.05,
        0.1
    ],

    "subsample": [
        0.8,
        1.0
    ],

    "colsample_bytree": [
        0.8,
        1.0
    ],

    "min_child_weight": [
        1,
        3
    ]
}


# ============================================================
# SUCCESSIVE-HALVING HYPERPARAMETER TUNING
# ============================================================

def tune_random_forest(
    X,
    y,
    cv=None,
    random_state=RANDOM_STATE
):
    """
    Tune Random Forest using successive-halving search.

    Optimization metric:
        Average Precision (PR-AUC).

    Imputation remains inside the pipeline.
    """

    if cv is None:

        cv = StratifiedKFold(
            n_splits=TUNING_FOLDS,
            shuffle=True,
            random_state=random_state
        )

    search = HalvingGridSearchCV(
        estimator=build_random_forest(random_state),
        param_grid=RANDOM_FOREST_PARAM_GRID,
        scoring="average_precision",
        cv=cv,
        factor=3,
        resource="n_samples",
        min_resources="exhaust",
        max_resources="auto",
        aggressive_elimination=False,
        refit=True,
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    search.fit(X, y)

    return search


def tune_xgboost(
    X,
    y,
    cv=None,
    random_state=RANDOM_STATE
):
    """
    Tune XGBoost using successive-halving search.

    Optimization metric:
        Average Precision (PR-AUC).

    Native missing-value handling is retained.
    """

    if cv is None:

        cv = StratifiedKFold(
            n_splits=TUNING_FOLDS,
            shuffle=True,
            random_state=random_state
        )

    search = HalvingGridSearchCV(
        estimator=build_xgboost(y, random_state),
        param_grid=XGBOOST_PARAM_GRID,
        scoring="average_precision",
        cv=cv,
        factor=3,
        resource="n_samples",
        min_resources="exhaust",
        max_resources="auto",
        aggressive_elimination=False,
        refit=True,
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    search.fit(X, y)

    return search


# ============================================================
# TRAINING FRACTION EXPERIMENT
# ============================================================

def training_fraction_sweep(
    X,
    y,
    models=None,
    fractions=TRAINING_FRACTIONS,
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE
):
    """
    Evaluate both models using repeated stratified splits
    with different training fractions.

    Training fractions:
        50%, 60%, 70%, 80%, 90%.

    Each experiment:
        - Stratifies train and validation partitions.
        - Uses the same splits for both models.
        - Fits preprocessing only on training observations.
        - Evaluates Average Precision on held-out observations.

    Returns:
        DataFrame containing individual and average results.
    """

    if models is None:
        models = build_models(y, random_state)

    results = []

    for fraction in fractions:

        if not 0 < fraction < 1:
            raise ValueError(
                "Training fractions must be between 0 and 1."
            )

        splitter = StratifiedShuffleSplit(
            n_splits=n_repeats,
            train_size=fraction,
            random_state=random_state
        )

        for repeat, (train_idx, test_idx) in enumerate(
            splitter.split(X, y),
            start=1
        ):

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]

            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            for model_name, estimator in models.items():

                fitted_model = clone(estimator)

                fitted_model.fit(
                    X_train,
                    y_train
                )

                probabilities = fitted_model.predict_proba(
                    X_test
                )[:, 1]

                score = average_precision_score(
                    y_test,
                    probabilities
                )

                results.append({
                    "Training Fraction": fraction,
                    "Training Percentage": fraction * 100,
                    "Repeat": repeat,
                    "Model": model_name,
                    "PR-AUC": score,
                    "Training Samples": len(train_idx),
                    "Validation Samples": len(test_idx)
                })

    results_df = pd.DataFrame(results)

    return results_df


def summarize_training_fraction(results_df):
    """
    Summarize mean and standard deviation of PR-AUC
    for each training fraction and model.
    """

    summary = (
        results_df
        .groupby(
            ["Training Percentage", "Model"]
        )["PR-AUC"]
        .agg(
            Mean_PR_AUC="mean",
            Std_PR_AUC="std",
            Runs="count"
        )
        .reset_index()
    )

    return summary


# ============================================================
# OUT-OF-FOLD PROBABILITIES
# ============================================================

def generate_oof_predictions(
    estimator,
    X,
    y,
    n_splits=THRESHOLD_FOLDS,
    random_state=RANDOM_STATE
):
    """
    Generate out-of-fold positive-class probabilities.

    Each patient receives a prediction from a model that
    did not train on that patient's observation.

    Returns:
        Array of out-of-fold positive-class probabilities.
    """

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    oof_probabilities = cross_val_predict(
        clone(estimator),
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    return oof_probabilities


# ============================================================
# OPTIMAL CLASSIFICATION THRESHOLD USING F2
# ============================================================

def find_optimal_threshold(
    y_true,
    probabilities,
    beta=F2_BETA
):
    """
    Find the classification threshold maximizing F-beta.

    Default beta = 2, giving greater importance to recall.

    Uses precision_recall_curve and evaluates every available
    probability threshold.

    Returns:
        Dictionary containing:
            threshold
            f2_score
            precision
            recall
    """

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    if len(thresholds) == 0:
        raise ValueError(
            "Unable to calculate classification thresholds."
        )

    beta_squared = beta ** 2

    denominator = (
        beta_squared * precision[:-1]
        + recall[:-1]
    )

    f_scores = np.divide(
        (1 + beta_squared) * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0
    )

    best_index = int(np.argmax(f_scores))

    optimal_threshold = float(
        thresholds[best_index]
    )

    return {
        "threshold": optimal_threshold,
        "f2_score": float(f_scores[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index])
    }


def optimize_model_threshold(
    estimator,
    X,
    y,
    model_name="Model",
    random_state=RANDOM_STATE
):
    """
    Generate OOF probabilities and optimize the F2 threshold.

    Returns:
        OOF probabilities.
        Threshold optimization results.
    """

    probabilities = generate_oof_predictions(
        estimator,
        X,
        y,
        random_state=random_state
    )

    threshold_results = find_optimal_threshold(
        y,
        probabilities,
        beta=F2_BETA
    )

    print(f"\n{model_name} Threshold Optimization")
    print("-" * 45)

    print(
        f"Optimal threshold: "
        f"{threshold_results['threshold']:.4f}"
    )

    print(
        f"OOF F2-score: "
        f"{threshold_results['f2_score']:.4f}"
    )

    print(
        f"OOF Precision: "
        f"{threshold_results['precision']:.4f}"
    )

    print(
        f"OOF Recall: "
        f"{threshold_results['recall']:.4f}"
    )

    return probabilities, threshold_results


# ============================================================
# CORRECTED REPEATED-CV PAIRED T-TEST
# ============================================================

def corrected_repeated_cv_ttest(
    model_a,
    model_b,
    X,
    y,
    n_splits=COMPARISON_FOLDS,
    n_repeats=COMPARISON_REPEATS,
    random_state=RANDOM_STATE
):
    """
    Compare two tuned classifiers using a corrected
    repeated-CV paired t-test.

    Metric:
        Average Precision (PR-AUC).

    Method:
        1. Generate identical repeated stratified folds.
        2. Fit both models on every training partition.
        3. Evaluate both models on the same test partition.
        4. Calculate paired score differences.
        5. Apply the Nadeau-Bengio corrected variance.

    Difference convention:
        Model A PR-AUC minus Model B PR-AUC.

    The correction accounts approximately for dependence
    between cross-validation results caused by overlapping
    training sets.

    Returns:
        Dictionary containing:
            mean scores
            mean difference
            corrected standard error
            t statistic
            degrees of freedom
            two-sided p-value
            95% confidence interval
    """

    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state
    )

    differences = []

    scores_a = []
    scores_b = []

    test_train_ratios = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X, y),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        fitted_a = clone(model_a)
        fitted_b = clone(model_b)

        fitted_a.fit(
            X_train,
            y_train
        )

        fitted_b.fit(
            X_train,
            y_train
        )

        probabilities_a = fitted_a.predict_proba(
            X_test
        )[:, 1]

        probabilities_b = fitted_b.predict_proba(
            X_test
        )[:, 1]

        score_a = average_precision_score(
            y_test,
            probabilities_a
        )

        score_b = average_precision_score(
            y_test,
            probabilities_b
        )

        difference = score_a - score_b

        scores_a.append(score_a)
        scores_b.append(score_b)
        differences.append(difference)

        test_train_ratios.append(
            len(test_idx) / len(train_idx)
        )

    differences = np.asarray(differences)

    n = len(differences)

    mean_difference = float(
        np.mean(differences)
    )

    variance = float(
        np.var(differences, ddof=1)
    )

    # Nadeau-Bengio corrected resampled t-test.
    #
    # Corrected variance:
    # (1/n + n_test/n_train) * sample_variance

    average_ratio = float(
        np.mean(test_train_ratios)
    )

    correction_factor = (
        (1 / n) + average_ratio
    )

    corrected_variance = (
        correction_factor * variance
    )

    corrected_se = float(
        np.sqrt(corrected_variance)
    )

    if corrected_se == 0:

        if mean_difference == 0:
            t_statistic = 0.0
            p_value = 1.0
        else:
            t_statistic = np.sign(
                mean_difference
            ) * np.inf

            p_value = 0.0

    else:

        t_statistic = (
            mean_difference / corrected_se
        )

        p_value = float(
            2 * student_t.sf(
                abs(t_statistic),
                df=n - 1
            )
        )

    degrees_freedom = n - 1

    critical_value = student_t.ppf(
        0.975,
        df=degrees_freedom
    )

    ci_lower = (
        mean_difference
        - critical_value * corrected_se
    )

    ci_upper = (
        mean_difference
        + critical_value * corrected_se
    )

    results = {
        "Model A Mean PR-AUC": float(
            np.mean(scores_a)
        ),

        "Model B Mean PR-AUC": float(
            np.mean(scores_b)
        ),

        "Mean Difference (A - B)": mean_difference,

        "Corrected Standard Error": corrected_se,

        "t-statistic": float(t_statistic),

        "Degrees of Freedom": degrees_freedom,

        "p-value": p_value,

        "95% CI Lower": float(ci_lower),

        "95% CI Upper": float(ci_upper),

        "Number of CV Evaluations": n,

        "Average Test/Train Ratio": average_ratio
    }

    return results


# ============================================================
# COMPLETE MODEL DEVELOPMENT WORKFLOW
# ============================================================

def train_and_tune_models(
    df,
    random_state=RANDOM_STATE,
    run_training_sweep=True,
    run_statistical_test=True
):
    """
    Complete model development workflow.

    Steps:
        1. Prepare the cleaned dataset.
        2. Run repeated training-fraction experiments.
        3. Tune Random Forest using successive halving.
        4. Tune XGBoost using successive halving.
        5. Generate OOF predictions.
        6. Optimize each model's F2 threshold.
        7. Compare tuned models using corrected repeated-CV
           paired t-test.

    Returns:
        Dictionary containing all fitted models,
        searches, thresholds, predictions, and results.

    Important:
        The fitted best estimators are trained on the full
        supplied dataset by the search object's refit=True.
        Do not use their in-sample predictions as test results.
    """

    print("\n" + "=" * 65)
    print("DIABETES CLASSIFICATION MODEL DEVELOPMENT")
    print("=" * 65)

    # --------------------------------------------------------
    # STEP 1: DATA PREPARATION
    # --------------------------------------------------------

    X, y = prepare_data(df)

    print("\nDataset Information")
    print("-" * 45)

    print(f"Total patients: {len(X)}")
    print(f"Clinical features: {X.shape[1]}")
    print(f"Negative patients: {(y == 0).sum()}")
    print(f"Positive patients: {(y == 1).sum()}")
    print(f"Missing feature cells: {X.isna().sum().sum()}")

    # --------------------------------------------------------
    # STEP 2: MODEL INITIALIZATION
    # --------------------------------------------------------

    models = build_models(
        y,
        random_state
    )

    # --------------------------------------------------------
    # STEP 3: TRAINING FRACTION EXPERIMENT
    # --------------------------------------------------------

    training_results = None
    training_summary = None

    if run_training_sweep:

        print("\n" + "=" * 65)
        print("REPEATED TRAINING-FRACTION EXPERIMENT")
        print("=" * 65)

        training_results = training_fraction_sweep(
            X,
            y,
            models=models,
            random_state=random_state
        )

        training_summary = summarize_training_fraction(
            training_results
        )

        print("\nTraining Fraction Results:")
        print(training_summary.to_string(index=False))

    # --------------------------------------------------------
    # STEP 4: RANDOM FOREST SUCCESSIVE-HALVING TUNING
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
    print("=" * 65)

    rf_search = tune_random_forest(
        X,
        y,
        random_state=random_state
    )

    print("\nRandom Forest Best Parameters:")
    print(rf_search.best_params_)

    print(
        "Random Forest Best CV PR-AUC:",
        round(rf_search.best_score_, 4)
    )

    # --------------------------------------------------------
    # STEP 5: XGBOOST SUCCESSIVE-HALVING TUNING
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("XGBOOST HYPERPARAMETER OPTIMIZATION")
    print("=" * 65)

    xgb_search = tune_xgboost(
        X,
        y,
        random_state=random_state
    )

    print("\nXGBoost Best Parameters:")
    print(xgb_search.best_params_)

    print(
        "XGBoost Best CV PR-AUC:",
        round(xgb_search.best_score_, 4)
    )

    # --------------------------------------------------------
    # STEP 6: BEST ESTIMATORS
    # --------------------------------------------------------

    best_models = {
        "Random Forest": rf_search.best_estimator_,
        "XGBoost": xgb_search.best_estimator_
    }

    # --------------------------------------------------------
    # STEP 7: OOF THRESHOLD OPTIMIZATION
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("OUT-OF-FOLD F2 THRESHOLD OPTIMIZATION")
    print("=" * 65)

    oof_predictions = {}
    optimal_thresholds = {}

    for model_name, estimator in best_models.items():

        probabilities, threshold_results = (
            optimize_model_threshold(
                estimator,
                X,
                y,
                model_name=model_name,
                random_state=random_state
            )
        )

        oof_predictions[model_name] = probabilities

        optimal_thresholds[model_name] = (
            threshold_results
        )

    # --------------------------------------------------------
    # STEP 8: CORRECTED REPEATED-CV STATISTICAL COMPARISON
    # --------------------------------------------------------

    statistical_comparison = None

    if run_statistical_test:

        print("\n" + "=" * 65)
        print("CORRECTED REPEATED-CV PAIRED T-TEST")
        print("=" * 65)

        statistical_comparison = (
            corrected_repeated_cv_ttest(
                model_a=best_models["Random Forest"],
                model_b=best_models["XGBoost"],
                X=X,
                y=y,
                n_splits=COMPARISON_FOLDS,
                n_repeats=COMPARISON_REPEATS,
                random_state=random_state
            )
        )

        print("\nStatistical Comparison:")

        for key, value in statistical_comparison.items():

            print(f"{key}: {value}")

        p_value = statistical_comparison["p-value"]

        if p_value < 0.05:

            print(
                "\nResult: Statistically significant "
                "difference at alpha = 0.05."
            )

        else:

            print(
                "\nResult: No statistically significant "
                "difference at alpha = 0.05."
            )

    # --------------------------------------------------------
    # STEP 9: RETURN ALL RESULTS
    # --------------------------------------------------------

    results = {
        "X": X,
        "y": y,

        "training_fraction_results": training_results,
        "training_fraction_summary": training_summary,

        "random_forest_search": rf_search,
        "xgboost_search": xgb_search,

        "best_models": best_models,

        "oof_predictions": oof_predictions,

        "optimal_thresholds": optimal_thresholds,

        "statistical_comparison": statistical_comparison
    }

    print("\n" + "=" * 65)
    print("MODEL DEVELOPMENT COMPLETED")
    print("=" * 65)

    return results


# ============================================================
# END OF MODULE
# ============================================================

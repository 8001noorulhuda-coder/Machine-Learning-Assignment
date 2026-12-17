"""
evaluation.py
-------------
Independent test-set evaluation for diabetes classifiers.

Features:
    1. Classification metrics:
       - Accuracy
       - Precision
       - Recall / Sensitivity
       - Specificity
       - F1-score
       - F2-score
       - ROC-AUC
       - PR-AUC
       - Brier score

    2. Confusion matrices:
       - Default threshold (0.5)
       - OOF-derived F2 threshold

    3. ROC and Precision-Recall curves.

    4. XGBoost:
       - Early stopping
       - Training and validation log-loss
       - Training and validation PR-AUC

    5. Random Forest:
       - OOB score as trees increase
       - OOB error as trees increase

    6. Permutation feature importance.

    7. Probability calibration curves.

All plots are saved as PNG files.

Usage:
    from evaluation import evaluate_models

    evaluation = evaluate_models(
        X_train,
        y_train,
        X_test,
        y_test,
        results["best_models"],
        results["optimal_thresholds"]
    )
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    log_loss
)

from sklearn.calibration import calibration_curve

from sklearn.inspection import permutation_importance

from sklearn.impute import IterativeImputer

from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path("evaluation_results")

RANDOM_STATE = 42

DEFAULT_THRESHOLD = 0.50

F2_BETA = 2

EARLY_STOPPING_ROUNDS = 30

XGB_VALIDATION_SIZE = 0.15

PERMUTATION_REPEATS = 20

CALIBRATION_BINS = 10

sns.set_theme(
    style="whitegrid",
    context="notebook"
)


# ============================================================
# SHARED HELPERS
# ============================================================

def create_output_directory(output_dir=OUTPUT_DIR):
    """Create the evaluation output directory."""

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return output_dir


def save_figure(fig, filename, output_dir=OUTPUT_DIR):
    """Save a figure as a high-resolution PNG."""

    output_dir = create_output_directory(output_dir)

    path = output_dir / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return str(path)


def get_positive_probabilities(model, X):
    """Return predicted probabilities for class 1."""

    probabilities = model.predict_proba(X)

    return probabilities[:, 1]


# ============================================================
# 1. CLASSIFICATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold=DEFAULT_THRESHOLD
):
    """
    Calculate binary classification metrics.

    Specificity = TN / (TN + FP)

    Sensitivity / Recall = TP / (TP + FN)

    Brier score measures the mean squared error between
    predicted probabilities and actual binary outcomes.

    Lower Brier scores indicate better probabilistic accuracy.
    """

    y_true = np.asarray(y_true).astype(int)

    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    metrics = {
        "Threshold": float(threshold),

        "Accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "Precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "Recall_Sensitivity": float(sensitivity),

        "Specificity": float(specificity),

        "F1_Score": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),

        "F2_Score": float(
            fbeta_score(
                y_true,
                predictions,
                beta=F2_BETA,
                zero_division=0
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),

        "PR_AUC": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),

        "Brier_Score": float(
            brier_score_loss(
                y_true,
                probabilities
            )
        ),

        "True_Negatives": int(tn),
        "False_Positives": int(fp),
        "False_Negatives": int(fn),
        "True_Positives": int(tp)
    }

    return metrics


# ============================================================
# 2. CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    y_true,
    probabilities,
    threshold,
    model_name,
    threshold_name,
    output_dir=OUTPUT_DIR
):
    """Generate a labeled confusion matrix."""

    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        square=True,
        cbar=False,
        xticklabels=[
            "Predicted Negative",
            "Predicted Positive"
        ],
        yticklabels=[
            "Actual Negative",
            "Actual Positive"
        ],
        ax=ax
    )

    ax.set_title(
        f"{model_name} - Confusion Matrix\n"
        f"{threshold_name} (Threshold = {threshold:.3f})"
    )

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    fig.tight_layout()

    filename = (
        f"{model_name.lower().replace(' ', '_')}_"
        f"confusion_{threshold_name.lower().replace(' ', '_')}.png"
    )

    return save_figure(
        fig,
        filename,
        output_dir
    )


# ============================================================
# 3. ROC CURVE
# ============================================================

def plot_roc_curves(
    y_true,
    model_probabilities,
    output_dir=OUTPUT_DIR
):
    """Plot ROC curves for both classifiers."""

    fig, ax = plt.subplots(figsize=(9, 7))

    for model_name, probabilities in model_probabilities.items():

        fpr, tpr, _ = roc_curve(
            y_true,
            probabilities
        )

        auc = roc_auc_score(
            y_true,
            probabilities
        )

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC = {auc:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Random Classifier"
    )

    ax.set_title(
        "Receiver Operating Characteristic (ROC) Curves"
    )

    ax.set_xlabel(
        "False Positive Rate (1 - Specificity)"
    )

    ax.set_ylabel(
        "True Positive Rate (Sensitivity)"
    )

    ax.legend(loc="lower right")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    fig.tight_layout()

    return save_figure(
        fig,
        "roc_curves.png",
        output_dir
    )


# ============================================================
# 4. PRECISION-RECALL CURVE
# ============================================================

def plot_precision_recall_curves(
    y_true,
    model_probabilities,
    output_dir=OUTPUT_DIR
):
    """Plot Precision-Recall curves for both classifiers."""

    fig, ax = plt.subplots(figsize=(9, 7))

    positive_prevalence = np.mean(y_true)

    for model_name, probabilities in model_probabilities.items():

        precision, recall, _ = precision_recall_curve(
            y_true,
            probabilities
        )

        ap = average_precision_score(
            y_true,
            probabilities
        )

        ax.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{model_name} (AP = {ap:.4f})"
        )

    ax.axhline(
        positive_prevalence,
        linestyle="--",
        color="grey",
        label=f"Positive prevalence = {positive_prevalence:.3f}"
    )

    ax.set_title(
        "Precision-Recall Curves"
    )

    ax.set_xlabel("Recall (Sensitivity)")

    ax.set_ylabel("Precision")

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.02)

    ax.legend(loc="best")

    fig.tight_layout()

    return save_figure(
        fig,
        "precision_recall_curves.png",
        output_dir
    )


# ============================================================
# 5. XGBOOST EARLY STOPPING
# ============================================================

def fit_xgboost_with_early_stopping(
    xgb_model,
    X_train,
    y_train,
    validation_size=XGB_VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    early_stopping_rounds=EARLY_STOPPING_ROUNDS
):
    """
    Refit the tuned XGBoost estimator with early stopping.

    The supplied training data is split into:
        - XGBoost fitting subset.
        - Internal validation subset.

    The untouched external test set is never passed here.

    Both log-loss and PR-AUC are monitored.

    Returns:
        fitted_model
        evaluation_history
        metadata
    """

    from xgboost import XGBClassifier

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=validation_size,
        stratify=y_train,
        random_state=random_state
    )

    model = clone(xgb_model)

    if not isinstance(model, XGBClassifier):
        raise TypeError(
            "The supplied XGBoost estimator must be an XGBClassifier."
        )

    model.set_params(
        eval_metric=["logloss", "aucpr"],
        early_stopping_rounds=early_stopping_rounds
    )

    model.fit(
        X_fit,
        y_fit,
        eval_set=[
            (X_fit, y_fit),
            (X_val, y_val)
        ],
        verbose=False
    )

    history = model.evals_result()

    metadata = {
        "best_iteration": int(model.best_iteration),
        "best_score": float(model.best_score),
        "early_stopping_rounds": early_stopping_rounds,
        "fitting_samples": len(X_fit),
        "validation_samples": len(X_val)
    }

    return model, history, metadata


def plot_xgboost_learning_curves(
    evaluation_history,
    output_dir=OUTPUT_DIR
):
    """
    Plot XGBoost training and validation log-loss and
    PR-AUC across boosting rounds.
    """

    training = evaluation_history["validation_0"]
    validation = evaluation_history["validation_1"]

    required_metrics = [
        "logloss",
        "aucpr"
    ]

    for metric in required_metrics:

        if metric not in training or metric not in validation:

            raise ValueError(
                f"XGBoost evaluation history is missing {metric}."
            )

    rounds = np.arange(
        1,
        len(training["logloss"]) + 1
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6)
    )

    # Log-loss.
    axes[0].plot(
        rounds,
        training["logloss"],
        label="Training Log-Loss"
    )

    axes[0].plot(
        rounds,
        validation["logloss"],
        label="Validation Log-Loss"
    )

    axes[0].set_title(
        "XGBoost Log-Loss per Boosting Round"
    )

    axes[0].set_xlabel(
        "Boosting Round"
    )

    axes[0].set_ylabel(
        "Log-Loss"
    )

    axes[0].legend()

    # PR-AUC.
    axes[1].plot(
        rounds,
        training["aucpr"],
        label="Training PR-AUC"
    )

    axes[1].plot(
        rounds,
        validation["aucpr"],
        label="Validation PR-AUC"
    )

    axes[1].set_title(
        "XGBoost PR-AUC per Boosting Round"
    )

    axes[1].set_xlabel(
        "Boosting Round"
    )

    axes[1].set_ylabel(
        "PR-AUC"
    )

    axes[1].legend()

    fig.suptitle(
        "XGBoost Training and Validation Performance",
        fontsize=15
    )

    fig.tight_layout()

    return save_figure(
        fig,
        "xgboost_learning_curves.png",
        output_dir
    )


# ============================================================
# 6. RANDOM FOREST OOB SCORE AS TREES INCREASE
# ============================================================

def evaluate_random_forest_tree_progression(
    rf_pipeline,
    X_train,
    y_train,
    output_dir=OUTPUT_DIR,
    random_state=RANDOM_STATE
):
    """
    Evaluate Random Forest OOB score and error as trees
    are progressively added.

    The pipeline's IterativeImputer is fitted on training data.

    The fitted transformation is reused for the tree sweep.

    Random Forest is fitted with:
        bootstrap=True
        oob_score=True
        warm_start=True

    Returns:
        DataFrame containing tree count, OOB score,
        and OOB error.
    """

    if "imputer" not in rf_pipeline.named_steps:
        raise ValueError(
            "Random Forest pipeline must contain an imputer step."
        )

    if "classifier" not in rf_pipeline.named_steps:
        raise ValueError(
            "Random Forest pipeline must contain a classifier step."
        )

    imputer = clone(
        rf_pipeline.named_steps["imputer"]
    )

    classifier = clone(
        rf_pipeline.named_steps["classifier"]
    )

    X_transformed = imputer.fit_transform(
        X_train
    )

    bootstrap = classifier.get_params().get(
        "bootstrap",
        True
    )

    if not bootstrap:
        raise ValueError(
            "OOB evaluation requires bootstrap=True."
        )

    classifier.set_params(
        warm_start=True,
        oob_score=True,
        random_state=random_state
    )

    maximum_trees = classifier.get_params()["n_estimators"]

    tree_counts = sorted(set(
        count
        for count in [10, 25, 50, 100, 200, 400, 600]
        if count < maximum_trees
    ) | {maximum_trees})

    results = []

    for number_of_trees in tree_counts:

        classifier.set_params(
            n_estimators=number_of_trees
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            classifier.fit(
                X_transformed,
                y_train
            )

        oob_score = float(
            classifier.oob_score_
        )

        results.append({
            "Number of Trees": number_of_trees,
            "OOB Score": oob_score,
            "OOB Error": 1 - oob_score
        })

    results_df = pd.DataFrame(results)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    axes[0].plot(
        results_df["Number of Trees"],
        results_df["OOB Score"],
        marker="o"
    )

    axes[0].set_title(
        "Random Forest OOB Score vs Number of Trees"
    )

    axes[0].set_xlabel(
        "Number of Trees"
    )

    axes[0].set_ylabel(
        "Out-of-Bag Accuracy"
    )

    axes[1].plot(
        results_df["Number of Trees"],
        results_df["OOB Error"],
        marker="o"
    )

    axes[1].set_title(
        "Random Forest OOB Error vs Number of Trees"
    )

    axes[1].set_xlabel(
        "Number of Trees"
    )

    axes[1].set_ylabel(
        "Out-of-Bag Error"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "random_forest_tree_progression.png",
        output_dir
    )

    return results_df


# ============================================================
# 7. PERMUTATION FEATURE IMPORTANCE
# ============================================================

def calculate_permutation_importance(
    model,
    X_test,
    y_test,
    model_name,
    output_dir=OUTPUT_DIR,
    n_repeats=PERMUTATION_REPEATS,
    random_state=RANDOM_STATE
):
    """
    Calculate permutation feature importance using
    Average Precision as the scoring metric.

    Importance is calculated on held-out test data.

    A feature is considered important when shuffling it
    substantially decreases the model's PR-AUC.
    """

    result = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance_Mean": result.importances_mean,
        "Importance_Std": result.importances_std
    }).sort_values(
        "Importance_Mean",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance_Mean"],
        xerr=importance_df["Importance_Std"],
        capsize=4
    )

    ax.axvline(
        0,
        linestyle="--",
        color="grey"
    )

    ax.set_title(
        f"{model_name} - Permutation Feature Importance"
    )

    ax.set_xlabel(
        "Mean Decrease in PR-AUC After Permutation"
    )

    ax.set_ylabel(
        "Clinical Feature"
    )

    fig.tight_layout()

    filename = (
        f"{model_name.lower().replace(' ', '_')}_"
        "permutation_importance.png"
    )

    save_figure(
        fig,
        filename,
        output_dir
    )

    return importance_df


# ============================================================
# 8. PROBABILITY CALIBRATION
# ============================================================

def plot_calibration_curves(
    y_true,
    model_probabilities,
    output_dir=OUTPUT_DIR,
    n_bins=CALIBRATION_BINS
):
    """
    Plot reliability diagrams for both classifiers.

    A perfectly calibrated model follows the diagonal.

    The Brier score is also included in the legend.
    """

    fig, ax = plt.subplots(figsize=(9, 7))

    for model_name, probabilities in model_probabilities.items():

        fraction_positive, mean_predicted = calibration_curve(
            y_true,
            probabilities,
            n_bins=n_bins,
            strategy="uniform"
        )

        score = brier_score_loss(
            y_true,
            probabilities
        )

        ax.plot(
            mean_predicted,
            fraction_positive,
            marker="o",
            linewidth=2,
            label=f"{model_name} (Brier = {score:.4f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
        label="Perfect Calibration"
    )

    ax.set_title(
        "Probability Calibration Curves"
    )

    ax.set_xlabel(
        "Mean Predicted Probability"
    )

    ax.set_ylabel(
        "Observed Positive Fraction"
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1)

    ax.legend(loc="best")

    fig.tight_layout()

    return save_figure(
        fig,
        "calibration_curves.png",
        output_dir
    )


# ============================================================
# 9. COMPLETE MODEL EVALUATION
# ============================================================

def evaluate_models(
    X_train,
    y_train,
    X_test,
    y_test,
    best_models,
    optimal_thresholds,
    output_dir=OUTPUT_DIR,
    random_state=RANDOM_STATE
):
    """
    Execute the complete independent test-set evaluation.

    Parameters:
        X_train:
            Training clinical features.

        y_train:
            Training outcomes.

        X_test:
            Untouched test clinical features.

        y_test:
            Untouched test outcomes.

        best_models:
            Dictionary from models.py:
                Random Forest
                XGBoost

        optimal_thresholds:
            OOF threshold dictionary from models.py.

    Returns:
        Dictionary of:
            test metrics
            test probabilities
            thresholds
            XGBoost learning history
            Random Forest tree progression
            permutation importances
            generated plot paths
    """

    output_dir = create_output_directory(output_dir)

    model_names = [
        "Random Forest",
        "XGBoost"
    ]

    # --------------------------------------------------------
    # STEP 1: REFIT XGBOOST WITH EARLY STOPPING
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("XGBOOST EARLY STOPPING")
    print("=" * 65)

    xgb_model, xgb_history, xgb_metadata = (
        fit_xgboost_with_early_stopping(
            best_models["XGBoost"],
            X_train,
            y_train,
            random_state=random_state
        )
    )

    evaluation_models = {
        "Random Forest": best_models["Random Forest"],
        "XGBoost": xgb_model
    }

    # --------------------------------------------------------
    # STEP 2: XGBOOST LEARNING CURVES
    # --------------------------------------------------------

    xgb_learning_plot = plot_xgboost_learning_curves(
        xgb_history,
        output_dir
    )

    # --------------------------------------------------------
    # STEP 3: RANDOM FOREST TREE PROGRESSION
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("RANDOM FOREST TREE PROGRESSION")
    print("=" * 65)

    rf_tree_progression = (
        evaluate_random_forest_tree_progression(
            best_models["Random Forest"],
            X_train,
            y_train,
            output_dir,
            random_state
        )
    )

    # --------------------------------------------------------
    # STEP 4: TEST PREDICTIONS
    # --------------------------------------------------------

    model_probabilities = {}

    for model_name, model in evaluation_models.items():

        model_probabilities[model_name] = (
            get_positive_probabilities(
                model,
                X_test
            )
        )

    # --------------------------------------------------------
    # STEP 5: TEST METRICS AT BOTH THRESHOLDS
    # --------------------------------------------------------

    metrics = {}

    confusion_plots = {}

    for model_name in model_names:

        probabilities = model_probabilities[model_name]

        threshold = float(
            optimal_thresholds[model_name]["threshold"]
        )

        metrics[model_name] = {
            "threshold_0.5": calculate_metrics(
                y_test,
                probabilities,
                threshold=DEFAULT_THRESHOLD
            ),

            "threshold_f2": calculate_metrics(
                y_test,
                probabilities,
                threshold=threshold
            )
        }

        # Default threshold confusion matrix.
        confusion_plots[
            f"{model_name}_0.5"
        ] = plot_confusion_matrix(
            y_test,
            probabilities,
            DEFAULT_THRESHOLD,
            model_name,
            "Default Threshold",
            output_dir
        )

        # F2 threshold confusion matrix.
        confusion_plots[
            f"{model_name}_f2"
        ] = plot_confusion_matrix(
            y_test,
            probabilities,
            threshold,
            model_name,
            "F2 Threshold",
            output_dir
        )

    # --------------------------------------------------------
    # STEP 6: ROC AND PR CURVES
    # --------------------------------------------------------

    roc_plot = plot_roc_curves(
        y_test,
        model_probabilities,
        output_dir
    )

    pr_plot = plot_precision_recall_curves(
        y_test,
        model_probabilities,
        output_dir
    )

    # --------------------------------------------------------
    # STEP 7: PERMUTATION IMPORTANCE
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PERMUTATION FEATURE IMPORTANCE")
    print("=" * 65)

    importances = {}

    for model_name, model in evaluation_models.items():

        importances[model_name] = (
            calculate_permutation_importance(
                model,
                X_test,
                y_test,
                model_name,
                output_dir
            )
        )

    # --------------------------------------------------------
    # STEP 8: CALIBRATION
    # --------------------------------------------------------

    calibration_plot = plot_calibration_curves(
        y_test,
        model_probabilities,
        output_dir
    )

    # --------------------------------------------------------
    # STEP 9: METRIC SUMMARY
    # --------------------------------------------------------

    summary_rows = []

    for model_name in model_names:

        for threshold_name, values in metrics[model_name].items():

            summary_rows.append({
                "Model": model_name,
                "Threshold Type": threshold_name,
                **values
            })

    metrics_summary = pd.DataFrame(
        summary_rows
    )

    print("\n" + "=" * 65)
    print("FINAL TEST-SET METRICS")
    print("=" * 65)

    print(
        metrics_summary.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # STEP 10: RETURN
    # --------------------------------------------------------

    results = {
        "metrics": metrics,

        "metrics_summary": metrics_summary,

        "models": evaluation_models,

        "probabilities": model_probabilities,

        "thresholds": {
            model: float(
                optimal_thresholds[model]["threshold"]
            )
            for model in model_names
        },

        "xgboost": {
            "metadata": xgb_metadata,
            "history": xgb_history,
            "learning_curve": xgb_learning_plot
        },

        "random_forest": {
            "tree_progression": rf_tree_progression
        },

        "permutation_importance": importances,

        "plots": {
            "confusion_matrices": confusion_plots,
            "roc_curve": roc_plot,
            "precision_recall_curve": pr_plot,
            "calibration_curve": calibration_plot
        }
    }

    return results


# ============================================================
# END OF MODULE
# ============================================================

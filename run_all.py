"""
run_all.py
----------
Complete diabetes classification project runner.

Execution order:
    1. Load and clean dataset.
    2. Save cleaning audit.
    3. Split into stratified training and test sets.
    4. Generate EDA visualizations.
    5. Run training-fraction experiments.
    6. Tune Random Forest and XGBoost.
    7. Optimize thresholds using OOF F2.
    8. Compare models using corrected repeated-CV t-test.
    9. Evaluate on untouched test set.
    10. Save all numerical results to results.json.

Usage:
    python run_all.py

Custom dataset:
    python run_all.py --data my_dataset.xlsx

Dependencies:
    pip install pandas numpy scipy scikit-learn xgboost \
                matplotlib seaborn openpyxl
"""

import argparse
import json
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from cleaning import clean_diabetes_data

from eda import (
    plot_cleaning_log,
    plot_class_balance,
    plot_missing_value_matrix,
    plot_violin_by_outcome,
    plot_spearman_correlation,
    plot_mutual_information,
    plot_pairplot_strongest_features
)

from models import (
    prepare_data,
    train_and_tune_models
)

from evaluation import evaluate_models


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

OUTPUT_DIR = Path("results")

EDA_DIR = OUTPUT_DIR / "eda"

EVALUATION_DIR = OUTPUT_DIR / "evaluation"

RESULTS_FILE = OUTPUT_DIR / "results.json"


# ============================================================
# JSON SERIALIZATION
# ============================================================

def make_json_serializable(value):
    """
    Convert NumPy and pandas objects into JSON-compatible types.

    Handles:
        - NumPy integers
        - NumPy floating-point values
        - NumPy arrays
        - Pandas DataFrames
        - Pandas Series
        - Dictionaries
        - Tuples and lists
        - NaN and infinity
        - Path objects
    """

    if isinstance(value, dict):

        return {
            str(key): make_json_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_serializable(item)
            for item in value
        ]

    if isinstance(value, pd.DataFrame):

        return make_json_serializable(
            value.to_dict(orient="records")
        )

    if isinstance(value, pd.Series):

        return make_json_serializable(
            value.to_dict()
        )

    if isinstance(value, np.ndarray):

        return make_json_serializable(
            value.tolist()
        )

    if isinstance(value, (np.integer,)):

        return int(value)

    if isinstance(value, (np.floating,)):

        value = float(value)

        return value if np.isfinite(value) else None

    if isinstance(value, (np.bool_,)):

        return bool(value)

    if isinstance(value, float):

        return value if np.isfinite(value) else None

    if isinstance(value, Path):

        return str(value)

    if value is None or isinstance(
        value,
        (str, int, bool)
    ):

        return value

    return str(value)


def save_results(results, output_file=RESULTS_FILE):
    """Write the complete project results to JSON."""

    output_file = Path(output_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    serializable_results = make_json_serializable(
        results
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            serializable_results,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print(
        f"\nResults saved successfully: {output_file}"
    )


# ============================================================
# DATASET INFORMATION
# ============================================================

def print_dataset_summary(df, X, y):
    """Display basic dataset information."""

    print("\n" + "=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(f"Total cleaned patients: {len(X)}")

    print(f"Number of clinical features: {X.shape[1]}")

    print(f"Negative outcomes: {(y == 0).sum()}")

    print(f"Positive outcomes: {(y == 1).sum()}")

    print(
        f"Missing feature values: {X.isna().sum().sum()}"
    )

    print("\nFeature missingness:")

    print(
        X.isna().sum().to_string()
    )


# ============================================================
# EDA WORKFLOW
# ============================================================

def run_eda(df, cleaning_log):
    """Generate all seven EDA visualizations."""

    print("\n" + "=" * 70)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    EDA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    plots = {}

    plots["cleaning_log"] = str(
        plot_cleaning_log(
            cleaning_log,
            output_dir=EDA_DIR
        )
    )

    plots["class_balance"] = str(
        plot_class_balance(
            df,
            output_dir=EDA_DIR
        )
    )

    plots["missing_value_matrix"] = str(
        plot_missing_value_matrix(
            df,
            output_dir=EDA_DIR
        )
    )

    plots["violin_plots"] = str(
        plot_violin_by_outcome(
            df,
            output_dir=EDA_DIR
        )
    )

    plots["spearman_correlation"] = str(
        plot_spearman_correlation(
            df,
            output_dir=EDA_DIR
        )
    )

    plots["mutual_information"] = str(
        plot_mutual_information(
            df,
            output_dir=EDA_DIR
        )
    )

    plots["pairplot"] = str(
        plot_pairplot_strongest_features(
            df,
            output_dir=EDA_DIR
        )
    )

    print("\nAll EDA figures generated.")

    return plots


# ============================================================
# MAIN PROJECT RUNNER
# ============================================================

def run_project(dataset_path):
    """
    Execute the complete diabetes classification workflow.

    The untouched test partition is never passed to:
        - Hyperparameter optimization.
        - Training-fraction model fitting.
        - OOF threshold optimization.
        - Corrected repeated-CV comparison.
        - XGBoost early stopping.

    Final test evaluation happens only in evaluation.py.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 70)
    print("DIABETES CLASSIFICATION PROJECT")
    print("=" * 70)

    # --------------------------------------------------------
    # STEP 1: LOAD AND CLEAN DATASET
    # --------------------------------------------------------

    print("\n[1/7] DATA CLEANING")

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df, cleaning_log = clean_diabetes_data(
        str(dataset_path)
    )

    if not isinstance(df, pd.DataFrame):

        raise TypeError(
            "clean_diabetes_data must return a DataFrame."
        )

    print("\nCleaning completed.")

    # --------------------------------------------------------
    # STEP 2: PREPARE DATA
    # --------------------------------------------------------

    print("\n[2/7] DATA PREPARATION")

    X, y = prepare_data(df)

    print_dataset_summary(
        df,
        X,
        y
    )

    # --------------------------------------------------------
    # STEP 3: STRATIFIED TRAIN-TEST SPLIT
    # --------------------------------------------------------

    print("\n[3/7] TRAIN-TEST SPLIT")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    print(
        f"Training observations: {len(X_train)} "
        f"({(1 - TEST_SIZE) * 100:.0f}%)"
    )

    print(
        f"Test observations: {len(X_test)} "
        f"({TEST_SIZE * 100:.0f}%)"
    )

    print(
        f"Training positive cases: {(y_train == 1).sum()}"
    )

    print(
        f"Test positive cases: {(y_test == 1).sum()}"
    )

    # --------------------------------------------------------
    # STEP 4: EDA
    # --------------------------------------------------------

    print("\n[4/7] EXPLORATORY DATA ANALYSIS")

    eda_plots = run_eda(
        df,
        cleaning_log
    )

    # --------------------------------------------------------
    # STEP 5: MODEL DEVELOPMENT AND TUNING
    # --------------------------------------------------------

    print("\n[5/7] MODEL DEVELOPMENT")

    # Reconstruct a training-only DataFrame.
    # The test partition is deliberately excluded.

    training_df = X_train.copy()

    training_df["Outcome"] = y_train

    model_results = train_and_tune_models(
        training_df,
        random_state=RANDOM_STATE,
        run_training_sweep=True,
        run_statistical_test=True
    )

    best_models = model_results["best_models"]

    optimal_thresholds = (
        model_results["optimal_thresholds"]
    )

    # --------------------------------------------------------
    # STEP 6: INDEPENDENT TEST EVALUATION
    # --------------------------------------------------------

    print("\n[6/7] INDEPENDENT TEST EVALUATION")

    evaluation_results = evaluate_models(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        best_models=best_models,
        optimal_thresholds=optimal_thresholds,
        output_dir=EVALUATION_DIR,
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------------
    # STEP 7: COLLECT AND SAVE RESULTS
    # --------------------------------------------------------

    print("\n[7/7] SAVING PROJECT RESULTS")

    rf_search = model_results["random_forest_search"]

    xgb_search = model_results["xgboost_search"]

    # Include original dataset dimensions and split information.
    dataset_information = {
        "dataset_file": str(dataset_path),
        "original_rows": len(df),
        "features": list(X.columns),
        "number_of_features": X.shape[1],
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "training_fraction": 1 - TEST_SIZE,
        "test_fraction": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "training_class_distribution": (
            y_train.value_counts().to_dict()
        ),
        "test_class_distribution": (
            y_test.value_counts().to_dict()
        ),
        "training_missing_values": (
            X_train.isna().sum().to_dict()
        ),
        "test_missing_values": (
            X_test.isna().sum().to_dict()
        )
    }

    # Hyperparameter tuning information.
    tuning_information = {
        "Random Forest": {
            "best_parameters": rf_search.best_params_,
            "best_cv_pr_auc": rf_search.best_score_,
            "best_index": rf_search.best_index_,
            "number_of_candidates": len(rf_search.cv_results_["params"])
        },

        "XGBoost": {
            "best_parameters": xgb_search.best_params_,
            "best_cv_pr_auc": xgb_search.best_score_,
            "best_index": xgb_search.best_index_,
            "number_of_candidates": len(xgb_search.cv_results_["params"])
        }
    }

    # Include OOF threshold selection results.
    threshold_information = model_results[
        "optimal_thresholds"
    ]

    # Include training-fraction experiments.
    training_information = {
        "individual_results": model_results[
            "training_fraction_results"
        ],

        "summary": model_results[
            "training_fraction_summary"
        ]
    }

    # Include corrected repeated-CV test.
    statistical_information = model_results[
        "statistical_comparison"
    ]

    # Include independent test evaluation.
    test_information = {
        "metrics": evaluation_results["metrics"],

        "metrics_summary": evaluation_results[
            "metrics_summary"
        ],

        "thresholds": evaluation_results[
            "thresholds"
        ]
    }

    # Include model diagnostics.
    diagnostic_information = {
        "xgboost": {
            "early_stopping": evaluation_results[
                "xgboost"
            ]["metadata"],

            "learning_history": evaluation_results[
                "xgboost"
            ]["history"]
        },

        "random_forest": {
            "tree_progression": evaluation_results[
                "random_forest"
            ]["tree_progression"]
        },

        "permutation_importance": (
            evaluation_results["permutation_importance"]
        )
    }

    # Include all figure locations.
    plot_information = {
        "eda": eda_plots,

        "evaluation": evaluation_results["plots"],

        "xgboost_learning_curve": evaluation_results[
            "xgboost"
        ]["learning_curve"]
    }

    # Cleaning audit.
    cleaning_information = {
        "cleaning_log": cleaning_log
    }

    # Final JSON structure.
    final_results = {
        "project": "Diabetes Classification",

        "dataset": dataset_information,

        "cleaning": cleaning_information,

        "training_fraction_experiments": training_information,

        "hyperparameter_tuning": tuning_information,

        "optimal_thresholds": threshold_information,

        "statistical_comparison": statistical_information,

        "test_evaluation": test_information,

        "model_diagnostics": diagnostic_information,

        "generated_plots": plot_information
    }

    save_results(
        final_results,
        RESULTS_FILE
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PROJECT EXECUTION COMPLETED")
    print("=" * 70)

    print("\nFinal test-set PR-AUC:")

    for model_name, values in evaluation_results["metrics"].items():

        pr_auc = values["threshold_0.5"]["PR_AUC"]

        roc_auc = values["threshold_0.5"]["ROC_AUC"]

        print(
            f"{model_name}: "
            f"PR-AUC = {pr_auc:.4f}, "
            f"ROC-AUC = {roc_auc:.4f}"
        )

    print("\nOptimal F2 thresholds:")

    for model_name, threshold in optimal_thresholds.items():

        print(
            f"{model_name}: "
            f"{threshold['threshold']:.4f}"
        )

    print("\nOutput directory:")
    print(OUTPUT_DIR.resolve())

    print("\nResults JSON:")
    print(RESULTS_FILE.resolve())

    return {
        "model_results": model_results,
        "evaluation_results": evaluation_results,
        "final_results": final_results
    }


# ============================================================
# COMMAND-LINE ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the complete diabetes classification "
            "and evaluation workflow."
        )
    )

    parser.add_argument(
        "--data",
        type=str,
        default="dataset.xlsx",
        help="Path to the diabetes dataset Excel file."
    )

    args = parser.parse_args()

    with warnings.catch_warnings():

        warnings.simplefilter("default")

        run_project(
            dataset_path=args.data
        )


if __name__ == "__main__":

    main()


# ============================================================
# END OF MODULE
# ============================================================

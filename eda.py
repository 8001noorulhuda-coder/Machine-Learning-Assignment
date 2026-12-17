"""
eda.py
------
Exploratory Data Analysis module for the Diabetes Classification project.

Functions:
    1. plot_cleaning_log()
    2. plot_class_balance()
    3. plot_missing_value_matrix()
    4. plot_violin_by_outcome()
    5. plot_spearman_correlation()
    6. plot_mutual_information()
    7. plot_pairplot_strongest_features()

Each function:
    - Creates one or more related visualizations in a single PNG.
    - Adds appropriate titles and axis labels.
    - Saves figures at 300 DPI.
    - Returns the saved file path.

Usage:
    from cleaning import clean_diabetes_data
    from eda import *

    df, cleaning_log = clean_diabetes_data("dataset.xlsx")

    plot_cleaning_log(cleaning_log)
    plot_class_balance(df)
    plot_missing_value_matrix(df)
    plot_violin_by_outcome(df)
    plot_spearman_correlation(df)
    plot_mutual_information(df)
    plot_pairplot_strongest_features(df)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_DIR = Path("eda_plots")

TARGET_COLUMN = "Outcome"

# Canonical feature names and common alternatives.
FEATURE_ALIASES = {
    "Pregnancies": [
        "Pregnancies",
        "pregnancies"
    ],
    "Glucose": [
        "Glucose",
        "glucose_level (mg/dL)",
        "glucose_level",
        "Glucose Level"
    ],
    "BloodPressure": [
        "BloodPressure",
        "Blood Pressure",
        "blood_pressure",
        "blood_pressure (mmHg)"
    ],
    "SkinThickness": [
        "SkinThickness",
        "SKIN_THICKNESS",
        "Skin Thickness"
    ],
    "Insulin": [
        "Insulin",
        "insulin"
    ],
    "BMI": [
        "BMI",
        "bmi"
    ],
    "DiabetesPedigree": [
        "DiabetesPedigree",
        "Diabetes_Pedigree_Func",
        "Diabetes Pedigree",
        "DiabetesPedigreeFunction"
    ],
    "Age": [
        "Age",
        "age"
    ]
}

# Consistent plotting configuration.
sns.set_theme(
    style="whitegrid",
    context="notebook",
    palette="deep"
)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11


# ============================================================
# SHARED HELPER FUNCTIONS
# ============================================================

def _prepare_output_directory(output_dir=OUTPUT_DIR):
    """Create output directory if it does not exist."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


def _save_figure(fig, filename, output_dir=OUTPUT_DIR):
    """Save and close a matplotlib figure."""

    output_dir = _prepare_output_directory(output_dir)

    file_path = output_dir / filename

    fig.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return file_path


def _normalise_name(name):
    """Normalize column names for matching."""

    return "".join(
        character.lower()
        for character in str(name).strip()
        if character.isalnum()
    )


def _resolve_columns(df):
    """
    Resolve dataset column names to canonical feature names.

    Supports alternative column naming conventions from the
    original Excel workbook and cleaned DataFrame.
    """

    resolved = {}

    normalized_columns = {
        _normalise_name(column): column
        for column in df.columns
    }

    for canonical, aliases in FEATURE_ALIASES.items():

        for alias in aliases:

            normalized_alias = _normalise_name(alias)

            if normalized_alias in normalized_columns:

                resolved[canonical] = normalized_columns[
                    normalized_alias
                ]

                break

    return resolved


def _prepare_dataframe(df):
    """
    Prepare a copy of the cleaned DataFrame.

    - Resolves feature names.
    - Converts feature columns to numeric.
    - Converts outcome to binary integers.
    - Does not modify the original DataFrame.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    resolved = _resolve_columns(df)

    if len(resolved) != 8:

        missing = set(FEATURE_ALIASES) - set(resolved)

        raise ValueError(
            f"Missing clinical features: {sorted(missing)}"
        )

    target_matches = [
        column for column in df.columns
        if _normalise_name(column) == _normalise_name(TARGET_COLUMN)
    ]

    if not target_matches:
        raise ValueError(
            "The DataFrame must contain an Outcome column."
        )

    target_original = target_matches[0]

    result = pd.DataFrame(index=df.index)

    for canonical, original in resolved.items():

        result[canonical] = pd.to_numeric(
            df[original],
            errors="coerce"
        )

    result[TARGET_COLUMN] = pd.to_numeric(
        df[target_original],
        errors="coerce"
    )

    # Retain only the two valid binary classes.
    result.loc[
        ~result[TARGET_COLUMN].isin([0, 1]),
        TARGET_COLUMN
    ] = np.nan

    return result


def _get_features(df):
    """Return canonical feature names."""

    return list(FEATURE_ALIASES.keys())


def _prepare_feature_target(df):
    """Return numeric features and valid binary target rows."""

    data = _prepare_dataframe(df)

    data = data.dropna(subset=[TARGET_COLUMN])

    X = data[_get_features(data)]
    y = data[TARGET_COLUMN].astype(int)

    return X, y


# ============================================================
# 1. CLEANING LOG VISUALIZATION
# ============================================================

def plot_cleaning_log(
    cleaning_log,
    output_dir=OUTPUT_DIR
):
    """
    Visualize the cleaning log using a stacked bar chart.

    Displays the number of cells classified into each category
    for every dataset column.

    Expected classifications:
        clean_number
        number_hidden_in_text
        missing_word
        sentinel
        impossible
        valid_category
        unrecognized

    Supports either:
        - A DataFrame with columns representing classifications
          and rows representing dataset columns.
        - A DataFrame with classifications in rows and columns
          representing dataset features, where recognizable.
    """

    if not isinstance(cleaning_log, pd.DataFrame):
        raise TypeError("cleaning_log must be a pandas DataFrame.")

    log = cleaning_log.copy()

    # Support the common row-oriented cleaning-log structure.
    if "column" in log.columns:

        log = log.set_index("column")

    elif "feature" in log.columns:

        log = log.set_index("feature")

    else:

        log.index = log.index.astype(str)

    # Exclude non-classification columns.
    excluded = {
        "total",
        "total_cells",
        "column",
        "feature"
    }

    log = log.drop(
        columns=[
            column for column in log.columns
            if str(column).lower() in excluded
        ],
        errors="ignore"
    )

    # Keep numeric classification counts only.
    log = log.apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    if log.empty:
        raise ValueError("Cleaning log contains no classification data.")

    fig, ax = plt.subplots(figsize=(13, 7))

    log.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        colormap="tab20",
        width=0.8
    )

    ax.set_title(
        "Data Cleaning Audit: Cell Classifications by Feature"
    )

    ax.set_xlabel("Dataset Feature")

    ax.set_ylabel("Number of Cells")

    ax.legend(
        title="Cell Classification",
        bbox_to_anchor=(1.02, 1),
        loc="upper left"
    )

    ax.tick_params(
        axis="x",
        rotation=35
    )

    fig.tight_layout()

    return _save_figure(
        fig,
        "cleaning_log.png",
        output_dir
    )


# ============================================================
# 2. CLASS BALANCE
# ============================================================

def plot_class_balance(
    df,
    output_dir=OUTPUT_DIR
):
    """
    Visualize the distribution of diabetes outcome classes.

    Class 0 = Negative
    Class 1 = Positive
    """

    data = _prepare_dataframe(df)

    target = data[TARGET_COLUMN].dropna().astype(int)

    if target.empty:
        raise ValueError("No valid outcome values found.")

    counts = target.value_counts().reindex(
        [0, 1],
        fill_value=0
    )

    percentages = (
        counts / counts.sum()
    ) * 100

    labels = [
        "Negative (0)",
        "Positive (1)"
    ]

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(
        labels,
        counts.values,
        color=["#4C72B0", "#DD8452"],
        width=0.55
    )

    for bar, count, percentage in zip(
        bars,
        counts.values,
        percentages.values
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10
        )

    ax.set_title(
        "Diabetes Outcome Class Distribution"
    )

    ax.set_xlabel("Diabetes Outcome")

    ax.set_ylabel("Number of Patients")

    ax.set_ylim(
        0,
        max(counts.values) * 1.18
    )

    fig.tight_layout()

    return _save_figure(
        fig,
        "class_balance.png",
        output_dir
    )


# ============================================================
# 3. MISSING VALUE MATRIX
# ============================================================

def plot_missing_value_matrix(
    df,
    output_dir=OUTPUT_DIR
):
    """
    Generate a patient-by-feature missing-value matrix.

    Orange = Missing value
    Blue = Available value

    Missingness is evaluated after cleaning.
    """

    data = _prepare_dataframe(df)

    columns = _get_features(data) + [TARGET_COLUMN]

    missing_matrix = data[columns].isna().astype(int)

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        missing_matrix,
        cmap=sns.color_palette(
            ["#34495E", "#F39C12"],
            as_cmap=True
        ),
        cbar=True,
        cbar_kws={
            "ticks": [0, 1],
            "label": "Missingness (0 = Available, 1 = Missing)"
        },
        yticklabels=False,
        ax=ax
    )

    ax.set_title(
        "Missing Value Matrix Across Patient Records"
    )

    ax.set_xlabel("Clinical Features and Outcome")

    ax.set_ylabel("Patient Record")

    ax.set_xticklabels(
        columns,
        rotation=40,
        ha="right"
    )

    fig.tight_layout()

    return _save_figure(
        fig,
        "missing_value_matrix.png",
        output_dir
    )


# ============================================================
# 4. VIOLIN PLOTS BY OUTCOME
# ============================================================

def plot_violin_by_outcome(
    df,
    output_dir=OUTPUT_DIR
):
    """
    Generate violin plots for all eight clinical features,
    comparing positive and negative diabetes outcomes.

    Each subplot displays:
        - Feature distribution
        - Median
        - Interquartile range
        - Distribution density
    """

    data = _prepare_dataframe(df)

    features = _get_features(data)

    ncols = 2

    nrows = int(np.ceil(len(features) / ncols))

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(15, 4.5 * nrows)
    )

    axes = np.array(axes).flatten()

    for index, feature in enumerate(features):

        ax = axes[index]

        plot_data = data[
            [feature, TARGET_COLUMN]
        ].dropna().copy()

        plot_data[TARGET_COLUMN] = (
            plot_data[TARGET_COLUMN].astype(int)
        )

        if plot_data.empty:

            ax.set_title(f"{feature}: No available observations")

            ax.set_xlabel("Diabetes Outcome")

            ax.set_ylabel(feature)

            continue

        sns.violinplot(
            data=plot_data,
            x=TARGET_COLUMN,
            y=feature,
            hue=TARGET_COLUMN,
            order=[0, 1],
            hue_order=[0, 1],
            palette={
                0: "#4C72B0",
                1: "#DD8452"
            },
            inner="quartile",
            cut=0,
            legend=False,
            ax=ax
        )

        ax.set_title(
            f"{feature} Distribution by Outcome"
        )

        ax.set_xlabel(
            "Diabetes Outcome (0 = Negative, 1 = Positive)"
        )

        ax.set_ylabel(feature)

    # Hide unused subplot positions.
    for index in range(len(features), len(axes)):
        axes[index].set_visible(False)

    fig.suptitle(
        "Clinical Feature Distributions by Diabetes Outcome",
        fontsize=16,
        y=1.01
    )

    fig.tight_layout()

    return _save_figure(
        fig,
        "violin_plots_by_outcome.png",
        output_dir
    )


# ============================================================
# 5. SPEARMAN CORRELATION HEATMAP
# ============================================================

def plot_spearman_correlation(
    df,
    output_dir=OUTPUT_DIR
):
    """
    Calculate and visualize Spearman rank correlations.

    Includes:
        - All eight clinical features
        - Diabetes outcome

    Spearman correlation is used because clinical measurements
    may have nonlinear monotonic relationships and skewed
    distributions.
    """

    data = _prepare_dataframe(df)

    columns = _get_features(data) + [TARGET_COLUMN]

    correlation = data[columns].corr(
        method="spearman"
    )

    fig, ax = plt.subplots(figsize=(12, 9))

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={
            "label": "Spearman Correlation Coefficient"
        },
        ax=ax
    )

    ax.set_title(
        "Spearman Rank Correlation Heatmap"
    )

    ax.set_xlabel("Features")

    ax.set_ylabel("Features")

    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=40,
        ha="right"
    )

    ax.set_yticklabels(
        ax.get_yticklabels(),
        rotation=0
    )

    fig.tight_layout()

    return _save_figure(
        fig,
        "spearman_correlation.png",
        output_dir
    )


# ============================================================
# 6. MUTUAL INFORMATION
# ============================================================

def plot_mutual_information(
    df,
    output_dir=OUTPUT_DIR,
    random_state=42
):
    """
    Calculate mutual information between each feature and
    the diabetes outcome.

    Missing feature values are median-imputed for this EDA
    calculation only.

    This imputation does not modify the original DataFrame
    and must not replace training-pipeline imputation.

    Higher mutual information indicates greater estimated
    statistical dependency with the outcome.
    """

    X, y = _prepare_feature_target(df)

    # Remove entirely missing features.
    available_features = [
        column
        for column in X.columns
        if X[column].notna().any()
    ]

    if not available_features:
        raise ValueError(
            "No usable clinical features available."
        )

    X = X[available_features]

    # Median imputation exclusively for MI calculation.
    imputer = SimpleImputer(strategy="median")

    X_imputed = imputer.fit_transform(X)

    # Treat integer-valued counts and age as discrete.
    discrete_features = [
        feature in ["Pregnancies", "Age"]
        for feature in available_features
    ]

    mi_scores = mutual_info_classif(
        X_imputed,
        y,
        discrete_features=discrete_features,
        random_state=random_state
    )

    mi_results = pd.DataFrame({
        "Feature": available_features,
        "Mutual Information": mi_scores
    })

    mi_results = mi_results.sort_values(
        "Mutual Information",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    bars = ax.barh(
        mi_results["Feature"],
        mi_results["Mutual Information"],
        color=sns.color_palette(
            "viridis",
            len(mi_results)
        )
    )

    for bar in bars:

        width = bar.get_width()

        ax.text(
            width,
            bar.get_y() + bar.get_height() / 2,
            f" {width:.4f}",
            va="center",
            fontsize=9
        )

    ax.set_title(
        "Mutual Information Between Clinical Features and Outcome"
    )

    ax.set_xlabel(
        "Mutual Information Score (nats)"
    )

    ax.set_ylabel(
        "Clinical Feature"
    )

    fig.tight_layout()

    return _save_figure(
        fig,
        "mutual_information.png",
        output_dir
    )


# ============================================================
# 7. PAIRPLOT OF STRONGEST FEATURES
# ============================================================

def plot_pairplot_strongest_features(
    df,
    output_dir=OUTPUT_DIR,
    top_n=4,
    random_state=42
):
    """
    Generate a pairplot using the strongest features ranked
    by mutual information with the diabetes outcome.

    Features:
        - Selected using mutual information.
        - Median-imputed for visualization only.
        - Colored according to diabetes outcome.

    The pairplot displays:
        - Pairwise scatterplots.
        - Individual feature distributions.
        - Class separation patterns.

    A maximum of 1,500 observations is used to keep plotting
    computationally manageable.
    """

    if top_n < 2:
        raise ValueError(
            "top_n must be at least 2."
        )

    X, y = _prepare_feature_target(df)

    available_features = [
        column
        for column in X.columns
        if X[column].notna().any()
    ]

    if len(available_features) < 2:
        raise ValueError(
            "At least two usable features are required."
        )

    X = X[available_features]

    imputer = SimpleImputer(strategy="median")

    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=available_features,
        index=X.index
    )

    discrete_features = [
        feature in ["Pregnancies", "Age"]
        for feature in available_features
    ]

    mi_scores = mutual_info_classif(
        X_imputed,
        y,
        discrete_features=discrete_features,
        random_state=random_state
    )

    mi_ranking = pd.Series(
        mi_scores,
        index=available_features
    ).sort_values(
        ascending=False
    )

    strongest_features = (
        mi_ranking
        .head(min(top_n, len(mi_ranking)))
        .index
        .tolist()
    )

    # Prepare pairplot dataset.
    pair_data = X_imputed[
        strongest_features
    ].copy()

    pair_data[TARGET_COLUMN] = y

    # Sample for performance if necessary.
    if len(pair_data) > 1500:

        pair_data = pair_data.sample(
            n=1500,
            random_state=random_state
        )

    pair_data[TARGET_COLUMN] = (
        pair_data[TARGET_COLUMN]
        .map({
            0: "Negative",
            1: "Positive"
        })
    )

    # Generate pairplot.
    grid = sns.pairplot(
        pair_data,
        vars=strongest_features,
        hue=TARGET_COLUMN,
        hue_order=["Negative", "Positive"],
        palette={
            "Negative": "#4C72B0",
            "Positive": "#DD8452"
        },
        corner=True,
        diag_kind="hist",
        plot_kws={
            "alpha": 0.55,
            "s": 25
        },
        diag_kws={
            "bins": 20,
            "alpha": 0.6
        }
    )

    grid.fig.suptitle(
        "Pairplot of Strongest Clinical Features by Outcome",
        fontsize=15,
        y=1.02
    )

    # Explicit axis labels.
    for row in range(len(strongest_features)):

        for col in range(len(strongest_features)):

            ax = grid.axes[row, col]

            if ax is not None:

                if row == len(strongest_features) - 1:
                    ax.set_xlabel(strongest_features[col])

                if col == 0:
                    ax.set_ylabel(strongest_features[row])

    output_dir = _prepare_output_directory(output_dir)

    file_path = (
        output_dir / "pairplot_strongest_features.png"
    )

    grid.fig.savefig(
        file_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(grid.fig)

    return file_path


# ============================================================
# END OF MODULE
# ============================================================

"""Exploratory figures. Each function saves one PNG and returns its path.

Mutual information and the pairplot's feature choice look at the outcome. If
they will guide modelling decisions, pass the training split only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from sklearn.feature_selection import mutual_info_classif

if __package__:
    from .cleaning import clean
else:
    from cleaning import clean

TARGET = "outcome"
LABELS = {
    "pregnancies": "Pregnancies (count)",
    "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Diastolic BP (mmHg)",
    "skin_thickness": "Skin fold (mm)",
    "insulin": "Insulin (mu U/ml)",
    "bmi": "BMI (kg/m²)",
    "pedigree": "Pedigree score",
    "age": "Age (years)",
    "outcome": "Outcome",
}
CLASSES = {0: "No diabetes", 1: "Diabetes"}
COLORS = {0: "#257de0", 1: "#f47230"}
KIND_STYLE = {
    "clean_number": ("Clean number", "#e7e7e7"),
    "number_in_text": ("Number in text", "#257de0"),
    "missing_word": ("Missing word", "#f47230"),
    "sentinel": ("Sentinel", "#00b894"),
    "impossible": ("Impossible", "#f2a600"),
}

sns.set_theme(style="white", rc={
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "figure.titleweight": "bold",
})


def _features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != TARGET]


def _save(fig: plt.Figure, outdir: str | Path, name: str) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_cleaning_log(log: pd.DataFrame, outdir: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    names = [LABELS[c] for c in log.columns]
    left = np.zeros(len(names))
    for kind, (label, color) in KIND_STYLE.items():
        counts = log.loc[kind].to_numpy()
        bars = ax.barh(names, counts, left=left, color=color, label=label,
                       edgecolor="white", linewidth=1)
        # Label only segments wide enough to hold the number.
        ax.bar_label(bars, labels=[str(v) if v >= 30 else "" for v in counts],
                     label_type="center", fontsize=8)
        left += counts
    ax.invert_yaxis()
    ax.set(title="Cleaning log: kind of value found in each raw cell",
           xlabel="Cells (raw rows, before removing duplicates)", ylabel="Column")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    return _save(fig, outdir, "01_cleaning_log")


def plot_class_balance(df: pd.DataFrame, outdir: str | Path) -> Path:
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    bars = ax.bar([CLASSES[k] for k in counts.index], counts,
                  color=[COLORS[k] for k in counts.index], width=0.6)
    ax.bar_label(bars, labels=[f"{n} ({n / len(df):.0%})" for n in counts], padding=3)
    ax.set(title="Class balance", xlabel="Outcome", ylabel="Patients")
    ax.margins(y=0.1)
    return _save(fig, outdir, "02_class_balance")


def plot_missing_matrix(df: pd.DataFrame, outdir: str | Path) -> Path:
    missing = df[_features(df)].isna()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(missing.to_numpy(), aspect="auto", interpolation="nearest",
              cmap=ListedColormap(["#e7e7e7", "#257de0"]), vmin=0, vmax=1)
    ax.set_xticks(range(missing.shape[1]),
                  [f"{LABELS[c]}\n{missing[c].mean():.1%}" for c in missing],
                  rotation=45, ha="right")
    ax.set(title="Missing values after cleaning (percentage per column)",
           xlabel="Feature", ylabel="Patient (file order, duplicates removed)")
    ax.legend(handles=[Patch(color="#e7e7e7", label="Present"),
                       Patch(color="#257de0", label="Missing")],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return _save(fig, outdir, "03_missing_matrix")


def plot_violins(df: pd.DataFrame, outdir: str | Path) -> Path:
    features = _features(df)
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for ax, col in zip(axes.flat, features):
        data = df[[col, TARGET]].dropna()
        # cut=0 stops the density extending past the observed range.
        sns.violinplot(data=data, x=TARGET, y=col, hue=TARGET, palette=COLORS,
                       order=[0, 1], cut=0, inner="quartile", legend=False, ax=ax)
        ax.set_xticks([0, 1], [CLASSES[0], CLASSES[1]])
        ax.set(title=f"{LABELS[col].split(' (')[0]} (n={len(data)})",
               xlabel="Outcome", ylabel=LABELS[col])
    fig.suptitle("Feature distributions by outcome (observed values only)")
    fig.tight_layout()
    return _save(fig, outdir, "04_violins")


def plot_spearman(df: pd.DataFrame, outdir: str | Path) -> Path:
    corr = df.corr(method="spearman")  # uses pairwise complete observations
    names = [LABELS[c] for c in corr.columns]
    cmap = LinearSegmentedColormap.from_list("bgr", ["#257de0", "#efefef", "#ec4647"])
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), k=1),
                cmap=cmap, vmin=-1, vmax=1, annot=True, fmt=".2f", square=True,
                linewidths=1, xticklabels=names, yticklabels=names,
                cbar_kws={"label": "Spearman rho", "shrink": 0.7}, ax=ax)
    ax.set(title="Spearman correlation (pairwise complete)",
           xlabel="Variable", ylabel="Variable")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    return _save(fig, outdir, "05_spearman")


def mutual_information(df: pd.DataFrame, repeats: int = 25) -> pd.DataFrame:
    """MI of each feature with the outcome, on that feature's observed rows.

    Nothing is imputed. The estimator is noisy, so scores are averaged over
    several seeds.
    """
    rows = {}
    for col in _features(df):
        data = df[[col, TARGET]].dropna()
        scores = [
            mutual_info_classif(data[[col]], data[TARGET],
                                discrete_features=(col == "pregnancies"),
                                random_state=seed)[0]
            for seed in range(repeats)
        ]
        rows[col] = {"mi": float(np.mean(scores)), "n": len(data)}
    return pd.DataFrame(rows).T.sort_values("mi", ascending=False)


def plot_mutual_information(df: pd.DataFrame, outdir: str | Path) -> Path:
    table = mutual_information(df)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars = ax.barh([LABELS[c] for c in table.index], table["mi"], color="#257de0")
    ax.bar_label(bars, padding=3, fontsize=9,
                 labels=[f"{r.mi:.3f}  (n={int(r.n)})" for r in table.itertuples()])
    ax.invert_yaxis()
    ax.margins(x=0.2)
    ax.set(title="Mutual information with the outcome",
           xlabel="Mutual information (nats)", ylabel="Feature")
    return _save(fig, outdir, "06_mutual_information")


def plot_pairplot(df: pd.DataFrame, outdir: str | Path, top: int = 4) -> Path:
    best = mutual_information(df).index[:top].tolist()
    data = df[best + [TARGET]].dropna().rename(columns=LABELS)
    data[LABELS[TARGET]] = data[LABELS[TARGET]].map(CLASSES)
    grid = sns.pairplot(
        data, hue=LABELS[TARGET], hue_order=list(CLASSES.values()),
        palette={CLASSES[k]: v for k, v in COLORS.items()},
        markers=["o", "^"], corner=True, diag_kind="kde",
        diag_kws={"common_norm": False, "cut": 0},
        plot_kws={"s": 22, "alpha": 0.6, "linewidth": 0},
    )
    # corner=True leaves the first density panel without a y label.
    first = grid.axes[0, 0]
    first.yaxis.set_visible(True)
    first.spines["left"].set_visible(True)
    first.set_ylabel("Density (per class)")
    first.tick_params(left=False, labelleft=False)
    grid.figure.suptitle(
        f"Top {len(best)} features by mutual information (complete rows, n={len(data)})",
        y=1.02)
    return _save(grid.figure, outdir, "07_pairplot")


def run_eda(df: pd.DataFrame, log: pd.DataFrame, outdir: str | Path = "figures") -> list[Path]:
    return [
        plot_cleaning_log(log, outdir),
        plot_class_balance(df, outdir),
        plot_missing_matrix(df, outdir),
        plot_violins(df, outdir),
        plot_spearman(df, outdir),
        plot_mutual_information(df, outdir),
        plot_pairplot(df, outdir),
    ]


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python eda.py <spreadsheet.xlsx> [output_dir]")
    frame, report = clean(sys.argv[1])
    for saved in run_eda(frame, report, *sys.argv[2:]):
        print(saved)
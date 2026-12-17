"""Turn the raw patient spreadsheet into a numeric dataframe, and log every cell.

No imputation or scaling happens here: both must be fitted on training data only.
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

# Column order matches the spreadsheet.
COLUMNS = [
    "pregnancies", "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi", "pedigree", "age", "outcome",
]
# Normalised header text expected for each column, to catch reordered files.
HEADERS = [
    "pregnancies", "glucose_level (mg/dl)", "blood pressure", "skin_thickness",
    "insulin (mu u/ml)", "bmi", "diabetes_pedigree_func", "age", "outcome / target",
]

# Inclusive limits of what a living adult could have. These are deliberately wide:
# they reject impossible values, not unusual ones.
RANGES = {
    "pregnancies": (0, 20),
    "glucose": (30, 600),          # mg/dL
    "blood_pressure": (20, 150),   # diastolic, mmHg
    "skin_thickness": (1, 110),    # triceps fold, mm
    "insulin": (1, 1500),          # mu U/ml
    "bmi": (10, 100),              # kg/m2
    "pedigree": (0.01, 5),
    "age": (18, 120),              # years
    "outcome": (0, 1),
}

# The only unit each column may carry. Any other unit raises an error.
UNITS = {"glucose": "mg/dl", "blood_pressure": "mmhg", "bmi": "kg/m2"}

MISSING_WORDS = {"", "?", "-", "n/a", "na", "nan", "none", "null", "missing"}
SENTINELS = {-99.0, -999.0, -9999.0}
NUMBER_WORDS = {"zero": 0.0}
OUTCOME_WORDS = {
    "yes": 1.0, "true": 1.0, "pos": 1.0, "positive": 1.0,
    "no": 0.0, "false": 0.0, "neg": 0.0, "negative": 0.0,
}

KINDS = ["clean_number", "number_in_text", "missing_word", "sentinel", "impossible"]


def classify_cell(value: object, column: str) -> tuple[float, str]:
    """Return (cleaned value, kind) for one raw cell.

    Each cell gets exactly one kind. A number recovered from text that then
    fails the range check (for example "zero" insulin) counts as impossible.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, "missing_word"

    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        number, kind = float(value), "clean_number"
    else:
        text = str(value).strip().strip("\"'").strip().lower()
        if text in MISSING_WORDS:
            return np.nan, "missing_word"
        kind = "number_in_text"
        if column == "outcome" and text in OUTCOME_WORDS:
            number = OUTCOME_WORDS[text]
        elif text in NUMBER_WORDS:
            number = NUMBER_WORDS[text]
        else:
            unit = UNITS.get(column)
            if unit and text.endswith(unit):
                text = text[: -len(unit)].strip()
            if not re.fullmatch(r"-?\d+([.,]\d+)?", text):
                raise ValueError(f"Unrecognised value in {column!r}: {value!r}")
            number = float(text.replace(",", "."))

    if number in SENTINELS:
        return np.nan, "sentinel"
    low, high = RANGES[column]
    if not low <= number <= high:
        return np.nan, "impossible"
    return number, kind


def load_raw(path: str, sheet: str | int = 0) -> pd.DataFrame:
    """Read the sheet exactly as stored. The index is the Excel row number."""
    # na_filter=False stops pandas silently turning "N/A", "null" etc. into NaN.
    grid = pd.read_excel(path, sheet_name=sheet, header=None,
                         dtype=object, na_filter=False)
    filled = grid.ne("").any(axis=1)
    header_at = filled.idxmax()

    found = [str(h).strip().lower() for h in grid.loc[header_at]]
    if found != HEADERS:
        raise ValueError(f"Unexpected headers: {found}")

    raw = grid.loc[header_at + 1:]
    raw = raw[filled.loc[raw.index]].copy()
    raw.columns = COLUMNS
    raw.index = (raw.index + 1).rename("excel_row")
    return raw


def clean(path: str, sheet: str | int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean dataframe, log of cell kinds per column).

    The log covers every raw row, before duplicates are removed, so each of its
    columns sums to the raw row count. log.attrs records the rows dropped.
    """
    raw = load_raw(path, sheet)
    values, counts = {}, {}
    for column in COLUMNS:
        results = [classify_cell(v, column) for v in raw[column]]
        values[column] = [number for number, _ in results]
        counts[column] = pd.Series([kind for _, kind in results]).value_counts()

    df = pd.DataFrame(values, index=raw.index)
    log = (pd.DataFrame(counts).reindex(index=KINDS, columns=COLUMNS)
           .fillna(0).astype(int))

    duplicate = df.duplicated()
    no_label = df["outcome"].isna() & ~duplicate
    log.attrs = {
        "raw_rows": len(df),
        "duplicate_rows": df.index[duplicate].tolist(),
        "unlabelled_rows": df.index[no_label].tolist(),
    }
    df = df[~duplicate & ~no_label].astype({"outcome": int})
    return df, log


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python cleaning.py <spreadsheet.xlsx>")
    frame, report = clean(sys.argv[1])
    print(report.to_string())
    print()
    for key, value in report.attrs.items():
        print(f"{key}: {value}")
    print(f"\nclean shape: {frame.shape}")
    print("missing per column:")
    print(frame.isna().sum().to_string())
    print("\n", frame.describe().loc[["min", "max"]].T)
"""Data cleaning and cell-level audit utilities for the diabetes dataset.

Public API
----------
clean_diabetes_data(source) -> (clean_df, cleaning_log)

`source` may be an Excel file path or a pandas DataFrame whose columns are the
actual column headers. The supplied workbook has a blank first row, so Excel
files are read with header=1.

The cleaning log counts exactly one classification per input cell and column.
The original row order is retained; duplicate rows are NOT removed here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


# Broad screening limits, not diagnostic reference ranges. These deliberately
# allow unusual-but-possible observations while flagging clearly implausible
# values. Units are those indicated by the source spreadsheet.
FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "Pregnancies": (0, 30),
    "Glucose": (1, 1000),                 # mg/dL
    "BloodPressure": (1, 200),           # mmHg (diastolic in the source dataset)
    "SkinThickness": (1, 100),           # mm
    "Insulin": (1, 10000),               # mu U/ml
    "BMI": (1, 100),                     # kg/m^2
    "DiabetesPedigree": (0, 10),
    "Age": (18, 120),                    # adult cohort
}

INTEGER_FEATURES = {"Pregnancies", "Age"}

# In this dataset, zero is a known missing-measurement code for these features.
# Zero pregnancies, by contrast, is a valid observation.
ZERO_SENTINEL_FEATURES = {
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"
}

MISSING_TOKENS = {
    "", "?", "missing", "na", "n/a", "nan", "null", "none", "not available"
}

POSITIVE_LABELS = {"1", "positive", "pos", "yes", "true"}
NEGATIVE_LABELS = {"0", "negative", "neg", "no", "false"}

LOG_KINDS = (
    "clean_number",
    "number_hidden_in_text",
    "missing_word",
    "sentinel",
    "impossible",
    "valid_category",
    "unrecognized",
)

# Normalized source headers -> stable output names.
HEADER_ALIASES = {
    "pregnancies": "Pregnancies",
    "glucoselevelmgdl": "Glucose",
    "bloodpressure": "BloodPressure",
    "skinthickness": "SkinThickness",
    "insulinmuuml": "Insulin",
    "bmi": "BMI",
    "diabetespedigreefunc": "DiabetesPedigree",
    "age": "Age",
    "outcometarget": "Outcome",
}

UNIT_PATTERN = re.compile(r"\s*(?:mg\s*/\s*dL|mmHg|kg\s*/\s*m\s*2)\s*$", re.I)
NUMBER_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def _normalise_header(value: Any) -> str:
    """Remove spaces/punctuation and lowercase a column name for matching."""
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _prepare_dataframe(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load the workbook or copy a supplied DataFrame, then standardize headers."""
    if isinstance(source, pd.DataFrame):
        raw = source.copy(deep=True)
    else:
        # The attached workbook has a completely blank first row.
        raw = pd.read_excel(source, header=1, dtype=object)

    renamed: dict[Any, str] = {}
    for column in raw.columns:
        key = _normalise_header(column)
        if key not in HEADER_ALIASES:
            raise ValueError(
                f"Unrecognized column header {column!r}. Expected the diabetes "
                "dataset's eight clinical features and outcome column."
            )
        renamed[column] = HEADER_ALIASES[key]

    raw = raw.rename(columns=renamed)
    expected = list(HEADER_ALIASES.values())
    missing_columns = [name for name in expected if name not in raw.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if raw.columns.duplicated().any():
        duplicates = raw.columns[raw.columns.duplicated()].tolist()
        raise ValueError(f"Duplicate columns after header normalization: {duplicates}")

    # Keep a predictable feature/target order.
    return raw[expected].reset_index(drop=True)


def _is_missing(value: Any) -> bool:
    """Recognize actual blank cells and common textual missing markers."""
    if value is None or pd.isna(value):
        return True
    return str(value).strip().strip("\"'").strip().casefold() in MISSING_TOKENS


def _extract_number(value: Any) -> tuple[float | None, bool]:
    """Return (number, was_embedded_in_text); None means not numeric."""
    if isinstance(value, bool):
        return None, False
    if isinstance(value, (int, float)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None, False
        return (number, False) if pd.notna(number) else (None, False)

    text = str(value).strip()
    if not text:
        return None, False

    hidden = False
    # Quoted numbers, decimal-comma numbers, and numbers with units are all
    # recoverable numbers embedded in text.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
        hidden = True

    unit_stripped = UNIT_PATTERN.sub("", text).strip()
    if unit_stripped != text:
        text = unit_stripped
        hidden = True

    if "," in text and "." not in text and text.count(",") == 1:
        text = text.replace(",", ".")
        hidden = True

    if not NUMBER_PATTERN.fullmatch(text):
        return None, False

    try:
        return float(text), hidden
    except ValueError:
        return None, False


def _classify_numeric_cell(value: Any, feature: str) -> tuple[float | None, str]:
    """Classify and clean one clinical-feature cell."""
    if _is_missing(value):
        return None, "missing_word"

    # The literal word 'zero' is used as a missing marker for insulin in this file.
    if isinstance(value, str) and value.strip().strip("\"'").casefold() == "zero":
        return None, "sentinel"

    number, hidden = _extract_number(value)
    if number is None:
        return None, "unrecognized"

    # Explicit sentinel used in the source file.
    if number == -999:
        return None, "sentinel"

    # In this clinical dataset, zero measurements for these five features are
    # treated as unrecorded measurements, not physiological zeroes.
    if number == 0 and feature in ZERO_SENTINEL_FEATURES:
        return None, "sentinel"

    low, high = FEATURE_RANGES[feature]
    if not (low <= number <= high):
        return None, "impossible"

    # Counts and age are integer-valued features; fractional values are invalid.
    if feature in INTEGER_FEATURES and not number.is_integer():
        return None, "impossible"

    return number, "number_hidden_in_text" if hidden else "clean_number"


def _classify_outcome(value: Any) -> tuple[int | None, str]:
    """Normalize the source's numeric and textual binary outcome labels."""
    if _is_missing(value):
        return None, "missing_word"

    number, hidden = _extract_number(value)
    if number is not None:
        if number in (0, 1):
            return int(number), "number_hidden_in_text" if hidden else "clean_number"
        return None, "impossible"

    label = str(value).strip().strip("\"'").casefold()
    if label in POSITIVE_LABELS:
        return 1, "valid_category"
    if label in NEGATIVE_LABELS:
        return 0, "valid_category"
    return None, "unrecognized"


def clean_diabetes_data(
    source: str | Path | pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the diabetes spreadsheet and return ``(clean_df, cleaning_log)``.

    Parameters
    ----------
    source:
        Excel path, or DataFrame with the original column headers.

    Returns
    -------
    clean_df:
        Standardized dataframe. Clinical features are numeric; impossible,
        sentinel, and missing values are represented by ``pd.NA``/NaN. Outcome
        is nullable integer 0/1. Duplicate rows are retained for a later,
        separately logged duplicate-handling step.
    cleaning_log:
        One row per column, with counts for every classification kind. The
        counts across the seven kinds sum to ``total`` for each column.
    """
    raw = _prepare_dataframe(source)
    clean = pd.DataFrame(index=raw.index)
    log_rows: list[dict[str, Any]] = []

    for feature in FEATURE_RANGES:
        cleaned_values: list[float | None] = []
        counts = {kind: 0 for kind in LOG_KINDS}
        for value in raw[feature].tolist():
            cleaned_value, kind = _classify_numeric_cell(value, feature)
            cleaned_values.append(cleaned_value)
            counts[kind] += 1

        series = pd.Series(cleaned_values, index=raw.index, dtype="float64")
        if feature in INTEGER_FEATURES:
            clean[feature] = series.astype("Int64")
        else:
            clean[feature] = series

        log_rows.append({"column": feature, **counts, "total": len(raw)})

    outcome_values: list[int | None] = []
    outcome_counts = {kind: 0 for kind in LOG_KINDS}
    for value in raw["Outcome"].tolist():
        cleaned_value, kind = _classify_outcome(value)
        outcome_values.append(cleaned_value)
        outcome_counts[kind] += 1
    clean["Outcome"] = pd.Series(outcome_values, index=raw.index, dtype="Int64")
    log_rows.append({"column": "Outcome", **outcome_counts, "total": len(raw)})

    # Stable output order: eight features followed by the target.
    clean = clean[list(FEATURE_RANGES) + ["Outcome"]]
    cleaning_log = pd.DataFrame(log_rows, columns=["column", *LOG_KINDS, "total"])
    return clean, cleaning_log


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clean and audit the diabetes Excel dataset.")
    parser.add_argument("workbook", help="Path to the .xlsx workbook")
    parser.add_argument("--output", default="diabetes_cleaned.csv", help="Clean CSV output path")
    parser.add_argument("--log", default="cleaning_log.csv", help="Cell-classification log CSV path")
    args = parser.parse_args()

    cleaned_df, log_df = clean_diabetes_data(args.workbook)
    cleaned_df.to_csv(args.output, index=False)
    log_df.to_csv(args.log, index=False)
    print("\nCleaning log:")
    print(log_df.to_string(index=False))
    print(f"\nSaved cleaned data to: {args.output}")
    print(f"Saved cleaning log to: {args.log}")

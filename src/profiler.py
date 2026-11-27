"""Intelligent dataset profiling engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.utils import (
    infer_column_semantic_type,
    is_missing_value,
    normalize_dataframe_index,
    try_parse_numeric,
)

PROFILE_COLUMNS = [
    "column",
    "raw_dtype",
    "inferred_type",
    "non_missing_count",
    "missing_count",
    "missing_pct",
    "completeness_pct",
    "unique_count",
    "cardinality_ratio",
    "cardinality_level",
    "mean",
    "median",
    "std",
    "min",
    "max",
    "q1",
    "q3",
    "top_value",
    "top_freq",
]


def _classify_cardinality(unique_count: int, non_missing_count: int) -> str:
    if non_missing_count == 0 or unique_count == 0:
        return "Empty"
    if unique_count == 1:
        return "Constant"
    ratio = unique_count / non_missing_count
    if unique_count == non_missing_count:
        return "Unique"
    if unique_count <= 15 or ratio <= 0.15:
        return "Low"
    if unique_count <= 50 or ratio <= 0.5:
        return "Medium"
    return "High"


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Generate comprehensive dataset and column-level profiling statistics and distributions."""
    if df is None or df.shape[1] == 0:
        return {
            "summary": {
                "total_rows": 0,
                "total_columns": 0,
                "total_cells": 0,
                "missing_cells": 0,
                "completeness_pct": 0.0,
                "duplicate_rows": 0,
                "duplicate_pct": 0.0,
                "memory_kb": 0.0,
                "numeric_columns": 0,
                "categorical_columns": 0,
                "datetime_columns": 0,
                "other_columns": 0,
            },
            "columns_df": pd.DataFrame(columns=PROFILE_COLUMNS),
            "distributions": {},
        }

    work_df = normalize_dataframe_index(df)
    total_rows, total_cols = work_df.shape
    total_cells = total_rows * total_cols

    if total_rows == 0:
        empty_rows = [
            {
                "column": str(col),
                "raw_dtype": str(work_df[col].dtype),
                "inferred_type": "empty",
                "non_missing_count": 0,
                "missing_count": 0,
                "missing_pct": 0.0,
                "completeness_pct": 0.0,
                "unique_count": 0,
                "cardinality_ratio": 0.0,
                "cardinality_level": "Empty",
                "mean": None,
                "median": None,
                "std": None,
                "min": None,
                "max": None,
                "q1": None,
                "q3": None,
                "top_value": None,
                "top_freq": 0,
            }
            for col in work_df.columns
        ]
        return {
            "summary": {
                "total_rows": 0,
                "total_columns": int(total_cols),
                "total_cells": 0,
                "missing_cells": 0,
                "completeness_pct": 0.0,
                "duplicate_rows": 0,
                "duplicate_pct": 0.0,
                "memory_kb": round(float(work_df.memory_usage(deep=True).sum()) / 1024, 2),
                "numeric_columns": 0,
                "categorical_columns": 0,
                "datetime_columns": 0,
                "other_columns": int(total_cols),
            },
            "columns_df": pd.DataFrame(empty_rows, columns=PROFILE_COLUMNS),
            "distributions": {str(c): {"type": "empty"} for c in work_df.columns},
        }

    # Exact duplicate rows (normalizing whitespace-only strings to NaN for consistency)
    dup_norm = work_df.copy()
    for col in dup_norm.columns:
        if dup_norm[col].dtype == object or pd.api.types.is_string_dtype(dup_norm[col]):
            dup_norm[col] = dup_norm[col].apply(lambda v: np.nan if is_missing_value(v) else v)
    duplicate_rows = int(dup_norm.duplicated(keep="first").sum())
    duplicate_pct = round((duplicate_rows / total_rows) * 100, 2) if total_rows else 0.0

    total_missing_cells = 0
    column_records: list[dict[str, Any]] = []
    distributions: dict[str, dict[str, Any]] = {}
    type_counts = {"numeric": 0, "categorical": 0, "datetime": 0, "other": 0}

    for col in work_df.columns:
        series = work_df[col]
        raw_values = series.tolist()
        missing_mask = [is_missing_value(v) for v in raw_values]
        missing_count = int(sum(missing_mask))
        non_missing_vals = [v for v, is_miss in zip(raw_values, missing_mask) if not is_miss]
        non_missing_count = len(non_missing_vals)
        total_missing_cells += missing_count

        missing_pct = round((missing_count / total_rows) * 100, 2)
        completeness_pct = round(100.0 - missing_pct, 2)
        inferred_type = infer_column_semantic_type(series, str(col))

        if inferred_type == "numeric":
            type_counts["numeric"] += 1
        elif inferred_type in ("categorical", "boolean"):
            type_counts["categorical"] += 1
        elif inferred_type == "datetime":
            type_counts["datetime"] += 1
        else:
            type_counts["other"] += 1

        # Unique counts over non-missing normalized strings/values
        unique_keys = {str(v) for v in non_missing_vals}
        unique_count = len(unique_keys)
        cardinality_ratio = round(unique_count / non_missing_count, 4) if non_missing_count > 0 else 0.0
        cardinality_level = _classify_cardinality(unique_count, non_missing_count)

        # Numeric statistics (also computed for coercible numeric values in mixed columns)
        mean_val = median_val = std_val = min_val = max_val = q1_val = q3_val = None
        parsed_nums: list[float] = []
        if inferred_type == "numeric" or pd.api.types.is_numeric_dtype(series):
            for v in non_missing_vals:
                ok, fval, _ = try_parse_numeric(v)
                if ok and fval is not None:
                    parsed_nums.append(fval)

        if parsed_nums:
            arr = np.array(parsed_nums, dtype=float)
            mean_val = round(float(np.mean(arr)), 4)
            median_val = round(float(np.median(arr)), 4)
            std_val = round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else 0.0
            min_val = round(float(np.min(arr)), 4)
            max_val = round(float(np.max(arr)), 4)
            q1_val = round(float(np.percentile(arr, 25)), 4)
            q3_val = round(float(np.percentile(arr, 75)), 4)
            distributions[str(col)] = {
                "type": "numeric",
                "values": parsed_nums,
                "mean": mean_val,
                "median": median_val,
            }
        elif non_missing_vals:
            vc = pd.Series([str(v) for v in non_missing_vals]).value_counts().head(15)
            distributions[str(col)] = {
                "type": "categorical",
                "labels": vc.index.tolist(),
                "counts": vc.values.tolist(),
            }
        else:
            distributions[str(col)] = {"type": "empty"}

        # Top value & frequency
        top_value = None
        top_freq = 0
        if non_missing_vals:
            vc_top = pd.Series([str(v) for v in non_missing_vals]).value_counts()
            top_value = str(vc_top.index[0])
            top_freq = int(vc_top.iloc[0])

        column_records.append(
            {
                "column": str(col),
                "raw_dtype": str(series.dtype),
                "inferred_type": inferred_type,
                "non_missing_count": non_missing_count,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "completeness_pct": completeness_pct,
                "unique_count": unique_count,
                "cardinality_ratio": cardinality_ratio,
                "cardinality_level": cardinality_level,
                "mean": mean_val,
                "median": median_val,
                "std": std_val,
                "min": min_val,
                "max": max_val,
                "q1": q1_val,
                "q3": q3_val,
                "top_value": top_value,
                "top_freq": top_freq,
            }
        )

    overall_completeness = round(((total_cells - total_missing_cells) / total_cells) * 100, 2) if total_cells else 0.0

    return {
        "summary": {
            "total_rows": int(total_rows),
            "total_columns": int(total_cols),
            "total_cells": int(total_cells),
            "missing_cells": int(total_missing_cells),
            "completeness_pct": overall_completeness,
            "duplicate_rows": duplicate_rows,
            "duplicate_pct": duplicate_pct,
            "memory_kb": round(float(work_df.memory_usage(deep=True).sum()) / 1024, 2),
            "numeric_columns": type_counts["numeric"],
            "categorical_columns": type_counts["categorical"],
            "datetime_columns": type_counts["datetime"],
            "other_columns": type_counts["other"],
        },
        "columns_df": pd.DataFrame(column_records, columns=PROFILE_COLUMNS),
        "distributions": distributions,
    }

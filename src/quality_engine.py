"""Explainable 0-100 data quality scoring engine."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.issue_detector import detect_issues
from src.profiler import profile_dataset

DIMENSION_WEIGHTS = {
    "completeness": 0.30,
    "uniqueness": 0.20,
    "validity": 0.30,
    "consistency": 0.20,
}

VALIDITY_ISSUE_TYPES = {
    "Invalid Format",
    "Invalid Date Format",
    "Invalid Numeric Value",
    "Prohibited Negative Value",
    "Suspicious/Ambiguous Value",
}

CONSISTENCY_ISSUE_TYPES = {
    "Inconsistent Category",
    "Inconsistent Date Format",
    "Data Type Inconsistency",
    "Leading/Trailing Whitespace",
}


def evaluate_quality(
    df: pd.DataFrame,
    issues_df: pd.DataFrame | None = None,
    non_negative_columns: list[str] | set[str] | None = None,
    respect_verified: bool = True,
) -> dict[str, Any]:
    """Calculate explainable 0-100 quality scores across Completeness, Uniqueness, Validity, and Consistency."""
    if df is None or df.shape[0] == 0 or df.shape[1] == 0:
        return {
            "is_empty": True,
            "overall_score": 0.0,
            "dimensions": {
                "Completeness": 0.0,
                "Uniqueness": 0.0,
                "Validity": 0.0,
                "Consistency": 0.0,
            },
            "metrics": {
                "total_rows": int(df.shape[0]) if df is not None else 0,
                "total_columns": int(df.shape[1]) if df is not None else 0,
                "total_cells": 0,
                "missing_cells": 0,
                "duplicate_rows": 0,
                "potential_duplicate_rows": 0,
                "total_issues": 0,
                "unresolved_issues": 0,
                "critical_issues": 0,
                "records_requiring_review": 0,
                "validity_defects": 0,
                "consistency_defects": 0,
                "outlier_count": 0,
            },
            "issue_type_counts": {},
            "severity_counts": {},
            "formula_explanation": "Dataset is empty; scores cannot be computed from 0 records.",
        }

    profile = profile_dataset(df)
    summary = profile["summary"]

    if issues_df is None:
        detection = detect_issues(df, non_negative_columns=non_negative_columns)
        issues_df = detection["issues_df"]

    total_rows = max(summary["total_rows"], 1)
    total_cells = max(summary["total_cells"], 1)
    missing_cells = summary["missing_cells"]

    # Active / unresolved issues (or all if respect_verified=False)
    if issues_df.empty:
        active_issues = issues_df
    elif respect_verified and "review_status" in issues_df.columns:
        active_issues = issues_df[~issues_df["review_status"].isin(["Verified", "Corrected", "Retained", "Deleted"])]
    else:
        active_issues = issues_df

    # 1. Completeness: actual percentage of non-missing cells
    completeness_score = round(
        max(0.0, min(100.0, ((total_cells - missing_cells) / total_cells) * 100.0)),
        2,
    )

    # 2. Uniqueness: penalize exact duplicates (1.0 weight) and active potential duplicates (0.5 weight)
    exact_dups = summary["duplicate_rows"]
    if not active_issues.empty:
        exact_dup_issues = int((active_issues["issue_type"] == "Exact Duplicate").sum())
        potential_dup_issues = int((active_issues["issue_type"] == "Potential Duplicate").sum())
        effective_exact = exact_dup_issues if respect_verified else exact_dups
    else:
        effective_exact = 0 if respect_verified and not issues_df.empty else exact_dups
        potential_dup_issues = 0

    uniqueness_penalty = (effective_exact + 0.5 * potential_dup_issues) / total_rows
    uniqueness_score = round(max(0.0, min(100.0, (1.0 - uniqueness_penalty) * 100.0)), 2)

    # 3. Validity: penalize unique cells with active validity defects (weighted slightly for critical errors, bounded [0,100])
    if active_issues.empty:
        validity_cells: set[tuple[Any, str]] = set()
        outlier_cells: set[tuple[Any, str]] = set()
        consistency_cells: set[tuple[Any, str]] = set()
        critical_count = 0
        review_rows: set[Any] = set()
    else:
        val_mask = active_issues["issue_type"].isin(VALIDITY_ISSUE_TYPES)
        validity_cells = set(
            zip(active_issues.loc[val_mask, "row_id"], active_issues.loc[val_mask, "column"])
        )
        out_mask = active_issues["issue_type"] == "Outlier"
        outlier_cells = set(
            zip(active_issues.loc[out_mask, "row_id"], active_issues.loc[out_mask, "column"])
        )
        cons_mask = active_issues["issue_type"].isin(CONSISTENCY_ISSUE_TYPES)
        consistency_cells = set(
            zip(active_issues.loc[cons_mask, "row_id"], active_issues.loc[cons_mask, "column"])
        )
        critical_count = int((active_issues["visual_status"] == "Critical Issue").sum())
        review_rows = set(active_issues["row_id"].tolist())

    # Outliers get 0.25 weight because they are suspicious rather than guaranteed invalid
    validity_defect_weight = len(validity_cells) + 0.25 * len(outlier_cells)
    validity_score = round(
        max(0.0, min(100.0, (1.0 - (validity_defect_weight / total_cells)) * 100.0)),
        2,
    )

    # 4. Consistency: penalize cells with inconsistent categories, mixed date formats, type mix, whitespace
    consistency_score = round(
        max(0.0, min(100.0, (1.0 - (len(consistency_cells) / total_cells)) * 100.0)),
        2,
    )

    overall_score = round(
        DIMENSION_WEIGHTS["completeness"] * completeness_score
        + DIMENSION_WEIGHTS["uniqueness"] * uniqueness_score
        + DIMENSION_WEIGHTS["validity"] * validity_score
        + DIMENSION_WEIGHTS["consistency"] * consistency_score,
        2,
    )

    issue_type_counts = (
        active_issues["issue_type"].value_counts().to_dict() if not active_issues.empty else {}
    )
    severity_counts = (
        active_issues["visual_status"].value_counts().to_dict() if not active_issues.empty else {}
    )

    return {
        "is_empty": False,
        "overall_score": overall_score,
        "dimensions": {
            "Completeness": completeness_score,
            "Uniqueness": uniqueness_score,
            "Validity": validity_score,
            "Consistency": consistency_score,
        },
        "metrics": {
            "total_rows": summary["total_rows"],
            "total_columns": summary["total_columns"],
            "total_cells": summary["total_cells"],
            "missing_cells": missing_cells,
            "duplicate_rows": effective_exact,
            "potential_duplicate_rows": potential_dup_issues,
            "total_issues": int(len(issues_df)),
            "unresolved_issues": int(len(active_issues)),
            "critical_issues": critical_count,
            "records_requiring_review": len(review_rows),
            "validity_defects": len(validity_cells),
            "consistency_defects": len(consistency_cells),
            "outlier_count": len(outlier_cells),
        },
        "issue_type_counts": issue_type_counts,
        "severity_counts": severity_counts,
        "formula_explanation": (
            "Overall = 0.30 × Completeness + 0.20 × Uniqueness + 0.30 × Validity + 0.20 × Consistency. "
            "Each dimension is computed directly from observed missing cells, duplicate rows, "
            "validation failures, and formatting/category inconsistencies."
        ),
    }

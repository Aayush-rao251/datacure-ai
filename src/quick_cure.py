"""Quick Cure engine: strictly safe, predictable, non-destructive automatic data cleaning with exact cell metadata."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.audit_logger import AuditLogger
from src.issue_detector import SYNONYM_CLUSTERS, detect_issues
from src.review_engine import update_cell_correction_metadata, values_differ
from src.utils import (
    infer_column_semantic_type,
    is_missing_value,
    is_placeholder_value,
    try_parse_date,
    try_parse_numeric,
)


def _compute_safe_category_plan(series: pd.Series) -> dict[str, str]:
    """Build a mapping ONLY for unambiguous case differences and known safe synonyms."""
    non_miss = [
        str(v).strip()
        for v in series.tolist()
        if not is_missing_value(v) and not is_placeholder_value(v)
    ]
    if not non_miss:
        return {}

    freq = Counter(non_miss)
    unique_vals = list(freq.keys())
    mapping: dict[str, str] = {}

    # 1. Known safe synonym clusters (e.g. 'm'/'male' -> 'Male', 'usa'/'u.s.a.' -> 'United States')
    for cluster in SYNONYM_CLUSTERS:
        present = [u for u in unique_vals if u.lower() in cluster]
        if len(present) > 1 or any(u != cluster[u.lower()] for u in present):
            canonical = next(iter(cluster.values()))
            for u in present:
                if u != canonical:
                    mapping[u] = canonical

    # 2. Exact case-only variants (same .lower() spelling, e.g. 'active' -> 'Active')
    by_lower: dict[str, list[str]] = {}
    for u in unique_vals:
        by_lower.setdefault(u.lower(), []).append(u)
    for _, variants in by_lower.items():
        if len(variants) > 1:
            canonical = max(variants, key=lambda x: (freq[x], x.istitle(), not x.islower()))
            for v in variants:
                if v != canonical and v not in mapping:
                    mapping[v] = canonical

    return mapping


def _run_quick_cure_pass(
    df: pd.DataFrame,
    issues_df: pd.DataFrame,
    apply: bool,
    audit_logger: AuditLogger | None = None,
    original_df: pd.DataFrame | None = None,
    existing_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[tuple[Any, str], dict[str, Any]]]:
    """Identify or apply only low-risk, predictable fixes without deleting rows or guessing."""
    corrections: dict[tuple[Any, str], dict[str, Any]] = dict(existing_corrections or {})
    if df is None or df.empty:
        return (
            df,
            {
                "total_fixes": 0,
                "cells_corrected": 0,
                "whitespace_trimmed": 0,
                "blank_spaces_cleaned": 0,
                "categories_standardized": 0,
                "dates_standardized": 0,
                "numbers_normalized": 0,
                "flagged_for_review": 0,
                "preview_changes": [],
                "corrected_cells": [],
            },
            corrections,
        )

    out_df = df.copy(deep=True)
    counts = {
        "whitespace_trimmed": 0,
        "blank_spaces_cleaned": 0,
        "categories_standardized": 0,
        "dates_standardized": 0,
        "numbers_normalized": 0,
    }
    preview_changes: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    touched_this_run: dict[tuple[Any, str], dict[str, Any]] = {}

    def _record_change(
        row_id: Any,
        col_name: str,
        prev_val: Any,
        new_val: Any,
        itype: str,
        action: str,
        detail: str,
        review_status: str = "Corrected",
    ) -> None:
        nonlocal corrections
        if not values_differ(prev_val, new_val):
            return
        true_orig = (
            original_df.at[row_id, col_name]
            if original_df is not None and row_id in original_df.index and col_name in original_df.columns
            else prev_val
        )
        if len(preview_changes) < 25:
            preview_changes.append(
                {
                    "Row": int(row_id) + 1 if isinstance(row_id, (int, float)) else row_id,
                    "Column": col_name,
                    "Before": repr(prev_val) if isinstance(prev_val, str) and prev_val.strip() == "" else str(prev_val),
                    "After": "<EMPTY>" if is_missing_value(new_val) else str(new_val),
                    "Fix Type": action,
                }
            )
        if apply:
            corrections = update_cell_correction_metadata(
                corrections,
                row_id=row_id,
                column=col_name,
                original_value=true_orig,
                current_value=new_val,
                issue_type=itype,
                action=action,
                review_status=review_status,
                source="Quick Cure",
            )
            touched_this_run[(row_id, col_name)] = corrections[(row_id, col_name)]
            audit_records.append(
                {
                    "row_id": row_id,
                    "column": col_name,
                    "previous_value": prev_val,
                    "new_value": new_val,
                    "issue_type": itype,
                    "action_taken": action,
                    "review_status": review_status,
                    "source": "Quick Cure",
                    "details": detail,
                }
            )

    for col in out_df.columns:
        col_name = str(col)
        series = out_df[col]
        sem_type = infer_column_semantic_type(series, col_name)

        # Pass 1: Trim leading/trailing whitespace & convert whitespace-only cells to NaN
        for idx in out_df.index:
            val = out_df.at[idx, col]
            if isinstance(val, str):
                stripped = val.strip()
                if val != stripped:
                    if stripped == "":
                        counts["blank_spaces_cleaned"] += 1
                        new_val: Any = np.nan
                        action = "Clean Whitespace-Only Cell"
                        itype = "Missing Value"
                        detail = "Replaced accidental spaces-only entry with clean empty cell (not 0)"
                        rev_status = "Needs Review"
                    else:
                        counts["whitespace_trimmed"] += 1
                        new_val = stripped
                        action = "Trim Whitespace"
                        itype = "Leading/Trailing Whitespace"
                        detail = f"Removed extra spaces around '{stripped}'"
                        rev_status = "Corrected"

                    if apply:
                        out_df.at[idx, col] = new_val
                    _record_change(idx, col_name, val, new_val, itype, action, detail, rev_status)

        # Pass 2: Standardize unambiguous equivalent categories
        if sem_type in ("categorical", "boolean"):
            cat_plan = _compute_safe_category_plan(out_df[col])
            if cat_plan:
                for idx in out_df.index:
                    val = out_df.at[idx, col]
                    if is_missing_value(val) or is_placeholder_value(val):
                        continue
                    s = str(val).strip()
                    if s in cat_plan and cat_plan[s] != str(val):
                        target = cat_plan[s]
                        counts["categories_standardized"] += 1
                        if apply:
                            if out_df[col].dtype != object:
                                out_df[col] = out_df[col].astype(object)
                            out_df.at[idx, col] = target
                        _record_change(
                            idx,
                            col_name,
                            val,
                            target,
                            "Inconsistent Category",
                            "Standardize Spelling/Case",
                            f"Standardized '{val}' to '{target}'",
                        )

        # Pass 3: Safe date normalization ONLY when unambiguous
        if sem_type == "datetime":
            seen_fmts: set[str] = set()
            parsed_map: dict[Any, tuple[pd.Timestamp, str]] = {}
            for idx in out_df.index:
                val = out_df.at[idx, col]
                ok, ts, fmt_label = try_parse_date(val)
                if ok and ts is not None and fmt_label is not None:
                    seen_fmts.add(fmt_label)
                    parsed_map[idx] = (ts, fmt_label)

            has_slash_mix = "MM/DD/YYYY" in seen_fmts and (
                "DD-MM-YYYY" in seen_fmts or "DD/MM/YYYY" in seen_fmts
            )

            if len(seen_fmts) > 1 or any(f != "YYYY-MM-DD" for f in seen_fmts):
                for idx, (ts, fmt_label) in parsed_map.items():
                    if fmt_label == "YYYY-MM-DD":
                        continue
                    raw_s = str(out_df.at[idx, col]).strip()
                    # Refuse to guess ambiguous MM/DD vs DD/MM dates like 04/05/2024 whenever formats mix
                    if fmt_label in ("MM/DD/YYYY", "DD/MM/YYYY") and (has_slash_mix or len(seen_fmts) > 1):
                        parts = raw_s.split("/")
                        if len(parts) == 3 and int(parts[0]) <= 12 and int(parts[1]) <= 12 and parts[0] != parts[1]:
                            continue

                    iso_str = ts.strftime("%Y-%m-%d")
                    if raw_s != iso_str:
                        counts["dates_standardized"] += 1
                        if apply:
                            if out_df[col].dtype != object:
                                out_df[col] = out_df[col].astype(object)
                            out_df.at[idx, col] = iso_str
                        _record_change(
                            idx,
                            col_name,
                            raw_s,
                            iso_str,
                            "Inconsistent Date Format",
                            "Standardize Date Format",
                            f"Standardized unambiguous '{fmt_label}' date to ISO '{iso_str}'",
                        )

        # Pass 4: Safe numeric normalization ONLY for clean currency/comma-wrapped values in numeric columns
        if sem_type == "numeric":
            for idx in out_df.index:
                val = out_df.at[idx, col]
                if not isinstance(val, str) or is_missing_value(val) or is_placeholder_value(val):
                    continue
                ok, fval, note = try_parse_numeric(val)
                if ok and fval is not None and note in ("currency_or_comma", "whitespace"):
                    clean_num: Any = int(fval) if float(fval).is_integer() else round(float(fval), 4)
                    counts["numbers_normalized"] += 1
                    if apply:
                        if out_df[col].dtype != object:
                            out_df[col] = out_df[col].astype(object)
                        out_df.at[idx, col] = clean_num
                    _record_change(
                        idx,
                        col_name,
                        val,
                        clean_num,
                        "Invalid Numeric Value",
                        "Clean Number Formatting",
                        f"Normalized formatted number '{val}' to {clean_num}",
                    )

    if apply and audit_logger is not None and audit_records:
        audit_logger.log_batch_actions(audit_records)

    total_fixes = sum(counts.values())
    flagged_count = 0
    if issues_df is not None and not issues_df.empty:
        flagged_count = int((issues_df["review_status"] == "Pending").sum())

    summary = {
        **counts,
        "total_fixes": total_fixes,
        "cells_corrected": len([m for m in touched_this_run.values() if m.get("changed")]) if apply else total_fixes,
        "flagged_for_review": flagged_count,
        "preview_changes": preview_changes,
        "corrected_cells": list(touched_this_run.values()),
    }
    return out_df, summary, corrections


def preview_quick_cure(df: pd.DataFrame, issues_df: pd.DataFrame) -> dict[str, Any]:
    """Preview what Quick Cure will safely fix without modifying the dataset."""
    _, summary, _ = _run_quick_cure_pass(df, issues_df, apply=False)
    return summary


def apply_quick_cure(
    working_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    audit_logger: AuditLogger,
    non_negative_columns: list[str] | set[str] | None = None,
    z_threshold: float = 3.0,
    original_df: pd.DataFrame | None = None,
    existing_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run Quick Cure safely on working_df, log all changes, track metadata, and re-detect review flags."""
    cleaned_df, summary, updated_corrections = _run_quick_cure_pass(
        working_df,
        issues_df,
        apply=True,
        audit_logger=audit_logger,
        original_df=original_df,
        existing_corrections=existing_corrections,
    )

    # Preserve any prior human review decisions on surviving unchanged issues
    prior_decisions: dict[str, tuple[str, str]] = {}
    if issues_df is not None and not issues_df.empty:
        for row in issues_df.itertuples(index=False):
            if row.review_status in ("Verified", "Retained", "Flagged", "Corrected", "Deleted"):
                prior_decisions[row.issue_id] = (row.review_status, row.visual_status)

    det = detect_issues(
        cleaned_df,
        non_negative_columns=non_negative_columns,
        z_threshold=z_threshold,
    )
    new_issues = det["issues_df"]
    if not new_issues.empty and prior_decisions:
        for idx in new_issues.index:
            iid = new_issues.at[idx, "issue_id"]
            if iid in prior_decisions:
                rev_status, _ = prior_decisions[iid]
                if rev_status in ("Verified", "Retained"):
                    new_issues.at[idx, "review_status"] = rev_status
                    new_issues.at[idx, "visual_status"] = "Verified"
                elif rev_status == "Flagged":
                    new_issues.at[idx, "review_status"] = "Flagged"

    # If a cell still has an unresolved Pending/Flagged issue (e.g. spaces-only -> NaN, or trimmed invalid email),
    # reflect its actual unresolved status instead of marking it Corrected
    if not new_issues.empty:
        active_cells = {
            (r.row_id, str(r.column)): str(r.visual_status)
            for r in new_issues.itertuples(index=False)
            if r.review_status in ("Pending", "Flagged") and str(r.column) != "[ROW]"
        }
        for key, vis_status in active_cells.items():
            if key in updated_corrections:
                updated_corrections[key]["review_status"] = vis_status

    active_pending = (
        new_issues[new_issues["review_status"].isin(["Pending", "Flagged"])]
        if not new_issues.empty
        else new_issues
    )
    remaining_pending = int(len(active_pending))
    flagged_rows = int(active_pending["row_id"].nunique()) if not active_pending.empty else 0
    critical_count = int((active_pending["visual_status"] == "Critical Issue").sum()) if not active_pending.empty else 0
    dup_count = int((active_pending["visual_status"] == "Duplicate").sum()) if not active_pending.empty else 0

    summary["issues_remaining"] = remaining_pending
    summary["records_flagged_for_review"] = flagged_rows
    summary["critical_issues"] = critical_count
    summary["duplicate_records"] = dup_count
    summary["cell_corrections"] = updated_corrections
    summary["corrected_cells"] = [
        m
        for m in updated_corrections.values()
        if m.get("changed") and m.get("review_status") == "Corrected"
    ]
    summary["cells_corrected"] = len(summary["corrected_cells"])
    return cleaned_df, new_issues, summary

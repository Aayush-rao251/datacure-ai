"""Data Cleaning Studio engine with preview, conversion-failure reporting, and undo-friendly operations."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from src.audit_logger import AuditLogger
from src.utils import is_missing_value, try_parse_date, try_parse_numeric


def _safe_copy(df: pd.DataFrame) -> pd.DataFrame:
    return df.copy(deep=True)


def _build_preview_diff(
    before_df: pd.DataFrame, after_df: pd.DataFrame, cols: list[str], limit: int = 20
) -> pd.DataFrame:
    """Return a sample table of changed rows/cells for previewing before applying."""
    rows: list[dict[str, Any]] = []
    common_idx = [idx for idx in before_df.index if idx in after_df.index]
    for idx in common_idx:
        for col in cols:
            if col not in before_df.columns or col not in after_df.columns:
                continue
            b_val = before_df.at[idx, col]
            a_val = after_df.at[idx, col]
            b_miss = is_missing_value(b_val)
            a_miss = is_missing_value(a_val)
            if b_miss and a_miss:
                continue
            if (b_miss != a_miss) or (str(b_val) != str(a_val)):
                rows.append(
                    {
                        "row_id": idx,
                        "column": str(col),
                        "before": "<MISSING>" if b_miss else str(b_val),
                        "after": "<MISSING>" if a_miss else str(a_val),
                    }
                )
                if len(rows) >= limit:
                    return pd.DataFrame(rows)
    return pd.DataFrame(rows, columns=["row_id", "column", "before", "after"])


def preview_or_remove_duplicates(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str = "first",
    row_ids_to_drop: list[Any] | None = None,
    apply: bool = False,
    confirmed: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preview or remove duplicate rows by row IDs or column subset."""
    if df.empty:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Dataset is empty."}

    work_df = _safe_copy(df)
    if row_ids_to_drop is not None:
        drop_ids = [rid for rid in dict.fromkeys(row_ids_to_drop) if rid in work_df.index]
    else:
        sub_cols = [c for c in (subset or list(work_df.columns)) if c in work_df.columns]
        if not sub_cols:
            return work_df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "No valid columns selected."}
        norm = work_df[sub_cols].copy()
        for c in sub_cols:
            norm[c] = norm[c].apply(lambda v: "__MISSING__" if is_missing_value(v) else str(v))
        dup_mask = norm.duplicated(keep=keep)
        drop_ids = list(work_df.index[dup_mask])

    affected_rows = len(drop_ids)
    affected_cells = affected_rows * work_df.shape[1]
    preview_df = work_df.loc[drop_ids].head(20) if drop_ids else pd.DataFrame(columns=work_df.columns)

    if not apply:
        return work_df, {
            "success": True,
            "affected_rows": affected_rows,
            "affected_cells": affected_cells,
            "drop_row_ids": drop_ids,
            "preview_df": preview_df,
            "message": f"{affected_rows} duplicate row(s) ({affected_cells} cells) would be removed.",
        }

    if not confirmed:
        return work_df, {
            "success": False,
            "affected_rows": 0,
            "affected_cells": 0,
            "message": "Confirmation required before removing duplicate rows.",
        }

    if affected_rows == 0:
        return work_df, {"success": True, "affected_rows": 0, "affected_cells": 0, "message": "No duplicate rows to remove."}

    cleaned_df = work_df.drop(index=drop_ids).copy(deep=True)
    if audit_logger is not None:
        audit_logger.log_batch_actions(
            [
                {
                    "row_id": rid,
                    "column": "[ROW]",
                    "previous_value": f"Duplicate Row {rid}",
                    "new_value": "<DELETED>",
                    "issue_type": "Exact Duplicate",
                    "action_taken": "Remove Duplicates",
                    "review_status": "Deleted",
                    "source": "Cleaning Studio",
                    "details": f"Removed duplicate row (keep={keep})",
                }
                for rid in drop_ids
            ]
        )
    return cleaned_df, {
        "success": True,
        "affected_rows": affected_rows,
        "affected_cells": affected_cells,
        "message": f"Removed {affected_rows} duplicate row(s).",
    }


def preview_or_fill_missing(
    df: pd.DataFrame,
    columns: list[str],
    strategy: str = "median",
    custom_value: Any = None,
    apply: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preview or fill missing cells using mean, median, mode, or explicit custom value."""
    if df.empty or not columns:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Select at least one column."}

    out_df = _safe_copy(df)
    valid_cols = [c for c in columns if c in out_df.columns]
    warnings: list[str] = []
    affected_row_set: set[Any] = set()
    affected_cells = 0
    fill_values: dict[str, Any] = {}

    for col in valid_cols:
        series = out_df[col]
        miss_idx = [idx for idx, val in zip(out_df.index, series.tolist()) if is_missing_value(val)]
        if not miss_idx:
            continue

        fill_val: Any = None
        if strategy in ("mean", "median"):
            nums = []
            for val in series.tolist():
                ok, fval, _ = try_parse_numeric(val)
                if ok and fval is not None:
                    nums.append(fval)
            if not nums:
                warnings.append(f"Column '{col}' has no numeric values to compute {strategy}.")
                continue
            fill_val = round(float(np.mean(nums) if strategy == "mean" else np.median(nums)), 4)
        elif strategy == "mode":
            non_miss = [v for v in series.tolist() if not is_missing_value(v)]
            if not non_miss:
                warnings.append(f"Column '{col}' is all-null; mode cannot be computed.")
                continue
            fill_val = pd.Series(non_miss).mode().iloc[0]
        elif strategy == "custom":
            if custom_value is None or (isinstance(custom_value, str) and custom_value == ""):
                warnings.append("Custom replacement value cannot be empty.")
                continue
            fill_val = custom_value
        else:
            warnings.append(f"Unknown imputation strategy '{strategy}'.")
            continue

        fill_values[col] = fill_val
        if out_df[col].dtype != object and isinstance(fill_val, str):
            out_df[col] = out_df[col].astype(object)
        for idx in miss_idx:
            out_df.at[idx, col] = fill_val
            affected_row_set.add(idx)
            affected_cells += 1

    preview_df = _build_preview_diff(df, out_df, valid_cols)
    if not apply:
        return df, {
            "success": len(fill_values) > 0,
            "affected_rows": len(affected_row_set),
            "affected_cells": affected_cells,
            "fill_values": fill_values,
            "warnings": warnings,
            "preview_df": preview_df,
            "message": f"{affected_cells} missing cell(s) across {len(affected_row_set)} row(s) will be filled.",
        }

    if affected_cells == 0:
        return df, {
            "success": False,
            "affected_rows": 0,
            "affected_cells": 0,
            "warnings": warnings,
            "message": warnings[0] if warnings else "No missing values found in selected columns.",
        }

    if audit_logger is not None:
        logs = []
        for col, fval in fill_values.items():
            for idx in df.index:
                if is_missing_value(df.at[idx, col]):
                    logs.append(
                        {
                            "row_id": idx,
                            "column": col,
                            "previous_value": df.at[idx, col],
                            "new_value": fval,
                            "issue_type": "Missing Value",
                            "action_taken": f"Fill Missing ({strategy})",
                            "review_status": "Corrected",
                            "source": "Cleaning Studio",
                            "details": f"Imputed missing cell with {strategy}: {fval}",
                        }
                    )
        audit_logger.log_batch_actions(logs)

    return out_df, {
        "success": True,
        "affected_rows": len(affected_row_set),
        "affected_cells": affected_cells,
        "fill_values": fill_values,
        "warnings": warnings,
        "message": f"Filled {affected_cells} missing cell(s) across {len(affected_row_set)} row(s).",
    }


def preview_or_drop_rows(
    df: pd.DataFrame,
    row_ids: list[Any],
    apply: bool = False,
    confirmed: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preview or drop specific rows by row ID with mandatory confirmation."""
    valid_ids = [rid for rid in dict.fromkeys(row_ids) if rid in df.index]
    affected_rows = len(valid_ids)
    affected_cells = affected_rows * df.shape[1]
    preview_df = df.loc[valid_ids].head(20) if valid_ids else pd.DataFrame(columns=df.columns)

    if not apply:
        return df, {
            "success": affected_rows > 0,
            "affected_rows": affected_rows,
            "affected_cells": affected_cells,
            "preview_df": preview_df,
            "message": f"{affected_rows} selected row(s) ({affected_cells} cells) will be permanently removed from working dataset.",
        }

    if not confirmed:
        return df, {
            "success": False,
            "affected_rows": 0,
            "affected_cells": 0,
            "message": "Confirmation required before dropping rows.",
        }

    if affected_rows == 0:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "No valid rows selected."}

    cleaned = df.drop(index=valid_ids).copy(deep=True)
    if audit_logger is not None:
        audit_logger.log_batch_actions(
            [
                {
                    "row_id": rid,
                    "column": "[ROW]",
                    "previous_value": f"Row {rid}",
                    "new_value": "<DELETED>",
                    "issue_type": "Manual Row Drop",
                    "action_taken": "Drop Rows",
                    "review_status": "Deleted",
                    "source": "Cleaning Studio",
                    "details": "User confirmed row removal in Cleaning Studio",
                }
                for rid in valid_ids
            ]
        )
    return cleaned, {
        "success": True,
        "affected_rows": affected_rows,
        "affected_cells": affected_cells,
        "message": f"Dropped {affected_rows} row(s) from working dataset.",
    }


def preview_or_trim_whitespace(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    apply: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trim leading/trailing whitespace in string values across selected columns."""
    if df.empty:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Dataset is empty."}

    cols = [c for c in (columns or list(df.columns)) if c in df.columns]
    out_df = _safe_copy(df)
    affected_rows: set[Any] = set()
    affected_cells = 0
    logs = []

    for col in cols:
        for idx in out_df.index:
            val = out_df.at[idx, col]
            if isinstance(val, str):
                trimmed = val.strip()
                if trimmed != val:
                    out_df.at[idx, col] = np.nan if trimmed == "" else trimmed
                    affected_rows.add(idx)
                    affected_cells += 1
                    logs.append(
                        {
                            "row_id": idx,
                            "column": col,
                            "previous_value": val,
                            "new_value": "<MISSING>" if trimmed == "" else trimmed,
                            "issue_type": "Leading/Trailing Whitespace",
                            "action_taken": "Trim Whitespace",
                            "review_status": "Corrected",
                            "source": "Cleaning Studio",
                            "details": "Trimmed leading/trailing whitespace",
                        }
                    )

    preview_df = _build_preview_diff(df, out_df, cols)
    if not apply:
        return df, {
            "success": True,
            "affected_rows": len(affected_rows),
            "affected_cells": affected_cells,
            "preview_df": preview_df,
            "message": f"{affected_cells} cell(s) across {len(affected_rows)} row(s) have whitespace to trim.",
        }

    if affected_cells == 0:
        return df, {"success": True, "affected_rows": 0, "affected_cells": 0, "message": "No whitespace issues found."}

    if audit_logger is not None:
        audit_logger.log_batch_actions(logs)
    return out_df, {
        "success": True,
        "affected_rows": len(affected_rows),
        "affected_cells": affected_cells,
        "message": f"Trimmed whitespace in {affected_cells} cell(s).",
    }


def preview_or_standardize_case(
    df: pd.DataFrame,
    columns: list[str],
    case_mode: str = "title",
    apply: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize text case ('lower', 'upper', 'title', 'sentence') on selected columns."""
    if df.empty or not columns:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Select at least one column."}

    transforms = {
        "lower": lambda s: s.lower(),
        "upper": lambda s: s.upper(),
        "title": lambda s: s.title(),
        "sentence": lambda s: s[:1].upper() + s[1:].lower() if s else s,
    }
    if case_mode not in transforms:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": f"Unsupported case mode '{case_mode}'."}

    fn = transforms[case_mode]
    out_df = _safe_copy(df)
    cols = [c for c in columns if c in out_df.columns]
    affected_rows: set[Any] = set()
    affected_cells = 0
    logs = []

    for col in cols:
        for idx in out_df.index:
            val = out_df.at[idx, col]
            if isinstance(val, str) and not is_missing_value(val):
                new_val = fn(val.strip())
                if new_val != val:
                    out_df.at[idx, col] = new_val
                    affected_rows.add(idx)
                    affected_cells += 1
                    logs.append(
                        {
                            "row_id": idx,
                            "column": col,
                            "previous_value": val,
                            "new_value": new_val,
                            "issue_type": "Inconsistent Category",
                            "action_taken": f"Standardize Case ({case_mode})",
                            "review_status": "Corrected",
                            "source": "Cleaning Studio",
                            "details": f"Standardized text case to {case_mode}",
                        }
                    )

    preview_df = _build_preview_diff(df, out_df, cols)
    if not apply:
        return df, {
            "success": True,
            "affected_rows": len(affected_rows),
            "affected_cells": affected_cells,
            "preview_df": preview_df,
            "message": f"{affected_cells} cell(s) across {len(affected_rows)} row(s) will change.",
        }

    if affected_cells == 0:
        return df, {"success": True, "affected_rows": 0, "affected_cells": 0, "message": "All selected values already match target case."}

    if audit_logger is not None:
        audit_logger.log_batch_actions(logs)
    return out_df, {
        "success": True,
        "affected_rows": len(affected_rows),
        "affected_cells": affected_cells,
        "message": f"Standardized case in {affected_cells} cell(s).",
    }


def preview_or_apply_category_mapping(
    df: pd.DataFrame,
    column: str,
    mapping: dict[str, str],
    apply: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply user-approved category mapping dictionary to a column."""
    if df.empty or column not in df.columns or not mapping:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Provide a valid column and mapping."}

    out_df = _safe_copy(df)
    affected_rows = 0
    logs = []
    # Support matching both raw and stripped values
    stripped_map = {str(k).strip(): v for k, v in mapping.items()}

    for idx in out_df.index:
        val = out_df.at[idx, column]
        if is_missing_value(val):
            continue
        raw_s = str(val)
        key_s = raw_s.strip()
        target = mapping.get(raw_s, stripped_map.get(key_s))
        if target is not None and str(target) != raw_s:
            if out_df[column].dtype != object:
                out_df[column] = out_df[column].astype(object)
            out_df.at[idx, column] = target
            affected_rows += 1
            logs.append(
                {
                    "row_id": idx,
                    "column": column,
                    "previous_value": val,
                    "new_value": target,
                    "issue_type": "Inconsistent Category",
                    "action_taken": "Map Categories",
                    "review_status": "Corrected",
                    "source": "Cleaning Studio",
                    "details": f"Approved category mapping '{val}' -> '{target}'",
                }
            )

    preview_df = _build_preview_diff(df, out_df, [column])
    if not apply:
        return df, {
            "success": True,
            "affected_rows": affected_rows,
            "affected_cells": affected_rows,
            "preview_df": preview_df,
            "message": f"{affected_rows} cell(s) in '{column}' match the approved mapping.",
        }

    if affected_rows == 0:
        return df, {"success": True, "affected_rows": 0, "affected_cells": 0, "message": "No cells changed by mapping."}

    if audit_logger is not None:
        audit_logger.log_batch_actions(logs)
    return out_df, {
        "success": True,
        "affected_rows": affected_rows,
        "affected_cells": affected_rows,
        "message": f"Mapped {affected_rows} category value(s) in '{column}'.",
    }


def preview_or_convert_type(
    df: pd.DataFrame,
    column: str,
    target_type: str,
    on_error: str = "report_only",
    apply: bool = False,
    confirmed: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert column data type while explicitly reporting any failing rows instead of silent data loss."""
    if df.empty or column not in df.columns:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "failed_rows": [], "message": "Invalid column."}

    out_df = _safe_copy(df)
    failed_rows: list[dict[str, Any]] = []
    converted_values: dict[Any, Any] = {}

    for idx in out_df.index:
        val = out_df.at[idx, column]
        if is_missing_value(val):
            converted_values[idx] = np.nan
            continue

        if target_type in ("float", "int"):
            ok, fval, _ = try_parse_numeric(val)
            if not ok or fval is None:
                failed_rows.append({"row_id": idx, "value": str(val), "reason": f"Cannot parse '{val}' as {target_type}"})
                converted_values[idx] = np.nan
            else:
                if target_type == "int":
                    if not float(fval).is_integer():
                        failed_rows.append({"row_id": idx, "value": str(val), "reason": f"Value '{val}' has non-zero decimal part for integer"})
                        converted_values[idx] = np.nan
                    else:
                        converted_values[idx] = int(fval)
                else:
                    converted_values[idx] = float(fval)
        elif target_type == "datetime":
            ok, ts, _ = try_parse_date(val)
            if not ok or ts is None:
                failed_rows.append({"row_id": idx, "value": str(val), "reason": f"Cannot parse '{val}' as date"})
                converted_values[idx] = np.nan
            else:
                converted_values[idx] = ts.strftime("%Y-%m-%d")
        elif target_type == "boolean":
            s = str(val).strip().lower()
            if s in ("true", "1", "yes", "y"):
                converted_values[idx] = True
            elif s in ("false", "0", "no", "n"):
                converted_values[idx] = False
            else:
                failed_rows.append({"row_id": idx, "value": str(val), "reason": f"Cannot interpret '{val}' as boolean"})
                converted_values[idx] = np.nan
        elif target_type == "string":
            converted_values[idx] = str(val)
        else:
            return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "failed_rows": [], "message": f"Unsupported target type '{target_type}'."}

    failed_df = pd.DataFrame(failed_rows, columns=["row_id", "value", "reason"])
    changed_count = sum(
        1
        for idx in out_df.index
        if str(out_df.at[idx, column]) != str(converted_values[idx])
        and not (is_missing_value(out_df.at[idx, column]) and is_missing_value(converted_values[idx]))
    )

    if not apply:
        return df, {
            "success": len(failed_rows) == 0 or on_error == "coerce_null",
            "affected_rows": changed_count,
            "affected_cells": changed_count,
            "failed_count": len(failed_rows),
            "failed_rows": failed_rows,
            "failed_df": failed_df,
            "message": (
                f"Conversion to '{target_type}' ready ({changed_count} cell(s) updated, 0 failures)."
                if not failed_rows
                else f"Detected {len(failed_rows)} conversion failure(s) in '{column}'."
            ),
        }

    if failed_rows and on_error != "coerce_null":
        return df, {
            "success": False,
            "affected_rows": 0,
            "affected_cells": 0,
            "failed_count": len(failed_rows),
            "failed_rows": failed_rows,
            "failed_df": failed_df,
            "message": (
                f"Conversion aborted to prevent silent data loss: {len(failed_rows)} value(s) failed conversion. "
                "Fix them in Data Review or explicitly allow coercing failures to missing."
            ),
        }

    if failed_rows and on_error == "coerce_null" and not confirmed:
        return df, {
            "success": False,
            "affected_rows": 0,
            "affected_cells": 0,
            "failed_count": len(failed_rows),
            "failed_rows": failed_rows,
            "failed_df": failed_df,
            "message": "Explicit confirmation required to coerce failed conversions to missing.",
        }

    new_series = pd.Series([converted_values[idx] for idx in out_df.index], index=out_df.index)
    if target_type == "float":
        out_df[column] = pd.to_numeric(new_series, errors="coerce")
    elif target_type == "int":
        if failed_rows or new_series.isna().any():
            out_df[column] = new_series.astype("Int64")
        else:
            out_df[column] = new_series.astype(int)
    elif target_type == "boolean":
        out_df[column] = new_series.astype("boolean") if new_series.isna().any() else new_series.astype(bool)
    elif target_type == "string":
        out_df[column] = new_series.astype(object)
    else:
        out_df[column] = new_series

    if audit_logger is not None:
        audit_logger.log_action(
            row_id="BATCH",
            column=column,
            previous_value=str(df[column].dtype),
            new_value=target_type,
            issue_type="Data Type Inconsistency",
            action_taken="Convert Type",
            review_status="Corrected",
            source="Cleaning Studio",
            details=f"Converted '{column}' to {target_type} ({len(failed_rows)} coerced failures)",
        )

    return out_df, {
        "success": True,
        "affected_rows": changed_count,
        "affected_cells": changed_count,
        "failed_count": len(failed_rows),
        "failed_rows": failed_rows,
        "failed_df": failed_df,
        "message": f"Converted '{column}' to {target_type} ({changed_count} cell(s) updated, {len(failed_rows)} failed -> missing).",
    }


def preview_or_handle_outliers(
    df: pd.DataFrame,
    column: str,
    action: str = "cap",
    row_ids: list[Any] | None = None,
    apply: bool = False,
    confirmed: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect IQR outliers in a numeric column and cap, flag, or remove selected rows."""
    if df.empty or column not in df.columns:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Select a valid column."}

    parsed: list[tuple[Any, float]] = []
    for idx in df.index:
        ok, fval, _ = try_parse_numeric(df.at[idx, column])
        if ok and fval is not None:
            parsed.append((idx, fval))

    if len(parsed) < 5:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "At least 5 numeric values are required for IQR outlier handling."}

    arr = np.array([v for _, v in parsed], dtype=float)
    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))
    iqr = q3 - q1
    if iqr <= 0:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Column IQR is 0; no IQR fence outliers detected."}

    lower = round(q1 - 1.5 * iqr, 4)
    upper = round(q3 + 1.5 * iqr, 4)

    all_outlier_rows = [(idx, val) for idx, val in parsed if val < lower or val > upper]
    if row_ids is not None:
        target_set = set(row_ids)
        target_outliers = [(idx, val) for idx, val in all_outlier_rows if idx in target_set]
    else:
        target_outliers = all_outlier_rows

    if not target_outliers:
        return df, {"success": True, "affected_rows": 0, "affected_cells": 0, "message": "No matching IQR outliers found."}

    preview_rows = []
    for idx, val in target_outliers[:20]:
        capped = upper if val > upper else lower
        preview_rows.append(
            {
                "row_id": idx,
                "column": column,
                "original": val,
                "proposed": "<DELETE ROW>" if action == "remove" else ("FLAGGED" if action == "flag" else capped),
                "iqr_bounds": f"[{lower}, {upper}]",
            }
        )
    preview_df = pd.DataFrame(preview_rows)

    if not apply:
        return df, {
            "success": True,
            "affected_rows": len(target_outliers),
            "affected_cells": len(target_outliers) * (df.shape[1] if action == "remove" else 1),
            "lower_fence": lower,
            "upper_fence": upper,
            "outlier_row_ids": [idx for idx, _ in target_outliers],
            "preview_df": preview_df,
            "message": f"{len(target_outliers)} outlier(s) outside [{lower}, {upper}] will be processed via '{action}'.",
        }

    if not confirmed:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Confirmation required before modifying or deleting outlier records."}

    out_df = _safe_copy(df)
    logs = []
    if action == "remove":
        drop_ids = [idx for idx, _ in target_outliers]
        out_df = out_df.drop(index=drop_ids).copy(deep=True)
        for rid, val in target_outliers:
            logs.append(
                {
                    "row_id": rid,
                    "column": column,
                    "previous_value": val,
                    "new_value": "<DELETED>",
                    "issue_type": "Outlier",
                    "action_taken": "Remove Outlier Row",
                    "review_status": "Deleted",
                    "source": "Cleaning Studio",
                    "details": f"Removed outlier outside IQR [{lower}, {upper}]",
                }
            )
    elif action == "cap":
        for rid, val in target_outliers:
            capped = upper if val > upper else lower
            if out_df[column].dtype != object and not pd.api.types.is_float_dtype(out_df[column]):
                out_df[column] = out_df[column].astype(float)
            out_df.at[rid, column] = capped
            logs.append(
                {
                    "row_id": rid,
                    "column": column,
                    "previous_value": val,
                    "new_value": capped,
                    "issue_type": "Outlier",
                    "action_taken": "Cap Outlier (IQR)",
                    "review_status": "Corrected",
                    "source": "Cleaning Studio",
                    "details": f"Capped outlier to IQR fence [{lower}, {upper}]",
                }
            )
    elif action == "flag":
        flag_col = f"{column}_outlier_flag"
        if flag_col not in out_df.columns:
            out_df[flag_col] = False
        for rid, val in target_outliers:
            out_df.at[rid, flag_col] = True
            logs.append(
                {
                    "row_id": rid,
                    "column": column,
                    "previous_value": val,
                    "new_value": f"Flagged in {flag_col}",
                    "issue_type": "Outlier",
                    "action_taken": "Flag Outlier",
                    "review_status": "Flagged",
                    "source": "Cleaning Studio",
                    "details": f"Flagged outlier outside IQR [{lower}, {upper}]",
                }
            )
    else:
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": f"Unsupported outlier action '{action}'."}

    if audit_logger is not None:
        audit_logger.log_batch_actions(logs)

    return out_df, {
        "success": True,
        "affected_rows": len(target_outliers),
        "affected_cells": len(target_outliers),
        "message": f"Processed {len(target_outliers)} outlier(s) in '{column}' using '{action}'.",
    }


def preview_or_custom_replace(
    df: pd.DataFrame,
    columns: list[str],
    find_value: str,
    replace_value: str,
    use_regex: bool = False,
    case_sensitive: bool = True,
    apply: bool = False,
    audit_logger: AuditLogger | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Preview or apply exact or regex-based value replacement across selected columns."""
    if df.empty or not columns or find_value == "":
        return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": "Select columns and enter a search value."}

    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = None
    if use_regex:
        try:
            pattern = re.compile(find_value, flags)
        except re.error as exc:
            return df, {"success": False, "affected_rows": 0, "affected_cells": 0, "message": f"Invalid regex pattern: {exc}"}

    out_df = _safe_copy(df)
    cols = [c for c in columns if c in out_df.columns]
    affected_rows: set[Any] = set()
    affected_cells = 0
    logs = []

    for col in cols:
        for idx in out_df.index:
            val = out_df.at[idx, col]
            if is_missing_value(val):
                continue
            sval = str(val)
            if use_regex and pattern is not None:
                if pattern.search(sval):
                    new_val = pattern.sub(replace_value, sval)
                else:
                    continue
            else:
                matched = sval == find_value if case_sensitive else sval.lower() == find_value.lower()
                if not matched:
                    continue
                new_val = replace_value

            if new_val != sval:
                if out_df[col].dtype != object:
                    out_df[col] = out_df[col].astype(object)
                out_df.at[idx, col] = np.nan if new_val == "" else new_val
                affected_rows.add(idx)
                affected_cells += 1
                logs.append(
                    {
                        "row_id": idx,
                        "column": col,
                        "previous_value": val,
                        "new_value": new_val,
                        "issue_type": "Custom Replacement",
                        "action_taken": "Custom Replace",
                        "review_status": "Corrected",
                        "source": "Cleaning Studio",
                        "details": f"Replaced '{find_value}' with '{replace_value}'",
                    }
                )

    preview_df = _build_preview_diff(df, out_df, cols)
    if not apply:
        return df, {
            "success": True,
            "affected_rows": len(affected_rows),
            "affected_cells": affected_cells,
            "preview_df": preview_df,
            "message": f"{affected_cells} cell(s) across {len(affected_rows)} row(s) match '{find_value}'.",
        }

    if affected_cells == 0:
        return df, {"success": True, "affected_rows": 0, "affected_cells": 0, "message": "No matching values found."}

    if audit_logger is not None:
        audit_logger.log_batch_actions(logs)
    return out_df, {
        "success": True,
        "affected_rows": len(affected_rows),
        "affected_cells": affected_cells,
        "message": f"Replaced {affected_cells} cell(s) across {len(affected_rows)} row(s).",
    }

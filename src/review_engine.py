"""Human-controlled review, correction metadata tracking, and cell-level status highlighting."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.audit_logger import AuditLogger
from src.utils import is_missing_value

STATUS_COLORS = {
    "Corrected": "#16A34A",
    "Verified": "#16A34A",
    "Needs Review": "#F59E0B",
    "Critical Issue": "#DC2626",
    "Duplicate": "#2563EB",
}


def values_differ(val_a: Any, val_b: Any) -> bool:
    """Return True if two cell values are meaningfully different (treating NaN/None/blank consistently)."""
    miss_a = is_missing_value(val_a)
    miss_b = is_missing_value(val_b)
    if miss_a and miss_b:
        # Distinguish whitespace-only string vs NaN only if raw strings differ when one is non-empty spaces
        if isinstance(val_a, str) and isinstance(val_b, str):
            return val_a != val_b
        return val_a is not val_b and not (pd.isna(val_a) if not isinstance(val_a, str) else False)
    if miss_a != miss_b:
        return True
    return str(val_a) != str(val_b)


def update_cell_correction_metadata(
    cell_corrections: dict[tuple[Any, str], dict[str, Any]],
    row_id: Any,
    column: str,
    original_value: Any,
    current_value: Any,
    issue_type: str,
    action: str,
    review_status: str,
    source: str = "Guided Cure",
) -> dict[tuple[Any, str], dict[str, Any]]:
    """Record or update exact cell correction metadata without falsely inferring changes."""
    updated = dict(cell_corrections)
    key = (row_id, str(column))
    if key in updated:
        true_orig = updated[key]["original_value"]
        prev_issue = updated[key]["issue_type"]
        combined_issue = (
            prev_issue if issue_type in prev_issue else f"{prev_issue}; {issue_type}"
        )
        prev_action = updated[key]["action"]
        combined_action = action if action in prev_action else f"{prev_action} + {action}"
    else:
        true_orig = original_value
        combined_issue = issue_type
        combined_action = action

    changed = values_differ(true_orig, current_value)
    updated[key] = {
        "row_id": row_id,
        "column": str(column),
        "original_value": true_orig,
        "current_value": current_value,
        "issue_type": combined_issue,
        "changed": changed,
        "action": combined_action,
        "source": source,
        "review_status": review_status,
    }
    return updated


def build_styled_preview(
    df: pd.DataFrame,
    cell_status_map: dict[tuple[Any, str], str],
    max_rows: int = 100,
) -> Any:
    """Create a light-themed Pandas Styler object highlighting only affected/corrected cells."""
    preview_df = df.head(max_rows).copy()
    # Normalize mixed-type object columns for clean Arrow/Streamlit rendering without mutating source df
    for col in preview_df.columns:
        if preview_df[col].dtype == object:
            non_null = [v for v in preview_df[col].tolist() if not is_missing_value(v)]
            types_present = {type(v) for v in non_null}
            if len(types_present) > 1:
                preview_df[col] = preview_df[col].apply(
                    lambda v: "" if is_missing_value(v) else str(v)
                )

    def _highlight_row(row: pd.Series) -> list[str]:
        rid = row.name
        styles: list[str] = []
        row_dup_status = cell_status_map.get((rid, "[ROW]"))
        for col in preview_df.columns:
            status = cell_status_map.get((rid, str(col))) or row_dup_status
            if status == "Critical Issue":
                styles.append(
                    "background-color: #FEE2E2; color: #991B1B; border-left: 3px solid #DC2626;"
                )
            elif status == "Needs Review":
                styles.append(
                    "background-color: #FEF3C7; color: #92400E; border-left: 3px solid #F59E0B;"
                )
            elif status == "Duplicate":
                styles.append(
                    "background-color: #DBEAFE; color: #1E40AF; border-left: 3px solid #2563EB;"
                )
            elif status in ("Corrected", "Verified"):
                styles.append(
                    "background-color: #DCFCE7; color: #166534; border-left: 3px solid #16A34A;"
                )
            else:
                styles.append("background-color: #FFFFFF; color: #1E293B;")
        return styles

    return preview_df.style.apply(_highlight_row, axis=1)


def apply_cell_correction(
    working_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    issue_id: str,
    new_value: Any,
    audit_logger: AuditLogger,
    action_label: str = "Correct",
    cell_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
    original_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, bool, str]:
    """Apply a human-approved cell value correction to working_df without touching original_df."""
    if issues_df.empty or issue_id not in set(issues_df["issue_id"]):
        return working_df, issues_df, False, f"Issue '{issue_id}' not found."

    out_df = working_df.copy(deep=True)
    out_issues = issues_df.copy(deep=True)
    mask = out_issues["issue_id"] == issue_id
    issue_row = out_issues.loc[mask].iloc[0]

    row_id = issue_row["row_id"]
    col = str(issue_row["column"])

    if col == "[ROW]" or col not in out_df.columns:
        return out_df, out_issues, False, "Row-level duplicate issues cannot be edited as a single cell."
    if row_id not in out_df.index:
        return out_df, out_issues, False, f"Row {row_id} no longer exists in working dataset."

    prev_val = out_df.at[row_id, col]
    true_orig = (
        original_df.at[row_id, col]
        if original_df is not None and row_id in original_df.index and col in original_df.columns
        else prev_val
    )

    final_val = new_value
    if pd.api.types.is_numeric_dtype(out_df[col]) and not is_missing_value(new_value):
        try:
            final_val = float(new_value) if "." in str(new_value) else int(new_value)
        except (ValueError, TypeError):
            out_df[col] = out_df[col].astype(object)

    if out_df[col].dtype != object and isinstance(final_val, str):
        out_df[col] = out_df[col].astype(object)

    out_df.at[row_id, col] = final_val

    out_issues.loc[mask, "review_status"] = "Corrected"
    out_issues.loc[mask, "visual_status"] = "Verified"

    if cell_corrections is not None:
        updated_meta = update_cell_correction_metadata(
            cell_corrections,
            row_id=row_id,
            column=col,
            original_value=true_orig,
            current_value=final_val,
            issue_type=str(issue_row["issue_type"]),
            action=action_label,
            review_status="Corrected",
            source="Guided Cure",
        )
        cell_corrections.clear()
        cell_corrections.update(updated_meta)

    audit_logger.log_action(
        row_id=row_id,
        column=col,
        previous_value=prev_val,
        new_value=final_val,
        issue_type=str(issue_row["issue_type"]),
        action_taken=action_label,
        review_status="Corrected",
        source="Review & Correction",
        details=f"Applied human-reviewed correction for {issue_id}",
    )
    return out_df, out_issues, True, f"Updated Row {row_id} [{col}] -> '{final_val}'."


def retain_issue_original(
    issues_df: pd.DataFrame,
    issue_id: str,
    audit_logger: AuditLogger,
    reason_note: str = "User retained original value",
    cell_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, bool, str]:
    """Mark an issue as Retained/Verified without modifying working_df."""
    if issues_df.empty or issue_id not in set(issues_df["issue_id"]):
        return issues_df, False, f"Issue '{issue_id}' not found."

    out_issues = issues_df.copy(deep=True)
    mask = out_issues["issue_id"] == issue_id
    issue_row = out_issues.loc[mask].iloc[0]

    out_issues.loc[mask, "review_status"] = "Retained"
    out_issues.loc[mask, "visual_status"] = "Verified"

    if cell_corrections is not None and str(issue_row["column"]) != "[ROW]":
        updated_meta = update_cell_correction_metadata(
            cell_corrections,
            row_id=issue_row["row_id"],
            column=str(issue_row["column"]),
            original_value=issue_row["original_value"],
            current_value=issue_row["original_value"],
            issue_type=str(issue_row["issue_type"]),
            action="Keep Original",
            review_status="Retained",
            source="Guided Cure",
        )
        cell_corrections.clear()
        cell_corrections.update(updated_meta)

    audit_logger.log_action(
        row_id=issue_row["row_id"],
        column=str(issue_row["column"]),
        previous_value=issue_row["original_value"],
        new_value=issue_row["original_value"],
        issue_type=str(issue_row["issue_type"]),
        action_taken="Keep Original",
        review_status="Retained",
        source="Review & Correction",
        details=reason_note,
    )
    return out_issues, True, f"Retained original value for Row {issue_row['row_id']} [{issue_row['column']}]."


def mark_issue_reviewed(
    issues_df: pd.DataFrame,
    issue_id: str,
    audit_logger: AuditLogger,
    cell_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, bool, str]:
    """Mark an issue as Reviewed & Verified without changing data."""
    if issues_df.empty or issue_id not in set(issues_df["issue_id"]):
        return issues_df, False, f"Issue '{issue_id}' not found."

    out_issues = issues_df.copy(deep=True)
    mask = out_issues["issue_id"] == issue_id
    issue_row = out_issues.loc[mask].iloc[0]

    out_issues.loc[mask, "review_status"] = "Verified"
    out_issues.loc[mask, "visual_status"] = "Verified"

    if cell_corrections is not None and str(issue_row["column"]) != "[ROW]":
        updated_meta = update_cell_correction_metadata(
            cell_corrections,
            row_id=issue_row["row_id"],
            column=str(issue_row["column"]),
            original_value=issue_row["original_value"],
            current_value=issue_row["original_value"],
            issue_type=str(issue_row["issue_type"]),
            action="Mark as Reviewed",
            review_status="Verified",
            source="Guided Cure",
        )
        cell_corrections.clear()
        cell_corrections.update(updated_meta)

    audit_logger.log_action(
        row_id=issue_row["row_id"],
        column=str(issue_row["column"]),
        previous_value=issue_row["original_value"],
        new_value=issue_row["original_value"],
        issue_type=str(issue_row["issue_type"]),
        action_taken="Mark as Reviewed",
        review_status="Verified",
        source="Review & Correction",
        details="Marked reviewed and verified by analyst",
    )
    return out_issues, True, f"Marked Row {issue_row['row_id']} [{issue_row['column']}] as Verified."


def flag_issue_for_later(
    issues_df: pd.DataFrame,
    issue_id: str,
    audit_logger: AuditLogger,
    note: str = "Flagged for follow-up review",
) -> tuple[pd.DataFrame, bool, str]:
    """Flag an issue for later investigation without modifying data."""
    if issues_df.empty or issue_id not in set(issues_df["issue_id"]):
        return issues_df, False, f"Issue '{issue_id}' not found."

    out_issues = issues_df.copy(deep=True)
    mask = out_issues["issue_id"] == issue_id
    issue_row = out_issues.loc[mask].iloc[0]

    out_issues.loc[mask, "review_status"] = "Flagged"

    audit_logger.log_action(
        row_id=issue_row["row_id"],
        column=str(issue_row["column"]),
        previous_value=issue_row["original_value"],
        new_value=issue_row["original_value"],
        issue_type=str(issue_row["issue_type"]),
        action_taken="Flag for Later",
        review_status="Flagged",
        source="Review & Correction",
        details=note,
    )
    return out_issues, True, f"Flagged Row {issue_row['row_id']} [{issue_row['column']}] for later."


def delete_selected_rows(
    working_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    row_ids: list[Any],
    confirmed: bool,
    audit_logger: AuditLogger,
    reason: str = "User confirmed record deletion",
) -> tuple[pd.DataFrame, pd.DataFrame, bool, str]:
    """Delete specified rows from working_df ONLY when explicit confirmation is True."""
    if not confirmed:
        return (
            working_df,
            issues_df,
            False,
            "Deletion blocked: explicit user confirmation is required before deleting records.",
        )

    existing_ids = [rid for rid in dict.fromkeys(row_ids) if rid in working_df.index]
    if not existing_ids:
        return working_df, issues_df, False, "No matching rows found to delete."

    out_df = working_df.drop(index=existing_ids).copy(deep=True)
    out_issues = issues_df.copy(deep=True)

    if not out_issues.empty:
        del_mask = out_issues["row_id"].isin(existing_ids)
        out_issues.loc[del_mask, "review_status"] = "Deleted"

    batch_logs = []
    for rid in existing_ids:
        batch_logs.append(
            {
                "row_id": rid,
                "column": "[ROW]",
                "previous_value": f"Record {rid}",
                "new_value": "<DELETED>",
                "issue_type": "Record Removal",
                "action_taken": "Delete Selected",
                "review_status": "Deleted",
                "source": "Review & Correction",
                "details": reason,
            }
        )
    audit_logger.log_batch_actions(batch_logs)
    return out_df, out_issues, True, f"Deleted {len(existing_ids)} record(s) from working dataset."


def bulk_accept_suggestions(
    working_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    issue_ids: list[str],
    audit_logger: AuditLogger,
    cell_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
    original_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, int, str]:
    """Apply suggested corrections for selected issues that have non-null suggested_value."""
    out_df = working_df.copy(deep=True)
    out_issues = issues_df.copy(deep=True)
    applied = 0
    for iid in issue_ids:
        match = out_issues[out_issues["issue_id"] == iid]
        if match.empty:
            continue
        row = match.iloc[0]
        sugg = row["suggested_value"]
        col = str(row["column"])
        if sugg is None or (isinstance(sugg, float) and pd.isna(sugg)) or col == "[ROW]":
            continue
        out_df, out_issues, ok, _ = apply_cell_correction(
            out_df,
            out_issues,
            iid,
            sugg,
            audit_logger,
            action_label="Accept Suggestion",
            cell_corrections=cell_corrections,
            original_df=original_df,
        )
        if ok:
            applied += 1
    msg = f"Applied {applied} suggested correction(s)." if applied else "No selected issues had actionable suggestions."
    return out_df, out_issues, applied, msg


def sync_cell_status_map(
    base_map: dict[tuple[Any, str], str],
    issues_df: pd.DataFrame,
    cell_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
    working_df: pd.DataFrame | None = None,
) -> dict[tuple[Any, str], str]:
    """Compute exact cell visual status map combining tracked corrections (GREEN) and unresolved issues (RED/YELLOW/BLUE)."""
    updated: dict[tuple[Any, str], str] = {}
    rank = {
        "Critical Issue": 4,
        "Needs Review": 3,
        "Duplicate": 2,
        "Corrected": 1,
        "Verified": 0,
    }

    # 1. Tracked actual corrections / verified decisions -> GREEN
    if cell_corrections:
        for (rid, col), meta in cell_corrections.items():
            if working_df is not None and (rid not in working_df.index or col not in working_df.columns):
                continue
            if meta.get("changed"):
                updated[(rid, str(col))] = "Corrected"
            elif meta.get("review_status") in ("Verified", "Retained"):
                updated[(rid, str(col))] = "Verified"

    # 2. Issues from detector (unresolved RED/YELLOW/BLUE override green if cell still has an active problem!)
    if issues_df is not None and not issues_df.empty:
        for row in issues_df.itertuples(index=False):
            if row.review_status == "Deleted":
                continue
            if working_df is not None and row.row_id not in working_df.index:
                continue
            key = (row.row_id, str(row.column))
            if row.review_status in ("Verified", "Corrected", "Retained"):
                status = "Corrected" if row.review_status == "Corrected" else "Verified"
            else:
                status = str(row.visual_status)

            if key not in updated or rank.get(status, 0) > rank.get(updated[key], -1):
                updated[key] = status

    return updated

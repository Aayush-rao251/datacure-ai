"""Before-and-after comparison and downloadable CSV, Markdown, and styled Excel XLSX generation."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.utils import format_value_for_display, is_missing_value


def compute_before_after_comparison(
    orig_quality: dict[str, Any],
    work_quality: dict[str, Any],
    orig_profile: dict[str, Any],
    work_profile: dict[str, Any],
    audit_counts: dict[str, int],
    cell_corrections: dict[tuple[Any, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute honest before-and-after metrics comparing original vs working datasets."""
    orig_m = orig_quality["metrics"]
    work_m = work_quality["metrics"]
    orig_s = orig_profile["summary"]
    work_s = work_profile["summary"]

    score_delta = round(work_quality["overall_score"] - orig_quality["overall_score"], 2)
    completeness_delta = round(work_s["completeness_pct"] - orig_s["completeness_pct"], 2)
    missing_delta = work_m["missing_cells"] - orig_m["missing_cells"]
    dup_delta = work_m["duplicate_rows"] - orig_m["duplicate_rows"]
    unresolved_delta = work_m["unresolved_issues"] - orig_m["unresolved_issues"]

    corrected_cells_count = (
        len([m for m in cell_corrections.values() if m.get("changed")])
        if cell_corrections is not None
        else audit_counts.get("corrected", 0)
    )

    return {
        "original": {
            "rows": orig_s["total_rows"],
            "columns": orig_s["total_columns"],
            "missing_cells": orig_m["missing_cells"],
            "duplicate_rows": orig_m["duplicate_rows"],
            "overall_score": orig_quality["overall_score"],
            "completeness": orig_quality["dimensions"]["Completeness"],
            "uniqueness": orig_quality["dimensions"]["Uniqueness"],
            "validity": orig_quality["dimensions"]["Validity"],
            "consistency": orig_quality["dimensions"]["Consistency"],
            "unresolved_issues": orig_m["unresolved_issues"],
        },
        "cleaned": {
            "rows": work_s["total_rows"],
            "columns": work_s["total_columns"],
            "missing_cells": work_m["missing_cells"],
            "duplicate_rows": work_m["duplicate_rows"],
            "overall_score": work_quality["overall_score"],
            "completeness": work_quality["dimensions"]["Completeness"],
            "uniqueness": work_quality["dimensions"]["Uniqueness"],
            "validity": work_quality["dimensions"]["Validity"],
            "consistency": work_quality["dimensions"]["Consistency"],
            "unresolved_issues": work_m["unresolved_issues"],
        },
        "deltas": {
            "rows": work_s["total_rows"] - orig_s["total_rows"],
            "columns": work_s["total_columns"] - orig_s["total_columns"],
            "missing_cells": missing_delta,
            "duplicate_rows": dup_delta,
            "overall_score": score_delta,
            "completeness": completeness_delta,
            "unresolved_issues": unresolved_delta,
        },
        "review_outcomes": {
            "corrected": max(corrected_cells_count, audit_counts.get("corrected", 0)),
            "corrected_cells": corrected_cells_count,
            "retained": audit_counts.get("retained", 0),
            "flagged": audit_counts.get("flagged", 0),
            "deleted": audit_counts.get("deleted", 0),
            "unresolved": work_m["unresolved_issues"],
        },
        "has_genuine_improvement": score_delta > 0 or unresolved_delta < 0,
    }


def generate_review_export_df(working_df: pd.DataFrame, issues_df: pd.DataFrame) -> pd.DataFrame:
    """Create a CSV-ready DataFrame of records requiring review with explicit issue metadata columns."""
    export_cols = ["Issue_Status", "Issue_Type", "Issue_Reason", "Review_Status", "Suggested_Correction"]
    if issues_df is None or issues_df.empty:
        out = working_df.head(0).copy()
        for col in export_cols:
            out[col] = pd.Series(dtype="object")
        return out

    rows_out: list[dict[str, Any]] = []
    grouped = issues_df.groupby("row_id", sort=False)
    for row_id, group in grouped:
        if row_id not in working_df.index:
            continue
        base_rec = working_df.loc[row_id].to_dict()
        statuses = group["visual_status"].tolist()
        if "Critical Issue" in statuses:
            top_status = "Critical Issue"
        elif "Duplicate" in statuses:
            top_status = "Duplicate"
        elif "Needs Review" in statuses:
            top_status = "Needs Review"
        else:
            top_status = "Verified"

        issue_types = "; ".join(
            f"[{r.column}] {r.issue_type}" for r in group.itertuples(index=False)
        )
        issue_reasons = " | ".join(
            f"[{r.column}] {r.explanation}" for r in group.itertuples(index=False)
        )
        rev_statuses = "; ".join(
            sorted({str(r.review_status) for r in group.itertuples(index=False)})
        )
        suggestions = "; ".join(
            f"[{r.column}] -> {r.suggested_value}"
            for r in group.itertuples(index=False)
            if r.suggested_value is not None and not (isinstance(r.suggested_value, float) and pd.isna(r.suggested_value))
        )

        base_rec["Row_ID"] = row_id
        base_rec["Issue_Status"] = top_status
        base_rec["Issue_Type"] = issue_types
        base_rec["Issue_Reason"] = issue_reasons
        base_rec["Review_Status"] = rev_statuses
        base_rec["Suggested_Correction"] = suggestions
        rows_out.append(base_rec)

    if not rows_out:
        out = working_df.head(0).copy()
        out["Row_ID"] = pd.Series(dtype="object")
        for col in export_cols:
            out[col] = pd.Series(dtype="object")
        return out

    ordered_cols = ["Row_ID"] + list(working_df.columns) + export_cols
    return pd.DataFrame(rows_out)[ordered_cols]


def generate_issue_summary_df(issues_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate detected issues by issue_type, visual_status, column, and review_status."""
    cols = ["issue_type", "visual_status", "column", "review_status", "issue_count"]
    if issues_df is None or issues_df.empty:
        return pd.DataFrame(columns=cols)
    summary = (
        issues_df.groupby(["issue_type", "visual_status", "column", "review_status"], dropna=False)
        .size()
        .reset_index(name="issue_count")
        .sort_values(["issue_count", "issue_type"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return summary


def generate_quality_report_markdown(
    quality_result: dict[str, Any],
    profile_result: dict[str, Any],
    comparison: dict[str, Any] | None = None,
    dataset_name: str = "Dataset",
) -> str:
    """Build a structured, factual Markdown data quality report."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    dims = quality_result["dimensions"]
    m = quality_result["metrics"]
    s = profile_result["summary"]

    lines = [
        "# DataCure AI — Data Quality Analysis Report",
        "",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Generated:** {now_str}",
        f"- **Rows / Columns:** {s['total_rows']:,} rows × {s['total_columns']} columns ({s['total_cells']:,} cells)",
        f"- **Overall Quality Score:** **{quality_result['overall_score']:.2f} / 100**",
        "",
        "## Dimension Scores",
        "",
        "| Dimension | Weight | Score (/100) |",
        "|---|---:|---:|",
        f"| Completeness | 30% | {dims['Completeness']:.2f} |",
        f"| Uniqueness | 20% | {dims['Uniqueness']:.2f} |",
        f"| Validity | 30% | {dims['Validity']:.2f} |",
        f"| Consistency | 20% | {dims['Consistency']:.2f} |",
        "",
        f"> **Scoring Methodology:** {quality_result['formula_explanation']}",
        "",
        "## Key Quality Metrics",
        "",
        f"- **Completeness:** {s['completeness_pct']:.2f}% ({m['missing_cells']:,} missing cells)",
        f"- **Duplicate Rows:** {m['duplicate_rows']:,} exact, {m['potential_duplicate_rows']:,} potential",
        f"- **Total Detected Issues:** {m['total_issues']:,}",
        f"- **Unresolved Issues:** {m['unresolved_issues']:,}",
        f"- **Critical Issues:** {m['critical_issues']:,}",
        f"- **Records Requiring Review:** {m['records_requiring_review']:,}",
        f"- **Outliers Flagged:** {m['outlier_count']:,}",
    ]

    if quality_result.get("issue_type_counts"):
        lines.extend(["", "## Active Issues by Type", "", "| Issue Type | Count |", "|---|---:|"])
        for itype, cnt in quality_result["issue_type_counts"].items():
            lines.append(f"| {itype} | {cnt} |")

    if comparison is not None:
        orig = comparison["original"]
        cln = comparison["cleaned"]
        lines.extend(
            [
                "",
                "## Before vs. After Comparison",
                "",
                "| Metric | Original | Working / Cleaned | Delta |",
                "|---|---:|---:|---:|",
                f"| Rows | {orig['rows']} | {cln['rows']} | {comparison['deltas']['rows']:+d} |",
                f"| Missing Cells | {orig['missing_cells']} | {cln['missing_cells']} | {comparison['deltas']['missing_cells']:+d} |",
                f"| Duplicate Rows | {orig['duplicate_rows']} | {cln['duplicate_rows']} | {comparison['deltas']['duplicate_rows']:+d} |",
                f"| Quality Score | {orig['overall_score']:.2f} | {cln['overall_score']:.2f} | {comparison['deltas']['overall_score']:+.2f} |",
                f"| Unresolved Issues | {orig['unresolved_issues']} | {cln['unresolved_issues']} | {comparison['deltas']['unresolved_issues']:+d} |",
            ]
        )

    return "\n".join(lines) + "\n"


def generate_issue_summary_markdown(issues_df: pd.DataFrame, dataset_name: str = "Dataset") -> str:
    """Build a human-readable Markdown issue summary report."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    summary_df = generate_issue_summary_df(issues_df)
    lines = [
        "# DataCure AI — Issue Summary Report",
        "",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Generated:** {now_str}",
        f"- **Total Issue Records:** {len(issues_df) if issues_df is not None else 0}",
        "",
    ]
    if summary_df.empty:
        lines.append("No data quality issues detected in the current dataset.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Issue Type | Visual Status | Column | Review Status | Count |",
            "|---|---|---|---|---:|",
        ]
    )
    for row in summary_df.itertuples(index=False):
        lines.append(
            f"| {row.issue_type} | {row.visual_status} | {row.column} | {row.review_status} | {row.issue_count} |"
        )
    return "\n".join(lines) + "\n"


def generate_excel_workbook_bytes(
    working_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    cell_status_map: dict[tuple[Any, str], str],
    cell_corrections: dict[tuple[Any, str], dict[str, Any]],
    audit_df: pd.DataFrame,
) -> bytes:
    """Generate a styled multi-sheet Excel XLSX workbook preserving values and cell-level color highlights."""
    wb = Workbook()
    ws_data = wb.active
    ws_data.title = "Cleaned Data"

    # Excel style definitions matching the UI legend
    thin_side = Side(style="thin", color="CBD5E1")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)

    status_styles = {
        "Corrected": (
            PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid"),
            Font(color="166534", bold=True),
        ),
        "Verified": (
            PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid"),
            Font(color="166534"),
        ),
        "Needs Review": (
            PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"),
            Font(color="92400E"),
        ),
        "Critical Issue": (
            PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"),
            Font(color="991B1B", bold=True),
        ),
        "Duplicate": (
            PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid"),
            Font(color="1E40AF"),
        ),
    }
    normal_font = Font(color="1E293B")

    # 1. Sheet: Cleaned Data
    cols = [str(c) for c in working_df.columns]
    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws_data.cell(row=1, column=c_idx, value=col_name)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="left", vertical="center")
        cell.border = cell_border

    for r_offset, (rid, row_series) in enumerate(working_df.iterrows(), start=2):
        row_dup_status = cell_status_map.get((rid, "[ROW]"))
        for c_idx, col_name in enumerate(cols, start=1):
            raw_val = row_series[col_name]
            excel_val = None if is_missing_value(raw_val) and not isinstance(raw_val, str) else (
                "" if (isinstance(raw_val, str) and raw_val.strip() == "") else raw_val
            )
            if isinstance(excel_val, float) and pd.isna(excel_val):
                excel_val = None
            cell = ws_data.cell(row=r_offset, column=c_idx, value=excel_val)
            cell.border = cell_border
            status = cell_status_map.get((rid, col_name)) or row_dup_status
            if status in status_styles:
                fill, font = status_styles[status]
                cell.fill = fill
                cell.font = font
            else:
                cell.font = normal_font

    ws_data.freeze_panes = "A2"

    # Legend placed cleanly to the right of the Cleaned Data table (so A1 table remains read_excel friendly)
    legend_col = len(cols) + 2
    legend_title = ws_data.cell(row=1, column=legend_col, value="Color Legend")
    legend_title.fill = header_fill
    legend_title.font = header_font
    legend_desc_hdr = ws_data.cell(row=1, column=legend_col + 1, value="Meaning")
    legend_desc_hdr.fill = header_fill
    legend_desc_hdr.font = header_font

    legend_items = [
        ("GREEN", "Corrected", "Cell corrected by Quick Cure or Guided Cure"),
        ("YELLOW", "Needs Review", "Unresolved value needing human review"),
        ("RED", "Critical Issue", "Invalid or prohibited critical value"),
        ("BLUE", "Duplicate", "Exact or potential duplicate record"),
        ("WHITE", "Normal", "No detected issue and no change required"),
    ]
    for offset, (lbl, st_key, desc) in enumerate(legend_items, start=2):
        c1 = ws_data.cell(row=offset, column=legend_col, value=lbl)
        c2 = ws_data.cell(row=offset, column=legend_col + 1, value=desc)
        c1.border = cell_border
        c2.border = cell_border
        if st_key in status_styles:
            c1.fill, c1.font = status_styles[st_key]
        else:
            c1.font = normal_font
        c2.font = normal_font

    # Auto-fit column widths on Cleaned Data
    for c_idx in range(1, legend_col + 2):
        col_letter = get_column_letter(c_idx)
        max_len = 10
        for row_cells in ws_data.iter_rows(min_col=c_idx, max_col=c_idx, max_row=min(ws_data.max_row, 200)):
            val = row_cells[0].value
            if val is not None:
                max_len = max(max_len, len(str(val)))
        ws_data.column_dimensions[col_letter].width = min(max_len + 4, 42)

    # 2. Sheet: Issue Summary
    ws_issues = wb.create_sheet(title="Issue Summary")
    issue_headers = [
        "Row",
        "Column",
        "Current Value",
        "Issue Type",
        "Visual Status",
        "Review Status",
        "Explanation",
        "Suggested Fix",
    ]
    for c_idx, h in enumerate(issue_headers, start=1):
        c = ws_issues.cell(row=1, column=c_idx, value=h)
        c.fill = header_fill
        c.font = header_font
        c.border = cell_border

    if issues_df is not None and not issues_df.empty:
        for r_idx, row in enumerate(issues_df.itertuples(index=False), start=2):
            row_disp = int(row.row_id) + 1 if isinstance(row.row_id, (int, float)) else str(row.row_id)
            vals = [
                row_disp,
                str(row.column),
                str(row.display_value),
                str(row.issue_type),
                str(row.visual_status),
                str(row.review_status),
                str(row.explanation),
                str(row.suggestion_label or ""),
            ]
            for c_idx, val in enumerate(vals, start=1):
                c = ws_issues.cell(row=r_idx, column=c_idx, value=val)
                c.border = cell_border
                if c_idx == 5 and row.visual_status in status_styles:
                    c.fill, c.font = status_styles[row.visual_status]
                else:
                    c.font = normal_font
    ws_issues.freeze_panes = "A2"
    for c_idx in range(1, len(issue_headers) + 1):
        col_letter = get_column_letter(c_idx)
        max_len = max(
            [len(str(ws_issues.cell(row=r, column=c_idx).value or "")) for r in range(1, min(ws_issues.max_row, 200) + 1)],
            default=12,
        )
        ws_issues.column_dimensions[col_letter].width = min(max_len + 4, 52)

    # 3. Sheet: Cleaning History
    ws_hist = wb.create_sheet(title="Cleaning History")
    hist_headers = [
        "Row",
        "Column",
        "Original Value",
        "Current Value",
        "Changed",
        "Issue Type",
        "Action",
        "Source",
        "Review Status",
    ]
    for c_idx, h in enumerate(hist_headers, start=1):
        c = ws_hist.cell(row=1, column=c_idx, value=h)
        c.fill = header_fill
        c.font = header_font
        c.border = cell_border

    r_cursor = 2
    if cell_corrections:
        for meta in cell_corrections.values():
            rid = meta.get("row_id")
            row_disp = int(rid) + 1 if isinstance(rid, (int, float)) else str(rid)
            vals = [
                row_disp,
                str(meta.get("column", "")),
                format_value_for_display(meta.get("original_value")),
                format_value_for_display(meta.get("current_value")),
                "Yes" if meta.get("changed") else "No",
                str(meta.get("issue_type", "")),
                str(meta.get("action", "")),
                str(meta.get("source", "")),
                str(meta.get("review_status", "")),
            ]
            for c_idx, val in enumerate(vals, start=1):
                c = ws_hist.cell(row=r_cursor, column=c_idx, value=val)
                c.border = cell_border
                if meta.get("changed") and c_idx in (4, 9):
                    c.fill, c.font = status_styles["Corrected"]
                else:
                    c.font = normal_font
            r_cursor += 1
    elif audit_df is not None and not audit_df.empty:
        for row in audit_df.itertuples(index=False):
            vals = [
                str(row.row_id),
                str(row.column),
                str(row.previous_value),
                str(row.new_value),
                "Yes" if str(row.previous_value) != str(row.new_value) else "No",
                str(row.issue_type),
                str(row.action_taken),
                str(row.source),
                str(row.review_status),
            ]
            for c_idx, val in enumerate(vals, start=1):
                c = ws_hist.cell(row=r_cursor, column=c_idx, value=val)
                c.border = cell_border
                c.font = normal_font
            r_cursor += 1

    ws_hist.freeze_panes = "A2"
    for c_idx in range(1, len(hist_headers) + 1):
        col_letter = get_column_letter(c_idx)
        max_len = max(
            [len(str(ws_hist.cell(row=r, column=c_idx).value or "")) for r in range(1, min(ws_hist.max_row, 200) + 1)],
            default=12,
        )
        ws_hist.column_dimensions[col_letter].width = min(max_len + 4, 48)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()

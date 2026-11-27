"""Pytest tests for Quick Cure, cell correction metadata, messy_customer_data rules, and XLSX export."""

import io

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from src.audit_logger import AuditLogger
from src.issue_detector import detect_issues
from src.plain_language import format_plain_issue_table
from src.quick_cure import apply_quick_cure, preview_quick_cure
from src.report_generator import generate_excel_workbook_bytes
from src.review_engine import apply_cell_correction, sync_cell_status_map
from src.utils import load_sample_dataset


def _build_messy_customer_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["CUST-1", "CUST-1", "CUST-2", "CUST-3", "CUST-4", "CUST-5", "CUST-6", "CUST-7"],
            "full_name": ["Alice Lee", "Alice Lee", "  Bob Ray ", "Cara Poe", "Dan Kim", "Eve Wu", "Fay Fox", "Gus Zen"],
            "city": ["Austin", "Austin", "  New York ", "Chicago", "Seattle", "Boston", "Denver", "Miami"],
            "gender": ["Female", "Female", "male", "f", "Male", "M", "Female", "Male"],
            "email": [
                "alice@test.com",
                "alice@test.com",
                "bad@@email",
                np.nan,
                "dan@test.com",
                "eve@test.com",
                "fay@test.com",
                "gus@test.com",
            ],
            "signup_date": [
                "2024-01-10",
                "2024-01-10",
                "15-03-2024",
                "04/05/2024",
                "2024-13-45",
                "2024-05-01",
                "2024-06-01",
                "2024-07-01",
            ],
            "age": [29, 29, 34, np.nan, 120, 41, 30, 35],
            "purchase_amount": [120.0, 120.0, 0.0, -25.0, 150.0, 40.0, 85.0, 99999.0],
        }
    )


def test_messy_customer_quick_cure_highlighting_metadata_and_xlsx():
    orig = _build_messy_customer_df()
    orig_snap = orig.copy(deep=True)
    audit = AuditLogger()
    det = detect_issues(orig)
    issues_df = det["issues_df"]

    preview = preview_quick_cure(orig, issues_df)
    assert preview["total_fixes"] > 0

    cleaned, updated_issues, summary = apply_quick_cure(
        orig,
        issues_df,
        audit,
        original_df=orig,
    )
    cell_corr = summary["cell_corrections"]
    status_map = sync_cell_status_map(
        {}, updated_issues, cell_corrections=cell_corr, working_df=cleaned
    )

    # 1. Duplicate customer row (row 1) preserved & marked BLUE
    assert len(cleaned) == len(orig)
    assert status_map.get((1, "[ROW]")) == "Duplicate"

    # 2. Extra spaces removed from full_name & city -> GREEN (Corrected), untouched cells NORMAL (not green)
    assert cleaned.at[2, "full_name"] == "Bob Ray"
    assert cleaned.at[2, "city"] == "New York"
    assert status_map.get((2, "full_name")) == "Corrected"
    assert status_map.get((2, "city")) == "Corrected"
    # Row 3 full_name ("Cara Poe") was untouched -> NORMAL (absent from status_map)
    assert (3, "full_name") not in status_map

    # 3. Gender normalization -> GREEN only where actually changed
    assert cleaned.at[2, "gender"] == "Male"
    assert cleaned.at[3, "gender"] == "Female"
    assert status_map.get((2, "gender")) == "Corrected"
    assert status_map.get((3, "gender")) == "Corrected"
    # Row 4 gender was already "Male" -> untouched, must NOT be green
    assert (4, "gender") not in status_map

    # 4. Metadata accuracy check
    meta_name = cell_corr[(2, "full_name")]
    assert meta_name["original_value"] == "  Bob Ray "
    assert meta_name["current_value"] == "Bob Ray"
    assert meta_name["changed"] is True
    assert meta_name["review_status"] == "Corrected"

    # 5. Unresolved issues remain flagged with proper severity
    assert status_map.get((2, "email")) == "Critical Issue"       # invalid email -> RED
    assert status_map.get((3, "email")) == "Needs Review"         # missing email -> YELLOW
    assert status_map.get((3, "signup_date")) == "Needs Review"   # ambiguous date -> YELLOW
    assert status_map.get((4, "signup_date")) == "Critical Issue" # invalid date -> RED
    assert status_map.get((3, "age")) == "Needs Review"           # missing age -> YELLOW
    assert status_map.get((4, "age")) == "Critical Issue"         # age 120 -> RED
    assert status_map.get((3, "purchase_amount")) == "Critical Issue"  # -25.0 -> RED
    assert status_map.get((7, "purchase_amount")) == "Needs Review"    # 99999.0 outlier -> YELLOW
    assert cleaned.at[7, "purchase_amount"] == 99999.0                 # outlier NOT auto-modified

    # 6. 0 purchase amount (row 2) is NOT classified as invalid
    assert (2, "purchase_amount") not in status_map

    # 7. Guided Cure manual edit also turns a cell GREEN
    age_issue_id = updated_issues[
        (updated_issues["row_id"] == 3) & (updated_issues["column"] == "age")
    ].iloc[0]["issue_id"]
    cleaned2, issues2, ok, _ = apply_cell_correction(
        cleaned,
        updated_issues,
        age_issue_id,
        28,
        audit,
        cell_corrections=cell_corr,
        original_df=orig,
    )
    assert ok is True
    det2 = detect_issues(cleaned2)
    status_map2 = sync_cell_status_map(
        det2["cell_status_map"], det2["issues_df"], cell_corrections=cell_corr, working_df=cleaned2
    )
    assert status_map2.get((3, "age")) == "Corrected"

    # 8. Original DataFrame remains strictly untouched
    pd.testing.assert_frame_equal(orig, orig_snap)

    # 9. Excel XLSX export contains all 3 worksheets, real values, and GREEN/YELLOW/RED/BLUE fills
    xlsx_bytes = generate_excel_workbook_bytes(
        working_df=cleaned2,
        issues_df=det2["issues_df"],
        cell_status_map=status_map2,
        cell_corrections=cell_corr,
        audit_df=audit.get_dataframe(),
    )
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Cleaned Data", "Issue Summary", "Cleaning History"]

    ws = wb["Cleaned Data"]
    headers = [ws.cell(row=1, column=c).value for c in range(1, len(cleaned2.columns) + 1)]
    assert headers == list(cleaned2.columns)

    name_col = headers.index("full_name") + 1
    email_col = headers.index("email") + 1
    age_col = headers.index("age") + 1

    # Row index 2 -> Excel row 4 (header is row 1)
    assert ws.cell(row=4, column=name_col).value == "Bob Ray"
    assert ws.cell(row=4, column=name_col).fill.start_color.rgb.endswith("DCFCE7")  # GREEN
    assert ws.cell(row=4, column=email_col).fill.start_color.rgb.endswith("FEE2E2")  # RED
    # Row index 3 -> Excel row 5: missing email YELLOW, manually fixed age GREEN
    assert ws.cell(row=5, column=email_col).fill.start_color.rgb.endswith("FEF3C7")  # YELLOW
    assert ws.cell(row=5, column=age_col).value == 28
    assert ws.cell(row=5, column=age_col).fill.start_color.rgb.endswith("DCFCE7")   # GREEN
    # Row index 1 -> Excel row 3 (duplicate): untouched cell BLUE
    assert ws.cell(row=3, column=name_col).fill.start_color.rgb.endswith("DBEAFE")  # BLUE

    ws_hist = wb["Cleaning History"]
    assert ws_hist.max_row >= 5


def test_quick_cure_on_sample_and_clean_datasets():
    sample_df, _ = load_sample_dataset()
    det = detect_issues(sample_df)
    plain = format_plain_issue_table(det["issues_df"])
    assert not plain.empty
    assert "What Is Wrong" in plain.columns

    audit = AuditLogger()
    cleaned, new_issues, summary = apply_quick_cure(
        sample_df, det["issues_df"], audit, original_df=sample_df
    )
    assert len(cleaned) == len(sample_df)
    assert summary["cells_corrected"] > 0
    assert summary["issues_remaining"] < len(det["issues_df"])

    clean_df = pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4", "C5"],
            "email": ["a@b.com", "c@d.com", "e@f.com", "g@h.com", "i@j.com"],
            "age": [25, 30, 35, 40, 45],
            "status": ["Active", "Active", "Inactive", "Active", "Inactive"],
        }
    )
    clean_det = detect_issues(clean_df)
    assert clean_det["issues_df"].empty
    _, clean_issues, clean_summary = apply_quick_cure(
        clean_df, clean_det["issues_df"], AuditLogger(), original_df=clean_df
    )
    assert clean_summary["cells_corrected"] == 0
    assert clean_summary["issues_remaining"] == 0
    assert clean_issues.empty

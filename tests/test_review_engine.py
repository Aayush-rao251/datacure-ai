"""Pytest tests for Human Review workflow, deletion confirmation, audit logger, and exports."""

import pandas as pd

from src.audit_logger import AuditLogger
from src.issue_detector import detect_issues
from src.profiler import profile_dataset
from src.quality_engine import evaluate_quality
from src.report_generator import (
    compute_before_after_comparison,
    generate_issue_summary_df,
    generate_quality_report_markdown,
    generate_review_export_df,
)
from src.review_engine import (
    apply_cell_correction,
    build_styled_preview,
    bulk_accept_suggestions,
    delete_selected_rows,
    flag_issue_for_later,
    mark_issue_reviewed,
    retain_issue_original,
)


def test_review_workflow_correct_retain_flag_verify_and_delete_confirmation():
    orig_df = pd.DataFrame(
        {
            "email": ["bad-email", "good@site.com", "good@site.com"],
            "age": [25, -3, 40],
        }
    )
    orig_snap = orig_df.copy(deep=True)
    working_df = orig_df.copy(deep=True)
    audit = AuditLogger()

    det = detect_issues(working_df)
    issues_df = det["issues_df"]

    email_issue_id = issues_df[issues_df["column"] == "email"].iloc[0]["issue_id"]
    neg_issue_id = issues_df[issues_df["column"] == "age"].iloc[0]["issue_id"]

    # Manual correction
    working_df, issues_df, ok_corr, _ = apply_cell_correction(
        working_df, issues_df, email_issue_id, "fixed@site.com", audit
    )
    assert ok_corr is True
    assert working_df.at[0, "email"] == "fixed@site.com"
    assert issues_df.loc[issues_df["issue_id"] == email_issue_id, "review_status"].iloc[0] == "Corrected"

    # Retain original value
    issues_df, ok_ret, _ = retain_issue_original(issues_df, neg_issue_id, audit)
    assert ok_ret is True
    assert working_df.at[1, "age"] == -3
    assert issues_df.loc[issues_df["issue_id"] == neg_issue_id, "review_status"].iloc[0] == "Retained"

    # Flag & Mark Reviewed
    issues_df, ok_flag, _ = flag_issue_for_later(issues_df, neg_issue_id, audit)
    assert ok_flag is True
    issues_df, ok_mark, _ = mark_issue_reviewed(issues_df, neg_issue_id, audit)
    assert ok_mark is True

    # Deletion without confirmation MUST be blocked
    working_df, issues_df, ok_del_blocked, msg = delete_selected_rows(
        working_df, issues_df, [2], confirmed=False, audit_logger=audit
    )
    assert ok_del_blocked is False
    assert "confirmation" in msg.lower()
    assert 2 in working_df.index

    # Deletion WITH confirmation succeeds on working_df only
    working_df, issues_df, ok_del, _ = delete_selected_rows(
        working_df, issues_df, [2], confirmed=True, audit_logger=audit
    )
    assert ok_del is True
    assert 2 not in working_df.index

    # Original dataset must remain untouched
    pd.testing.assert_frame_equal(orig_df, orig_snap)
    counts = audit.get_summary_counts(issues_df)
    assert counts["corrected"] >= 1
    assert counts["deleted"] >= 1


def test_bulk_accept_styler_and_exports():
    df = pd.DataFrame(
        {
            "name": ["  Alice ", "Bob", "Charlie"],
            "gender": ["male", "Male", "Male"],
            "email": ["alice@x.com", "bad-email", "charlie@x.com"],
        }
    )
    audit = AuditLogger()
    det = detect_issues(df)
    issues_df = det["issues_df"]

    # Pandas Styler preview builds without errors
    styled = build_styled_preview(df, det["cell_status_map"])
    assert hasattr(styled, "to_html")

    # Review export includes required metadata columns
    review_export = generate_review_export_df(df, issues_df)
    for col in ("Issue_Status", "Issue_Type", "Issue_Reason", "Review_Status"):
        assert col in review_export.columns
    assert not review_export.empty

    # Bulk accept suggestions
    sugg_ids = issues_df[issues_df["suggested_value"].notna()]["issue_id"].tolist()
    cleaned_df, updated_issues, applied, _ = bulk_accept_suggestions(df, issues_df, sugg_ids, audit)
    assert applied >= 1
    assert cleaned_df.at[0, "name"] == "Alice"
    assert cleaned_df.at[0, "gender"] == "Male"

    # Reports and comparisons
    orig_p = profile_dataset(df)
    work_p = profile_dataset(cleaned_df)
    orig_q = evaluate_quality(df, issues_df=issues_df, respect_verified=False)
    work_q = evaluate_quality(cleaned_df, issues_df=updated_issues, respect_verified=True)
    comp = compute_before_after_comparison(orig_q, work_q, orig_p, work_p, audit.get_summary_counts(updated_issues))
    assert comp["cleaned"]["overall_score"] >= comp["original"]["overall_score"]

    md = generate_quality_report_markdown(work_q, work_p, comparison=comp, dataset_name="test.csv")
    assert "Overall Quality Score" in md
    summary_df = generate_issue_summary_df(updated_issues)
    assert not summary_df.empty
    assert len(audit.to_csv_bytes()) > 0

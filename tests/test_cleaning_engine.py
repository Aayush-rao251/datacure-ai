"""Pytest tests for Data Cleaning Studio operations, failure reporting, and original preservation."""

import numpy as np
import pandas as pd

from src.audit_logger import AuditLogger
from src.cleaning_engine import (
    preview_or_apply_category_mapping,
    preview_or_convert_type,
    preview_or_custom_replace,
    preview_or_drop_rows,
    preview_or_fill_missing,
    preview_or_handle_outliers,
    preview_or_remove_duplicates,
    preview_or_standardize_case,
    preview_or_trim_whitespace,
)


def test_cleaning_preserves_original_and_logs_audit():
    orig = pd.DataFrame(
        {
            "name": ["  Alice ", "Bob", "  Alice ", None],
            "age": [30, 32, 30, np.nan],
            "gender": ["male", "M", "male", "Female"],
        }
    )
    snapshot = orig.copy(deep=True)
    audit = AuditLogger()

    # Trim whitespace
    df1, res1 = preview_or_trim_whitespace(orig, apply=True, audit_logger=audit)
    assert res1["success"] and res1["affected_cells"] == 2

    # Fill missing with median (never auto-zero)
    df2, res2 = preview_or_fill_missing(df1, columns=["age"], strategy="median", apply=True, audit_logger=audit)
    assert res2["success"]
    assert df2["age"].isna().sum() == 0
    assert df2.at[3, "age"] == 30.0

    # Standardize case & category mapping
    df3, _ = preview_or_standardize_case(df2, columns=["name"], case_mode="title", apply=True, audit_logger=audit)
    df4, _ = preview_or_apply_category_mapping(df3, "gender", {"male": "Male", "M": "Male"}, apply=True, audit_logger=audit)
    assert set(df4["gender"].unique()) == {"Male", "Female"}

    # Original dataframe must remain completely untouched
    pd.testing.assert_frame_equal(orig, snapshot)
    assert len(audit.entries) > 0


def test_failed_type_conversion_reported_not_silently_dropped():
    df = pd.DataFrame({"age": ["25", "thirty", "40", "N/A"]})
    audit = AuditLogger()

    # Without coerce_null, conversion must abort and report failing rows
    out_df, res = preview_or_convert_type(df, "age", "int", on_error="report_only", apply=True, audit_logger=audit)
    assert res["success"] is False
    assert res["failed_count"] == 2
    assert len(res["failed_rows"]) == 2
    pd.testing.assert_frame_equal(out_df, df)

    # With coerce_null + confirmation, it converts and logs coerced failures
    out_df2, res2 = preview_or_convert_type(
        df, "age", "int", on_error="coerce_null", apply=True, confirmed=True, audit_logger=audit
    )
    assert res2["success"] is True
    assert out_df2.at[0, "age"] == 25
    assert pd.isna(out_df2.at[1, "age"])


def test_duplicate_removal_drop_rows_outliers_and_custom_replace():
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3, 4, 5, 6],
            "spend": [100.0, 100.0, 110.0, 105.0, 115.0, 108.0, 9999.0],
            "note": ["ok", "ok", "TBD", "ok", "ok", "ok", "ok"],
        }
    )
    audit = AuditLogger()

    # Unconfirmed removal blocked
    _, blocked_dup = preview_or_remove_duplicates(df, apply=True, confirmed=False)
    assert blocked_dup["success"] is False

    df_dedup, ok_dup = preview_or_remove_duplicates(df, apply=True, confirmed=True, audit_logger=audit)
    assert ok_dup["success"] and len(df_dedup) == 6

    # Outliers cap
    df_cap, ok_cap = preview_or_handle_outliers(df_dedup, "spend", action="cap", apply=True, confirmed=True, audit_logger=audit)
    assert ok_cap["success"]
    assert df_cap["spend"].max() < 9999.0

    # Custom replace
    df_rep, ok_rep = preview_or_custom_replace(df_cap, ["note"], "TBD", "Verified", apply=True, audit_logger=audit)
    assert ok_rep["success"] and "TBD" not in df_rep["note"].values

    # Drop row requires confirmation
    _, blocked_drop = preview_or_drop_rows(df_rep, [0], apply=True, confirmed=False)
    assert blocked_drop["success"] is False
    df_dropped, ok_drop = preview_or_drop_rows(df_rep, [0], apply=True, confirmed=True, audit_logger=audit)
    assert ok_drop["success"] and len(df_dropped) == len(df_rep) - 1


def test_large_permitted_dataset_performance():
    n = 5000
    df = pd.DataFrame(
        {
            "id": range(n),
            "val": np.random.default_rng(42).normal(100, 10, size=n),
            "cat": np.where(np.arange(n) % 2 == 0, "Alpha", "Beta"),
        }
    )
    _, res = preview_or_trim_whitespace(df, apply=True)
    assert res["success"] is True

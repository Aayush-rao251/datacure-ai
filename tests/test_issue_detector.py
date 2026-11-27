"""Pytest tests for all 12 data quality issue detectors and edge cases."""

import numpy as np
import pandas as pd

from src.issue_detector import detect_issues
from src.utils import load_sample_dataset


def test_detects_missing_whitespace_duplicates_formats_negatives_outliers():
    df = pd.DataFrame(
        {
            "customer_id": ["C1", "C1", "C2", "C3", "C4", "C5", "C6", "C7"],
            "name": ["Alice", "Alice", "  Bob ", "", "   ", "Dan", "Eve", "Fay"],
            "email": [
                "alice@x.com",
                "alice@x.com",
                "bob@@x.com",
                "bad-email",
                "c4@x.com",
                "dan@x.com",
                "eve@x.com",
                "fay@x.com",
            ],
            "signup_date": [
                "2024-01-01",
                "2024-01-01",
                "03/04/2024",
                "2024-13-45",
                "15-05-2024",
                "2024-06-01",
                "2024-07-01",
                "2024-08-01",
            ],
            "age": [30, 30, 32, -5, "thirty", 28, 31, 29],
            "monthly_spend": [100.0, 100.0, 110.0, 105.0, 115.0, 108.0, 112.0, 50000.0],
            "gender": ["Male", "Male", "male", "F", "Female", "M", "Female", "N/A"],
        }
    )
    res = detect_issues(df)
    issues = res["issues_df"]
    found_types = set(issues["issue_type"].tolist())

    assert "Missing Value" in found_types
    assert "Leading/Trailing Whitespace" in found_types
    assert "Exact Duplicate" in found_types
    assert "Invalid Format" in found_types
    assert "Invalid Date Format" in found_types
    assert "Inconsistent Date Format" in found_types
    assert "Prohibited Negative Value" in found_types
    assert "Invalid Numeric Value" in found_types
    assert "Outlier" in found_types
    assert "Inconsistent Category" in found_types
    assert "Suspicious/Ambiguous Value" in found_types


def test_sample_dataset_triggers_all_core_categories_and_near_duplicates():
    df, _ = load_sample_dataset()
    res = detect_issues(df)
    issues = res["issues_df"]
    found_types = set(issues["issue_type"].tolist())
    assert "Exact Duplicate" in found_types
    assert "Potential Duplicate" in found_types
    assert "Outlier" in found_types
    assert "Missing Value" in found_types
    assert len(res["duplicate_groups"]) >= 2


def test_mixed_types_and_duplicate_index_handling():
    df = pd.DataFrame(
        {"val": [10, 20, "abc", 30, 40, 50], "tag": ["A", "A", "a", "A", "A", "A"]},
        index=[1, 1, 2, 3, 4, 5],
    )
    res = detect_issues(df)
    assert not res["issues_df"].empty
    empty_res = detect_issues(pd.DataFrame(columns=["x", "y"]))
    assert empty_res["issues_df"].empty

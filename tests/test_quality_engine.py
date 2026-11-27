"""Pytest tests for DataCure AI explainable quality scoring engine."""

import numpy as np
import pandas as pd

from src.quality_engine import evaluate_quality


def test_clean_dataset_scores_100():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "email": ["a@b.com", "c@d.com", "e@f.com", "g@h.com", "i@j.com"],
            "age": [25, 30, 35, 40, 45],
            "status": ["Active", "Active", "Inactive", "Active", "Inactive"],
        }
    )
    q = evaluate_quality(df)
    assert q["is_empty"] is False
    assert q["overall_score"] == 100.0
    assert all(v == 100.0 for v in q["dimensions"].values())


def test_dirty_dataset_lowers_scores_deterministically():
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3, 4],
            "email": ["a@b.com", "a@b.com", "bad-email", None, "e@f.com"],
            "age": [25, 25, -10, 35, 40],
            "status": ["Active", "Active", "active", "Inactive", "Active"],
        }
    )
    q = evaluate_quality(df)
    assert q["overall_score"] < 100.0
    assert q["dimensions"]["Completeness"] < 100.0
    assert q["dimensions"]["Uniqueness"] < 100.0
    assert q["dimensions"]["Validity"] < 100.0
    assert q["dimensions"]["Consistency"] < 100.0
    assert q["metrics"]["critical_issues"] >= 2


def test_empty_dataset_quality_score():
    empty_df = pd.DataFrame()
    q = evaluate_quality(empty_df)
    assert q["is_empty"] is True
    assert q["overall_score"] == 0.0

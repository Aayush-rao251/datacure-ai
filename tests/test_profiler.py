"""Pytest tests for DataCure AI dataset profiling and CSV ingestion."""

import io
import numpy as np
import pandas as pd
import pytest

from src.profiler import profile_dataset
from src.utils import load_csv_file, load_sample_dataset


def test_profile_basic_and_numeric_stats():
    df = pd.DataFrame(
        {
            "age": [20, 30, 40, np.nan],
            "city": ["NYC", "NYC", "LA", "   "],
        }
    )
    prof = profile_dataset(df)
    s = prof["summary"]
    assert s["total_rows"] == 4
    assert s["total_columns"] == 2
    assert s["missing_cells"] == 2  # np.nan and whitespace-only "   "
    assert s["completeness_pct"] == 75.0

    cols = prof["columns_df"].set_index("column")
    assert cols.loc["age", "mean"] == 30.0
    assert cols.loc["age", "median"] == 30.0
    assert cols.loc["age", "min"] == 20.0
    assert cols.loc["age", "max"] == 40.0
    assert cols.loc["city", "missing_count"] == 1
    assert cols.loc["city", "unique_count"] == 2


def test_profile_empty_and_all_null_and_duplicate_index():
    # Empty 0-row DataFrame
    empty_df = pd.DataFrame(columns=["a", "b"])
    prof_empty = profile_dataset(empty_df)
    assert prof_empty["summary"]["total_rows"] == 0
    assert prof_empty["summary"]["total_columns"] == 2

    # All-null column + duplicate index
    df_dup_idx = pd.DataFrame(
        {"all_null": [None, np.nan, ""], "num": [10, 10, 20]},
        index=[0, 0, 1],
    )
    prof = profile_dataset(df_dup_idx)
    cols = prof["columns_df"].set_index("column")
    assert cols.loc["all_null", "missing_count"] == 3
    assert cols.loc["all_null", "completeness_pct"] == 0.0
    assert prof["summary"]["total_rows"] == 3


def test_csv_loader_delimiters_and_invalid_files():
    semicolon_csv = b"id;name;amount\n1;Alice;100\n2;Bob;200\n"
    df, meta = load_csv_file(io.BytesIO(semicolon_csv), filename="semi.csv")
    assert meta["delimiter"] == ";"
    assert df.shape == (2, 3)

    with pytest.raises(ValueError):
        load_csv_file(io.BytesIO(b""), filename="empty.csv")

    with pytest.raises(ValueError):
        load_csv_file(io.BytesIO(b"abc"), filename="bad.exe")


def test_load_sample_dataset():
    df, meta = load_sample_dataset()
    assert meta["filename"] == "sample_dataset.csv"
    assert df.shape[0] >= 50
    assert df.shape[1] == 10

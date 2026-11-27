"""Shared utilities, safe CSV ingestion, parsing helpers, and domain constants."""

from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MAX_UPLOAD_MB = 50
MAX_ROWS_LIMIT = 250_000
SAMPLE_DATASET_PATH = Path(__file__).resolve().parent.parent / "sample_data" / "sample_dataset.csv"

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
CURRENCY_CLEAN_REGEX = re.compile(r"^\s*[$€£¥]?\s*-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*$|^\s*[$€£¥]?\s*-?\d+(?:\.\d+)?\s*$")

PLACEHOLDER_STRINGS = {
    "na",
    "n/a",
    "null",
    "none",
    "unknown",
    "tbd",
    "?",
    "-",
    "--",
    "nan",
    "nil",
    "missing",
    "undefined",
    "not available",
    "n.a.",
}

NON_NEGATIVE_KEYWORDS = (
    "age",
    "price",
    "cost",
    "amount",
    "revenue",
    "spend",
    "salary",
    "qty",
    "quantity",
    "count",
    "duration",
    "balance",
    "score",
    "rating",
    "weight",
    "height",
    "distance",
    "total",
    "fee",
    "tax",
    "income",
)

DATE_FORMATS: list[tuple[str, str]] = [
    ("%Y-%m-%d", "YYYY-MM-DD"),
    ("%Y/%m/%d", "YYYY/MM/DD"),
    ("%m/%d/%Y", "MM/DD/YYYY"),
    ("%d-%m-%Y", "DD-MM-YYYY"),
    ("%d/%m/%Y", "DD/MM/YYYY"),
    ("%Y-%m-%d %H:%M:%S", "YYYY-MM-DD HH:MM:SS"),
    ("%m-%d-%Y", "MM-DD-YYYY"),
    ("%b %d, %Y", "Mon DD, YYYY"),
    ("%B %d, %Y", "Month DD, YYYY"),
]


def is_missing_value(val: Any) -> bool:
    """Return True if value is NaN, None, NaT, empty string, or whitespace-only string."""
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    try:
        if pd.isna(val):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def is_placeholder_value(val: Any) -> bool:
    """Return True if value is a known suspicious placeholder string like 'N/A', 'TBD', '?'."""
    if is_missing_value(val):
        return False
    if isinstance(val, str):
        return val.strip().lower() in PLACEHOLDER_STRINGS
    return False


def format_value_for_display(val: Any) -> str:
    """Safely format any cell value for UI display without losing blank/whitespace distinction."""
    if val is None:
        return "<MISSING>"
    try:
        if pd.isna(val):
            return "<MISSING>"
    except (TypeError, ValueError):
        pass
    if isinstance(val, str):
        if val == "":
            return "<BLANK>"
        if val.strip() == "":
            return f"<WHITESPACE ({len(val)})>"
        return val
    if isinstance(val, (float, np.floating)):
        if math.isfinite(float(val)) and float(val).is_integer():
            return str(int(val))
        return f"{float(val):.4g}" if abs(float(val)) >= 10000 else str(round(float(val), 4))
    return str(val)


def format_file_size(size_bytes: int) -> str:
    """Format byte size into human-readable KB/MB string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def normalize_dataframe_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a clean 0..N-1 RangeIndex if the input has duplicate or non-standard index."""
    out = df.copy(deep=True)
    if not out.index.is_unique or not isinstance(out.index, pd.RangeIndex):
        out = out.reset_index(drop=True)
    return out


def try_parse_numeric(val: Any) -> tuple[bool, float | None, str | None]:
    """Attempt to parse a value as a finite float, reporting formatting notes if string-wrapped."""
    if is_missing_value(val) or isinstance(val, bool) or isinstance(val, np.bool_):
        return False, None, None
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if not math.isfinite(fval):
            return False, None, "non_finite"
        return True, fval, None
    if isinstance(val, str):
        raw = val
        stripped = raw.strip()
        if not stripped or stripped.lower() in PLACEHOLDER_STRINGS:
            return False, None, None
        # Direct numeric string
        try:
            fval = float(stripped)
            if not math.isfinite(fval):
                return False, None, "non_finite"
            note = "whitespace" if raw != stripped else None
            return True, fval, note
        except ValueError:
            pass
        # Currency / comma formatted numeric string (e.g. "$1,450.00")
        if CURRENCY_CLEAN_REGEX.match(stripped):
            cleaned = re.sub(r"[$€£¥,\s]", "", stripped)
            try:
                fval = float(cleaned)
                if math.isfinite(fval):
                    return True, fval, "currency_or_comma"
            except ValueError:
                pass
    return False, None, None


def try_parse_date(val: Any) -> tuple[bool, pd.Timestamp | None, str | None]:
    """Parse a value against common explicit date formats and return (ok, Timestamp, format_label)."""
    if is_missing_value(val):
        return False, None, None
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        ts = pd.to_datetime(val, errors="coerce")
        if pd.notna(ts):
            return True, ts, "YYYY-MM-DD"
        return False, None, None
    if not isinstance(val, str):
        return False, None, None

    s = val.strip()
    if not s or s.lower() in PLACEHOLDER_STRINGS:
        return False, None, None

    for fmt, label in DATE_FORMATS:
        try:
            ts = pd.to_datetime(s, format=fmt, errors="raise")
            if pd.notna(ts):
                return True, ts, label
        except (ValueError, TypeError):
            continue
    return False, None, None


def is_valid_email(val: Any) -> bool:
    """Validate basic RFC-like email format without network calls."""
    if not isinstance(val, str):
        return False
    return bool(EMAIL_REGEX.match(val.strip()))


def is_non_negative_business_column(col_name: str) -> bool:
    """Return True if column name matches common non-negative business metrics."""
    lowered = re.sub(r"[^a-z0-9]+", " ", str(col_name).lower()).strip()
    tokens = set(lowered.split())
    return any(kw in tokens or kw in lowered for kw in NON_NEGATIVE_KEYWORDS)


def infer_column_semantic_type(series: pd.Series, col_name: str = "") -> str:
    """Infer semantic data type ('email', 'datetime', 'numeric', 'boolean', 'categorical', 'text', 'empty')."""
    non_missing = [v for v in series.tolist() if not is_missing_value(v) and not is_placeholder_value(v)]
    if not non_missing:
        return "empty"

    col_lower = str(col_name).lower()
    total = len(non_missing)

    # Check boolean
    bool_tokens = {"true", "false", "yes", "no", "0", "1", "y", "n"}
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if all(isinstance(v, (bool, np.bool_)) or (isinstance(v, str) and v.strip().lower() in bool_tokens) for v in non_missing):
        unique_lower = {str(v).strip().lower() for v in non_missing}
        if unique_lower <= bool_tokens and len(unique_lower) <= 2:
            return "boolean"

    # Check email
    email_hits = sum(1 for v in non_missing if isinstance(v, str) and "@" in v)
    if "email" in col_lower or "e-mail" in col_lower or (email_hits / total >= 0.4):
        return "email"

    # Check datetime
    date_hits = sum(1 for v in non_missing if try_parse_date(v)[0])
    if any(k in col_lower for k in ("date", "dob", "timestamp", "created_at", "updated_at", "signup")) or (
        date_hits / total >= 0.5
    ):
        if date_hits > 0 or any(k in col_lower for k in ("date", "dob", "signup")):
            return "datetime"

    # Check numeric
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    num_hits = sum(1 for v in non_missing if try_parse_numeric(v)[0])
    if num_hits / total >= 0.5 or (
        num_hits > 0 and any(k in col_lower for k in ("age", "price", "spend", "revenue", "salary", "score", "amount", "qty", "count"))
    ):
        return "numeric"

    # Categorical vs Text
    str_vals = [str(v).strip() for v in non_missing]
    unique_count = len(set(str_vals))
    if "id" in col_lower.split("_") or col_lower.endswith("id") or col_lower == "id":
        if unique_count / total >= 0.7:
            return "id"

    avg_len = sum(len(s) for s in str_vals) / total
    if unique_count <= 25 or (total >= 10 and unique_count / total <= 0.35 and avg_len <= 40):
        return "categorical"
    return "text"


def _detect_delimiter(sample_text: str) -> str:
    """Detect delimiter from header/sample text safely."""
    candidates = [",", ";", "\t", "|"]
    lines = [ln for ln in sample_text.splitlines() if ln.strip()][:10]
    if not lines:
        return ","
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters="".join(candidates))
        if dialect.delimiter in candidates:
            return dialect.delimiter
    except csv.Error:
        pass
    # Fallback: pick delimiter with highest consistent count in first line
    header = lines[0]
    counts = {d: header.count(d) for d in candidates}
    best = max(counts, key=lambda k: counts[k])
    return best if counts[best] > 0 else ","


def load_csv_file(
    file_input: Any,
    filename: str = "dataset.csv",
    max_size_mb: int = MAX_UPLOAD_MB,
    max_rows: int = MAX_ROWS_LIMIT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Safely load a CSV file from path, bytes, or file-like object with encoding/delimiter handling."""
    allowed_exts = {".csv", ".tsv", ".txt"}
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in allowed_exts:
        raise ValueError(
            f"Unsupported file format '{suffix}'. Please upload a CSV, TSV, or delimited text file."
        )

    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        raw_bytes = path.read_bytes()
        filename = path.name
    elif isinstance(file_input, (bytes, bytearray)):
        raw_bytes = bytes(file_input)
    elif hasattr(file_input, "getvalue"):
        raw_bytes = bytes(file_input.getvalue())
    elif hasattr(file_input, "read"):
        raw_bytes = file_input.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
    else:
        raise ValueError("Unsupported file input object.")

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise ValueError("The uploaded file is empty (0 bytes).")
    if size_bytes > max_size_mb * 1024 * 1024:
        raise ValueError(
            f"File size ({format_file_size(size_bytes)}) exceeds the {max_size_mb} MB safety limit."
        )

    decoded_text: str | None = None
    used_encoding = "utf-8"
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1", "iso-8859-1"):
        try:
            decoded_text = raw_bytes.decode(enc)
            used_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        raise ValueError("Could not decode file using UTF-8, Windows-1252, or Latin-1 encodings.")

    delimiter = _detect_delimiter(decoded_text[:8192])

    try:
        df = pd.read_csv(
            io.StringIO(decoded_text),
            sep=delimiter,
            keep_default_na=False,
            na_values=["", "NULL", "null", "None", "NONE", "NaN", "nan", "#N/A"],
            engine="python" if delimiter not in (",", "\t") else "c",
            on_bad_lines="error",
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file contains no columns or parseable header.") from exc
    except Exception as exc:
        # Retry with python engine and skip/warn only if C engine failed on malformed quoting
        try:
            df = pd.read_csv(
                io.StringIO(decoded_text),
                sep=delimiter,
                keep_default_na=False,
                na_values=["", "NULL", "null", "None", "NONE", "NaN", "nan", "#N/A"],
                engine="python",
            )
        except Exception as inner_exc:
            raise ValueError(f"Unable to parse CSV structure: {inner_exc}") from exc

    if df.shape[1] == 0:
        raise ValueError("No columns were detected in the uploaded CSV file.")

    if len(df) > max_rows:
        raise ValueError(
            f"Dataset has {len(df):,} rows, which exceeds the in-memory limit of {max_rows:,} rows."
        )

    # Ensure unique column names if CSV had duplicate headers
    seen_cols: dict[str, int] = {}
    clean_cols: list[str] = []
    for col in df.columns:
        col_str = str(col).strip() or "unnamed_col"
        if col_str in seen_cols:
            seen_cols[col_str] += 1
            clean_cols.append(f"{col_str}_{seen_cols[col_str]}")
        else:
            seen_cols[col_str] = 0
            clean_cols.append(col_str)
    df.columns = clean_cols
    df = df.reset_index(drop=True)

    metadata = {
        "filename": filename,
        "file_size_bytes": size_bytes,
        "file_size_human": format_file_size(size_bytes),
        "encoding": used_encoding,
        "delimiter": repr(delimiter) if delimiter == "\t" else delimiter,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    }
    return df, metadata


def load_sample_dataset() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the built-in DataCure AI sample dataset."""
    return load_csv_file(SAMPLE_DATASET_PATH, filename="sample_dataset.csv")

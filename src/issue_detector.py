"""Explainable 12-category data quality issue detector."""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils import (
    format_value_for_display,
    infer_column_semantic_type,
    is_missing_value,
    is_non_negative_business_column,
    is_placeholder_value,
    is_valid_email,
    try_parse_date,
    try_parse_numeric,
)

ISSUE_COLUMNS = [
    "issue_id",
    "row_id",
    "column",
    "original_value",
    "display_value",
    "issue_type",
    "severity",
    "visual_status",
    "explanation",
    "suggested_value",
    "suggestion_label",
    "review_status",
    "duplicate_group",
]

# Known canonical synonym clusters for categorical normalization
SYNONYM_CLUSTERS: list[dict[str, str]] = [
    {"m": "Male", "male": "Male", "man": "Male"},
    {"f": "Female", "female": "Female", "woman": "Female"},
    {
        "us": "United States",
        "usa": "United States",
        "u.s.": "United States",
        "u.s.a.": "United States",
        "united states": "United States",
        "united states of america": "United States",
    },
    {
        "uk": "United Kingdom",
        "u.k.": "United Kingdom",
        "gb": "United Kingdom",
        "united kingdom": "United Kingdom",
        "great britain": "United Kingdom",
    },
]


def _make_issue(
    row_id: Any,
    column: str,
    original_value: Any,
    issue_type: str,
    severity: str,
    visual_status: str,
    explanation: str,
    suggested_value: Any = None,
    suggestion_label: str = "",
    duplicate_group: str = "",
) -> dict[str, Any]:
    return {
        "issue_id": f"{row_id}::{column}::{issue_type}",
        "row_id": row_id,
        "column": str(column),
        "original_value": original_value,
        "display_value": format_value_for_display(original_value),
        "issue_type": issue_type,
        "severity": severity,
        "visual_status": visual_status,
        "explanation": explanation,
        "suggested_value": suggested_value,
        "suggestion_label": suggestion_label,
        "review_status": "Pending",
        "duplicate_group": duplicate_group,
    }


def _infer_email_suggestion(val: str) -> str | None:
    cleaned = val.strip()
    if "@@" in cleaned:
        candidate = re.sub(r"@+", "@", cleaned)
        if is_valid_email(candidate):
            return candidate
    return None


def _detect_duplicates(
    df: pd.DataFrame, row_ids: list[Any]
) -> tuple[list[dict[str, Any]], dict[str, list[Any]]]:
    """Detect exact duplicate rows and near/potential duplicate rows with group mappings."""
    issues: list[dict[str, Any]] = []
    duplicate_groups: dict[str, list[Any]] = {}
    if len(df) < 2:
        return issues, duplicate_groups

    # Normalize missing/whitespace for exact row comparison
    norm_df = pd.DataFrame(index=df.index)
    for col in df.columns:
        norm_df[col] = df[col].apply(
            lambda v: "__MISSING__" if is_missing_value(v) else str(v)
        )

    row_signatures: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for pos, row in enumerate(norm_df.itertuples(index=False, name=None)):
        row_signatures[row].append(pos)

    exact_dup_positions: set[int] = set()
    exact_group_idx = 1
    for sig, positions in row_signatures.items():
        if len(positions) > 1:
            group_id = f"EXACT-{exact_group_idx:03d}"
            exact_group_idx += 1
            group_rids = [row_ids[p] for p in positions]
            duplicate_groups[group_id] = group_rids
            first_rid = group_rids[0]
            for pos in positions[1:]:
                exact_dup_positions.add(pos)
                rid = row_ids[pos]
                issues.append(
                    _make_issue(
                        row_id=rid,
                        column="[ROW]",
                        original_value=f"Row {rid}",
                        issue_type="Exact Duplicate",
                        severity="Warning",
                        visual_status="Duplicate",
                        explanation=(
                            f"Exact duplicate of Row {first_rid} across all {df.shape[1]} columns "
                            f"(Group {group_id}: rows {', '.join(map(str, group_rids))})."
                        ),
                        suggested_value=None,
                        suggestion_label="Compare group and decide whether to retain or delete",
                        duplicate_group=group_id,
                    )
                )

    # Potential / near duplicates:
    # 1) Normalized key match (e.g. id or email column)
    # 2) TF-IDF / field-overlap similarity across columns
    col_names_lower = {c: str(c).lower() for c in df.columns}
    key_cols = [
        c
        for c in df.columns
        if any(k in col_names_lower[c] for k in ("id", "email", "phone"))
    ]

    near_pairs: dict[tuple[int, int], list[str]] = defaultdict(list)

    for kcol in key_cols:
        val_to_pos: dict[str, list[int]] = defaultdict(list)
        for pos, val in enumerate(df[kcol].tolist()):
            if is_missing_value(val) or is_placeholder_value(val):
                continue
            key_norm = str(val).strip().lower()
            val_to_pos[key_norm].append(pos)
        for key_norm, positions in val_to_pos.items():
            if len(positions) > 1:
                for i in range(len(positions)):
                    for j in range(i + 1, len(positions)):
                        p1, p2 = positions[i], positions[j]
                        if norm_df.iloc[p1].tolist() != norm_df.iloc[p2].tolist():
                            near_pairs[(p1, p2)].append(f"matching {kcol} ('{key_norm}')")

    # Field-level + TF-IDF similarity for datasets up to 5000 rows
    if 2 <= len(df) <= 5000 and df.shape[1] >= 3:
        row_texts = []
        clean_rows: list[list[str]] = []
        for pos in range(len(df)):
            vals = [
                "" if is_missing_value(v) else str(v).strip().lower()
                for v in df.iloc[pos].tolist()
            ]
            clean_rows.append(vals)
            row_texts.append(" | ".join(vals))

        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1)
            mat = vec.fit_transform(row_texts)
            sim_mat = cosine_similarity(mat)
            # Only inspect upper triangle where similarity >= 0.85
            high_i, high_j = np.where(np.triu(sim_mat, k=1) >= 0.85)
            for p1, p2 in zip(high_i.tolist(), high_j.tolist()):
                if norm_df.iloc[p1].tolist() == norm_df.iloc[p2].tolist():
                    continue
                same_cols = [
                    str(df.columns[c_idx])
                    for c_idx in range(df.shape[1])
                    if clean_rows[p1][c_idx] and clean_rows[p1][c_idx] == clean_rows[p2][c_idx]
                ]
                if len(same_cols) >= max(2, int(df.shape[1] * 0.4)):
                    score_pct = round(float(sim_mat[p1, p2]) * 100, 1)
                    near_pairs[(p1, p2)].append(
                        f"{score_pct}% text similarity across {len(same_cols)} fields"
                    )
        except ValueError:
            pass

    # Group connected components for potential duplicates
    adj: dict[int, set[int]] = defaultdict(set)
    pair_reasons: dict[tuple[int, int], str] = {}
    for (p1, p2), reasons in near_pairs.items():
        if p1 in exact_dup_positions and p2 in exact_dup_positions:
            continue
        adj[p1].add(p2)
        adj[p2].add(p1)
        pair_reasons[(min(p1, p2), max(p1, p2))] = "; ".join(dict.fromkeys(reasons))

    visited: set[int] = set()
    near_group_idx = 1
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            comp.append(curr)
            stack.extend(adj[curr] - visited)
        comp.sort()
        if len(comp) < 2:
            continue
        group_id = f"NEAR-{near_group_idx:03d}"
        near_group_idx += 1
        group_rids = [row_ids[p] for p in comp]
        duplicate_groups[group_id] = group_rids
        anchor_pos = comp[0]
        anchor_rid = row_ids[anchor_pos]
        for pos in comp[1:]:
            if pos in exact_dup_positions:
                continue
            rid = row_ids[pos]
            reason = pair_reasons.get((min(anchor_pos, pos), max(anchor_pos, pos)), "high record similarity")
            diff_cols = [
                str(c)
                for c in df.columns
                if str(df.iloc[anchor_pos][c]).strip() != str(df.iloc[pos][c]).strip()
            ]
            issues.append(
                _make_issue(
                    row_id=rid,
                    column="[ROW]",
                    original_value=f"Row {rid}",
                    issue_type="Potential Duplicate",
                    severity="Warning",
                    visual_status="Duplicate",
                    explanation=(
                        f"Potential duplicate of Row {anchor_rid} ({reason}). "
                        f"Differs in: {', '.join(diff_cols[:5]) if diff_cols else 'formatting only'}."
                    ),
                    suggested_value=None,
                    suggestion_label="Review side-by-side in Duplicate Comparator",
                    duplicate_group=group_id,
                )
            )

    return issues, duplicate_groups


def _detect_categorical_inconsistencies(
    series: pd.Series, col_name: str, row_ids: list[Any]
) -> list[dict[str, Any]]:
    """Detect case, synonym, and fuzzy spelling variations in categorical columns."""
    issues: list[dict[str, Any]] = []
    non_missing: list[tuple[Any, str]] = []
    for rid, val in zip(row_ids, series.tolist()):
        if is_missing_value(val) or is_placeholder_value(val):
            continue
        s = str(val).strip()
        if s:
            non_missing.append((rid, s))

    if not non_missing:
        return issues

    freq = Counter(s for _, s in non_missing)
    unique_vals = list(freq.keys())
    if len(unique_vals) <= 1:
        return issues

    # Map every variant to a canonical value
    variant_to_canonical: dict[str, tuple[str, str]] = {}

    # 1. Known synonym clusters (only if multiple members of the cluster appear)
    lower_to_originals: dict[str, list[str]] = defaultdict(list)
    for u in unique_vals:
        lower_to_originals[u.lower()].append(u)

    for cluster in SYNONYM_CLUSTERS:
        present = [u for u in unique_vals if u.lower() in cluster]
        if len(present) > 1 or any(u != cluster[u.lower()] for u in present):
            # Prefer full canonical label from cluster
            canonical = next(iter(cluster.values()))
            for u in present:
                if u != canonical:
                    variant_to_canonical[u] = (
                        canonical,
                        f"Abbreviation or variant '{u}' maps to standard category '{canonical}'",
                    )

    # 2. Case/spacing variants for remaining values
    for lower_key, originals in lower_to_originals.items():
        if len(originals) > 1:
            # Pick most frequent, breaking ties by Title Case / non-all-caps
            canonical = max(
                originals,
                key=lambda x: (freq[x], x.istitle(), not x.islower()),
            )
            for orig in originals:
                if orig != canonical and orig not in variant_to_canonical:
                    variant_to_canonical[orig] = (
                        canonical,
                        f"Inconsistent casing '{orig}' compared to standard '{canonical}' ({freq[canonical]} occurrences)",
                    )

    # 3. Fuzzy spelling variants among remaining values (e.g., 'Activ' vs 'Active')
    remaining = [u for u in unique_vals if u not in variant_to_canonical]
    remaining_sorted = sorted(remaining, key=lambda x: freq[x], reverse=True)
    for i, base in enumerate(remaining_sorted):
        if len(base) < 4:
            continue
        for other in remaining_sorted[i + 1 :]:
            if len(other) < 4 or other in variant_to_canonical:
                continue
            if base.lower() == other.lower():
                continue
            ratio = difflib.SequenceMatcher(None, base.lower(), other.lower()).ratio()
            if ratio >= 0.84 and freq[base] >= freq[other] * 2:
                variant_to_canonical[other] = (
                    base,
                    f"Possible typo/variant '{other}' ({round(ratio*100)}% similar to '{base}')",
                )

    for rid, raw_val in zip(row_ids, series.tolist()):
        if is_missing_value(raw_val) or is_placeholder_value(raw_val):
            continue
        stripped = str(raw_val).strip()
        if stripped in variant_to_canonical:
            canonical, reason = variant_to_canonical[stripped]
            issues.append(
                _make_issue(
                    row_id=rid,
                    column=col_name,
                    original_value=raw_val,
                    issue_type="Inconsistent Category",
                    severity="Warning",
                    visual_status="Needs Review",
                    explanation=reason + ".",
                    suggested_value=canonical,
                    suggestion_label=f"Standardize to '{canonical}'",
                )
            )
    return issues


def detect_issues(
    df: pd.DataFrame,
    non_negative_columns: list[str] | set[str] | None = None,
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """Run all 12 explainable data quality checks across the DataFrame.

    Returns dict with:
        - issues_df: DataFrame of all detected issues
        - duplicate_groups: mapping of group_id -> list of row_ids
        - cell_status_map: dict[(row_id, col_name)] -> visual_status
        - column_types: dict[col_name] -> inferred semantic type
    """
    if df is None or df.shape[1] == 0 or df.shape[0] == 0:
        return {
            "issues_df": pd.DataFrame(columns=ISSUE_COLUMNS),
            "duplicate_groups": {},
            "cell_status_map": {},
            "column_types": {},
        }

    # Handle duplicate index safely by using a clean row_id list while preserving unique RangeIndex/custom unique index
    if df.index.is_unique:
        row_ids = list(df.index)
        work_df = df.copy()
    else:
        work_df = df.reset_index(drop=True)
        row_ids = list(work_df.index)

    non_neg_set = (
        {str(c) for c in non_negative_columns}
        if non_negative_columns is not None
        else {str(c) for c in work_df.columns if is_non_negative_business_column(str(c))}
    )

    all_issues: list[dict[str, Any]] = []
    column_types: dict[str, str] = {}

    # 1. Exact & Potential Duplicates
    dup_issues, duplicate_groups = _detect_duplicates(work_df, row_ids)
    all_issues.extend(dup_issues)

    # 2. Per-column checks
    for col in work_df.columns:
        col_name = str(col)
        series = work_df[col]
        values = series.tolist()
        sem_type = infer_column_semantic_type(series, col_name)
        column_types[col_name] = sem_type

        # Precompute column stats for suggestions & outliers
        parsed_numeric_pairs: list[tuple[int, float]] = []
        if sem_type == "numeric":
            for pos, val in enumerate(values):
                ok, fval, _ = try_parse_numeric(val)
                if ok and fval is not None:
                    parsed_numeric_pairs.append((pos, fval))

        num_median = (
            round(float(np.median([x for _, x in parsed_numeric_pairs])), 4)
            if parsed_numeric_pairs
            else None
        )

        # Categorical mode suggestion
        non_miss_strs = [
            str(v).strip()
            for v in values
            if not is_missing_value(v) and not is_placeholder_value(v)
        ]
        cat_mode = Counter(non_miss_strs).most_common(1)[0][0] if non_miss_strs else None

        # Precompute date format stats if datetime
        date_formats_seen: Counter[str] = Counter()
        parsed_dates: dict[int, tuple[pd.Timestamp, str]] = {}
        if sem_type == "datetime":
            for pos, val in enumerate(values):
                ok, ts, fmt_label = try_parse_date(val)
                if ok and ts is not None and fmt_label is not None:
                    date_formats_seen[fmt_label] += 1
                    parsed_dates[pos] = (ts, fmt_label)
        dominant_date_fmt = (
            date_formats_seen.most_common(1)[0][0] if date_formats_seen else "YYYY-MM-DD"
        )
        has_mixed_slash_dates = (
            "MM/DD/YYYY" in date_formats_seen
            and ("DD-MM-YYYY" in date_formats_seen or "DD/MM/YYYY" in date_formats_seen)
        )

        # Precompute IQR & Z-score stats for numeric columns (excluding business-rule negatives)
        valid_for_outlier = [
            (pos, x)
            for pos, x in parsed_numeric_pairs
            if not (col_name in non_neg_set and x < 0)
        ]
        outlier_bounds: dict[str, float] | None = None
        if len(valid_for_outlier) >= 5:
            arr = np.array([x for _, x in valid_for_outlier], dtype=float)
            q1 = float(np.percentile(arr, 25))
            q3 = float(np.percentile(arr, 75))
            iqr = q3 - q1
            mean_v = float(np.mean(arr))
            std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            outlier_bounds = {
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower": q1 - 1.5 * iqr,
                "upper": q3 + 1.5 * iqr,
                "mean": mean_v,
                "std": std_v,
            }

        # Check data type consistency for object columns
        type_tags: list[str] = []
        for val in values:
            if is_missing_value(val) or is_placeholder_value(val):
                type_tags.append("missing")
            elif isinstance(val, (bool, np.bool_)):
                type_tags.append("boolean")
            elif try_parse_numeric(val)[0]:
                type_tags.append("numeric")
            elif try_parse_date(val)[0]:
                type_tags.append("datetime")
            else:
                type_tags.append("string")
        non_miss_tags = [t for t in type_tags if t != "missing"]
        tag_counts = Counter(non_miss_tags)
        dominant_tag = tag_counts.most_common(1)[0][0] if tag_counts else None
        has_type_mix = len(tag_counts) > 1

        # Track cells flagged by more specific rules so we don't spam redundant issues
        flagged_cells: set[int] = set()

        # Pass A: Cell-level Missing, Whitespace, Placeholders, Formats, Numeric, Negative, Type Mix
        for pos, (rid, val) in enumerate(zip(row_ids, values)):
            # 1. Missing values (NaN, null, blank, whitespace-only)
            if is_missing_value(val):
                sugg = num_median if sem_type == "numeric" else (cat_mode if sem_type in ("categorical", "boolean") else None)
                sugg_label = (
                    f"Suggested median: {sugg}"
                    if sem_type == "numeric" and sugg is not None
                    else (f"Suggested mode: '{sugg}'" if sugg is not None else "Enter value manually or retain missing")
                )
                all_issues.append(
                    _make_issue(
                        row_id=rid,
                        column=col_name,
                        original_value=val,
                        issue_type="Missing Value",
                        severity="Warning",
                        visual_status="Needs Review",
                        explanation="Cell is null, blank, or contains only whitespace.",
                        suggested_value=sugg,
                        suggestion_label=sugg_label,
                    )
                )
                flagged_cells.add(pos)
                continue

            # 2. Leading/trailing whitespace
            if isinstance(val, str) and val != val.strip() and val.strip() != "":
                all_issues.append(
                    _make_issue(
                        row_id=rid,
                        column=col_name,
                        original_value=val,
                        issue_type="Leading/Trailing Whitespace",
                        severity="Info",
                        visual_status="Needs Review",
                        explanation=f"Value '{val}' contains leading or trailing whitespace.",
                        suggested_value=val.strip(),
                        suggestion_label=f"Trim whitespace -> '{val.strip()}'",
                    )
                )

            # 3. Suspicious / Placeholder values
            if is_placeholder_value(val):
                sugg = num_median if sem_type == "numeric" else None
                all_issues.append(
                    _make_issue(
                        row_id=rid,
                        column=col_name,
                        original_value=val,
                        issue_type="Suspicious/Ambiguous Value",
                        severity="Warning",
                        visual_status="Needs Review",
                        explanation=f"Placeholder or ambiguous marker '{str(val).strip()}' found instead of an actual value.",
                        suggested_value=sugg,
                        suggestion_label=(
                            f"Replace with median ({sugg}) or clear to missing"
                            if sugg is not None
                            else "Confirm intent or replace with valid value"
                        ),
                    )
                )
                flagged_cells.add(pos)
                continue

            # 4. Email format validation
            if sem_type == "email":
                if not is_valid_email(str(val)):
                    sugg = _infer_email_suggestion(str(val))
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=val,
                            issue_type="Invalid Format",
                            severity="Critical",
                            visual_status="Critical Issue",
                            explanation=f"'{val}' is not a valid email address format (expected user@domain.tld).",
                            suggested_value=sugg,
                            suggestion_label=(
                                f"Fix syntax -> '{sugg}'" if sugg else "Correct email address manually"
                            ),
                        )
                    )
                    flagged_cells.add(pos)
                continue

            # 5. Date format validation & consistency
            if sem_type == "datetime":
                if pos not in parsed_dates:
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=val,
                            issue_type="Invalid Date Format",
                            severity="Critical",
                            visual_status="Critical Issue",
                            explanation=f"'{val}' could not be parsed as a valid calendar date.",
                            suggested_value=None,
                            suggestion_label="Enter valid date (YYYY-MM-DD)",
                        )
                    )
                    flagged_cells.add(pos)
                else:
                    ts, fmt_label = parsed_dates[pos]
                    iso_str = ts.strftime("%Y-%m-%d")
                    # Check ambiguous MM/DD vs DD/MM when column mixes formats
                    if fmt_label == "MM/DD/YYYY" and has_mixed_slash_dates:
                        parts = str(val).strip().split("/")
                        if len(parts) == 3 and int(parts[0]) <= 12 and int(parts[1]) <= 12 and parts[0] != parts[1]:
                            all_issues.append(
                                _make_issue(
                                    row_id=rid,
                                    column=col_name,
                                    original_value=val,
                                    issue_type="Suspicious/Ambiguous Value",
                                    severity="Warning",
                                    visual_status="Needs Review",
                                    explanation=(
                                        f"Ambiguous date '{val}': both month and day are <= 12 while column mixes "
                                        "MM/DD/YYYY and DD-MM-YYYY formats."
                                    ),
                                    suggested_value=iso_str,
                                    suggestion_label=f"Confirm date -> '{iso_str}' (or swap day/month)",
                                )
                            )
                            flagged_cells.add(pos)
                            continue
                    if len(date_formats_seen) > 1 and fmt_label != dominant_date_fmt:
                        all_issues.append(
                            _make_issue(
                                row_id=rid,
                                column=col_name,
                                original_value=val,
                                issue_type="Inconsistent Date Format",
                                severity="Warning",
                                visual_status="Needs Review",
                                explanation=(
                                    f"Date uses '{fmt_label}' format whereas dominant column format is '{dominant_date_fmt}'."
                                ),
                                suggested_value=iso_str,
                                suggestion_label=f"Standardize to ISO '{iso_str}'",
                            )
                        )
                continue

            # 6. Numeric validation, business-rule negatives, suspicious numeric bounds
            if sem_type == "numeric":
                ok_num, fval, note = try_parse_numeric(val)
                if not ok_num or fval is None:
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=val,
                            issue_type="Invalid Numeric Value",
                            severity="Critical",
                            visual_status="Critical Issue",
                            explanation=f"Expected numeric value in '{col_name}', found '{val}'.",
                            suggested_value=None,
                            suggestion_label="Enter valid numeric value",
                        )
                    )
                    flagged_cells.add(pos)
                    continue

                if note == "currency_or_comma":
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=val,
                            issue_type="Invalid Numeric Value",
                            severity="Warning",
                            visual_status="Needs Review",
                            explanation=f"Numeric value '{val}' includes currency symbols or thousand separators.",
                            suggested_value=fval,
                            suggestion_label=f"Convert to numeric -> {fval}",
                        )
                    )
                    flagged_cells.add(pos)

                if col_name in non_neg_set and fval < 0:
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=val,
                            issue_type="Prohibited Negative Value",
                            severity="Critical",
                            visual_status="Critical Issue",
                            explanation=(
                                f"Negative value ({fval}) violates the non-negative business rule for '{col_name}'."
                            ),
                            suggested_value=None,
                            suggestion_label="Correct negative value or verify adjustment",
                        )
                    )
                    flagged_cells.add(pos)
                    continue

                # Domain-suspicious bounds (e.g. human age >= 120, or score=99 in 1-5 scale)
                col_l = col_name.lower()
                if "age" in col_l and fval >= 120:
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=val,
                            issue_type="Suspicious/Ambiguous Value",
                            severity="Critical",
                            visual_status="Critical Issue",
                            explanation=f"Age value {fval} meets or exceeds plausible upper bound (>= 120 years).",
                            suggested_value=None,
                            suggestion_label="Verify source record or correct age",
                        )
                    )
                    flagged_cells.add(pos)
                    continue
                if "score" in col_l or "rating" in col_l:
                    in_range = [x for _, x in valid_for_outlier if 0 <= x <= 10]
                    if len(valid_for_outlier) >= 5 and len(in_range) / len(valid_for_outlier) >= 0.8 and fval > 10:
                        all_issues.append(
                            _make_issue(
                                row_id=rid,
                                column=col_name,
                                original_value=val,
                                issue_type="Suspicious/Ambiguous Value",
                                severity="Warning",
                                visual_status="Needs Review",
                                explanation=f"Score value {fval} sits outside the typical 0–10 scale used by >= 80% of records.",
                                suggested_value=None,
                                suggestion_label="Verify if scale error or outlier",
                            )
                        )
                        flagged_cells.add(pos)
                        continue

            # 7. Data Type Inconsistency (for non-numeric/non-datetime columns with mixed types)
            if has_type_mix and dominant_tag and type_tags[pos] != dominant_tag and pos not in flagged_cells:
                if sem_type not in ("categorical", "text", "id"):
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=val,
                            issue_type="Data Type Inconsistency",
                            severity="Warning",
                            visual_status="Needs Review",
                            explanation=(
                                f"Cell has inferred type '{type_tags[pos]}' while column '{col_name}' is predominantly '{dominant_tag}'."
                            ),
                            suggested_value=None,
                            suggestion_label="Inspect value type consistency",
                        )
                    )

        # Pass B: Numeric Outliers (IQR and/or Z-score)
        if outlier_bounds is not None:
            iqr = outlier_bounds["iqr"]
            lower = outlier_bounds["lower"]
            upper = outlier_bounds["upper"]
            mean_v = outlier_bounds["mean"]
            std_v = outlier_bounds["std"]
            for pos, fval in valid_for_outlier:
                if pos in flagged_cells:
                    continue
                iqr_flag = iqr > 0 and (fval < lower or fval > upper)
                z_val = (fval - mean_v) / std_v if std_v > 0 else 0.0
                z_flag = std_v > 0 and abs(z_val) > z_threshold
                if iqr_flag or z_flag:
                    reasons = []
                    if iqr_flag:
                        bound_desc = f"below IQR lower fence ({lower:.2f})" if fval < lower else f"exceeds IQR upper fence ({upper:.2f})"
                        reasons.append(bound_desc)
                    if z_flag:
                        reasons.append(f"Z-score = {z_val:+.2f} (threshold ±{z_threshold:.1f})")
                    capped = round(min(max(fval, lower), upper), 4) if iqr > 0 else None
                    rid = row_ids[pos]
                    all_issues.append(
                        _make_issue(
                            row_id=rid,
                            column=col_name,
                            original_value=values[pos],
                            issue_type="Outlier",
                            severity="Warning",
                            visual_status="Needs Review",
                            explanation=(
                                f"Statistical outlier ({fval}): {' and '.join(reasons)}. "
                                "Not automatically wrong — review before retaining or capping."
                            ),
                            suggested_value=capped,
                            suggestion_label=(
                                f"Optional IQR cap -> {capped} (or Keep Original)"
                                if capped is not None
                                else "Verify unusual value"
                            ),
                        )
                    )

        # Pass C: Inconsistent Categorical Values
        if sem_type in ("categorical", "boolean"):
            all_issues.extend(_detect_categorical_inconsistencies(series, col_name, row_ids))

    issues_df = pd.DataFrame(all_issues, columns=ISSUE_COLUMNS)
    if not issues_df.empty:
        # Sort Critical Issues first, then Duplicates, then Needs Review
        priority = {"Critical Issue": 0, "Duplicate": 1, "Needs Review": 2, "Verified": 3}
        issues_df["_prio"] = issues_df["visual_status"].map(priority).fillna(9)
        issues_df = issues_df.sort_values(["_prio", "row_id", "column"], kind="stable").drop(columns=["_prio"]).reset_index(drop=True)

    # Build cell_status_map prioritizing Critical Issue > Duplicate > Needs Review
    cell_status_map: dict[tuple[Any, str], str] = {}
    status_rank = {"Critical Issue": 3, "Duplicate": 2, "Needs Review": 1, "Verified": 0}
    for rec in all_issues:
        key = (rec["row_id"], rec["column"])
        new_status = rec["visual_status"]
        if key not in cell_status_map or status_rank.get(new_status, 0) > status_rank.get(cell_status_map[key], 0):
            cell_status_map[key] = new_status

    return {
        "issues_df": issues_df,
        "duplicate_groups": duplicate_groups,
        "cell_status_map": cell_status_map,
        "column_types": column_types,
    }

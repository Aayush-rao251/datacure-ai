"""Plain-language translation layer for non-technical DataCure AI users."""

from __future__ import annotations

from typing import Any

import pandas as pd

ISSUE_PLAIN_META: dict[str, dict[str, str]] = {
    "Missing Value": {
        "title": "Empty cell",
        "why_it_matters": "Blank entries can cause incomplete summaries or skewed counts.",
        "auto_fixable": "Needs your decision",
        "default_suggestion": "Fill with a typical value or leave blank intentionally",
    },
    "Leading/Trailing Whitespace": {
        "title": "Extra spaces around text",
        "why_it_matters": "Hidden spaces before or after words can split matching items apart.",
        "auto_fixable": "Yes — Safe auto-fix",
        "default_suggestion": "Remove extra spaces automatically",
    },
    "Inconsistent Category": {
        "title": "Different spellings or capitalization",
        "why_it_matters": "Entries like 'male', 'Male', and 'M' get counted as separate groups.",
        "auto_fixable": "Yes — Safe for obvious matches",
        "default_suggestion": "Use one standard label",
    },
    "Inconsistent Date Format": {
        "title": "Mixed date styles",
        "why_it_matters": "Different date formats in the same column make sorting unreliable.",
        "auto_fixable": "Yes — Safe when unambiguous",
        "default_suggestion": "Standardize to YYYY-MM-DD",
    },
    "Invalid Date Format": {
        "title": "Unreadable date",
        "why_it_matters": "This text is not a valid calendar date and cannot be sorted.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Enter a valid date (YYYY-MM-DD)",
    },
    "Invalid Format": {
        "title": "Invalid text or email format",
        "why_it_matters": "Malformed addresses or formats can fail exports and lookups.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Fix the format or keep as-is",
    },
    "Invalid Numeric Value": {
        "title": "Text or symbols in a number column",
        "why_it_matters": "Words or currency symbols prevent totals, averages, and charts from working.",
        "auto_fixable": "Yes — Currency/comma cleanup only",
        "default_suggestion": "Convert clean currency text or fix manually",
    },
    "Prohibited Negative Value": {
        "title": "Unexpected negative number",
        "why_it_matters": "Negative numbers in fields like age or spend usually indicate a data entry mistake.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Check source record and enter the correct number",
    },
    "Exact Duplicate": {
        "title": "Exact repeat row",
        "why_it_matters": "Identical rows inflate totals and customer counts.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Compare duplicates and decide what to keep",
    },
    "Potential Duplicate": {
        "title": "Possible duplicate record",
        "why_it_matters": "This record closely matches another row and may be a repeat entry.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Compare both rows side by side",
    },
    "Outlier": {
        "title": "Unusually high or low number",
        "why_it_matters": "Extreme numbers stand far apart from typical records and can skew averages.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Verify if real, keep as-is, or adjust to typical range",
    },
    "Suspicious/Ambiguous Value": {
        "title": "Unclear or placeholder entry",
        "why_it_matters": "Placeholders like 'N/A', 'TBD', or ambiguous dates can mean different things.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Clarify the actual value or leave blank",
    },
    "Data Type Inconsistency": {
        "title": "Mixed entry types in column",
        "why_it_matters": "Mixing words and numbers in one column causes spreadsheet errors.",
        "auto_fixable": "Needs your review",
        "default_suggestion": "Update entry to match the rest of the column",
    },
}

STATUS_PLAIN_LABELS: dict[str, str] = {
    "Needs Review": "Needs your review",
    "Critical Issue": "Important error",
    "Duplicate": "Possible duplicate",
    "Verified": "Fixed or verified",
}

REVIEW_STATUS_PLAIN: dict[str, str] = {
    "Pending": "Needs attention",
    "Corrected": "Fixed",
    "Retained": "Kept original",
    "Verified": "Verified",
    "Flagged": "Saved for later",
    "Deleted": "Removed",
}


def get_plain_issue_info(issue_type: str) -> dict[str, str]:
    """Return plain-language title, explanation of impact, and auto-fix status."""
    return ISSUE_PLAIN_META.get(
        issue_type,
        {
            "title": issue_type,
            "why_it_matters": "This entry differs from expected column patterns.",
            "auto_fixable": "Needs your review",
            "default_suggestion": "Review and decide",
        },
    )


def format_plain_issue_table(issues_df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw technical issues_df into a clear, plain-language table for end users."""
    cols = [
        "Row",
        "Column",
        "Current Entry",
        "What Is Wrong",
        "Status",
        "Why It Matters",
        "Suggested Fix",
        "Auto-Fix Safe?",
        "Decision",
    ]
    if issues_df is None or issues_df.empty:
        return pd.DataFrame(columns=cols)

    records: list[dict[str, Any]] = []
    for row in issues_df.itertuples(index=False):
        meta = get_plain_issue_info(str(row.issue_type))
        where = "Entire row" if str(row.column) == "[ROW]" else str(row.column)
        row_num = int(row.row_id) + 1 if isinstance(row.row_id, (int, float)) else row.row_id
        sugg = str(row.suggestion_label).strip() if getattr(row, "suggestion_label", "") else meta["default_suggestion"]

        # Refine auto-fix label per specific issue context
        auto_fix = meta["auto_fixable"]
        if str(row.issue_type) == "Invalid Numeric Value" and (
            row.suggested_value is None or (isinstance(row.suggested_value, float) and pd.isna(row.suggested_value))
        ):
            auto_fix = "Needs your review"
        elif str(row.issue_type) == "Inconsistent Category" and "Possible typo" in str(row.explanation):
            auto_fix = "Needs your review"

        records.append(
            {
                "Row": row_num,
                "Column": where,
                "Current Entry": str(row.display_value),
                "What Is Wrong": f"{meta['title']} — {row.explanation}",
                "Status": STATUS_PLAIN_LABELS.get(str(row.visual_status), str(row.visual_status)),
                "Why It Matters": meta["why_it_matters"],
                "Suggested Fix": sugg,
                "Auto-Fix Safe?": auto_fix,
                "Decision": REVIEW_STATUS_PLAIN.get(str(row.review_status), str(row.review_status)),
            }
        )
    return pd.DataFrame(records, columns=cols)

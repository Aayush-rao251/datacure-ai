"""Audit history tracking for every review decision and cleaning action."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

AUDIT_COLUMNS = [
    "timestamp",
    "row_id",
    "column",
    "previous_value",
    "new_value",
    "issue_type",
    "action_taken",
    "review_status",
    "source",
    "details",
]


class AuditLogger:
    """Maintains an immutable-append audit log of human review decisions and cleaning operations."""

    def __init__(self, entries: list[dict[str, Any]] | None = None) -> None:
        self.entries: list[dict[str, Any]] = list(entries) if entries else []

    def log_action(
        self,
        row_id: Any,
        column: str,
        previous_value: Any,
        new_value: Any,
        issue_type: str,
        action_taken: str,
        review_status: str,
        source: str = "Review & Correction",
        details: str = "",
    ) -> dict[str, Any]:
        """Append a single structured audit record."""
        entry = {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "row_id": str(row_id),
            "column": str(column),
            "previous_value": self._serialize_value(previous_value),
            "new_value": self._serialize_value(new_value),
            "issue_type": str(issue_type),
            "action_taken": str(action_taken),
            "review_status": str(review_status),
            "source": str(source),
            "details": str(details),
        }
        self.entries.append(entry)
        return entry

    def log_batch_actions(self, records: list[dict[str, Any]]) -> None:
        """Append multiple audit records efficiently."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        for rec in records:
            self.entries.append(
                {
                    "timestamp": rec.get("timestamp", ts),
                    "row_id": str(rec.get("row_id", "BATCH")),
                    "column": str(rec.get("column", "ALL")),
                    "previous_value": self._serialize_value(rec.get("previous_value", "")),
                    "new_value": self._serialize_value(rec.get("new_value", "")),
                    "issue_type": str(rec.get("issue_type", "Batch Operation")),
                    "action_taken": str(rec.get("action_taken", "Applied")),
                    "review_status": str(rec.get("review_status", "Applied")),
                    "source": str(rec.get("source", "Cleaning Studio")),
                    "details": str(rec.get("details", "")),
                }
            )

    def get_dataframe(self) -> pd.DataFrame:
        """Return audit log entries as a structured DataFrame."""
        if not self.entries:
            return pd.DataFrame(columns=AUDIT_COLUMNS)
        df = pd.DataFrame(self.entries)
        for col in AUDIT_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        return df[AUDIT_COLUMNS]

    def get_summary_counts(self, issues_df: pd.DataFrame | None = None) -> dict[str, int]:
        """Compute counts of corrected, retained, flagged, deleted, and unresolved items."""
        corrected = 0
        retained = 0
        flagged = 0
        deleted = 0

        for e in self.entries:
            status = e.get("review_status", "")
            action = e.get("action_taken", "")
            if status == "Corrected" or action in ("Correct", "Accept Suggestion"):
                corrected += 1
            elif status == "Retained" or action == "Keep Original":
                retained += 1
            elif status == "Flagged" or action == "Flag for Later":
                flagged += 1
            elif status == "Deleted" or action in ("Delete Selected", "Drop Rows", "Remove Duplicates"):
                deleted += 1

        unresolved = 0
        if issues_df is not None and not issues_df.empty and "review_status" in issues_df.columns:
            unresolved = int((issues_df["review_status"] == "Pending").sum())
            # Also reflect issue-level counts when review_df is supplied so undo/reset stays accurate
            issue_corrected = int((issues_df["review_status"] == "Corrected").sum())
            issue_retained = int((issues_df["review_status"] == "Retained").sum())
            issue_flagged = int((issues_df["review_status"] == "Flagged").sum())
            issue_deleted = int((issues_df["review_status"] == "Deleted").sum())
            corrected = max(corrected, issue_corrected)
            retained = max(retained, issue_retained)
            flagged = max(flagged, issue_flagged)
            deleted = max(deleted, issue_deleted)

        return {
            "corrected": corrected,
            "retained": retained,
            "flagged": flagged,
            "deleted": deleted,
            "unresolved": unresolved,
            "total_actions": len(self.entries),
        }

    def truncate(self, length: int) -> None:
        """Trim audit entries back to a prior length (used for Undo synchronization if needed)."""
        if length >= 0:
            self.entries = self.entries[:length]

    def clear(self) -> None:
        """Clear all audit entries."""
        self.entries.clear()

    def to_csv_bytes(self) -> bytes:
        """Serialize audit log to UTF-8 CSV bytes."""
        return self.get_dataframe().to_csv(index=False).encode("utf-8")

    @staticmethod
    def _serialize_value(val: Any) -> str:
        if val is None:
            return "<NULL>"
        try:
            if pd.isna(val):
                return "<MISSING>"
        except (TypeError, ValueError):
            pass
        return str(val)

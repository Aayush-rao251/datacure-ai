"""Shared light SaaS UI components, 3-step progress tracker, Plotly theming, and session state helpers."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.audit_logger import AuditLogger
from src.issue_detector import detect_issues
from src.plain_language import STATUS_PLAIN_LABELS
from src.profiler import profile_dataset
from src.quality_engine import evaluate_quality
from src.review_engine import sync_cell_status_map
from src.utils import is_non_negative_business_column

PALETTE = {
    "bg_main": "#F5F7FA",
    "bg_surface": "#FFFFFF",
    "bg_muted": "#F8FAFC",
    "border": "#E2E8F0",
    "text_primary": "#1E293B",
    "text_secondary": "#64748B",
    "accent_primary": "#0D9488",
    "accent_secondary": "#2563EB",
    "warning": "#F59E0B",
    "critical": "#DC2626",
    "success": "#16A34A",
    "duplicate": "#2563EB",
}


def safe_df_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Return a display-safe copy where mixed-type object columns are stringified for PyArrow."""
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            non_null = [v for v in out[col].tolist() if v is not None and not (isinstance(v, float) and pd.isna(v))]
            if len({type(v) for v in non_null}) > 1:
                out[col] = out[col].apply(
                    lambda v: None if (v is None or (isinstance(v, float) and pd.isna(v))) else str(v)
                )
    return out


def inject_custom_css() -> None:
    """Apply clean, bright, modern SaaS light theme styling across the app."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["bg_main"]};
            color: {PALETTE["text_primary"]};
        }}
        .block-container {{
            max-width: 1180px;
            padding-top: 3.25rem;
            padding-bottom: 3rem;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["bg_surface"]};
            border-right: 1px solid {PALETTE["border"]};
        }}
        .dc-brand-bar {{
            background-color: {PALETTE["bg_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 14px 22px;
            margin-bottom: 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .dc-card {{
            background-color: {PALETTE["bg_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 14px;
            padding: 18px 20px;
            margin-bottom: 14px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        .dc-summary-card {{
            min-height: 128px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .dc-hero {{
            background-color: {PALETTE["bg_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 18px;
            padding: 36px 32px;
            margin-bottom: 22px;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }}
        .dc-hero-title {{
            font-size: 2.35rem;
            font-weight: 800;
            color: {PALETTE["text_primary"]};
            letter-spacing: -0.025em;
            line-height: 1.15;
            margin: 0 0 10px 0;
        }}
        .dc-hero-sub {{
            font-size: 1.08rem;
            color: {PALETTE["text_secondary"]};
            line-height: 1.55;
            max-width: 720px;
            margin: 0;
        }}
        .dc-metric-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            color: {PALETTE["text_secondary"]};
            font-weight: 600;
            margin-bottom: 6px;
            word-break: normal;
            overflow-wrap: break-word;
        }}
        .dc-metric-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE["text_primary"]};
            line-height: 1.2;
            overflow-wrap: break-word;
        }}
        .dc-metric-sub {{
            font-size: 0.84rem;
            color: {PALETTE["text_secondary"]};
            margin-top: 6px;
        }}
        .dc-badge {{
            display: inline-block;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
        }}
        .dc-step-pill {{
            background-color: {PALETTE["bg_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 12px 16px;
            height: 100%;
        }}
        .dc-step-active {{
            background-color: #F0FDFA;
            border: 2px solid {PALETTE["accent_primary"]};
        }}
        .dc-step-done {{
            background-color: #F0FDF4;
            border: 1px solid #86EFAC;
        }}
        div[data-testid="stMetric"] {{
            background-color: {PALETTE["bg_surface"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 12px;
            padding: 12px 14px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }}
        .stButton > button {{
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1.1rem;
        }}
        div[data-testid="stFileUploader"] {{
            background-color: {PALETTE["bg_muted"]};
            border: 2px dashed #CBD5E1;
            border-radius: 14px;
            padding: 12px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_summary_card(
    label: str,
    value: Any,
    subtitle: str = "",
    accent: str = PALETTE["accent_primary"],
) -> None:
    """Render a clean, subtle light summary card with uniform row height."""
    val_str = str(value)
    val_size = "1.15rem" if len(val_str) > 11 else "1.65rem"
    sub_html = f'<div class="dc-metric-sub">{html.escape(str(subtitle))}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="dc-card dc-summary-card" style="border-top: 3px solid {accent}; padding: 15px 16px;">
            <div class="dc-metric-label">{html.escape(str(label))}</div>
            <div class="dc-metric-value" style="color: {accent}; font-size: {val_size};">{html.escape(val_str)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(status: str, plain: bool = True) -> str:
    """Return light-theme HTML pill badge for issue or decision status."""
    label = STATUS_PLAIN_LABELS.get(status, status) if plain else status
    styles = {
        "Needs Review": ("#FEF3C7", "#92400E", "#F59E0B"),
        "Needs your review": ("#FEF3C7", "#92400E", "#F59E0B"),
        "Critical Issue": ("#FEE2E2", "#991B1B", "#DC2626"),
        "Important error": ("#FEE2E2", "#991B1B", "#DC2626"),
        "Duplicate": ("#DBEAFE", "#1E40AF", "#2563EB"),
        "Possible duplicate": ("#DBEAFE", "#1E40AF", "#2563EB"),
        "Verified": ("#DCFCE7", "#166534", "#16A34A"),
        "Fixed or verified": ("#DCFCE7", "#166534", "#16A34A"),
        "Corrected": ("#DCFCE7", "#166534", "#16A34A"),
        "Fixed": ("#DCFCE7", "#166534", "#16A34A"),
        "Retained": ("#DCFCE7", "#166534", "#16A34A"),
        "Kept original": ("#DCFCE7", "#166534", "#16A34A"),
        "Flagged": ("#EDE9FE", "#5B21B6", "#7C3AED"),
        "Saved for later": ("#EDE9FE", "#5B21B6", "#7C3AED"),
        "Deleted": ("#FEE2E2", "#991B1B", "#DC2626"),
        "Pending": ("#F1F5F9", "#475569", "#CBD5E1"),
        "Needs attention": ("#F1F5F9", "#475569", "#CBD5E1"),
    }
    bg, fg, border = styles.get(label, styles.get(status, ("#F1F5F9", "#475569", "#CBD5E1")))
    return (
        f'<span class="dc-badge" style="background:{bg}; color:{fg}; border:1px solid {border}66;">'
        f"{html.escape(str(label))}</span>"
    )


def render_color_legend() -> None:
    """Render the explicit 5-status cell color legend above highlighted previews."""
    st.markdown(
        f"""
        <div class="dc-card" style="padding: 10px 14px; margin-bottom: 10px;">
            <span style="font-size:0.84rem; font-weight:700; color:{PALETTE['text_primary']}; margin-right:12px;">Color Guide:</span>
            <span class="dc-badge" style="background:#DCFCE7; color:#166534; border:1px solid #16A34A66; margin-right:8px;">GREEN · Corrected / Verified</span>
            <span class="dc-badge" style="background:#FEF3C7; color:#92400E; border:1px solid #F59E0B66; margin-right:8px;">YELLOW · Needs Review</span>
            <span class="dc-badge" style="background:#FEE2E2; color:#991B1B; border:1px solid #DC262666; margin-right:8px;">RED · Critical Issue</span>
            <span class="dc-badge" style="background:#DBEAFE; color:#1E40AF; border:1px solid #2563EB66; margin-right:8px;">BLUE · Duplicate Record</span>
            <span class="dc-badge" style="background:#FFFFFF; color:#1E293B; border:1px solid #CBD5E1;">WHITE · Normal (No Issue)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_step_progress(current_step: int) -> None:
    """Render the clear 3-step guided workflow indicator."""
    steps = [
        (1, "STEP 1 — Upload Data", "Choose your CSV file and verify its rows"),
        (2, "STEP 2 — Find & Fix Issues", "Use Quick Cure or review problems yourself"),
        (3, "STEP 3 — Download Clean Data", "Compare before/after and export CSV or Excel"),
    ]
    cols = st.columns(3)
    for col, (num, title, desc) in zip(cols, steps):
        if current_step > num:
            cls = "dc-step-pill dc-step-done"
            tag = '<span style="color:#16A34A; font-weight:700;">✓ Completed</span>'
        elif current_step == num:
            cls = "dc-step-pill dc-step-active"
            tag = '<span style="color:#0D9488; font-weight:700;">● Current Step</span>'
        else:
            cls = "dc-step-pill"
            tag = '<span style="color:#64748B; font-weight:600;">Up next</span>'

        col.markdown(
            f"""
            <div class="{cls}">
                <div style="font-size:0.74rem; margin-bottom:3px;">{tag}</div>
                <div style="font-size:0.95rem; font-weight:700; color:{PALETTE['text_primary']};">{html.escape(title)}</div>
                <div style="font-size:0.8rem; color:{PALETTE['text_secondary']}; margin-top:2px;">{html.escape(desc)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)


def style_plotly_light(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    """Apply clean light SaaS layout to Plotly charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["text_primary"])) if title else None,
        paper_bgcolor=PALETTE["bg_surface"],
        plot_bgcolor=PALETTE["bg_surface"],
        font=dict(color=PALETTE["text_primary"], size=12),
        height=height,
        margin=dict(l=36, r=20, t=44 if title else 20, b=36),
        legend=dict(bgcolor="rgba(255,255,255,0)", font=dict(color=PALETTE["text_secondary"])),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")
    return fig


def init_session_state() -> None:
    """Initialize all required session state keys cleanly without wiping active work."""
    defaults: dict[str, Any] = {
        "top_nav": "Home",
        "workflow_step": 0,  # 0=Landing, 1=Upload Summary, 2=Find & Fix, 3=Final Cured Data
        "dataset_loaded": False,
        "analysis_complete": False,
        "dataset_meta": {},
        "original_df": None,
        "working_df": None,
        "non_negative_cols": [],
        "z_threshold": 3.0,
        "issues_df": pd.DataFrame(),
        "duplicate_groups": {},
        "cell_status_map": {},
        "cell_corrections": {},  # dict[(row_id, col)] -> exact correction metadata
        "orig_profile": None,
        "work_profile": None,
        "orig_quality": None,
        "work_quality": None,
        "audit_logger": AuditLogger(),
        "undo_stack": [],
        "active_cure_mode": "overview",  # "overview" | "quick_cure" | "guided_cure"
        "quick_cure_summary": None,
        "confirm_new_analysis": False,
        "last_uploaded_sig": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def stage_uploaded_dataset(df: pd.DataFrame, metadata: dict[str, Any], auto_analyze: bool = False) -> None:
    """Load an uploaded or sample dataset into memory cleanly without auto-modifying it."""
    orig = df.copy(deep=True)
    work = df.copy(deep=True)
    non_neg = [str(c) for c in orig.columns if is_non_negative_business_column(str(c))]

    st.session_state["dataset_loaded"] = True
    st.session_state["analysis_complete"] = False
    st.session_state["dataset_meta"] = metadata
    st.session_state["original_df"] = orig
    st.session_state["working_df"] = work
    st.session_state["non_negative_cols"] = non_neg
    st.session_state["audit_logger"] = AuditLogger()
    st.session_state["undo_stack"] = []
    st.session_state["issues_df"] = pd.DataFrame()
    st.session_state["duplicate_groups"] = {}
    st.session_state["cell_status_map"] = {}
    st.session_state["cell_corrections"] = {}
    st.session_state["orig_profile"] = None
    st.session_state["work_profile"] = None
    st.session_state["orig_quality"] = None
    st.session_state["work_quality"] = None
    st.session_state["quick_cure_summary"] = None
    st.session_state["active_cure_mode"] = "overview"
    st.session_state["confirm_new_analysis"] = False
    st.session_state["workflow_step"] = 1

    if auto_analyze:
        run_initial_analysis()


def run_initial_analysis() -> None:
    """Run profiling, issue detection, and baseline quality scoring after user clicks Analyze My Data."""
    orig: pd.DataFrame = st.session_state["original_df"]
    work: pd.DataFrame = st.session_state["working_df"]
    non_neg: list[str] = st.session_state.get("non_negative_cols", [])
    z_thresh: float = float(st.session_state.get("z_threshold", 3.0))

    orig_prof = profile_dataset(orig)
    orig_det = detect_issues(orig, non_negative_columns=non_neg, z_threshold=z_thresh)
    orig_qual = evaluate_quality(
        orig, issues_df=orig_det["issues_df"], non_negative_columns=non_neg, respect_verified=False
    )

    st.session_state["orig_profile"] = orig_prof
    st.session_state["orig_quality"] = orig_qual
    st.session_state["issues_df"] = orig_det["issues_df"].copy(deep=True)
    st.session_state["duplicate_groups"] = orig_det["duplicate_groups"]
    st.session_state["cell_status_map"] = sync_cell_status_map(
        orig_det["cell_status_map"],
        orig_det["issues_df"],
        cell_corrections=st.session_state.get("cell_corrections", {}),
        working_df=work,
    )
    st.session_state["work_profile"] = orig_prof
    st.session_state["work_quality"] = evaluate_quality(
        work, issues_df=st.session_state["issues_df"], non_negative_columns=non_neg, respect_verified=True
    )
    st.session_state["analysis_complete"] = True
    st.session_state["workflow_step"] = 2


def load_dataset_into_state(df: pd.DataFrame, metadata: dict[str, Any]) -> None:
    """Load dataset and immediately analyze it (used for one-click Sample Demo or programmatic setup)."""
    stage_uploaded_dataset(df, metadata, auto_analyze=True)


def refresh_working_analysis(preserve_review_decisions: bool = True) -> None:
    """Re-profile and re-detect issues on working_df while preserving human decisions & green cell metadata."""
    work_df: pd.DataFrame = st.session_state["working_df"]
    non_neg: list[str] = st.session_state.get("non_negative_cols", [])
    z_thresh: float = float(st.session_state.get("z_threshold", 3.0))

    prev_issues: pd.DataFrame = st.session_state.get("issues_df", pd.DataFrame())
    decision_map: dict[str, tuple[str, str]] = {}
    if preserve_review_decisions and not prev_issues.empty:
        for row in prev_issues.itertuples(index=False):
            if row.review_status in ("Verified", "Retained", "Flagged", "Corrected", "Deleted"):
                decision_map[row.issue_id] = (row.review_status, row.visual_status)

    det = detect_issues(work_df, non_negative_columns=non_neg, z_threshold=z_thresh)
    new_issues = det["issues_df"]

    if preserve_review_decisions and not new_issues.empty and decision_map:
        for idx in new_issues.index:
            iid = new_issues.at[idx, "issue_id"]
            if iid in decision_map:
                rev_status, _ = decision_map[iid]
                if rev_status in ("Verified", "Retained"):
                    new_issues.at[idx, "review_status"] = rev_status
                    new_issues.at[idx, "visual_status"] = "Verified"
                elif rev_status == "Flagged":
                    new_issues.at[idx, "review_status"] = "Flagged"

    cell_corr = st.session_state.get("cell_corrections", {})
    if not new_issues.empty and cell_corr:
        active_cells = {
            (r.row_id, str(r.column)): str(r.visual_status)
            for r in new_issues.itertuples(index=False)
            if r.review_status in ("Pending", "Flagged") and str(r.column) != "[ROW]"
        }
        for key, vis in active_cells.items():
            if key in cell_corr:
                cell_corr[key]["review_status"] = vis

    st.session_state["issues_df"] = new_issues
    st.session_state["duplicate_groups"] = det["duplicate_groups"]
    st.session_state["cell_status_map"] = sync_cell_status_map(
        det["cell_status_map"],
        new_issues,
        cell_corrections=cell_corr,
        working_df=work_df,
    )
    st.session_state["work_profile"] = profile_dataset(work_df)
    st.session_state["work_quality"] = evaluate_quality(
        work_df, issues_df=new_issues, non_negative_columns=non_neg, respect_verified=True
    )


def sync_after_issue_update(re_detect: bool = False) -> None:
    """Refresh quality scores and visual cell statuses after a Quick Cure or Guided Cure action."""
    if re_detect:
        refresh_working_analysis(preserve_review_decisions=True)
        return
    work_df: pd.DataFrame = st.session_state["working_df"]
    issues_df: pd.DataFrame = st.session_state["issues_df"]
    non_neg: list[str] = st.session_state.get("non_negative_cols", [])
    cell_corr: dict[tuple[Any, str], dict[str, Any]] = st.session_state.get("cell_corrections", {})

    st.session_state["cell_status_map"] = sync_cell_status_map(
        st.session_state.get("cell_status_map", {}),
        issues_df,
        cell_corrections=cell_corr,
        working_df=work_df,
    )
    st.session_state["work_profile"] = profile_dataset(work_df)
    st.session_state["work_quality"] = evaluate_quality(
        work_df, issues_df=issues_df, non_negative_columns=non_neg, respect_verified=True
    )


def push_undo_snapshot(label: str) -> None:
    """Save snapshot before mutating working_df, issues_df, or cell_corrections."""
    stack: list[dict[str, Any]] = st.session_state["undo_stack"]
    audit: AuditLogger = st.session_state["audit_logger"]
    corr_copy = {k: dict(v) for k, v in st.session_state.get("cell_corrections", {}).items()}
    stack.append(
        {
            "label": label,
            "working_df": st.session_state["working_df"].copy(deep=True),
            "issues_df": st.session_state["issues_df"].copy(deep=True),
            "cell_corrections": corr_copy,
            "audit_len": len(audit.entries),
            "quick_cure_summary": st.session_state.get("quick_cure_summary"),
        }
    )
    if len(stack) > 25:
        stack.pop(0)


def perform_undo() -> tuple[bool, str]:
    """Revert the most recent cleaning or review action."""
    stack: list[dict[str, Any]] = st.session_state.get("undo_stack", [])
    if not stack:
        return False, "Nothing to undo."
    snap = stack.pop()
    st.session_state["working_df"] = snap["working_df"]
    st.session_state["issues_df"] = snap["issues_df"]
    st.session_state["cell_corrections"] = snap.get("cell_corrections", {})
    st.session_state["quick_cure_summary"] = snap.get("quick_cure_summary")
    audit: AuditLogger = st.session_state["audit_logger"]
    audit.truncate(snap["audit_len"])
    audit.log_action(
        row_id="SYSTEM",
        column="ALL",
        previous_value="Modified State",
        new_value="Restored Previous Snapshot",
        issue_type="Undo",
        action_taken="Undo",
        review_status="Applied",
        source="System",
        details=f"Reverted: {snap['label']}",
    )
    sync_after_issue_update(re_detect=False)
    return True, f"Undid '{snap['label']}'."


def reset_to_original() -> str:
    """Restore working_df back to untouched original_df."""
    orig: pd.DataFrame = st.session_state["original_df"]
    st.session_state["working_df"] = orig.copy(deep=True)
    st.session_state["undo_stack"] = []
    st.session_state["cell_corrections"] = {}
    st.session_state["quick_cure_summary"] = None
    audit: AuditLogger = st.session_state["audit_logger"]
    audit.log_action(
        row_id="SYSTEM",
        column="ALL",
        previous_value="Working Dataset",
        new_value="Original Dataset",
        issue_type="Reset",
        action_taken="Reset to Original",
        review_status="Applied",
        source="System",
        details="Reset working dataset back to original uploaded file",
    )
    refresh_working_analysis(preserve_review_decisions=False)
    return "Your dataset has been reset back to the original uploaded file."


def has_unsaved_work() -> bool:
    """Return True if the user has applied fixes or review decisions in the current session."""
    audit: AuditLogger = st.session_state.get("audit_logger", AuditLogger())
    return bool(st.session_state.get("undo_stack")) or len(audit.entries) > 0


def start_new_analysis() -> None:
    """Clear current dataset state and return to the Upload landing view."""
    st.session_state["dataset_loaded"] = False
    st.session_state["analysis_complete"] = False
    st.session_state["dataset_meta"] = {}
    st.session_state["original_df"] = None
    st.session_state["working_df"] = None
    st.session_state["issues_df"] = pd.DataFrame()
    st.session_state["duplicate_groups"] = {}
    st.session_state["cell_status_map"] = {}
    st.session_state["cell_corrections"] = {}
    st.session_state["orig_profile"] = None
    st.session_state["work_profile"] = None
    st.session_state["orig_quality"] = None
    st.session_state["work_quality"] = None
    st.session_state["audit_logger"] = AuditLogger()
    st.session_state["undo_stack"] = []
    st.session_state["quick_cure_summary"] = None
    st.session_state["active_cure_mode"] = "overview"
    st.session_state["confirm_new_analysis"] = False
    st.session_state["last_uploaded_sig"] = None
    st.session_state["workflow_step"] = 0
    st.session_state["top_nav"] = "Home"

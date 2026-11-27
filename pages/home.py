"""Home & 3-Step Guided Workflow page (Landing -> Step 1 Upload -> Step 2 Find & Fix -> Step 3 Final Cured Data)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pages.guided_review import render_advanced_details_step2, render_guided_cure
from src.plain_language import format_plain_issue_table
from src.quick_cure import apply_quick_cure, preview_quick_cure
from src.report_generator import (
    compute_before_after_comparison,
    generate_excel_workbook_bytes,
    generate_issue_summary_df,
    generate_quality_report_markdown,
    generate_review_export_df,
)
from src.review_engine import build_styled_preview
from src.ui_components import (
    PALETTE,
    badge_html,
    has_unsaved_work,
    perform_undo,
    push_undo_snapshot,
    render_color_legend,
    render_step_progress,
    render_summary_card,
    reset_to_original,
    run_initial_analysis,
    safe_df_for_display,
    stage_uploaded_dataset,
    start_new_analysis,
    style_plotly_light,
    sync_after_issue_update,
)
from src.utils import format_value_for_display, load_csv_file, load_sample_dataset


def _render_landing() -> None:
    """Render the clean, inviting public-facing homepage before a dataset is uploaded."""
    st.markdown(
        f"""
        <div class="dc-hero">
            <h1 class="dc-hero-title">Clean Your Data Without the Hassle.</h1>
            <p class="dc-hero-sub">
                Upload your CSV file, discover data problems, fix them intelligently, and download a cleaner dataset in minutes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    up_col, side_col = st.columns([1.8, 1])
    with up_col:
        st.markdown("### Upload Your Spreadsheet")
        uploaded = st.file_uploader(
            "Drag and drop CSV file or click Browse files",
            type=["csv", "tsv", "txt"],
            help="Supported formats: CSV, TSV, TXT · Maximum upload size: 50 MB. Your data stays in memory only.",
            key="home_csv_uploader",
        )
        st.caption("Supported formats: **CSV, TSV, TXT** · Maximum upload size: **50 MB** · Your file is never stored permanently.")

        if uploaded is not None:
            sig = f"{uploaded.name}:{uploaded.size}"
            if st.session_state.get("last_uploaded_sig") != sig:
                try:
                    df, meta = load_csv_file(uploaded, filename=uploaded.name)
                    stage_uploaded_dataset(df, meta, auto_analyze=False)
                    st.session_state["last_uploaded_sig"] = sig
                    st.rerun()
                except Exception as exc:
                    st.error(
                        f"We couldn't read that file: {exc} Please make sure it is a valid CSV spreadsheet under 50 MB."
                    )

    with side_col:
        st.markdown(
            f"""
            <div class="dc-card" style="border-top: 3px solid {PALETTE['accent_primary']}; margin-top: 8px;">
                <div class="dc-metric-label">No file ready?</div>
                <h4 style="margin:4px 0 8px 0; color:{PALETTE['text_primary']};">Try With Sample Data</h4>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.9rem; margin-bottom:14px;">
                    Load our sample customer spreadsheet to see DataCure AI catch messy formatting, empty cells, and duplicates.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Load Sample Dataset", type="primary", use_container_width=True, key="home_load_sample"):
            try:
                df, meta = load_sample_dataset()
                stage_uploaded_dataset(df, meta, auto_analyze=False)
                st.session_state["last_uploaded_sig"] = "SAMPLE_HOME"
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load the sample dataset: {exc}")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    st.markdown("### How It Works in 4 Simple Steps")
    s1, s2, s3, s4 = st.columns(4)
    steps_copy = [
        ("1. Upload your spreadsheet", "Drop in any CSV file or start with our sample file."),
        ("2. DataCure finds issues", "We scan for empty cells, duplicates, typos, and invalid entries."),
        ("3. Review or auto-fix safely", "Use Quick Cure for safe fixes or Guided Cure to decide yourself."),
        ("4. Download clean data", "Export your cleaned spreadsheet plus a plain-English report."),
    ]
    for col, (title, desc) in zip((s1, s2, s3, s4), steps_copy):
        col.markdown(
            f"""
            <div class="dc-card" style="height: 100%; padding: 16px;">
                <div style="font-weight: 700; color:{PALETTE['accent_primary']}; margin-bottom: 6px; font-size: 0.95rem;">{title}</div>
                <div style="color:{PALETTE['text_secondary']}; font-size: 0.87rem;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### What DataCure AI Helps You Do")
    f1, f2, f3, f4 = st.columns(4)
    features = [
        ("🔍 Detect data issues", "Spot empty cells, broken emails, unreadable dates, and unusual numbers.", PALETTE["accent_primary"]),
        ("✨ Fix messy values", "Clean extra spaces and inconsistent labels without losing important data.", PALETTE["accent_secondary"]),
        ("📋 Find duplicates", "Compare repeat records side by side before deciding what to keep.", PALETTE["warning"]),
        ("⬇️ Download clean CSV", "Get a reliable spreadsheet ready for Excel, school, or business tools.", PALETTE["success"]),
    ]
    for col, (title, desc, color) in zip((f1, f2, f3, f4), features):
        col.markdown(
            f"""
            <div class="dc-card" style="border-top: 3px solid {color}; height: 100%; padding: 16px;">
                <div style="font-weight: 700; color:{PALETTE['text_primary']}; margin-bottom: 6px;">{title}</div>
                <div style="color:{PALETTE['text_secondary']}; font-size: 0.87rem;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_step1_upload_summary() -> None:
    """STEP 1 — Upload Your Data: simple summary and clear Analyze vs Choose Another File buttons."""
    render_step_progress(1)

    meta = st.session_state["dataset_meta"]
    orig_df: pd.DataFrame = st.session_state["original_df"]

    st.success("Your file is ready for analysis.")

    st.markdown("### Uploaded File Summary")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_summary_card("File Name", meta.get("filename", "dataset.csv"), accent=PALETTE["accent_primary"])
    with c2:
        render_summary_card("Total Records", f"{orig_df.shape[0]:,}", "Rows in your spreadsheet", accent=PALETTE["accent_secondary"])
    with c3:
        render_summary_card("Total Columns", f"{orig_df.shape[1]}", f"File size: {meta.get('file_size_human', '—')}", accent=PALETTE["accent_primary"])
    with c4:
        render_summary_card("Upload Status", "Ready", "Original file safely preserved", accent=PALETTE["success"])

    st.markdown("### Quick Preview (First 10 Rows)")
    st.dataframe(safe_df_for_display(orig_df.head(10)), use_container_width=True)

    a1, a2, _ = st.columns([1.3, 1.1, 1.8])
    if a1.button("Analyze My Data", type="primary", use_container_width=True, key="step1_analyze"):
        with st.spinner("Scanning your dataset for issues..."):
            run_initial_analysis()
        st.rerun()

    if a2.button("Choose Another File", use_container_width=True, key="step1_choose_other"):
        start_new_analysis()
        st.rerun()


def _build_corrected_cells_table(cell_corrections: dict) -> pd.DataFrame:
    """Build a display table of actually corrected cells from tracked metadata."""
    rows = []
    for meta in cell_corrections.values():
        if not meta.get("changed"):
            continue
        rid = meta.get("row_id")
        row_num = int(rid) + 1 if isinstance(rid, (int, float)) else rid
        rows.append(
            {
                "Row": row_num,
                "Column": str(meta.get("column", "")),
                "Original Value": format_value_for_display(meta.get("original_value")),
                "Current Value": format_value_for_display(meta.get("current_value")),
                "Issue Type": str(meta.get("issue_type", "")),
                "Action": str(meta.get("action", "")),
                "Review Status": str(meta.get("review_status", "Corrected")),
            }
        )
    return pd.DataFrame(rows)


def _style_corrected_cells_table(df: pd.DataFrame):
    """Apply clear green highlighting to corrected values in the Successfully Corrected table."""
    def _style_col(col: pd.Series) -> list[str]:
        if col.name in ("Current Value", "Review Status"):
            return ["background-color: #DCFCE7; color: #166534; font-weight: 600;" for _ in col]
        return ["background-color: #FFFFFF; color: #1E293B;" for _ in col]
    return df.style.apply(_style_col, axis=0)


def _style_unresolved_issues_table(df: pd.DataFrame):
    """Apply yellow/red/blue status highlighting to the Needs Human Review table."""
    def _highlight_row(row: pd.Series) -> list[str]:
        status = str(row.get("Status", ""))
        if status == "Important error":
            badge_style = "background-color: #FEE2E2; color: #991B1B; font-weight: 600;"
        elif status == "Possible duplicate":
            badge_style = "background-color: #DBEAFE; color: #1E40AF; font-weight: 600;"
        else:
            badge_style = "background-color: #FEF3C7; color: #92400E; font-weight: 600;"
        styles = []
        for col in df.columns:
            if col in ("Current Entry", "Status"):
                styles.append(badge_style)
            else:
                styles.append("background-color: #FFFFFF; color: #1E293B;")
        return styles
    return df.style.apply(_highlight_row, axis=1)


def _render_step2_find_and_fix() -> None:
    """STEP 2 — Find & Fix Issues: plain-language issues + Mode A Quick Cure & Mode B Guided Cure."""
    render_step_progress(2)

    orig_df: pd.DataFrame = st.session_state["original_df"]
    work_df: pd.DataFrame = st.session_state["working_df"]
    issues_df: pd.DataFrame = st.session_state["issues_df"]
    work_q = st.session_state["work_quality"]
    audit = st.session_state["audit_logger"]
    cell_corr: dict = st.session_state.get("cell_corrections", {})
    cell_status_map: dict = st.session_state.get("cell_status_map", {})
    m = work_q["metrics"]
    unresolved = m["unresolved_issues"]
    corrected_count = len([v for v in cell_corr.values() if v.get("changed") and v.get("review_status") == "Corrected"])

    # Top safety & workflow controls
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.65, 0.85, 1.15, 1.45])
    with ctrl1:
        if unresolved > 0:
            st.warning(f"**Your dataset needs some attention.** ({unresolved} issue(s) across {m['records_requiring_review']} row(s))")
        else:
            st.success("**Great news!** No unresolved issues remain in your dataset.")

    undo_cnt = len(st.session_state.get("undo_stack", []))
    if ctrl2.button(f"Undo ({undo_cnt})", disabled=undo_cnt == 0, use_container_width=True, key="s2_undo"):
        ok, msg = perform_undo()
        if ok:
            st.success(msg)
            st.rerun()

    if ctrl3.button("Reset to Original", use_container_width=True, key="s2_reset"):
        msg = reset_to_original()
        st.info(msg)
        st.rerun()

    if ctrl4.button("Go to Step 3: Final Data →", type="primary", use_container_width=True, key="s2_to_step3"):
        st.session_state["workflow_step"] = 3
        st.rerun()

    # Simple plain-language summary metrics
    dup_total = m["duplicate_rows"] + m["potential_duplicate_rows"]
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_summary_card("Cells Corrected", f"{corrected_count}", "Highlighted green", accent=PALETTE["success"])
    with k2:
        render_summary_card("Rows Needing Review", f"{m['records_requiring_review']}", f"{unresolved} unresolved issues", accent=PALETTE["warning"] if unresolved else PALETTE["success"])
    with k3:
        render_summary_card("Critical Issues", f"{m['critical_issues']}", "Highlighted red", accent=PALETTE["critical"] if m["critical_issues"] else PALETTE["success"])
    with k4:
        render_summary_card("Duplicates", f"{dup_total}", "Highlighted blue", accent=PALETTE["duplicate"])
    with k5:
        render_summary_card("Empty Cells", f"{m['missing_cells']}", "Highlighted yellow", accent=PALETTE["accent_secondary"])

    # Two Large Cleaning Mode Cards: Quick Cure & Guided Cure
    st.markdown("### Choose How to Clean Your Data")
    mode_a, mode_b = st.columns(2)

    qc_preview = preview_quick_cure(work_df, issues_df)
    with mode_a:
        st.markdown(
            f"""
            <div class="dc-card" style="border-top: 4px solid {PALETTE['accent_primary']};">
                <div class="dc-metric-label">Mode A · Automated & Safe</div>
                <h3 style="margin:4px 0 8px 0; color:{PALETTE['text_primary']};">Quick Cure</h3>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.93rem;">
                    Let DataCure automatically handle safe formatting and cleaning tasks.
                </p>
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:10px 12px; font-size:0.86rem; color:{PALETTE['text_primary']};">
                    <strong>Ready to safely apply ({qc_preview['total_fixes']} fix(es)):</strong><br>
                    • Trim extra spaces: <strong>{qc_preview['whitespace_trimmed']}</strong><br>
                    • Clean space-only cells: <strong>{qc_preview['blank_spaces_cleaned']}</strong><br>
                    • Standardize obvious spellings: <strong>{qc_preview['categories_standardized']}</strong><br>
                    • Normalize unambiguous dates & currency: <strong>{qc_preview['dates_standardized'] + qc_preview['numbers_normalized']}</strong><br>
                    <span style="color:#64748B;">Never deletes rows, fills blanks with 0, or guesses uncertain values.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(
            "Quick Cure — Fix Safe Issues",
            type="primary",
            use_container_width=True,
            key="btn_quick_cure",
        ):
            push_undo_snapshot("Quick Cure")
            non_neg = st.session_state.get("non_negative_cols", [])
            z_thresh = float(st.session_state.get("z_threshold", 3.0))
            new_df, new_issues, summary = apply_quick_cure(
                work_df,
                issues_df,
                audit,
                non_negative_columns=non_neg,
                z_threshold=z_thresh,
                original_df=orig_df,
                existing_corrections=cell_corr,
            )
            st.session_state["working_df"] = new_df
            st.session_state["issues_df"] = new_issues
            st.session_state["cell_corrections"] = summary.get("cell_corrections", cell_corr)
            st.session_state["quick_cure_summary"] = summary
            st.session_state["active_cure_mode"] = "quick_cure"
            sync_after_issue_update(re_detect=False)
            st.rerun()

    with mode_b:
        st.markdown(
            f"""
            <div class="dc-card" style="border-top: 4px solid {PALETTE['accent_secondary']};">
                <div class="dc-metric-label">Mode B · Step-by-Step Control</div>
                <h3 style="margin:4px 0 8px 0; color:{PALETTE['text_primary']};">Guided Cure</h3>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.93rem;">
                    Review each problem, understand the suggestion, and decide what to do.
                </p>
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:10px 12px; font-size:0.86rem; color:{PALETTE['text_primary']};">
                    <strong>Full human review controls:</strong><br>
                    • Edit empty or invalid cells manually<br>
                    • Compare possible duplicate rows side by side<br>
                    • Keep unusual numbers when they are genuine<br>
                    • Delete records only after your explicit confirmation<br>
                    <span style="color:#64748B;">Every decision is saved in your audit history.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(
            "Review & Fix Issues Myself",
            use_container_width=True,
            key="btn_guided_cure",
        ):
            st.session_state["active_cure_mode"] = "guided_cure"
            st.rerun()

    # Quick Cure Results Section (with Successfully Corrected & Needs Human Review)
    qc_res = st.session_state.get("quick_cure_summary")
    if qc_res is not None:
        st.markdown(
            f"""
            <div class="dc-card" style="background-color:#F0FDF4; border:1px solid #86EFAC;">
                <h4 style="margin:0 0 6px 0; color:#166534;">Quick Cure Results Summary</h4>
                <p style="margin:0; color:#1E293B; font-size:0.93rem;">
                    <strong>{corrected_count}</strong> cell(s) corrected (highlighted green) ·
                    <strong>{m['records_requiring_review']}</strong> record(s) requiring review ·
                    <strong>{m['critical_issues']}</strong> critical issue(s) ·
                    <strong>{dup_total}</strong> duplicate record(s) ·
                    <strong>{unresolved}</strong> unresolved issue(s).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        n1, n2, _ = st.columns([1.4, 1.75, 1.0])
        if n1.button("Review Remaining Issues", use_container_width=True, key="qc_open_guided"):
            st.session_state["active_cure_mode"] = "guided_cure"
            st.rerun()
        if n2.button("View & Download Cleaned CSV →", type="primary", use_container_width=True, key="qc_to_step3"):
            st.session_state["workflow_step"] = 3
            st.rerun()

    # Two clear sections whenever corrections or unresolved items exist:
    corrected_tbl = _build_corrected_cells_table(cell_corr)
    if not corrected_tbl.empty:
        st.markdown("### Successfully Corrected (Green)")
        st.caption("Only cells whose values actually changed during Quick Cure or Guided Cure are highlighted green.")
        st.dataframe(_style_corrected_cells_table(corrected_tbl), use_container_width=True, hide_index=True, height=240)

    # Guided Cure Workspace when active
    if st.session_state.get("active_cure_mode") == "guided_cure":
        st.divider()
        render_guided_cure()

    # Cell-level highlighted preview right inside Step 2
    st.divider()
    st.markdown("### Live Cell-Highlighted Dataset Preview")
    render_color_legend()
    st.dataframe(build_styled_preview(work_df, cell_status_map, max_rows=min(100, max(10, len(work_df)))), use_container_width=True, height=320)

    # Needs Human Review section
    st.markdown("### Needs Human Review (Yellow / Red / Blue)")
    active_issues = (
        issues_df[issues_df["review_status"].isin(["Pending", "Flagged"])]
        if not issues_df.empty
        else issues_df
    )
    plain_tbl = format_plain_issue_table(active_issues)
    if plain_tbl.empty:
        st.success("Zero unresolved issues remain for human review.")
    else:
        st.caption("These values were intentionally preserved for your review. Open Guided Cure above to fix, keep, or remove them.")
        st.dataframe(_style_unresolved_issues_table(plain_tbl), use_container_width=True, hide_index=True, height=320)

    render_advanced_details_step2()

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    if st.button("Continue to Step 3 — Final Cleaned Data →", type="primary", use_container_width=True, key="s2_bottom_step3"):
        st.session_state["workflow_step"] = 3
        st.rerun()


def _filter_rows_for_step3(
    work_df: pd.DataFrame,
    issues_df: pd.DataFrame,
    cell_corrections: dict,
    cell_status_map: dict,
    filter_choice: str,
) -> pd.DataFrame:
    """Filter working_df rows in Step 3 by record status without mutating row indices."""
    if filter_choice == "All records":
        return work_df

    corrected_rids = {
        meta["row_id"]
        for meta in cell_corrections.values()
        if meta.get("changed") and meta.get("review_status") == "Corrected"
    }
    if not issues_df.empty:
        corrected_rids.update(
            issues_df.loc[issues_df["review_status"] == "Corrected", "row_id"].tolist()
        )

    active = (
        issues_df[issues_df["review_status"].isin(["Pending", "Flagged"])]
        if not issues_df.empty
        else issues_df
    )
    needs_review_rids = (
        set(active.loc[active["visual_status"] == "Needs Review", "row_id"].tolist())
        if not active.empty
        else set()
    )
    critical_rids = (
        set(active.loc[active["visual_status"] == "Critical Issue", "row_id"].tolist())
        if not active.empty
        else set()
    )
    dup_rids = (
        set(active.loc[active["visual_status"] == "Duplicate", "row_id"].tolist())
        if not active.empty
        else set()
    )

    target_map = {
        "Corrected records": corrected_rids,
        "Needs review": needs_review_rids,
        "Critical issues": critical_rids,
        "Duplicates": dup_rids,
    }
    keep_ids = target_map.get(filter_choice, set(work_df.index))
    return work_df[work_df.index.isin(keep_ids)]


def _render_step3_final_cured_data() -> None:
    """STEP 3 — Final Cured Data: before/after summary, colored filtered table, XLSX & CSV downloads."""
    render_step_progress(3)

    orig_df: pd.DataFrame = st.session_state["original_df"]
    work_df: pd.DataFrame = st.session_state["working_df"]
    issues_df: pd.DataFrame = st.session_state["issues_df"]
    orig_q = st.session_state["orig_quality"]
    work_q = st.session_state["work_quality"]
    orig_p = st.session_state["orig_profile"]
    work_p = st.session_state["work_profile"]
    audit = st.session_state["audit_logger"]
    cell_corr: dict = st.session_state.get("cell_corrections", {})
    cell_status_map: dict = st.session_state.get("cell_status_map", {})
    meta = st.session_state.get("dataset_meta", {})
    dataset_name = meta.get("filename", "dataset.csv")
    base_stem = dataset_name.rsplit(".", 1)[0]

    audit_counts = audit.get_summary_counts(issues_df)
    comp = compute_before_after_comparison(
        orig_q, work_q, orig_p, work_p, audit_counts, cell_corrections=cell_corr
    )
    orig_m = comp["original"]
    cln_m = comp["cleaned"]
    ro = comp["review_outcomes"]

    st.markdown(
        f"""
        <div class="dc-hero" style="padding: 26px 28px; border-left: 5px solid {PALETTE['success']};">
            <h1 class="dc-hero-title" style="font-size: 2rem; margin-bottom: 6px;">Your Cleaned Dataset Is Ready!</h1>
            <p class="dc-hero-sub">
                Download your cleaned CSV or color-highlighted Excel workbook (.xlsx), or filter the highlighted table below.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if cln_m["unresolved_issues"] > 0:
        st.warning(
            f"**Your dataset has been cleaned, but some records still need review.** "
            f"({cln_m['unresolved_issues']} item(s) remain flagged — download the color-coded Excel workbook, the Review-Required CSV, or return to Step 2.)"
        )
    elif orig_m["unresolved_issues"] == 0:
        st.success("Your dataset passed all checks with zero issues detected.")
    else:
        st.success("Great work! All detected issues have been fixed or reviewed.")

    # Prominent Primary Downloads: CSV + Color-Highlighted Excel XLSX
    xlsx_bytes = generate_excel_workbook_bytes(
        working_df=work_df,
        issues_df=issues_df,
        cell_status_map=cell_status_map,
        cell_corrections=cell_corr,
        audit_df=audit.get_dataframe(),
    )
    dl_csv_col, dl_xlsx_col = st.columns(2)
    dl_csv_col.download_button(
        "⬇️ Download Final Cleaned CSV",
        data=work_df.to_csv(index=False).encode("utf-8"),
        file_name=f"cleaned_{base_stem}.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )
    dl_xlsx_col.download_button(
        "📊 Download Styled Excel Workbook (.xlsx)",
        data=xlsx_bytes,
        file_name=f"cleaned_{base_stem}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
        use_container_width=True,
    )

    # Clear Before-and-After Comparison
    st.markdown("### Before & After Summary")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        render_summary_card("Records (Before → After)", f"{orig_m['rows']:,} → {cln_m['rows']:,}", f"{comp['deltas']['rows']:+d} row(s)", accent=PALETTE["accent_secondary"])
    with b2:
        render_summary_card("Cells Corrected", f"{ro['corrected_cells']}", f"Kept original: {ro['retained']} · Removed: {ro['deleted']}", accent=PALETTE["success"])
    with b3:
        render_summary_card("Still Needs Review", f"{cln_m['unresolved_issues']}", f"Detected initially: {orig_m['unresolved_issues']}", accent=PALETTE["warning"] if cln_m["unresolved_issues"] else PALETTE["success"])
    with b4:
        render_summary_card("Quality Score", f"{orig_m['overall_score']:.1f} → {cln_m['overall_score']:.1f}", f"Change: {comp['deltas']['overall_score']:+.1f} points", accent=PALETTE["accent_primary"])

    comp_df = pd.DataFrame(
        [
            {"Metric": "Total records (rows)", "Before Cleaning": str(orig_m["rows"]), "After Cleaning": str(cln_m["rows"])},
            {"Metric": "Empty cells", "Before Cleaning": str(orig_m["missing_cells"]), "After Cleaning": str(cln_m["missing_cells"])},
            {"Metric": "Duplicate rows", "Before Cleaning": str(orig_m["duplicate_rows"]), "After Cleaning": str(cln_m["duplicate_rows"])},
            {"Metric": "Issues requiring review", "Before Cleaning": str(orig_m["unresolved_issues"]), "After Cleaning": str(cln_m["unresolved_issues"])},
            {"Metric": "Overall quality score (/100)", "Before Cleaning": f"{orig_m['overall_score']:.1f}", "After Cleaning": f"{cln_m['overall_score']:.1f}"},
        ]
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Highlighted Final Cleaned Dataset Preview with required filters & legend
    st.markdown("### Final Cleaned Dataset Preview (Cell-Level Highlighting)")
    render_color_legend()
    filter_choice = st.radio(
        "Filter records shown below",
        ["All records", "Corrected records", "Needs review", "Critical issues", "Duplicates"],
        horizontal=True,
        key="s3_preview_filter",
    )
    filtered_work_df = _filter_rows_for_step3(work_df, issues_df, cell_corr, cell_status_map, filter_choice)
    if filtered_work_df.empty:
        st.info(f"No records match the '{filter_choice}' filter.")
    else:
        st.caption(f"Showing {len(filtered_work_df)} record(s) matching '{filter_choice}'.")
        styled_final = build_styled_preview(
            filtered_work_df, cell_status_map, max_rows=max(len(filtered_work_df), 10)
        )
        st.dataframe(styled_final, use_container_width=True, height=380)

    # Secondary Downloads
    st.markdown("### Additional Downloads")
    review_export_df = generate_review_export_df(work_df, issues_df)
    quality_md = generate_quality_report_markdown(work_q, work_p, comparison=comp, dataset_name=dataset_name)
    issue_sum_df = generate_issue_summary_df(issues_df)

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        "Download Original CSV",
        data=orig_df.to_csv(index=False).encode("utf-8"),
        file_name=f"original_{base_stem}.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download Records Requiring Review",
        data=review_export_df.to_csv(index=False).encode("utf-8"),
        file_name="records_requiring_review.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d3.download_button(
        "Download Cleaning Report",
        data=quality_md.encode("utf-8"),
        file_name="datacure_cleaning_report.md",
        mime="text/markdown",
        use_container_width=True,
    )
    d4.download_button(
        "Download Audit History",
        data=audit.to_csv_bytes(),
        file_name="datacure_audit_history.csv",
        mime="text/csv",
        use_container_width=True,
    )

    with st.expander("Advanced Details (Charts, Issue Breakdown & Audit Log)", expanded=False):
        cats = ["Overall", "Completeness", "Uniqueness", "Validity", "Consistency"]
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Before", x=cats, y=[orig_m["overall_score"], orig_m["completeness"], orig_m["uniqueness"], orig_m["validity"], orig_m["consistency"]], marker_color="#94A3B8"))
        fig.add_trace(go.Bar(name="After", x=cats, y=[cln_m["overall_score"], cln_m["completeness"], cln_m["uniqueness"], cln_m["validity"], cln_m["consistency"]], marker_color=PALETTE["accent_primary"]))
        fig.update_layout(barmode="group", yaxis_range=[0, 105])
        st.plotly_chart(style_plotly_light(fig, "Quality Score Comparison", height=320), use_container_width=True)

        if not issue_sum_df.empty:
            st.markdown("**Issue Summary Breakdown**")
            st.dataframe(issue_sum_df, use_container_width=True, hide_index=True)

        audit_df = audit.get_dataframe()
        st.markdown("**Audit History**")
        if audit_df.empty:
            st.caption("No cleaning actions have been applied yet.")
        else:
            st.dataframe(audit_df.iloc[::-1], use_container_width=True, hide_index=True)

    # Bottom navigation & safety controls
    st.divider()
    nav1, nav2, nav3, nav4 = st.columns(4)
    if nav1.button("← Back to Step 2 (Fix More Issues)", use_container_width=True, key="s3_back"):
        st.session_state["workflow_step"] = 2
        st.rerun()

    undo_cnt = len(st.session_state.get("undo_stack", []))
    if nav2.button(f"Undo Last Change ({undo_cnt})", disabled=undo_cnt == 0, use_container_width=True, key="s3_undo"):
        ok, msg = perform_undo()
        if ok:
            st.success(msg)
            st.rerun()

    if nav3.button("Reset to Original File", use_container_width=True, key="s3_reset"):
        msg = reset_to_original()
        st.info(msg)
        st.rerun()

    if nav4.button("Start New Analysis", use_container_width=True, key="s3_new"):
        if has_unsaved_work():
            st.session_state["confirm_new_analysis"] = True
        else:
            start_new_analysis()
            st.rerun()

    if st.session_state.get("confirm_new_analysis"):
        st.warning("You have changes in your current working dataset. Make sure you have downloaded your cleaned CSV or Excel file before starting over.")
        c_yes, c_no, _ = st.columns([1.2, 1, 2])
        if c_yes.button("Confirm Start New Analysis", type="primary", use_container_width=True, key="s3_confirm_new"):
            start_new_analysis()
            st.rerun()
        if c_no.button("Cancel", use_container_width=True, key="s3_cancel_new"):
            st.session_state["confirm_new_analysis"] = False
            st.rerun()


def render() -> None:
    """Route inside Home across Landing (0), Step 1 (1), Step 2 (2), and Step 3 (3)."""
    step = st.session_state.get("workflow_step", 0)
    if not st.session_state.get("dataset_loaded") or step == 0:
        _render_landing()
    elif step == 1 or not st.session_state.get("analysis_complete"):
        _render_step1_upload_summary()
    elif step == 2:
        _render_step2_find_and_fix()
    else:
        _render_step3_final_cured_data()

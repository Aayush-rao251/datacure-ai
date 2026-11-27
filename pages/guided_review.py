"""Guided Cure workspace: approachable, plain-language human review, metadata tracking, and batch tools."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.cleaning_engine import (
    preview_or_convert_type,
    preview_or_custom_replace,
    preview_or_fill_missing,
    preview_or_standardize_case,
)
from src.plain_language import (
    REVIEW_STATUS_PLAIN,
    STATUS_PLAIN_LABELS,
    get_plain_issue_info,
)
from src.review_engine import (
    apply_cell_correction,
    build_styled_preview,
    bulk_accept_suggestions,
    delete_selected_rows,
    flag_issue_for_later,
    mark_issue_reviewed,
    retain_issue_original,
    update_cell_correction_metadata,
    values_differ,
)
from src.ui_components import (
    PALETTE,
    badge_html,
    push_undo_snapshot,
    refresh_working_analysis,
    render_color_legend,
    safe_df_for_display,
    style_plotly_light,
    sync_after_issue_update,
)
from src.utils import try_parse_numeric


def _record_batch_df_changes(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    cols: list[str],
    issue_type: str,
    action: str,
) -> None:
    """Update session cell_corrections for any cells that actually changed during a batch tool."""
    orig_df: pd.DataFrame = st.session_state["original_df"]
    cell_corr = dict(st.session_state.get("cell_corrections", {}))
    for rid in after_df.index:
        if rid not in before_df.index:
            continue
        for col in cols:
            if col not in before_df.columns or col not in after_df.columns:
                continue
            bval = before_df.at[rid, col]
            aval = after_df.at[rid, col]
            if values_differ(bval, aval):
                true_orig = (
                    orig_df.at[rid, col]
                    if orig_df is not None and rid in orig_df.index and col in orig_df.columns
                    else bval
                )
                cell_corr = update_cell_correction_metadata(
                    cell_corr,
                    row_id=rid,
                    column=str(col),
                    original_value=true_orig,
                    current_value=aval,
                    issue_type=issue_type,
                    action=action,
                    review_status="Corrected",
                    source="Cleaning Studio",
                )
    st.session_state["cell_corrections"] = cell_corr


def render_guided_cure() -> None:
    """Render the human-guided review and editing interface in plain language."""
    orig_df: pd.DataFrame = st.session_state["original_df"]
    work_df: pd.DataFrame = st.session_state["working_df"]
    issues_df: pd.DataFrame = st.session_state["issues_df"]
    audit = st.session_state["audit_logger"]
    dup_groups: dict = st.session_state.get("duplicate_groups", {})
    cell_corr: dict = st.session_state.setdefault("cell_corrections", {})

    st.markdown(
        f"""
        <div class="dc-card" style="border-left: 4px solid {PALETTE['accent_secondary']};">
            <h4 style="margin:0 0 4px 0; color:{PALETTE['text_primary']};">Guided Cure — Review & Fix Issues Yourself</h4>
            <p style="margin:0; color:{PALETTE['text_secondary']}; font-size:0.92rem;">
                Inspect each highlighted record below. You stay in complete control: edit a cell, accept a suggestion,
                keep the original entry, or remove duplicates only after confirming.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if issues_df.empty and not cell_corr:
        st.success("Great news — no issues remain to review in your dataset.")
        return

    # Plain-language filters
    f1, f2, f3 = st.columns([1.2, 1.2, 1.5])
    vis_vals = sorted(issues_df["visual_status"].unique().tolist()) if not issues_df.empty else []
    vis_options = ["All"] + [STATUS_PLAIN_LABELS.get(s, s) for s in vis_vals]
    vis_reverse = {v: k for k, v in STATUS_PLAIN_LABELS.items()}

    rev_vals = sorted(issues_df["review_status"].unique().tolist()) if not issues_df.empty else []
    rev_options = ["All"] + [REVIEW_STATUS_PLAIN.get(s, s) for s in rev_vals]
    rev_reverse = {v: k for k, v in REVIEW_STATUS_PLAIN.items()}

    sel_vis_plain = f1.selectbox("Filter by Status", vis_options, key="gc_vis_filter")
    default_rev_idx = rev_options.index("Needs attention") if "Needs attention" in rev_options else 0
    sel_rev_plain = f2.selectbox("Filter by Decision", rev_options, index=default_rev_idx, key="gc_rev_filter")
    search_q = f3.text_input("Search by column, row, or text", placeholder="e.g. email, age, Bob", key="gc_search")

    filtered = issues_df.copy()
    if not filtered.empty:
        if sel_vis_plain != "All":
            raw_vis = vis_reverse.get(sel_vis_plain, sel_vis_plain)
            filtered = filtered[filtered["visual_status"] == raw_vis]
        if sel_rev_plain != "All":
            raw_rev = rev_reverse.get(sel_rev_plain, sel_rev_plain)
            filtered = filtered[filtered["review_status"] == raw_rev]
        if search_q.strip():
            q = search_q.strip().lower()
            filtered = filtered[
                filtered["row_id"].astype(str).str.lower().str.contains(q, regex=False)
                | filtered["column"].astype(str).str.lower().str.contains(q, regex=False)
                | filtered["display_value"].astype(str).str.lower().str.contains(q, regex=False)
                | filtered["explanation"].astype(str).str.lower().str.contains(q, regex=False)
            ]

    tab_one, tab_table, tab_dups, tab_batch = st.tabs(
        [
            f"Fix Issues One by One ({len(filtered)})",
            "Highlighted Table Preview",
            f"Compare Duplicates ({len(dup_groups)})",
            "Bulk Approve Fixes",
        ]
    )

    # TAB 1: SINGLE ISSUE CARD INSPECTOR
    with tab_one:
        if filtered.empty:
            st.info("No issues match your current filters. Change the filter above to view resolved or other items.")
        else:
            issue_ids = filtered["issue_id"].tolist()
            labels = []
            for r in filtered.itertuples(index=False):
                pmeta = get_plain_issue_info(str(r.issue_type))
                row_num = int(r.row_id) + 1 if isinstance(r.row_id, (int, float)) else r.row_id
                where = "Entire row" if str(r.column) == "[ROW]" else str(r.column)
                labels.append(
                    f"Row {row_num} · {where} · {pmeta['title']} ({REVIEW_STATUS_PLAIN.get(r.review_status, r.review_status)})"
                )

            sel_pos = st.selectbox(
                "Pick an item to review",
                options=range(len(labels)),
                format_func=lambda i: labels[i],
                key="gc_issue_select",
            )
            chosen_id = issue_ids[sel_pos]
            issue = filtered.loc[filtered["issue_id"] == chosen_id].iloc[0]
            rid = issue["row_id"]
            col_name = str(issue["column"])
            row_num = int(rid) + 1 if isinstance(rid, (int, float)) else rid
            pmeta = get_plain_issue_info(str(issue["issue_type"]))

            left, right = st.columns([1.3, 1.1])
            with left:
                where_disp = "Entire row" if col_name == "[ROW]" else col_name
                sugg_disp = issue["suggestion_label"] or pmeta["default_suggestion"]
                st.markdown(
                    f"""
                    <div class="dc-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
                            <strong style="font-size:1.05rem;">Row {row_num} — {where_disp}</strong>
                            <span>{badge_html(issue['visual_status'])} {badge_html(issue['review_status'])}</span>
                        </div>
                        <p style="margin:6px 0;"><strong>What is wrong:</strong> {pmeta['title']} ({issue['explanation']})</p>
                        <p style="margin:6px 0;"><strong>Current entry:</strong> <code>{issue['display_value']}</code></p>
                        <p style="margin:6px 0; color:{PALETTE['text_secondary']};"><strong>Why it matters:</strong> {pmeta['why_it_matters']}</p>
                        <p style="margin:6px 0 0 0; color:{PALETTE['accent_primary']};"><strong>Suggested fix:</strong> {sugg_disp}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if rid in work_df.index:
                    st.caption(f"Full details for Row {row_num}:")
                    row_ctx = safe_df_for_display(work_df.loc[[rid]])
                    row_ctx.index = [row_num]
                    row_ctx.index.name = "Row"
                    st.dataframe(row_ctx, use_container_width=True)
                else:
                    st.warning("This row has already been removed from the working dataset.")

            with right:
                st.markdown("#### Choose What To Do")
                is_cell = col_name != "[ROW]" and rid in work_df.index
                sugg_val = issue["suggested_value"]
                default_val = "" if sugg_val is None or (isinstance(sugg_val, float) and pd.isna(sugg_val)) else str(sugg_val)

                if is_cell and issue["issue_type"] == "Missing Value":
                    nums = [
                        fval
                        for v in work_df[col_name].tolist()
                        for ok, fval, _ in [try_parse_numeric(v)]
                        if ok and fval is not None
                    ]
                    if nums:
                        avg_v = round(sum(nums) / len(nums), 2)
                        med_v = round(float(pd.Series(nums).median()), 2)
                        st.caption(
                            f"Optional reference for **{col_name}**: typical middle value (median) is **{med_v}**, average (mean) is **{avg_v}**. Leave empty or enter your own value."
                        )

                if is_cell:
                    edited_val = st.text_input(
                        "Enter corrected value (or adjust suggestion)",
                        value=default_val,
                        key=f"gc_input_{chosen_id}",
                    )
                    b1, b2 = st.columns(2)
                    if b1.button("Apply Fix", type="primary", use_container_width=True, key=f"gc_fix_{chosen_id}"):
                        if edited_val == "":
                            st.warning("Please type a value to apply, or click Keep Original.")
                        else:
                            push_undo_snapshot(f"Fix Row {row_num} ({col_name})")
                            new_df, new_issues, ok, msg = apply_cell_correction(
                                work_df,
                                issues_df,
                                chosen_id,
                                edited_val,
                                audit,
                                cell_corrections=cell_corr,
                                original_df=orig_df,
                            )
                            if ok:
                                st.session_state["working_df"] = new_df
                                st.session_state["issues_df"] = new_issues
                                st.session_state["cell_corrections"] = cell_corr
                                sync_after_issue_update(re_detect=True)
                                st.success(f"Updated Row {row_num} ({col_name}) to '{edited_val}'.")
                                st.rerun()
                            else:
                                st.error(msg)

                    if b2.button("Keep Original", use_container_width=True, key=f"gc_keep_{chosen_id}"):
                        push_undo_snapshot(f"Keep Row {row_num} ({col_name})")
                        new_issues, ok, _ = retain_issue_original(
                            issues_df, chosen_id, audit, cell_corrections=cell_corr
                        )
                        if ok:
                            st.session_state["issues_df"] = new_issues
                            st.session_state["cell_corrections"] = cell_corr
                            sync_after_issue_update(re_detect=False)
                            st.success(f"Kept original value for Row {row_num}.")
                            st.rerun()
                else:
                    if st.button("Keep Original", use_container_width=True, key=f"gc_keep_row_{chosen_id}"):
                        push_undo_snapshot(f"Keep Row {row_num}")
                        new_issues, ok, _ = retain_issue_original(
                            issues_df, chosen_id, audit, cell_corrections=cell_corr
                        )
                        if ok:
                            st.session_state["issues_df"] = new_issues
                            st.session_state["cell_corrections"] = cell_corr
                            sync_after_issue_update(re_detect=False)
                            st.success(f"Kept Row {row_num} as-is.")
                            st.rerun()

                b3, b4 = st.columns(2)
                if b3.button("Mark as Reviewed", use_container_width=True, key=f"gc_ver_{chosen_id}"):
                    push_undo_snapshot(f"Mark reviewed Row {row_num}")
                    new_issues, ok, _ = mark_issue_reviewed(
                        issues_df, chosen_id, audit, cell_corrections=cell_corr
                    )
                    if ok:
                        st.session_state["issues_df"] = new_issues
                        st.session_state["cell_corrections"] = cell_corr
                        sync_after_issue_update(re_detect=False)
                        st.success("Marked as reviewed.")
                        st.rerun()

                if b4.button("Flag for Later", use_container_width=True, key=f"gc_flag_{chosen_id}"):
                    push_undo_snapshot(f"Flag Row {row_num}")
                    new_issues, ok, _ = flag_issue_for_later(issues_df, chosen_id, audit)
                    if ok:
                        st.session_state["issues_df"] = new_issues
                        sync_after_issue_update(re_detect=False)
                        st.info("Saved for later follow-up.")
                        st.rerun()

                if rid in work_df.index:
                    st.divider()
                    confirm_del = st.checkbox(
                        f"Confirm removing Row {row_num} from my cleaned dataset (original file stays safe)",
                        key=f"gc_del_chk_{chosen_id}",
                    )
                    if st.button(
                        "Delete Selected Record",
                        disabled=not confirm_del,
                        use_container_width=True,
                        key=f"gc_del_btn_{chosen_id}",
                    ):
                        push_undo_snapshot(f"Delete Row {row_num}")
                        new_df, new_issues, ok, _ = delete_selected_rows(
                            work_df, issues_df, [rid], confirmed=confirm_del, audit_logger=audit
                        )
                        if ok:
                            st.session_state["working_df"] = new_df
                            st.session_state["issues_df"] = new_issues
                            sync_after_issue_update(re_detect=True)
                            st.warning(f"Removed Row {row_num} from working dataset.")
                            st.rerun()

    # TAB 2: COLOR-HIGHLIGHTED TABLE PREVIEW
    with tab_table:
        render_color_legend()
        max_rows = st.slider(
            "Rows to display",
            10,
            min(200, max(10, len(work_df))),
            min(60, len(work_df)),
            key="gc_prev_rows",
        )
        styled = build_styled_preview(
            work_df, st.session_state.get("cell_status_map", {}), max_rows=max_rows
        )
        st.dataframe(styled, use_container_width=True, height=420)

    # TAB 3: COMPARE DUPLICATES
    with tab_dups:
        if not dup_groups:
            st.success("No exact or possible duplicate rows were found.")
        else:
            grp_id = st.selectbox(
                "Select duplicate group to compare", list(dup_groups.keys()), key="gc_dup_grp"
            )
            grp_rids = [r for r in dup_groups[grp_id] if r in work_df.index]
            if not grp_rids:
                st.info("Records in this group have already been removed.")
            else:
                st.write(f"Comparing **{len(grp_rids)} matching records** side by side:")
                st.dataframe(safe_df_for_display(work_df.loc[grp_rids]), use_container_width=True)

                to_delete = st.multiselect(
                    "Choose duplicate rows to remove (leave empty to keep all)",
                    options=grp_rids,
                    default=grp_rids[1:] if grp_id.startswith("EXACT") and len(grp_rids) > 1 else [],
                    format_func=lambda r: f"Row {int(r) + 1 if isinstance(r, (int, float)) else r}",
                    key=f"gc_dup_sel_{grp_id}",
                )
                d1, d2 = st.columns(2)
                if d1.button("Keep All Records in Group", use_container_width=True, key=f"gc_dup_keep_{grp_id}"):
                    push_undo_snapshot(f"Keep duplicates {grp_id}")
                    cur = issues_df
                    for iid in cur[cur["duplicate_group"] == grp_id]["issue_id"].tolist():
                        cur, _, _ = retain_issue_original(
                            cur, iid, audit, reason_note=f"Kept all rows in {grp_id}", cell_corrections=cell_corr
                        )
                    st.session_state["issues_df"] = cur
                    st.session_state["cell_corrections"] = cell_corr
                    sync_after_issue_update(re_detect=False)
                    st.success("Kept all records and marked this group reviewed.")
                    st.rerun()

                with d2:
                    chk = st.checkbox(
                        f"Confirm removing {len(to_delete)} selected duplicate row(s)",
                        key=f"gc_dup_chk_{grp_id}",
                    )
                    if st.button(
                        "Delete Selected Duplicates",
                        disabled=len(to_delete) == 0 or not chk,
                        use_container_width=True,
                        key=f"gc_dup_del_{grp_id}",
                    ):
                        push_undo_snapshot(f"Remove duplicates {grp_id}")
                        new_df, new_issues, ok, _ = delete_selected_rows(
                            work_df,
                            issues_df,
                            to_delete,
                            confirmed=chk,
                            audit_logger=audit,
                            reason=f"User confirmed duplicate cleanup in {grp_id}",
                        )
                        if ok:
                            st.session_state["working_df"] = new_df
                            st.session_state["issues_df"] = new_issues
                            sync_after_issue_update(re_detect=True)
                            st.warning(f"Removed {len(to_delete)} duplicate row(s).")
                            st.rerun()

    # TAB 4: BULK SAFE APPROVALS
    with tab_batch:
        sugg_rows = (
            filtered[filtered["suggested_value"].notna() & (filtered["column"] != "[ROW]")]
            if not filtered.empty
            else filtered
        )
        if sugg_rows.empty:
            st.info("No suggested fixes are available in your current filter.")
        else:
            opts = {
                r.issue_id: f"Row {int(r.row_id) + 1 if isinstance(r.row_id, (int, float)) else r.row_id} · {r.column}: '{r.display_value}' → '{r.suggested_value}'"
                for r in sugg_rows.itertuples(index=False)
            }
            chosen = st.multiselect(
                "Select suggestions you want to approve together",
                options=list(opts.keys()),
                default=list(opts.keys()),
                format_func=lambda k: opts[k],
                key="gc_bulk_sel",
            )
            if st.button(
                f"Apply {len(chosen)} Approved Suggestion(s)",
                type="primary",
                disabled=len(chosen) == 0,
                key="gc_bulk_apply",
            ):
                push_undo_snapshot(f"Approve {len(chosen)} suggestions")
                new_df, new_issues, applied, msg = bulk_accept_suggestions(
                    work_df,
                    issues_df,
                    chosen,
                    audit,
                    cell_corrections=cell_corr,
                    original_df=orig_df,
                )
                if applied > 0:
                    st.session_state["working_df"] = new_df
                    st.session_state["issues_df"] = new_issues
                    st.session_state["cell_corrections"] = cell_corr
                    sync_after_issue_update(re_detect=True)
                    st.success(msg)
                    st.rerun()


def render_advanced_details_step2() -> None:
    """Optional expandable section for column statistics, business rules, and batch tools."""
    work_df: pd.DataFrame = st.session_state["working_df"]
    work_p = st.session_state["work_profile"]
    work_q = st.session_state["work_quality"]
    audit = st.session_state["audit_logger"]

    with st.expander("Advanced Details & Batch Cleaning Tools (Optional)", expanded=False):
        t_prof, t_score, t_tools = st.tabs(
            ["Column Statistics & Charts", "Quality Score Breakdown", "Batch Cleaning Tools"]
        )

        with t_prof:
            if work_p and not work_p["columns_df"].empty:
                st.dataframe(work_p["columns_df"], use_container_width=True, hide_index=True)
                sel_col = st.selectbox("Inspect column chart", work_p["columns_df"]["column"].tolist(), key="adv_col_dist")
                dist = work_p["distributions"].get(sel_col, {"type": "empty"})
                if dist["type"] == "numeric":
                    fig = px.histogram(x=dist["values"], nbins=20, color_discrete_sequence=[PALETTE["accent_primary"]])
                    fig.update_layout(xaxis_title=sel_col, yaxis_title="Count", showlegend=False)
                    st.plotly_chart(style_plotly_light(fig, f"Distribution: {sel_col}", height=300), use_container_width=True)
                elif dist["type"] == "categorical":
                    fig = go.Figure(
                        go.Bar(x=dist["counts"][::-1], y=dist["labels"][::-1], orientation="h", marker_color=PALETTE["accent_secondary"])
                    )
                    st.plotly_chart(style_plotly_light(fig, f"Top Entries: {sel_col}", height=300), use_container_width=True)

        with t_score:
            dims = work_q["dimensions"]
            d1, d2, d3, d4, d5 = st.columns(5)
            d1.metric("Overall Score", f"{work_q['overall_score']:.1f} / 100")
            d2.metric("Completeness (30%)", f"{dims['Completeness']:.1f}")
            d3.metric("Uniqueness (20%)", f"{dims['Uniqueness']:.1f}")
            d4.metric("Validity (30%)", f"{dims['Validity']:.1f}")
            d5.metric("Consistency (20%)", f"{dims['Consistency']:.1f}")
            st.caption(work_q["formula_explanation"])

            sel_non_neg = st.multiselect(
                "Columns that should never be negative",
                options=list(work_df.columns),
                default=[c for c in st.session_state.get("non_negative_cols", []) if c in work_df.columns],
                key="adv_non_neg",
            )
            z_thresh = st.slider("Outlier sensitivity (Z-score)", 2.0, 4.5, float(st.session_state.get("z_threshold", 3.0)), 0.25, key="adv_z")
            if st.button("Update Detection Rules", key="adv_rerun"):
                st.session_state["non_negative_cols"] = sel_non_neg
                st.session_state["z_threshold"] = z_thresh
                refresh_working_analysis(preserve_review_decisions=True)
                st.success("Rules updated.")
                st.rerun()

        with t_tools:
            tool = st.selectbox(
                "Choose a batch tool",
                ["Fill Empty Cells", "Standardize Text Case", "Convert Column Type", "Find & Replace"],
                key="adv_batch_tool",
            )
            if tool == "Fill Empty Cells":
                cols = st.multiselect("Columns", list(work_df.columns), key="adv_fill_cols")
                strat = st.selectbox("Strategy", ["median", "mean", "mode", "custom"], key="adv_fill_strat")
                cval = st.text_input("Custom value", key="adv_fill_cust") if strat == "custom" else None
                _, prev = preview_or_fill_missing(work_df, cols, strategy=strat, custom_value=cval, apply=False)
                st.info(prev["message"])
                if st.button("Apply Fill", disabled=prev["affected_cells"] == 0, key="adv_fill_btn"):
                    push_undo_snapshot("Batch Fill Missing")
                    new_df, res = preview_or_fill_missing(work_df, cols, strategy=strat, custom_value=cval, apply=True, audit_logger=audit)
                    if res["success"]:
                        _record_batch_df_changes(work_df, new_df, cols, "Missing Value", f"Fill Missing ({strat})")
                        st.session_state["working_df"] = new_df
                        refresh_working_analysis(preserve_review_decisions=True)
                        st.success(res["message"])
                        st.rerun()

            elif tool == "Standardize Text Case":
                tcols = [c for c in work_df.columns if work_df[c].dtype == object or pd.api.types.is_string_dtype(work_df[c])]
                cols = st.multiselect("Text columns", tcols, key="adv_case_cols")
                cmode = st.selectbox("Case", ["title", "lower", "upper", "sentence"], key="adv_case_mode")
                _, prev = preview_or_standardize_case(work_df, cols, case_mode=cmode, apply=False)
                st.info(prev["message"])
                if st.button("Apply Case Format", disabled=prev["affected_cells"] == 0, key="adv_case_btn"):
                    push_undo_snapshot(f"Case ({cmode})")
                    new_df, res = preview_or_standardize_case(work_df, cols, case_mode=cmode, apply=True, audit_logger=audit)
                    if res["success"]:
                        _record_batch_df_changes(work_df, new_df, cols, "Inconsistent Category", f"Standardize Case ({cmode})")
                        st.session_state["working_df"] = new_df
                        refresh_working_analysis(preserve_review_decisions=True)
                        st.success(res["message"])
                        st.rerun()

            elif tool == "Convert Column Type":
                col = st.selectbox("Column", list(work_df.columns), key="adv_conv_col")
                ttype = st.selectbox("Target type", ["float", "int", "datetime", "boolean", "string"], key="adv_conv_type")
                _, prev = preview_or_convert_type(work_df, col, ttype, on_error="report_only", apply=False)
                if prev.get("failed_count", 0) > 0:
                    st.warning(f"{prev['failed_count']} cell(s) cannot be converted cleanly. Fix them in Guided Cure or allow clearing failed values.")
                    st.dataframe(prev["failed_df"], use_container_width=True, hide_index=True)
                    allow = st.checkbox("Clear failed values to empty instead of canceling", key="adv_conv_allow")
                else:
                    st.success(prev["message"])
                    allow = True
                if st.button("Convert Type", disabled=(prev.get("failed_count", 0) > 0 and not allow), key="adv_conv_btn"):
                    push_undo_snapshot(f"Convert {col} -> {ttype}")
                    new_df, res = preview_or_convert_type(
                        work_df, col, ttype, on_error="coerce_null" if allow else "report_only", apply=True, confirmed=allow, audit_logger=audit
                    )
                    if res["success"]:
                        _record_batch_df_changes(work_df, new_df, [col], "Data Type Inconsistency", f"Convert Type ({ttype})")
                        st.session_state["working_df"] = new_df
                        refresh_working_analysis(preserve_review_decisions=True)
                        st.success(res["message"])
                        st.rerun()

            elif tool == "Find & Replace":
                cols = st.multiselect("Columns", list(work_df.columns), key="adv_rep_cols")
                fval = st.text_input("Find text", key="adv_rep_find")
                rval = st.text_input("Replace with", key="adv_rep_new")
                _, prev = preview_or_custom_replace(work_df, cols, fval, rval, apply=False)
                st.info(prev["message"])
                if st.button("Replace Matches", disabled=prev["affected_cells"] == 0, key="adv_rep_btn"):
                    push_undo_snapshot("Find & Replace")
                    new_df, res = preview_or_custom_replace(work_df, cols, fval, rval, apply=True, audit_logger=audit)
                    if res["success"]:
                        _record_batch_df_changes(work_df, new_df, cols, "Custom Replacement", "Custom Replace")
                        st.session_state["working_df"] = new_df
                        refresh_working_analysis(preserve_review_decisions=True)
                        st.success(res["message"])
                        st.rerun()

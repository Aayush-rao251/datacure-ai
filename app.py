"""DataCure AI — Clean, guided Streamlit entrypoint with compact top navigation."""

from __future__ import annotations

import streamlit as st

from pages import home, how_it_works, sample_demo
from src.ui_components import PALETTE, init_session_state, inject_custom_css

st.set_page_config(
    page_title="DataCure AI — Upload. Fix. Download.",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TOP_PAGES = {
    "Home": home.render,
    "How It Works": how_it_works.render,
    "Sample Demo": sample_demo.render,
}


def _render_top_navbar() -> None:
    """Render the clean SaaS brand header and 3-item top navigation."""
    st.markdown(
        f"""
        <div class="dc-brand-bar" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div>
                <span style="font-size:1.35rem; font-weight:800; color:{PALETTE['accent_primary']}; letter-spacing:-0.02em;">
                    DataCure AI
                </span>
                <span style="font-size:0.9rem; color:{PALETTE['text_secondary']}; margin-left:10px;">
                    Upload. Fix. Download. Your data, made cleaner.
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_cols = st.columns([0.9, 1.3, 1.3, 2.5])
    current = st.session_state.get("top_nav", "Home")
    for idx, label in enumerate(TOP_PAGES.keys()):
        btn_type = "primary" if current == label else "secondary"
        if nav_cols[idx].button(label, type=btn_type, use_container_width=True, key=f"topnav_{label}"):
            st.session_state["top_nav"] = label
            st.rerun()

    # Compact active dataset status pill when a file is loaded
    if st.session_state.get("dataset_loaded"):
        meta = st.session_state.get("dataset_meta", {})
        work_df = st.session_state.get("working_df")
        step = st.session_state.get("workflow_step", 1)
        step_text = {1: "Step 1: Ready to Analyze", 2: "Step 2: Find & Fix Issues", 3: "Step 3: Final Cured Data"}.get(step, "Active")
        nav_cols[3].markdown(
            f"""
            <div style="text-align:right; padding-top:6px; font-size:0.86rem; color:{PALETTE['text_secondary']};">
                File: <strong style="color:{PALETTE['text_primary']};">{meta.get('filename', 'dataset.csv')}</strong>
                ({len(work_df):,} rows) · <span style="color:{PALETTE['accent_primary']}; font-weight:600;">{step_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """Initialize state, apply light SaaS styling, render top navigation and active page."""
    init_session_state()
    inject_custom_css()
    _render_top_navbar()

    active_page = st.session_state.get("top_nav", "Home")
    render_fn = TOP_PAGES.get(active_page, home.render)
    render_fn()


if __name__ == "__main__":
    main()

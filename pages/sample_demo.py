"""Sample Demo page: guided zero-upload walkthrough using the built-in sample dataset."""

from __future__ import annotations

import streamlit as st

from src.ui_components import PALETTE, stage_uploaded_dataset
from src.utils import load_sample_dataset


def render() -> None:
    """Render the guided Sample Demo experience for first-time users."""
    st.markdown(
        f"""
        <div class="dc-hero" style="padding: 28px 30px;">
            <h1 class="dc-hero-title" style="font-size: 2rem;">Try DataCure AI with Sample Data</h1>
            <p class="dc-hero-sub">
                No spreadsheet handy? Load our built-in customer dataset (53 realistic customer records) to see how
                DataCure AI detects real-world errors, runs Quick Cure safely, and guides your manual review.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.4, 1])
    with c1:
        st.markdown(
            f"""
            <div class="dc-card">
                <h3 style="margin-top:0; color:{PALETTE['text_primary']};">What You Will Discover in the Sample File</h3>
                <ul style="color:{PALETTE['text_secondary']}; line-height:1.7; font-size:0.94rem;">
                    <li><strong style="color:{PALETTE['text_primary']};">Extra spaces & blank entries:</strong> Names like <code>"  Bob Smith "</code> and space-only cells.</li>
                    <li><strong style="color:{PALETTE['text_primary']};">Inconsistent spellings:</strong> Mixed gender labels (<code>Male</code>, <code>male</code>, <code>M</code>, <code>F</code>) and countries (<code>USA</code>, <code>usa</code>, <code>U.S.A.</code>).</li>
                    <li><strong style="color:{PALETTE['text_primary']};">Invalid entries:</strong> Malformed emails (<code>david.brown@@example.com</code>), unreadable dates (<code>2024-13-45</code>), and negative age (<code>-5</code>).</li>
                    <li><strong style="color:{PALETTE['text_primary']};">Duplicate records:</strong> Both an exact repeat row and a near-duplicate customer entry.</li>
                    <li><strong style="color:{PALETTE['text_primary']};">Unusual outliers & placeholders:</strong> Spend of <code>$48,500</code>, currency strings like <code>"$1,450.00"</code>, and <code>"TBD"</code> / <code>"N/A"</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="dc-card" style="border-top: 3px solid {PALETTE['accent_primary']};">
                <h3 style="margin-top:0; color:{PALETTE['text_primary']};">Guided 2-Minute Walkthrough</h3>
                <ol style="color:{PALETTE['text_secondary']}; line-height:1.65; font-size:0.92rem; padding-left: 18px;">
                    <li>Click <strong>Start Sample Demo</strong> below to load and scan the sample file.</li>
                    <li>Inspect the plain-language summary in <strong>Step 2</strong>.</li>
                    <li>Click <strong>Quick Cure — Fix Safe Issues</strong> to watch safe fixes apply automatically without deleting rows.</li>
                    <li>Open <strong>Review & Fix Issues Myself</strong> to compare duplicates or edit an email.</li>
                    <li>Click <strong>Continue to Step 3</strong> to preview and download your cleaned CSV.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Start Sample Demo (Load & Analyze)", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading sample dataset and scanning for data issues..."):
                    df, meta = load_sample_dataset()
                    stage_uploaded_dataset(df, meta, auto_analyze=True)
                    st.session_state["last_uploaded_sig"] = "SAMPLE_DEMO"
                    st.session_state["top_nav"] = "Home"
                st.rerun()
            except Exception as exc:
                st.error(f"Could not start sample demo: {exc}")

        if st.button("Load Sample at Step 1 (Preview Before Analyzing)", use_container_width=True):
            try:
                df, meta = load_sample_dataset()
                stage_uploaded_dataset(df, meta, auto_analyze=False)
                st.session_state["last_uploaded_sig"] = "SAMPLE_DEMO_STEP1"
                st.session_state["top_nav"] = "Home"
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load sample dataset: {exc}")

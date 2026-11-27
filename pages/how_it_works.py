"""How It Works page: clear, non-technical guide to DataCure AI's 3-step workflow and safety rules."""

from __future__ import annotations

import streamlit as st

from src.ui_components import PALETTE, badge_html


def render() -> None:
    """Render the plain-language How It Works guide."""
    st.markdown(
        f"""
        <div class="dc-hero" style="padding: 28px 30px;">
            <h1 class="dc-hero-title" style="font-size: 2rem;">How DataCure AI Works</h1>
            <p class="dc-hero-sub">
                Designed for anyone who works with spreadsheets — no coding, formulas, or data science background needed.
                Every step keeps your original file safe while helping you spot and fix problems clearly.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="dc-card" style="border-top: 3px solid {PALETTE['accent_primary']}; height: 100%;">
                <div class="dc-metric-label">Step 1</div>
                <h3 style="margin: 4px 0 8px 0; color:{PALETTE['text_primary']};">Upload Your File</h3>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.93rem;">
                    Drag and drop any CSV spreadsheet (up to 50 MB). DataCure reads common file encodings and delimiters
                    automatically without saving your file on disk.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="dc-card" style="border-top: 3px solid {PALETTE['accent_secondary']}; height: 100%;">
                <div class="dc-metric-label">Step 2</div>
                <h3 style="margin: 4px 0 8px 0; color:{PALETTE['text_primary']};">Find & Fix Issues</h3>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.93rem;">
                    Choose <strong>Quick Cure</strong> to automatically fix safe spacing and formatting issues, or use
                    <strong>Guided Cure</strong> to review highlighted rows and decide what to fix, keep, or remove.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="dc-card" style="border-top: 3px solid {PALETTE['success']}; height: 100%;">
                <div class="dc-metric-label">Step 3</div>
                <h3 style="margin: 4px 0 8px 0; color:{PALETTE['text_primary']};">Download Clean Data</h3>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.93rem;">
                    Inspect your before-and-after results, download your final cleaned CSV, and optionally grab a list of any
                    records that still need attention.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Quick Cure vs. Guided Cure")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"""
            <div class="dc-card">
                <h4 style="margin-top:0; color:{PALETTE['accent_primary']};">Mode A: Quick Cure — Fix Safe Issues</h4>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.92rem;">
                    Best when you want fast, risk-free cleanup first:
                </p>
                <ul style="color:{PALETTE['text_primary']}; font-size:0.9rem; line-height:1.6;">
                    <li>Removes accidental extra spaces around text</li>
                    <li>Cleans space-only cells into proper blank cells (never fills with 0)</li>
                    <li>Standardizes obvious spelling/case variants (like <code>male</code> → <code>Male</code>)</li>
                    <li>Cleans unambiguous date & currency formatting</li>
                    <li><strong>Never deletes rows</strong> and <strong>never guesses</strong> uncertain values</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f"""
            <div class="dc-card">
                <h4 style="margin-top:0; color:{PALETTE['accent_secondary']};">Mode B: Guided Cure — Review & Fix Myself</h4>
                <p style="color:{PALETTE['text_secondary']}; font-size:0.92rem;">
                    Best for important judgment calls where context matters:
                </p>
                <ul style="color:{PALETTE['text_primary']}; font-size:0.9rem; line-height:1.6;">
                    <li>Fill empty cells manually or use a suggested typical value</li>
                    <li>Compare exact and possible duplicate rows side by side</li>
                    <li>Inspect unusual high/low numbers and keep real VIP records</li>
                    <li>Fix invalid emails, unreadable dates, or negative numbers</li>
                    <li>Undo any change or reset to the original file at any time</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Understanding Color Indicators")
    st.markdown(
        f"""
        <div class="dc-card">
            <div style="display:flex; flex-wrap:wrap; gap:18px; align-items:center;">
                <span>{badge_html('Needs Review')} &nbsp;<span style="color:{PALETTE['text_secondary']}; font-size:0.9rem;">Missing, unusual, or unclear entry to check</span></span>
                <span>{badge_html('Critical Issue')} &nbsp;<span style="color:{PALETTE['text_secondary']}; font-size:0.9rem;">Invalid email, unreadable date, or impossible number</span></span>
                <span>{badge_html('Duplicate')} &nbsp;<span style="color:{PALETTE['text_secondary']}; font-size:0.9rem;">Exact or closely matching row</span></span>
                <span>{badge_html('Verified')} &nbsp;<span style="color:{PALETTE['text_secondary']}; font-size:0.9rem;">Fixed or reviewed and approved by you</span></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.1, 1.1, 2])
    if cta1.button("Go to Home & Upload File", type="primary", use_container_width=True):
        st.session_state["top_nav"] = "Home"
        st.rerun()
    if cta2.button("Try the Sample Demo", use_container_width=True):
        st.session_state["top_nav"] = "Sample Demo"
        st.rerun()

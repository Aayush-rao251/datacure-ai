"""Streamlit AppTest end-to-end tests for the redesigned 3-step guided DataCure AI UX."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_full_guided_workflow_navigation_and_state_preservation():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    assert at.session_state["dataset_loaded"] is False

    # Visit How It Works & Sample Demo with no dataset loaded (must not crash)
    at.button(key="topnav_How It Works").click().run()
    assert not at.exception
    at.button(key="topnav_Sample Demo").click().run()
    assert not at.exception

    # Back to Home and Load Sample Dataset -> lands in STEP 1 (Upload Summary)
    at.button(key="topnav_Home").click().run()
    assert not at.exception
    at.button(key="home_load_sample").click().run()
    assert not at.exception
    assert at.session_state["dataset_loaded"] is True
    assert at.session_state["workflow_step"] == 1
    assert at.session_state["analysis_complete"] is False

    orig_snapshot = at.session_state["original_df"].copy(deep=True)

    # Click "Analyze My Data" -> advances to STEP 2
    at.button(key="step1_analyze").click().run()
    assert not at.exception
    assert at.session_state["workflow_step"] == 2
    assert at.session_state["analysis_complete"] is True
    initial_issue_count = len(at.session_state["issues_df"])
    assert initial_issue_count > 0

    # Run Quick Cure -> safely fixes formatting, tracks cell_corrections, keeps GREEN cells in cell_status_map
    at.button(key="btn_quick_cure").click().run()
    assert not at.exception
    assert len(at.session_state["working_df"]) == len(orig_snapshot)
    assert at.session_state["quick_cure_summary"]["cells_corrected"] > 0
    assert any(v == "Corrected" for v in at.session_state["cell_status_map"].values())
    assert any(v in ("Needs Review", "Critical Issue") for v in at.session_state["cell_status_map"].values())

    # Open Guided Cure mode
    at.button(key="btn_guided_cure").click().run()
    assert not at.exception
    assert at.session_state["active_cure_mode"] == "guided_cure"

    # Navigate to How It Works and back to Home -> state MUST be preserved
    at.button(key="topnav_How It Works").click().run()
    assert not at.exception
    at.button(key="topnav_Home").click().run()
    assert not at.exception
    assert at.session_state["workflow_step"] == 2
    assert at.session_state["quick_cure_summary"] is not None

    # Advance to STEP 3 -> Final Cured Data screen and exercise all Step 3 record filters
    at.button(key="s2_to_step3").click().run()
    assert not at.exception
    assert at.session_state["workflow_step"] == 3

    for f_label in ["Corrected records", "Needs review", "Critical issues", "Duplicates", "All records"]:
        at.radio(key="s3_preview_filter").set_value(f_label).run()
        assert not at.exception, f"Step 3 filter '{f_label}' failed: {at.exception}"

    # Test Undo from Step 3 -> restores prior state cleanly
    at.button(key="s3_undo").click().run()
    assert not at.exception

    # Original dataset remains completely untouched
    pd.testing.assert_frame_equal(at.session_state["original_df"], orig_snapshot)

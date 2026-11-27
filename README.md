# DataCure AI — Upload. Fix. Download. Your data, made cleaner.

**DataCure AI** is a clean, guided Python & Streamlit data quality platform built for students, small business owners, office teams, researchers, and data analysts.

Instead of exposing a confusing technical dashboard or silently overwriting raw records, DataCure AI walks users through a clear **3-step workflow** grounded in the principle **Preserve First, Clean Second**:

1. **STEP 1 — Upload Data:** Drag and drop a CSV spreadsheet (up to 50 MB) or load the built-in sample dataset, verify its rows and columns, and start analysis when ready.
2. **STEP 2 — Find & Fix Issues:** View issues in plain language with clear color indicators, then choose **Quick Cure** (safe automated formatting fixes) or **Guided Cure** (human-controlled review, editing, duplicate comparison, and confirmed removal).
3. **STEP 3 — Download Clean Data:** Inspect an honest before-and-after summary, preview the final cleaned spreadsheet, and download the final cleaned CSV plus review and audit exports.

---

## Visual & UX Design

- **Light SaaS Theme:** Main background `#F5F7FA`, clean white surfaces `#FFFFFF`, slate typography (`#1E293B` / `#64748B`), teal primary accent (`#0D9488`), blue secondary accent (`#2563EB`), and semantic status badges (`#F59E0B` Yellow, `#DC2626` Red, `#2563EB` Blue, `#16A34A` Green).
- **Simple Top Navigation:** `Home`, `How It Works`, and `Sample Demo`.
- **Plain-Language Diagnostics:** Technical anomalies (nulls, whitespace, mixed categories, IQR/Z-score outliers, near-duplicates) are translated into understandable descriptions explaining *what is wrong*, *where it was found*, *why it matters*, and *whether it can be auto-fixed safely*.

---

## Core Capabilities

- **Quick Cure (Mode A — Automated & Safe):**
  - Trims leading/trailing spaces and cleans space-only cells into proper blank cells (never fills missing values with `0`).
  - Standardizes unambiguous equivalent category labels (e.g., `male`/`M` → `Male`, `usa` → `United States`, `active` → `Active`).
  - Normalizes unambiguous date formats and clean currency-wrapped numbers.
  - Never deletes rows, never removes duplicates silently, never guesses ambiguous dates (`04/05/2024`), and never alters outliers.
- **Guided Cure (Mode B — Review & Fix Myself):**
  - Light-themed Pandas Styler preview highlighting cells in Yellow, Red, Blue, and Green.
  - One-by-one record editor with manual correction, suggested values (mean/median/mode for missing values without forcing), Keep Original, Mark as Reviewed, Flag for Later, and Delete Selected (requires explicit confirmation).
  - Side-by-side Duplicate Comparator for exact and near-duplicate records.
  - Optional **Advanced Details & Batch Cleaning Tools** expander for column profiling statistics, quality score breakdown, business-rule configuration, case standardization, find & replace, and type conversion with explicit failure reporting.
- **Data Safety & Exports:**
  - Original dataset stays completely immutable in memory.
  - Undo recent operations, Reset to Original, and Start New Analysis confirmation when unsaved work exists.
  - Export Final Cleaned CSV, Original CSV, Records Requiring Review CSV (with `Issue_Status`, `Issue_Type`, `Issue_Reason`, `Review_Status`, `Suggested_Correction`), Cleaning Report (Markdown), and Audit History (CSV).

---

## Technology Stack

- Python 3.10+
- Streamlit
- Pandas & NumPy
- Plotly
- Scikit-learn (`TfidfVectorizer` + cosine similarity for near-duplicate matching)
- Pytest

No external paid APIs, API keys, or external LLMs are required.

---

## Project Architecture

```text
datacure-ai/
├── app.py                        # Main Streamlit entrypoint & top navigation
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml               # Light SaaS theme & upload limits
├── pages/
│   ├── __init__.py
│   ├── home.py                   # Landing + 3-step guided workflow
│   ├── guided_review.py          # Guided Cure review workspace & Advanced Details
│   ├── how_it_works.py           # Non-technical product guide
│   └── sample_demo.py            # Guided zero-upload sample walkthrough
├── src/
│   ├── __init__.py
│   ├── utils.py                  # Safe CSV ingestion, parsing & semantic inference
│   ├── profiler.py               # Dataset & column profiling + distributions
│   ├── issue_detector.py         # 12 explainable data quality detectors
│   ├── quality_engine.py         # 0–100 explainable quality scoring engine
│   ├── quick_cure.py             # Safe, predictable Quick Cure automation engine
│   ├── plain_language.py         # Plain-English issue & status translations
│   ├── review_engine.py          # Human review actions, Styler & confirmation checks
│   ├── cleaning_engine.py        # Preview-first batch cleaning & type failure reporting
│   ├── audit_logger.py           # Timestamped audit trail & outcome metrics
│   ├── report_generator.py       # Before/after comparison & report/CSV exporters
│   └── ui_components.py          # Light SaaS styling, 3-step tracker & session state
├── sample_data/
│   └── sample_dataset.csv
└── tests/
    ├── __init__.py
    ├── test_app_health.py
    ├── test_quick_cure.py
    ├── test_profiler.py
    ├── test_quality_engine.py
    ├── test_issue_detector.py
    ├── test_cleaning_engine.py
    └── test_review_engine.py
```

---

## Installation & Running Locally

```powershell
cd datacure-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## Running Tests

```powershell
pytest -v
```

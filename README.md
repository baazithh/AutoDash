# AutoDash

Turn any messy data file into a clean dataset and a ready-made dashboard in seconds.

Upload a CSV, Excel, JSON, TXT, or a PDF containing tables. AutoDash fixes the
problems, shows you exactly what it changed, and builds a dashboard you can
reshape by chatting with Claude.

## Features
- **Automatic cleaning pipeline**: detects misplaced headers, standardizes column
  names, converts placeholders (N/A, -, ?) to real missing values, parses
  currencies and mixed date formats, unifies inconsistent labels, removes
  duplicates, and fills or drops gaps
- **Transparent**: every change is logged, with a before/after view
- **Auto-generated dashboard**: KPI cards, bar, line, pie, scatter, histogram,
  box, and correlation charts
- **AI chat (optional)**: ask Claude to add or change charts. Only column names
  and 5 sample rows are sent, never your full file. Claude returns a chart
  plan, never code
- **Export**: download the cleaned data as CSV and a full PDF report
- **Works offline**: without an API key, built-in rules choose the charts

## Quick start
    pip install -r requirements.txt
    streamlit run app.py

Set `ANTHROPIC_API_KEY` to enable the AI features.

## Tech stack
Python, Streamlit, pandas, Plotly, matplotlib, ReportLab, pdfplumber, Gemini API

**Live demo:** https://autodaash.streamlit.app
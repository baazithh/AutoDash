
import hashlib
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import charts as ch
import theme
from cleaning import clean_dataframe
from loaders import load_file, make_sample_csv
from report import build_pdf


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="AutoDash",
    page_icon=str(BASE_DIR / "favicon.png"),
    layout="wide",
)

theme.inject()


# ============================================================
# APP SETTINGS
# ============================================================

MISSING = {
    "auto": "Auto-fill (median / 'Unknown')",
    "drop_rows": "Drop rows with gaps",
    "keep": "Leave as is",
}

OUTLIERS = {
    "flag": "Report only",
    "cap": "Cap extreme values",
    "off": "Ignore",
}

PAGES = {
    "Dashboard": ":material/dashboard:  Dashboard",
    "Cleaning": ":material/cleaning_services:  Cleaning",
    "Data": ":material/table_rows:  Data",
    "Chat": ":material/chat_bubble:  Chat",
}

HEADINGS = {
    "Dashboard": "Clean, explore, and share your data with ease.",
    "Cleaning": "Every change the pipeline made, step by step.",
    "Data": "Browse and search the cleaned dataset.",
    "Chat": "Ask Gemini to reshape your dashboard.",
}

CHART_CFG = {
    "displayModeBar": False,
}


# ============================================================
# SETTINGS HELPERS
# ============================================================

def get_secret(name, default=""):
    """Read a setting from Streamlit secrets or environment variables."""

    try:
        value = st.secrets.get(name, None)
        if value:
            return value
    except Exception:
        pass

    return os.getenv(name, default)


# ============================================================
# CACHED FUNCTIONS
# ============================================================

@st.cache_data(show_spinner="Reading file...")
def _load(name, data):
    return load_file(name, data)


@st.cache_data(show_spinner="Cleaning data...")
def _clean(df, missing, outliers, dedupe, max_missing):
    return clean_dataframe(
        df,
        missing,
        outliers,
        dedupe,
        max_missing,
    )


@st.cache_data(show_spinner="Building PDF...")
def _pdf(df, log, stats, plan, title, max_rows):
    return build_pdf(
        df,
        log,
        stats,
        plan,
        title,
        max_rows,
    )


# ============================================================
# CALLBACKS
# ============================================================

def _pick_sample():
    st.session_state["src"] = "sample"


def _pick_upload():
    st.session_state["src"] = "upload"


def _search():
    if st.session_state.get("search"):
        st.session_state["page"] = "Data"


# ============================================================
# CHART RENDERING
# ============================================================

def draw(spec, df, key, height=330):
    try:
        data = ch.prepare(df, spec)

        fig = ch.render_plotly(
            data,
            spec,
            height=height,
        )

        st.plotly_chart(
            fig,
            key=key,
            config=CHART_CFG,
        )

    except Exception as e:
        st.warning(f"Could not draw this chart: {e}")


# ============================================================
# SIDEBAR
# ============================================================

st.session_state.setdefault("page", "Dashboard")

with st.sidebar:

    # AutoDash logo and title
    logo_col, title_col = st.columns(
        [1, 3],
        vertical_alignment="center",
    )

    with logo_col:
        st.image(
            str(BASE_DIR / "favicon.png"),
            width=48,
        )

    with title_col:
        st.markdown(
            """
            <div style="
                color:#006400;
                font-size:22px;
                font-weight:800;
                letter-spacing:-0.5px;
            ">AutoDash</div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        theme.side_label("Menu"),
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Menu",
        list(PAGES),
        format_func=PAGES.get,
        key="page",
        label_visibility="collapsed",
    )

    st.markdown(
        theme.side_label("General"),
        unsafe_allow_html=True,
    )

    with st.expander(":material/settings:  Settings"):

        api_key = st.text_input(
            "Google Gemini API key (optional)",
            type="password",
            value=get_secret("GEMINI_API_KEY"),
            help=(
                "Enables AI-designed charts and dashboard chat. "
                "Only column names, types and 5 sample rows are sent "
                "to Gemini, never the full dataset."
            ),
        )

        model = st.text_input(
            "Gemini model",
            value=get_secret(
                "GEMINI_MODEL",
                "gemini-3.5-flash-lite",
            ),
            help="The Gemini model used for chart planning and chat.",
        )

        missing = st.selectbox(
            "Missing values",
            list(MISSING),
            format_func=MISSING.get,
        )

        outliers = st.selectbox(
            "Outliers",
            list(OUTLIERS),
            format_func=OUTLIERS.get,
        )

        dedupe = st.checkbox(
            "Remove duplicate rows",
            value=True,
        )

        max_missing = st.slider(
            "Drop columns with more than X% missing",
            30,
            100,
            60,
        ) / 100

        pdf_rows = st.number_input(
            "Rows to include in PDF",
            10,
            1000,
            100,
            step=10,
        )

    with st.expander(":material/help:  Help"):

        st.markdown(
            "Upload a file, or try the sample. Cleaning runs automatically. "
            "Use **Cleaning** to see every change, and **Chat** to reshape "
            "the charts using Gemini."
        )

    st.markdown(
        "<div style='height:28px'></div>",
        unsafe_allow_html=True,
    )

    with st.container(key="card_promo"):

        st.markdown(
            "<div class='promo-t'>Try the sample data</div>"
            "<div class='promo-s'>See the pipeline fix a deliberately messy sales file.</div>",
            unsafe_allow_html=True,
        )

        st.button(
            "Use sample data",
            on_click=_pick_sample,
            key="sample_side",
        )


# ============================================================
# TOP BAR
# ============================================================

top = st.columns(
    [6, 1.2, 2.8],
    vertical_alignment="center",
)

top[0].text_input(
    "Search",
    placeholder="Search your data",
    key="search",
    label_visibility="collapsed",
    on_change=_search,
)

icons_ph = top[1].empty()
profile_ph = top[2].empty()

head = st.columns(
    [4.2, 1.3, 1.3],
    vertical_alignment="bottom",
)

head[0].markdown(
    theme.page_title(
        page,
        HEADINGS[page],
    ),
    unsafe_allow_html=True,
)

with head[1].popover(":material/add:  Upload file"):

    up = st.file_uploader(
        "CSV, Excel, JSON, TXT, or PDF with tables",
        key="uploader",
        on_change=_pick_upload,
        type=[
            "csv",
            "tsv",
            "txt",
            "xlsx",
            "xls",
            "json",
            "pdf",
        ],
    )

head[2].button(
    "Use sample data",
    key="sample_top",
    on_click=_pick_sample,
)


# ============================================================
# FILE HANDLING
# ============================================================

src = st.session_state.get("src")

if src == "upload" and up:

    fname = up.name
    fbytes = up.getvalue()

elif src == "sample":

    fname = "sample_sales.csv"
    fbytes = make_sample_csv()

else:

    icons_ph.markdown(
        theme.top_icons(False),
        unsafe_allow_html=True,
    )

    st.markdown(
        theme.empty_state(),
        unsafe_allow_html=True,
    )

    st.stop()


try:

    tables = _load(
        fname,
        fbytes,
    )

except Exception as e:

    st.error(f"Could not read this file: {e}")
    st.stop()


if not tables:

    st.error(
        "No table-like data was found in this file. "
        "For PDFs, scanned pages need OCR first."
    )

    st.stop()


names = [
    n for n, _ in tables
]

choice = (
    st.selectbox("Table / sheet", names)
    if len(tables) > 1
    else names[0]
)

raw = dict(tables)[choice]


# ============================================================
# DATA CLEANING
# ============================================================

clean, log, stats = _clean(
    raw,
    missing,
    outliers,
    dedupe,
    max_missing,
)

if clean.empty:

    st.error(
        "Nothing usable is left after cleaning. "
        "Try 'Leave as is' for missing values."
    )

    st.stop()


# ============================================================
# GEMINI DASHBOARD PLANNING
# ============================================================

fhash = hashlib.sha256(fbytes).hexdigest()[:12]

key = (
    f"{fname}|{fhash}|{choice}|{missing}|"
    f"{outliers}|{dedupe}|{max_missing}"
)

if st.session_state.get("plan_key") != key:

    plan = ch.rule_based_plan(clean)

    st.session_state["plan_error"] = None

    if api_key:

        try:

            with st.spinner(
                "Gemini is designing your dashboard..."
            ):

                plan = ch.gemini_plan(
                    clean,
                    api_key,
                    model,
                )

        except Exception as e:

            st.session_state["plan_error"] = (
                f"AI planning failed ({e}). "
                "Showing automatic charts instead."
            )

    st.session_state.update(
        plan=plan,
        plan_key=key,
        messages=[],
    )


plan = st.session_state["plan"]
charts = plan["charts"]


# ============================================================
# DATA PROFILE AND STATUS
# ============================================================

kinds = {
    c: ch.column_kind(clean[c])
    for c in clean.columns
}

status = theme.column_status(
    clean,
    log,
)

icons_ph.markdown(
    theme.top_icons(
        any(
            v[0] == "review"
            for v in status.values()
        )
    ),
    unsafe_allow_html=True,
)

profile_ph.markdown(
    theme.profile(
        fname,
        len(clean),
        clean.shape[1],
    ),
    unsafe_allow_html=True,
)


# ============================================================
# DATA METRICS AND EXPORT PREPARATION
# ============================================================

comp_b = (
    1 - stats["missing_before"] /
    max(stats["cells_before"], 1)
)

comp_a = (
    1 - stats["missing_after"] /
    max(stats["cells_after"], 1)
)

csv_bytes = clean.to_csv(
    index=False,
).encode("utf-8-sig")

stem = fname.rsplit(".", 1)[0]


# ============================================================
# DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    if st.session_state.get("plan_error"):
        st.warning(st.session_state["plan_error"])

    fixed_gaps = max(
        stats["missing_before"] - stats["missing_after"],
        0,
    )

    k = st.columns(4)

    k[0].markdown(
        theme.kpi(
            "Total Rows",
            f"{stats['rows_after']:,}",
            f"{stats['rows_before']:,} rows in the raw file",
            True,
        ),
        unsafe_allow_html=True,
    )

    k[1].markdown(
        theme.kpi(
            "Columns",
            str(stats["cols_after"]),
            f"{stats['cols_before']} columns in the raw file",
        ),
        unsafe_allow_html=True,
    )

    k[2].markdown(
        theme.kpi(
            "Completeness",
            f"{comp_a:.1%}",
            f"Up from {comp_b:.1%} before cleaning",
        ),
        unsafe_allow_html=True,
    )

    gaps_label = (
        f"{fixed_gaps:,} gaps filled"
        if missing == "auto"
        else f"{fixed_gaps:,} gaps removed"
    )

    k[3].markdown(
        theme.kpi(
            "Duplicates Removed",
            str(stats["duplicates_removed"]),
            gaps_label,
        ),
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 1])

    with left:

        a1, a2 = st.columns([2, 1])

        with a1:

            with st.container(key="card_analytics"):

                if charts:

                    st.markdown(
                        theme.card_title(charts[0]["title"]),
                        unsafe_allow_html=True,
                    )

                    draw(
                        charts[0],
                        clean,
                        "main_chart",
                    )

                else:

                    st.markdown(
                        theme.card_title("Analytics"),
                        unsafe_allow_html=True,
                    )

                    st.info(
                        "No numeric or date columns to chart yet."
                    )

        with a2:

            with st.container(key="card_insight"):

                st.markdown(
                    theme.card_title("Insight"),
                    unsafe_allow_html=True,
                )

                headline = (
                    plan.get("summary") or ""
                ).split(". ")[0].strip()

                headline = (
                    headline[:120] + "..."
                    if len(headline) > 120
                    else headline
                )

                how = (
                    "Designed by Gemini"
                    if plan.get("source") == "ai"
                    else "Charts chosen by built-in rules"
                )

                st.markdown(
                    f"<div class='ins-h'>{theme.esc(headline)}</div>"
                    f"<div class='ins-s'>{len(charts)} charts. {how}.</div>",
                    unsafe_allow_html=True,
                )

                if api_key:

                    if st.button(
                        "Regenerate with AI",
                        type="primary",
                        key="regen",
                        icon=":material/auto_awesome:",
                    ):

                        try:

                            with st.spinner(
                                "Gemini is designing your dashboard..."
                            ):

                                st.session_state["plan"] = (
                                    ch.gemini_plan(
                                        clean,
                                        api_key,
                                        model,
                                    )
                                )

                            st.rerun()

                        except Exception as e:

                            st.error(
                                f"AI planning failed: {e}"
                            )

                else:

                    st.markdown(
                        "<div class='ins-s'>Add a Gemini API key "
                        "in Settings to let Gemini design this dashboard.</div>",
                        unsafe_allow_html=True,
                    )

        b1, b2 = st.columns([2, 1])

        with b1:

            with st.container(key="card_columns"):

                st.markdown(
                    theme.card_title(
                        "Columns",
                        f"{clean.shape[1]} total",
                    ),
                    unsafe_allow_html=True,
                )

                st.markdown(
                    theme.column_rows(clean, log, kinds),
                    unsafe_allow_html=True,
                )

        with b2:

            with st.container(key="card_gauge"):

                st.markdown(
                    theme.card_title("Data Completeness"),
                    unsafe_allow_html=True,
                )

                orig = min(comp_b, comp_a)

                st.markdown(
                    theme.gauge(
                        orig,
                        max(comp_a - orig, 0),
                        max(1 - comp_a, 0),
                        f"{comp_a:.0%}",
                        "Data complete",
                    ),
                    unsafe_allow_html=True,
                )

    with right:

        with st.container(key="card_steps"):

            st.markdown(
                theme.card_title(
                    "Cleaning Steps",
                    f"{len(log)}",
                ),
                unsafe_allow_html=True,
            )

            st.markdown(
                theme.step_rows(log, limit=7),
                unsafe_allow_html=True,
            )

        with st.container(key="card_export"):

            st.markdown(
                theme.card_title("Export"),
                unsafe_allow_html=True,
            )

            st.markdown(
                f"<div class='exp-big'>{len(clean):,} x {clean.shape[1]}</div>"
                "<div class='exp-sub'>Cleaned and ready to download</div>",
                unsafe_allow_html=True,
            )

            e1, e2 = st.columns(2)

            e1.download_button(
                "CSV",
                csv_bytes,
                file_name=f"cleaned_{stem}.csv",
                mime="text/csv",
                key="dl_csv",
                icon=":material/download:",
            )

            e2.download_button(
                "PDF",
                _pdf(
                    clean,
                    log,
                    stats,
                    plan,
                    f"Report: {fname}",
                    int(pdf_rows),
                ),
                file_name=f"report_{stem}.pdf",
                mime="application/pdf",
                key="dl_pdf",
                icon=":material/download:",
            )

    rest = charts[1:]

    if rest:

        st.markdown(
            "<div class='sec-title'>More insights</div>",
            unsafe_allow_html=True,
        )

        for r in range(0, len(rest), 3):

            cols = st.columns(3)

            for j, spec in enumerate(rest[r:r + 3]):

                with cols[j]:

                    with st.container(
                        key=f"card_chart_more_{r + j}"
                    ):

                        st.markdown(
                            theme.card_title(spec["title"]),
                            unsafe_allow_html=True,
                        )

                        draw(
                            spec,
                            clean,
                            f"more_{r + j}",
                            height=280,
                        )


# ============================================================
# CLEANING PAGE
# ============================================================

elif page == "Cleaning":

    c1, c2 = st.columns([1, 2])

    with c1:

        with st.container(key="card_steps"):

            st.markdown(
                theme.card_title(
                    "What the pipeline did",
                    f"{len(log)} steps",
                ),
                unsafe_allow_html=True,
            )

            st.markdown(
                theme.step_rows(log, limit=None),
                unsafe_allow_html=True,
            )

    with c2:

        with st.container(key="card_before"):

            st.markdown(
                theme.card_title(
                    "Before (raw)",
                    f"{len(raw):,} rows",
                ),
                unsafe_allow_html=True,
            )

            st.dataframe(
                raw.head(15),
                hide_index=True,
            )

            # TEMPORARY DEBUG SECTION
            with st.expander(
                "Debug: Inspect selected original transactions"
            ):

                id_col = next(
                    (
                        c for c in raw.columns
                        if str(c).strip().lower().replace(" ", "_")
                        == "transaction_id"
                    ),
                    None,
                )

                if id_col is None:

                    st.warning(
                        "transaction_id column was not found."
                    )

                else:

                    debug_ids = ["1001", "1003", "1041", "1061"]

                    debug_data = raw[
                        raw[id_col]
                        .astype(str)
                        .str.strip()
                        .str.replace(
                            r"\.0$",
                            "",
                            regex=True,
                        )
                        .isin(debug_ids)
                    ]

                    st.dataframe(
                        debug_data,
                        use_container_width=True,
                        hide_index=True,
                    )

                    if debug_data.empty:
                        st.warning(
                            "No matching transaction IDs were found."
                        )

        with st.container(key="card_after"):

            st.markdown(
                theme.card_title(
                    "After (cleaned)",
                    f"{len(clean):,} rows",
                ),
                unsafe_allow_html=True,
            )

            st.dataframe(
                clean.head(15),
                hide_index=True,
            )


# ============================================================
# DATA PAGE
# ============================================================

elif page == "Data":

    q = st.session_state.get(
        "search",
        "",
    ).strip()

    view = clean

    if q:

        hit = (
            clean.astype(str)
            .apply(
                lambda col: col.str.contains(
                    q,
                    case=False,
                    na=False,
                    regex=False,
                )
            )
            .any(axis=1)
        )

        view = clean[hit]

    with st.container(key="card_data"):

        st.markdown(
            theme.card_title(
                f"Matches for '{q}'" if q else "Cleaned data",
                f"{len(view):,} rows",
            ),
            unsafe_allow_html=True,
        )

        st.dataframe(
            view,
            hide_index=True,
        )

        st.download_button(
            "Download CSV",
            csv_bytes,
            file_name=f"cleaned_{stem}.csv",
            mime="text/csv",
            key="dl_csv_data",
            icon=":material/download:",
            type="primary",
        )


# ============================================================
# GEMINI CHAT PAGE
# ============================================================

else:

    with st.container(key="card_chat"):

        st.markdown(
            theme.card_title("Conversation"),
            unsafe_allow_html=True,
        )

        if not st.session_state["messages"]:

            st.caption(
                "Try: add a pie chart of products, or show revenue "
                "over time as a line chart."
            )

        for m in st.session_state["messages"]:

            st.chat_message(
                m["role"]
            ).write(
                m["content"]
            )

    prompt = st.chat_input(
        "Ask Gemini to change the dashboard"
    )

    if prompt:

        st.session_state["messages"].append(
            {
                "role": "user",
                "content": prompt,
            }
        )

        if not api_key:

            reply = (
                "Add your Google Gemini API key in Settings "
                "to use the chat."
            )

        else:

            try:

                new = ch.gemini_plan(
                    clean,
                    api_key,
                    model,
                    instruction=prompt,
                    current=charts,
                )

                st.session_state["plan"] = new

                reply = (
                    new.get("message")
                    or "Dashboard updated."
                )

            except Exception as e:

                reply = f"Sorry, that did not work: {e}"

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": reply,
            }
        )

        st.rerun()

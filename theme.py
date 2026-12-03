
"""Green dashboard theme (sidebar + card grid) and the small HTML pieces the app uses."""
from __future__ import annotations

import html
import math
import re

import streamlit as st

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root{
  --g950:#082B1D; --g900:#0B3D2A; --g800:#0F4A2E; --g700:#14573A; --g600:#1F6B45;
  --g500:#2E8B57; --g300:#6CC497; --g100:#E6F2EA;
  --bg:#EEF1EF; --card:#FFFFFF; --line:#E7EBE8; --text:#13231A; --muted:#8A958E;
}

.stApp{background:var(--bg); color:var(--text);}
.stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp textarea, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp [data-testid="stMarkdownContainer"]{
  font-family:'Plus Jakarta Sans', ui-sans-serif, system-ui, sans-serif;
}

header[data-testid="stHeader"]{background:transparent; height:2.2rem;}
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"]{display:none !important;}
.block-container{padding:1rem 2rem 3rem !important; max-width:1560px;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{background:#fff; border-right:1px solid var(--line);}
section[data-testid="stSidebar"] > div:first-child{padding-top:.4rem;}

/* AutoDash sidebar title: dark green */
.logo{
  display:flex;
  align-items:center;
  gap:10px;
  font-size:22px;
  font-weight:800;
  letter-spacing:-.02em;
  margin:6px 0 22px;
  color:#006400 !important;
}

.logo *{color:#006400 !important;}

.side-label{font-size:12px; font-weight:600; color:var(--muted); letter-spacing:.04em; margin:18px 0 6px 4px;}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"]{gap:4px;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]{
  position:relative; width:100%; padding:11px 12px; border-radius:10px; margin:0; cursor:pointer;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child{display:none;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p{color:var(--muted); font-weight:600; font-size:15px;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover{background:#F5F8F6;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p{color:var(--g900); font-weight:700;}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"]::before{
  content:""; position:absolute; left:-24px; top:7px; bottom:7px; width:5px;
  background:var(--g700); border-radius:0 6px 6px 0;}
section[data-testid="stSidebar"] [data-testid="stExpander"] details{border:none; background:transparent;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary{padding:10px 12px; color:var(--muted); font-weight:600; border-radius:10px;}
section[data-testid="stSidebar"] [data-testid="stExpander"] summary:hover{background:#F5F8F6;}
.promo-t{font-size:17px; font-weight:700; line-height:1.25; margin-bottom:4px;}
.promo-s{font-size:12px; color:rgba(255,255,255,.7); margin-bottom:12px;}

/* ---------- cards ---------- */
[class*="st-key-card_"]{background:var(--card); border:1px solid var(--line); border-radius:18px; padding:18px 20px;}
.ct{display:flex; justify-content:space-between; align-items:center; font-size:15px; font-weight:700; margin-bottom:6px;}
.pill-tag{font-size:12px; font-weight:600; padding:5px 14px; border:1px solid #cfd8d3; border-radius:999px; color:var(--text);}
.st-key-card_analytics, .st-key-card_insight{min-height:392px;}
.st-key-card_columns, .st-key-card_gauge{min-height:352px;}
.st-key-card_steps{min-height:542px;}

/* KPI cards */
.kpi{background:var(--card); border:1px solid var(--line); border-radius:18px; padding:18px 20px; min-height:158px;}
.kpi.dark{background:radial-gradient(120% 140% at 100% 0%, #2E8B57 0%, rgba(46,139,87,0) 55%), linear-gradient(135deg,#0F4A2E,#14573A); color:#fff; border:none;}
.kpi-top{display:flex; justify-content:space-between; align-items:center; font-size:15px; font-weight:600;}
.arrow{width:30px; height:30px; border-radius:50%; border:1px solid #cfd8d3; display:grid; place-items:center; font-size:14px;}
.kpi.dark .arrow{background:#fff; color:var(--g700); border:none;}
.kpi-val{font-size:50px; font-weight:700; line-height:1.05; margin:14px 0 12px; letter-spacing:-.02em;}
.tag{display:inline-flex; align-items:center; gap:6px; font-size:12px; color:var(--muted);}
.tag i{font-style:normal; font-size:10px; border:1px solid currentColor; border-radius:4px; padding:0 4px; line-height:14px;}
.kpi.dark .tag{color:rgba(255,255,255,.82);}

/* top bar */
.icons{display:flex; gap:10px; justify-content:flex-end;}
.icon-btn{width:44px; height:44px; border-radius:50%; background:#fff; border:1px solid var(--line); display:grid; place-items:center; position:relative;}
.icon-btn svg{width:19px; height:19px; stroke:var(--g700); fill:none; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round;}
.icon-btn .dot{position:absolute; top:11px; right:12px; width:8px; height:8px; border-radius:50%; background:#E3685B; border:2px solid #fff;}
.profile{display:flex; align-items:center; gap:10px; justify-content:flex-end;}
.avatar-lg{width:44px; height:44px; border-radius:50%; background:linear-gradient(135deg,#6CC497,#14573A); color:#fff; display:grid; place-items:center; font-weight:700;}
.pf-name{font-size:14px; font-weight:700; line-height:1.2;}
.pf-sub{font-size:12px; color:var(--muted);}
.pg-title{font-size:36px; font-weight:700; letter-spacing:-.02em; line-height:1.1; margin:0;}
.pg-sub{color:var(--muted); font-size:14px; margin:6px 0 18px;}

/* list rows */
.row{display:flex; align-items:center; gap:12px; padding:9px 0;}
.row .avatar{width:40px; height:40px; border-radius:50%; display:grid; place-items:center; font-size:13px; font-weight:700; flex:none;}
.row .ico{width:30px; height:30px; border-radius:9px; color:#fff; display:grid; place-items:center; font-size:14px; font-weight:700; flex:none;}
.rt{flex:1; min-width:0;}
.rn{font-size:14px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.rs{font-size:11.5px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.chip{font-size:11px; font-weight:600; padding:3px 10px; border-radius:6px; border:1px solid; white-space:nowrap;}
.chip.ok{background:#E6F4EC; color:#1F6B45; border-color:#BCE0CB;}
.chip.fixed{background:#FFF6E5; color:#B7791F; border-color:#F5DDA8;}
.chip.review{background:#FDECEC; color:#C0392B; border-color:#F5C2C0;}
.more{font-size:12px; color:var(--muted); padding-top:8px;}

/* insight card */
.ins-h{font-size:23px; font-weight:700; color:var(--g700); line-height:1.25; margin:12px 0 8px;}
.ins-s{font-size:13px; color:var(--muted); margin-bottom:18px;}

/* gauge */
.gauge{position:relative; width:100%; max-width:320px; margin:6px auto 0;}
.gauge .big{position:absolute; left:0; right:0; bottom:6px; text-align:center;}
.gauge .big b{font-size:38px; font-weight:700; letter-spacing:-.02em;}
.gauge .big span{display:block; font-size:12px; color:var(--muted); margin-top:-2px;}
.legend{display:flex; justify-content:center; gap:14px; font-size:11.5px; color:var(--muted); margin-top:14px; flex-wrap:wrap;}
.legend i{display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px;}
.legend i.hatch{background:repeating-linear-gradient(45deg,#9CB7A8 0 2px,#fff 2px 4px); border:1px solid #9CB7A8;}

/* dark cards */
.st-key-card_export, .st-key-card_promo{
  color:#fff; border:none;
  background:
    repeating-radial-gradient(circle at 95% 115%, rgba(255,255,255,.07) 0 2px, transparent 2px 11px),
    linear-gradient(140deg,#0B3D2A 0%,#14573A 55%,#0F4A2E 100%);}
.st-key-card_export{min-height:224px;}
.st-key-card_export .ct{color:#fff;}
.exp-big{font-size:34px; font-weight:700; letter-spacing:-.01em; margin:6px 0 2px;}
.exp-sub{font-size:12.5px; color:rgba(255,255,255,.7); margin-bottom:14px;}
.st-key-card_export button, .st-key-card_promo button{
  background:#fff !important; color:var(--g800) !important; border:none !important; width:100%;}
.st-key-card_export button p, .st-key-card_promo button p{color:var(--g800) !important; font-weight:700;}

/* ---------- widgets ---------- */
.stButton button, .stDownloadButton button, [data-testid="stPopover"] button{
  border-radius:999px; font-weight:600; padding:.55rem 1.4rem; transition:background .15s;}
button[data-testid="stBaseButton-primary"]{background:var(--g700); color:#fff; border:none;}
button[data-testid="stBaseButton-primary"]:hover{background:var(--g900);}
button[data-testid="stBaseButton-primary"] p{color:#fff;}
button[data-testid="stBaseButton-secondary"]{background:transparent; color:var(--text); border:1px solid #2b3a32;}
[data-testid="stPopover"] > div > button{background:var(--g700); color:#fff; border:none;}
[data-testid="stPopover"] > div > button p{color:#fff;}
[data-testid="stPopover"] > div > button:hover{background:var(--g900);}
.st-key-card_insight button{width:100%;}
.st-key-search [data-baseweb="input"], .st-key-search [data-baseweb="base-input"], .st-key-search [data-testid="stTextInputRootElement"]{
  border-radius:999px !important; background:#fff !important; border:1px solid var(--line) !important; min-height:48px;}
.st-key-search input{padding-left:50px !important; border-radius:999px !important;
  background:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%2314573A' stroke-width='2' stroke-linecap='round'><circle cx='11' cy='11' r='7'/><path d='M20 20l-4-4'/></svg>") no-repeat 20px center;}
[data-testid="stTextInput"] div[data-baseweb="input"]{border-radius:12px;}
[data-testid="stChatInput"]{border-radius:999px;}

/* Chat placeholder text: dark green */
[data-testid="stChatInput"] textarea::placeholder,
[data-testid="stChatInput"] input::placeholder,
[data-testid="stTextInput"] input::placeholder,
[data-testid="stTextArea"] textarea::placeholder {
  color:#006400 !important;
  -webkit-text-fill-color:#006400 !important;
  opacity:1 !important;
}

[data-testid="stDataFrame"]{border-radius:12px; overflow:hidden;}
.empty{background:linear-gradient(140deg,#0B3D2A,#14573A); color:#fff; border-radius:22px; padding:48px 40px; margin-top:8px;}
.empty h2{font-size:30px; font-weight:700; margin:0 0 8px; letter-spacing:-.02em; color:#fff;}
.empty p{color:rgba(255,255,255,.78); margin:0; max-width:560px; font-size:15px;}
"""

TITLES = [("mostly-empty", "Sparse columns"), ("containing missing", "Rows with gaps"),
          ("header row", "Header detected"), ("column name", "Column names"),
          ("placeholder", "Placeholders"), ("empty row", "Empty rows"),
          ("empty column", "Empty columns"), ("duplicate", "Duplicates"), ("already clean", "All clear")]

ICON_COLORS = ["#2E8B57", "#0F4A2E", "#F2A93B", "#6CC497", "#7C5CD6", "#E3685B"]

KIND_STYLE = {
    "numeric": ("#", "#DDF1E5", "#1F6B45"),
    "categorical": ("Aa", "#EAE6FA", "#6B4FC8"),
    "datetime": ("31", "#FFF1D6", "#B7791F"),
    "boolean": ("T/F", "#FDE6E3", "#C0392B")
}


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def inject() -> None:
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def logo() -> str:
    return (
        '<div class="logo">'
        '<svg width="34" height="34" viewBox="0 0 34 34">'
        '<circle cx="17" cy="17" r="16" fill="#14573A"/>'
        '<circle cx="17" cy="17" r="8" fill="none" stroke="#fff" stroke-width="3"/>'
        '<circle cx="17" cy="17" r="2.6" fill="#fff"/>'
        '</svg>'
        'AutoDash</div>'
    )


def side_label(text: str) -> str:
    return f'<div class="side-label">{esc(text.upper())}</div>'


def top_icons(alert: bool) -> str:
    mail = '<svg viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="3"/><path d="M4 7l8 6 8-6"/></svg>'
    bell = '<svg viewBox="0 0 24 24"><path d="M6 17V11a6 6 0 0 1 12 0v6l1.5 2h-15z"/><path d="M10 21h4"/></svg>'
    dot = '<span class="dot"></span>' if alert else ""
    return f'<div class="icons"><div class="icon-btn">{mail}</div><div class="icon-btn">{bell}{dot}</div></div>'


def profile(fname: str, rows: int, cols: int) -> str:
    return (
        f'<div class="profile"><div class="avatar-lg">{esc(fname[:1].upper())}</div><div>'
        f'<div class="pf-name">{esc(fname[:26])}</div>'
        f'<div class="pf-sub">{rows:,} rows, {cols} columns</div></div></div>'
    )


def page_title(title: str, sub: str) -> str:
    return f'<h1 class="pg-title">{esc(title)}</h1><p class="pg-sub">{esc(sub)}</p>'


def card_title(title: str, right: str = "") -> str:
    r = f'<span class="pill-tag">{esc(right)}</span>' if right else ""
    return f'<div class="ct"><span>{esc(title)}</span>{r}</div>'


def kpi(title: str, value: str, sub: str, dark: bool = False) -> str:
    return (
        f'<div class="kpi{" dark" if dark else ""}"><div class="kpi-top"><span>{esc(title)}</span>'
        f'<span class="arrow">\u2197</span></div><div class="kpi-val">{esc(value)}</div>'
        f'<div class="tag"><i>\u25A3</i>{esc(sub)}</div></div>'
    )


def column_status(df, log) -> dict:
    out = {}
    for c in df.columns:
        lines = [l for l in log if l.startswith(f"'{c}'")]
        if any("outlier" in l and ("kept" in l or "retained" in l) for l in lines):
            out[c] = ("review", "Review")
        elif lines:
            out[c] = ("fixed", "Fixed")
        else:
            out[c] = ("ok", "Clean")
    return out


def column_rows(df, log, kinds: dict, limit: int = 5) -> str:
    status = column_status(df, log)
    rows = []
    for c in list(df.columns)[:limit]:
        glyph, bg, fg = KIND_STYLE.get(kinds[c], KIND_STYLE["categorical"])
        cls, label = status[c]
        rows.append(
            f'<div class="row"><div class="avatar" style="background:{bg};color:{fg}">{glyph}</div>'
            f'<div class="rt"><div class="rn">{esc(c)}</div>'
            f'<div class="rs">{esc(kinds[c].capitalize())}, {df[c].nunique():,} unique values</div></div>'
            f'<span class="chip {cls}">{label}</span></div>'
        )
    if df.shape[1] > limit:
        rows.append(f'<div class="more">+{df.shape[1] - limit} more columns in the Data tab</div>')
    return "".join(rows)


def _step_title(line: str):
    m = re.match(r"^'([^']+)':\s*(.*)$", line)
    if m:
        return m.group(1), m.group(2)
    low = line.lower()
    for key, title in TITLES:
        if key in low:
            return title, line
    return line[:28], line


def step_rows(log: list[str], limit: int | None = 5) -> str:
    rows = []
    for i, line in enumerate(log[:limit] if limit else log):
        title, sub = _step_title(line)
        rows.append(
            f'<div class="row"><div class="ico" style="background:{ICON_COLORS[i % len(ICON_COLORS)]}">\u2713</div>'
            f'<div class="rt"><div class="rn">{esc(title)}</div>'
            f'<div class="rs" title="{esc(line)}">{esc(sub)}</div></div></div>'
        )
    if limit and len(log) > limit:
        rows.append(f'<div class="more">+{len(log) - limit} more in the Cleaning tab</div>')
    return "".join(rows)


def gauge(orig: float, fixed: float, pending: float, pct_text: str, label: str) -> str:
    cx, cy, r, w = 110, 108, 84, 30

    def pt(f):
        a = math.pi * (1 - f)
        return cx + r * math.cos(a), cy - r * math.sin(a)

    def seg(f0, f1, stroke):
        if f1 - f0 <= 0.0005:
            return ""
        (x0, y0), (x1, y1) = pt(f0), pt(min(f1, 0.9999))
        return (
            f'<path d="M{x0:.1f} {y0:.1f} A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}" fill="none" '
            f'stroke="{stroke}" stroke-width="{w}"/>'
        )

    a, b = orig, orig + fixed
    svg = (
        '<svg viewBox="0 0 220 124" width="100%"><defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" '
        'patternTransform="rotate(45)"><rect width="7" height="7" fill="#F4F7F5"/><line x1="0" y1="0" x2="0" y2="7" '
        'stroke="#A9C2B5" stroke-width="3.2"/></pattern></defs>'
        + seg(0, a, "#2E8B57")
        + seg(a, b, "#0B3D2A")
        + seg(b, 1, "url(#hatch)")
        + "</svg>"
    )
    return (
        f'<div class="gauge">{svg}<div class="big"><b>{esc(pct_text)}</b><span>{esc(label)}</span></div></div>'
        '<div class="legend"><span><i style="background:#2E8B57"></i>Original</span>'
        '<span><i style="background:#0B3D2A"></i>Fixed</span><span><i class="hatch"></i>Missing</span></div>'
    )


def empty_state() -> str:
    return (
        '<div class="empty"><h2>Bring your data, we will clean it up</h2>'
        '<p>Upload a CSV, Excel, JSON, TXT or a PDF with tables. AutoDash fixes the mess, builds your dashboard, '
        'and lets you download the cleaned data as CSV or a PDF report.</p></div>'
    )

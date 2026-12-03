"""Chart planning + rendering.

Claude never runs code. It only returns a small JSON *plan* (chart type, columns,
aggregation). This module validates the plan against the real columns and draws it.
"""
from __future__ import annotations

import io
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TYPES = {"bar", "line", "scatter", "pie", "hist", "box", "heatmap"}
AGGS = {"sum", "mean", "median", "min", "max", "count"}

SYSTEM = """You are a data-visualisation planner for a dashboard app.
You get a profile of a CLEANED dataset (columns, types, ranges) plus 5 sample rows.
Reply with ONLY valid JSON (no markdown fences, no commentary) in this shape:
{"summary": "2-3 plain-English sentences about what the data is and the most useful insights to look at",
 "message": "one short sentence describing what you changed (only when the user made a request)",
 "charts": [{"type": "bar|line|scatter|pie|hist|box|heatmap",
             "x": "column name", "y": "column name or null",
             "agg": "sum|mean|median|min|max|count or null",
             "top_n": 15, "title": "short chart title"}]}
Rules: use ONLY column names that exist in the profile. Return 4-6 varied, meaningful charts.
bar/pie: x categorical, y numeric (or null to count rows). line: x datetime or ordered, y numeric.
scatter: x and y both numeric. hist: x numeric. box: y numeric, x optional category.
heatmap: correlation of numeric columns (x and y null). Skip ID-like columns.
If the user asks for a change, return the FULL updated chart list."""


def column_kind(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "categorical"


def profile(df: pd.DataFrame) -> dict:
    cols = []
    for c in list(df.columns)[:40]:
        s = df[c]
        kind = column_kind(s)
        info = {"name": c, "kind": kind, "unique": int(s.nunique()), "missing": int(s.isna().sum())}
        if kind == "numeric":
            info.update(min=float(s.min()), max=float(s.max()), mean=float(s.mean()))
        elif kind == "datetime":
            info.update(min=str(s.min()), max=str(s.max()))
        else:
            info["top_values"] = s.value_counts().head(5).index.astype(str).tolist()
        cols.append(info)
    return {"rows": int(len(df)), "columns": cols}


def _split_cols(df: pd.DataFrame):
    nums, cats, dts = [], [], []
    for c in df.columns:
        s = df[c]
        k = column_kind(s)
        if k == "numeric":
            id_like = re.search(r"(^|_)id$", c) or (pd.api.types.is_integer_dtype(s) and s.nunique() == len(s) and len(s) > 20)
            if not id_like:
                nums.append(c)
        elif k == "datetime":
            dts.append(c)
        elif 2 <= s.nunique() <= 30:
            cats.append(c)
    return nums, cats, dts


def rule_based_plan(df: pd.DataFrame) -> dict:
    """Works offline with no API key."""
    nums, cats, dts = _split_cols(df)
    charts = []
    if dts and nums:
        charts.append(dict(type="line", x=dts[0], y=nums[0], agg="sum", title=f"{nums[0]} over time"))
    if cats and nums:
        charts.append(dict(type="bar", x=cats[0], y=nums[0], agg="sum", title=f"{nums[0]} by {cats[0]}"))
    if len(cats) > 1:
        charts.append(dict(type="pie" if df[cats[1]].nunique() <= 8 else "bar", x=cats[1], y=None,
                           agg="count", title=f"Share of rows by {cats[1]}"))
    if nums:
        charts.append(dict(type="hist", x=nums[0], y=None, agg=None, title=f"Distribution of {nums[0]}"))
    if len(nums) >= 2:
        charts.append(dict(type="scatter", x=nums[0], y=nums[1], agg=None, title=f"{nums[1]} vs {nums[0]}"))
    if cats and nums:
        charts.append(dict(type="box", x=cats[0], y=nums[-1], agg=None, title=f"{nums[-1]} spread by {cats[0]}"))
    if len(nums) >= 3:
        charts.append(dict(type="heatmap", x=None, y=None, agg=None, title="Correlation between numeric columns"))
    charts = validate_plan(df, charts)
    summary = (f"{len(df):,} rows across {df.shape[1]} columns, ready to explore. "
               f"Found {len(nums)} numeric, {len(cats)} categorical and {len(dts)} date columns, "
               "so the charts were chosen automatically from those types.")
    return {"summary": summary, "charts": charts, "source": "rules"}


def validate_plan(df: pd.DataFrame, charts) -> list[dict]:
    ok = []
    n_numeric = len([c for c in df.columns if column_kind(df[c]) == "numeric"])
    for c in charts or []:
        try:
            t = str(c.get("type", "")).lower()
            x = c.get("x") if c.get("x") in df.columns else None
            y = c.get("y") if c.get("y") in df.columns else None
            agg = c.get("agg") if c.get("agg") in AGGS else None
            kx = column_kind(df[x]) if x else None
            ky = column_kind(df[y]) if y else None
            good = (
                (t in ("bar", "pie", "line") and x and (y is None or ky == "numeric"))
                or (t == "scatter" and kx == "numeric" and ky == "numeric")
                or (t == "hist" and kx == "numeric")
                or (t == "box" and ky == "numeric")
                or (t == "heatmap" and n_numeric >= 2)
            )
            if t not in TYPES or not good:
                continue
            ok.append({"type": t, "x": x, "y": y, "agg": agg,
                       "top_n": int(c.get("top_n") or 15),
                       "title": str(c.get("title") or f"{y or 'Count'} by {x}")})
        except Exception:
            continue
    return ok


def claude_plan(df: pd.DataFrame, api_key: str, model: str, instruction: str | None = None,
                current: list | None = None) -> dict:
    import anthropic

    payload = {"profile": profile(df), "sample_rows": df.head(5).astype(str).to_dict("records")}
    user = json.dumps(payload, default=str)
    if instruction:
        user += f"\n\nCurrent charts: {json.dumps(current)}\nUser request: {instruction}"
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(model=model, max_tokens=2000, system=SYSTEM,
                                  messages=[{"role": "user", "content": user}])
    text = "".join(b.text for b in resp.content if b.type == "text")
    plan = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    charts = validate_plan(df, plan.get("charts"))
    if not charts:
        raise ValueError("Claude returned no usable charts for these columns.")
    return {"summary": plan.get("summary", ""), "message": plan.get("message", ""), "charts": charts, "source": "ai"}


def prepare(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Reduce the data to what the chart needs. Output columns: x, y (as applicable)."""
    t, x, y = spec["type"], spec.get("x"), spec.get("y")
    agg = spec.get("agg") or ("sum" if y else "count")
    top = spec.get("top_n") or 15

    if t in ("bar", "pie"):
        if y:
            d = df.groupby(x)[y].agg(agg).reset_index()
        else:
            d = df[x].value_counts().reset_index()
        d.columns = ["x", "y"]
        d = d.sort_values("y", ascending=False).head(top)
        d["x"] = d["x"].astype(str)
        return d
    if t == "line":
        base = df[[x] + ([y] if y else [])].dropna(subset=[x]).copy()
        if pd.api.types.is_datetime64_any_dtype(base[x]) and base[x].nunique() > 150:
            base[x] = base[x].dt.to_period("M").dt.to_timestamp()
        d = base.groupby(x)[y].agg(agg).reset_index() if y else base[x].value_counts().reset_index()
        d.columns = ["x", "y"]
        return d.sort_values("x")
    if t == "scatter":
        d = df[[x, y]].dropna()
        d = d.sample(min(len(d), 2000), random_state=0)
        d.columns = ["x", "y"]
        return d
    if t == "hist":
        d = df[[x]].dropna()
        d.columns = ["x"]
        return d
    if t == "box":
        if x:
            keep = df[x].value_counts().head(10).index
            d = df.loc[df[x].isin(keep), [x, y]].dropna()
            d.columns = ["x", "y"]
            d["x"] = d["x"].astype(str)
            return d
        d = df[[y]].dropna()
        d.columns = ["y"]
        return d
    if t == "heatmap":
        return df.select_dtypes("number").iloc[:, :12].corr()
    raise ValueError(f"Unknown chart type {t}")


G = {"900": "#0B3D2A", "700": "#14573A", "600": "#1F6B45", "500": "#2E8B57", "300": "#6CC497"}
SEQ = ["#0B3D2A", "#1F6B45", "#2E8B57", "#6CC497", "#A9D9BF", "#CFE8DA"]


def render_plotly(d: pd.DataFrame, spec: dict, height: int = 330):
    """Green-themed interactive chart. Top 3 bars are solid, the rest are hatched."""
    import plotly.express as px
    import plotly.graph_objects as go

    t = spec["type"]
    xl, yl = spec.get("x") or "", spec.get("y") or "Count"
    labels = {"x": xl, "y": yl}
    if t == "bar":
        n = len(d)
        solid = [G["900"], G["600"], G["300"]]
        colors = [solid[i] if i < 3 else "#7DBE9C" for i in range(n)]
        shapes = ["" if i < 3 else "/" for i in range(n)]

        def make(**extra):
            return go.Bar(x=d["x"], y=d["y"], hovertemplate="%{x}<br>%{y:,.2f}<extra></extra>",
                          marker=dict(color=colors, pattern=dict(shape=shapes, size=7, solidity=0.5), **extra))
        try:
            fig = go.Figure(make(cornerradius=12))
        except Exception:  # older plotly without rounded bars
            fig = go.Figure(make())
        fig.update_layout(bargap=0.35)
    elif t == "pie":
        fig = px.pie(d, names="x", values="y", hole=0.55, color_discrete_sequence=SEQ)
        fig.update_traces(marker_line_color="#fff", marker_line_width=2, textinfo="percent")
    elif t == "line":
        fig = px.line(d, x="x", y="y", labels=labels)
        fig.update_traces(line=dict(color=G["600"], width=3), fill="tozeroy", fillcolor="rgba(46,139,87,0.12)")
    elif t == "scatter":
        fig = px.scatter(d, x="x", y="y", labels=labels)
        fig.update_traces(marker=dict(color=G["500"], size=7, opacity=0.65))
    elif t == "hist":
        fig = px.histogram(d, x="x", labels=labels)
        fig.update_traces(marker_color=G["500"], marker_line_width=0)
        fig.update_layout(bargap=0.08)
    elif t == "box":
        kw = dict(x="x", y="y") if "x" in d else dict(y="y")
        fig = px.box(d, labels=labels, color_discrete_sequence=[G["600"]], **kw)
    else:
        fig = px.imshow(d, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                        color_continuous_scale=[[0, "#C9D3CD"], [0.5, "#F4F6F5"], [1, G["700"]]])
    fig.update_layout(height=height, margin=dict(l=4, r=4, t=10, b=4), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=(t == "pie"),
                      font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color="#5B6B62"))
    fig.update_xaxes(showgrid=False, zeroline=False, title_text=xl)
    fig.update_yaxes(gridcolor="#EEF1EF", zeroline=False, title_text=yl)
    return fig


def render_png(d: pd.DataFrame, spec: dict) -> bytes:
    """Static version for the PDF report (matplotlib, no browser needed)."""
    t = spec["type"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    if t == "bar":
        ax.bar(d["x"], d["y"], color="#2E8B57")
        ax.tick_params(axis="x", rotation=45)
    elif t == "pie":
        ax.pie(d["y"], labels=d["x"], autopct="%1.0f%%", textprops={"fontsize": 8}, colors=SEQ)
    elif t == "line":
        ax.plot(d["x"], d["y"], color="#2E8B57")
    elif t == "scatter":
        ax.scatter(d["x"], d["y"], s=10, alpha=0.6, color="#2E8B57")
    elif t == "hist":
        ax.hist(d["x"], bins=20, color="#2E8B57")
    elif t == "box":
        if "x" in d:
            groups = [g["y"].values for _, g in d.groupby("x")]
            ax.boxplot(groups)
            ax.set_xticks(range(1, len(groups) + 1), [str(k) for k, _ in d.groupby("x")])
            ax.tick_params(axis="x", rotation=45)
        else:
            ax.boxplot(d["y"].values)
    else:
        im = ax.imshow(d.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#C9D3CD", "#F4F6F5", "#14573A"]), vmin=-1, vmax=1)
        ax.set_xticks(range(len(d.columns)), d.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(d.index)), d.index, fontsize=7)
        fig.colorbar(im, ax=ax)
    if t not in ("pie", "heatmap"):
        ax.set_xlabel(spec.get("x") or "")
        ax.set_ylabel(spec.get("y") or "Count")
    ax.set_title(spec["title"], fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    return buf.getvalue()

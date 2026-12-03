"""Build a PDF report of the cleaned data with reportlab."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import charts as ch

COLS_PER_TABLE = 6
WIDTH = 7.0 * inch


def _fmt(v) -> str:
    if v is None or (not isinstance(v, (list, dict)) and pd.isna(v)):
        return ""
    if isinstance(v, float):
        return f"{v:,.2f}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    s = str(v)
    return s if len(s) <= 22 else s[:20] + "..."


def _grid(data, col_widths, header=True) -> Table:
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), 7.5), ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14573A")),
                  ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                  ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F7F4")])]
    t.setStyle(TableStyle(style))
    return t


def build_pdf(df: pd.DataFrame, log: list[str], stats: dict, plan: dict,
              title: str = "Data Report", max_rows: int = 100) -> bytes:
    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title), styles["Title"]),
             Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M}", styles["Normal"]), Spacer(1, 10)]

    if plan.get("summary"):
        story += [Paragraph("Summary", styles["Heading2"]), Paragraph(escape(plan["summary"]), styles["Normal"])]

    comp_b = 1 - stats["missing_before"] / max(stats["cells_before"], 1)
    comp_a = 1 - stats["missing_after"] / max(stats["cells_after"], 1)
    quality = [["Metric", "Before cleaning", "After cleaning"],
               ["Rows", f"{stats['rows_before']:,}", f"{stats['rows_after']:,}"],
               ["Columns", str(stats["cols_before"]), str(stats["cols_after"])],
               ["Missing cells", f"{stats['missing_before']:,}", f"{stats['missing_after']:,}"],
               ["Completeness", f"{comp_b:.1%}", f"{comp_a:.1%}"]]
    story += [Spacer(1, 8), Paragraph("Data quality", styles["Heading2"]),
              _grid(quality, [2.3 * inch, 2.3 * inch, 2.3 * inch])]

    story += [Spacer(1, 8), Paragraph("Cleaning steps applied", styles["Heading2"])]
    for line in log:
        story.append(Paragraph(escape(line), styles["Normal"], bulletText="\u2022"))

    charts_png = []
    for spec in plan.get("charts", []):
        try:
            charts_png.append(ch.render_png(ch.prepare(df, spec), spec))
        except Exception:
            continue
    if charts_png:
        story += [PageBreak(), Paragraph("Charts", styles["Heading2"])]
        for png in charts_png:
            story += [Image(io.BytesIO(png), width=6.2 * inch, height=6.2 * inch * 3.6 / 7), Spacer(1, 8)]

    shown = df.head(max_rows)
    story += [PageBreak(), Paragraph("Cleaned data", styles["Heading2"])]
    note = f"Showing {len(shown):,} of {len(df):,} rows."
    if len(shown) < len(df):
        note += " Download the CSV for the complete dataset."
    story += [Paragraph(note, styles["Italic"]), Spacer(1, 6)]
    cols = list(df.columns)
    for i in range(0, len(cols), COLS_PER_TABLE):
        chunk = cols[i:i + COLS_PER_TABLE]
        data = [["#"] + [c[:18] for c in chunk]]
        for idx, (_, row) in enumerate(shown[chunk].iterrows(), 1):
            data.append([str(idx)] + [_fmt(v) for v in row.values])
        w = [0.4 * inch] + [(WIDTH - 0.4 * inch) / len(chunk)] * len(chunk)
        story += [_grid(data, w), Spacer(1, 14)]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=0.6 * inch, rightMargin=0.6 * inch,
                      topMargin=0.6 * inch, bottomMargin=0.6 * inch, title=title).build(story)
    return buf.getvalue()

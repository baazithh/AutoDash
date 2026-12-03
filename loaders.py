"""Read many file types into raw (all-text) DataFrames. Cleaning happens later."""
from __future__ import annotations

import io
import json
import re

import pandas as pd


def _decode(data: bytes) -> str:
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="replace")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _read_delimited(text: str) -> pd.DataFrame:
    if not text.strip():
        return pd.DataFrame()
    kwargs = dict(dtype=str, on_bad_lines="skip", skipinitialspace=True)
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", **kwargs)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    except Exception:
        try:
            df = pd.read_csv(io.StringIO(text), sep=",", engine="python", **kwargs)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    if df.shape[1] == 1:  # maybe whitespace-aligned columns
        alt = pd.read_csv(io.StringIO(text), sep=r"\s{2,}", engine="python", **kwargs)
        if alt.shape[1] > 1:
            return alt
    return df


def _read_json(text: str) -> pd.DataFrame:
    obj = json.loads(text)
    if isinstance(obj, dict):
        lists = [v for v in obj.values() if isinstance(v, list) and v]
        obj = lists[0] if lists else [obj]
    if isinstance(obj, list):
        if not obj:
            return pd.DataFrame()
        if all(isinstance(item, dict) for item in obj):
            return pd.json_normalize(obj)
        return pd.DataFrame({"value": obj})
    return pd.DataFrame({"value": [obj]})


def _read_pdf(data: bytes) -> list[tuple[str, pd.DataFrame]]:
    import pdfplumber

    groups: dict[tuple, list[pd.DataFrame]] = {}
    text_rows: list[list[str]] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                if table and len(table) > 1:
                    header = [str(h) if h is not None else "" for h in table[0]]
                    frame = pd.DataFrame(table[1:], columns=header)
                    groups.setdefault(tuple(header), []).append(frame)
            for line in (page.extract_text() or "").splitlines():
                parts = [p for p in re.split(r"\s{2,}|\t|\|", line.strip()) if p]
                if len(parts) >= 2:
                    text_rows.append(parts)

    frames = [(f"pdf_table_{i}", pd.concat(g, ignore_index=True))
              for i, g in enumerate(groups.values(), 1)]
    if frames:
        return frames
    if len(text_rows) >= 3:  # no ruled tables: fall back to text lines split on wide gaps
        width = max(len(r) for r in text_rows)
        rows = [r + [None] * (width - len(r)) for r in text_rows]
        return [("pdf_text", pd.DataFrame(rows[1:], columns=[str(c) for c in rows[0]]))]
    return []


def load_file(name: str, data: bytes) -> list[tuple[str, pd.DataFrame]]:
    """Return a list of (table_name, raw_dataframe). Empty list if nothing usable."""
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext in ("xlsx", "xlsm", "xls"):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, dtype=str)
        return [(str(k), v) for k, v in sheets.items() if not v.dropna(how="all").empty]
    if ext == "pdf":
        return _read_pdf(data)
    text = _decode(data)
    if ext == "json":
        df = _read_json(text)
        return [] if df.dropna(how="all").empty else [("json", df)]
    df = _read_delimited(text)
    return [] if df.dropna(how="all").empty else [("data", df)]


def make_sample_csv() -> bytes:
    """A deliberately messy dataset to demo the cleaning pipeline."""
    import random

    random.seed(7)
    regions = ["North", "south", "SOUTH ", "East", "west", "West", "north"]
    products = ["Laptop", "Phone", "Tablet", "Monitor", "laptop", "Phone "]
    lines = ["Sales Report,,,,,,", ",,,,,,", "  Order Date ,Region,Product,Units,Unit Price,Revenue,Customer Rating"]
    for i in range(160):
        d = random.choice([f"2024-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}",
                           f"{random.randint(1, 12):02d}/{random.randint(13, 28):02d}/2024"])
        units = random.choice([str(random.randint(1, 20))] * 6 + ["N/A", "-"])
        price = random.randint(200, 1500)
        rev = f'"${price * (int(units) if units.isdigit() else 3):,.2f}"'
        if i == 40:
            rev = '"$9,999,999.00"'  # outlier
        rating = random.choice([f"{random.uniform(1, 5):.1f}"] * 5 + ["null", "?"])
        lines.append(f"{d},{random.choice(regions)},{random.choice(products)},{units},${price},{rev},{rating}")
        if i % 25 == 0:
            lines.append(lines[-1])  # duplicate row
        if i % 40 == 0:
            lines.append(",,,,,,")  # blank row
    return "\n".join(lines).encode()

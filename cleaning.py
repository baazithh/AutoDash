"""Cleaning pipeline: raw/messy DataFrame -> (clean DataFrame, log lines, stats)."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?",
               "missing", "#n/a", "undefined", "not available"}
BOOL_MAP = {"true": True, "false": False, "yes": True, "no": False, "y": True, "n": False}
DATE_RE = (r"^\s*(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?"
           r"|[A-Za-z]{3,9}\.? \d{1,2},? \d{4}|\d{1,2} [A-Za-z]{3,9}\.? \d{4})\s*$")


def _is_text(s: pd.Series) -> bool:
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _obj(s: pd.Series) -> pd.Series:
    """String-ish series -> plain object series with np.nan for missing."""
    return s.astype(object).where(s.notna(), np.nan)


def _to_numeric(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip()
    t = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True)      # (123) -> -123
    t = t.str.replace(r"[,\s$€£₹%]", "", regex=True)           # 1,234 / $5 / 12%
    return pd.to_numeric(_obj(t), errors="coerce").astype("float64")


def _fix_header(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    cols = list(df.columns)
    unnamed = sum(c is None or str(c).strip() == "" or str(c).lower().startswith("unnamed") for c in cols)
    if cols and unnamed / len(cols) >= 0.5:
        for i in range(min(len(df), 15)):
            row = df.iloc[i]
            if row.notna().mean() >= 0.5:
                df = df.iloc[i + 1:].copy()
                df.columns = [str(v).strip() if pd.notna(v) else "" for v in row.values]
                log.append(f"Header row was not on line 1: promoted row {i + 1} to column names")
                return df
    return df


def _normalize_columns(cols) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for c in cols:
        name = re.sub(r"[^0-9a-zA-Z]+", "_", str(c if c is not None else "")).strip("_").lower() or "column"
        n = seen.get(name, 0)
        seen[name] = n + 1
        out.append(name if n == 0 else f"{name}_{n + 1}")
    return out


def clean_dataframe(df: pd.DataFrame, missing: str = "auto", outliers: str = "flag",
                    drop_duplicates: bool = True, max_missing_col: float = 0.6):
    """
    missing:  'auto' (median for numbers, 'Unknown' for text) | 'drop_rows' | 'keep'
    outliers: 'flag' (report only) | 'cap' (clip to IQR fences) | 'off'
    """
    log: list[str] = []
    df = df.copy()
    stats = {"rows_before": len(df), "cols_before": df.shape[1]}

    df = _fix_header(df, log)

    old = list(df.columns)
    df.columns = _normalize_columns(df.columns)
    n_renamed = sum(str(a) != b for a, b in zip(old, df.columns))
    if n_renamed:
        log.append(f"Standardised {n_renamed} column name(s) to snake_case")

    # --- text tidy-up: trim, collapse spaces, turn placeholders like 'N/A' into real blanks
    n_tokens = 0
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            s = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
            is_null = (s.str.lower().isin(NULL_TOKENS) & s.notna()).fillna(False)
            n_tokens += int(is_null.sum())
            df[c] = _obj(s.mask(is_null))
    if n_tokens:
        log.append(f"Converted {n_tokens} placeholder value(s) (N/A, null, -, ?, blank) to proper missing values")

    # --- drop fully empty rows / columns
    shape = df.shape
    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.shape[0] < shape[0]:
        log.append(f"Removed {shape[0] - df.shape[0]} completely empty row(s)")
    if df.shape[1] < shape[1]:
        log.append(f"Removed {shape[1] - df.shape[1]} completely empty column(s)")

    stats["missing_before"] = int(df.isna().sum().sum())
    stats["cells_before"] = int(df.size)

    # --- type inference
    for c in list(df.columns):
        s = df[c]
        if not _is_text(s):
            continue
        nn = s.dropna()
        if nn.empty:
            continue
        strs = nn.astype(str)
        low = strs.str.lower()
        if low.isin(BOOL_MAP).all():
            df[c] = s.map(lambda v: BOOL_MAP.get(str(v).lower()) if pd.notna(v) else pd.NA).astype("boolean")
            log.append(f"'{c}': converted to true/false")
            continue
        if not strs.str.match(r"^0\d+$").any():  # keep zip codes / ids with leading zeros as text
            num = _to_numeric(s)
            if num.notna().sum() / len(nn) >= 0.9:
                lost = int(s.notna().sum() - num.notna().sum())
                if num.notna().all() and (num % 1 == 0).all():
                    num = num.astype("int64")
                df[c] = num
                msg = f"'{c}': converted text to numbers"
                if strs.str.contains(r"[,$€£₹%]").any():
                    msg += " (stripped currency symbols / thousands separators)"
                if lost:
                    msg += f"; {lost} unreadable value(s) set to missing"
                log.append(msg)
                continue
        if strs.str.match(DATE_RE).mean() >= 0.8:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    dt = pd.to_datetime(s, errors="coerce", format="mixed")
                except (TypeError, ValueError):
                    dt = pd.to_datetime(s, errors="coerce")
            if dt.notna().sum() / len(nn) >= 0.9:
                df[c] = dt
                log.append(f"'{c}': parsed as dates (mixed formats handled)")
                continue

    # --- harmonise inconsistent labels: 'north', 'North ', 'NORTH' -> 'North'
    for c in df.columns:
        s = df[c]
        if not _is_text(s):
            continue
        nn = s.dropna()
        if nn.empty or not (nn.nunique() <= 50 or nn.nunique() / len(nn) < 0.5):
            continue
        key = s.str.lower()
        canon = s.groupby(key).agg(lambda x: x.value_counts().idxmax())
        new = key.map(canon).where(s.notna())
        changed = int((s.notna() & (new != s)).sum())
        if changed:
            df[c] = new
            log.append(f"'{c}': unified {changed} inconsistently written label(s) (case / spacing)")

    # --- duplicates
    if drop_duplicates:
        n = len(df)
        df = df.drop_duplicates()
        stats["duplicates_removed"] = n - len(df)
        if n > len(df):
            log.append(f"Removed {n - len(df)} duplicate row(s)")
    else:
        stats["duplicates_removed"] = 0

    # --- sparse columns
    ratio = df.isna().mean()
    sparse = [c for c in df.columns if ratio[c] > max_missing_col]
    if sparse:
        df = df.drop(columns=sparse)
        log.append(f"Dropped {len(sparse)} mostly-empty column(s) (> {int(max_missing_col * 100)}% missing): {', '.join(sparse)}")

    # --- missing values
    if missing == "drop_rows":
        n = len(df)
        df = df.dropna()
        log.append(f"Dropped {n - len(df)} row(s) containing missing values")
    elif missing == "auto":
        for c in df.columns:
            n_na = int(df[c].isna().sum())
            if not n_na:
                continue
            if pd.api.types.is_bool_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].fillna(df[c].median())
                log.append(f"'{c}': filled {n_na} missing value(s) with the median")
            else:
                df[c] = df[c].fillna("Unknown")
                log.append(f"'{c}': filled {n_na} missing value(s) with 'Unknown'")

    # --- outliers (IQR rule)
    if outliers != "off":
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s) or s.nunique() <= 10:
                continue
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr == 0:
                continue
            lo, hi = q1 - 3 * iqr, q3 + 3 * iqr  # 3x IQR = only extreme values
            n_out = int(((s < lo) | (s > hi)).sum())
            if n_out:
                if outliers == "cap":
                    df[c] = s.clip(lo, hi)
                    log.append(f"'{c}': capped {n_out} extreme outlier(s) to the range [{lo:,.2f}, {hi:,.2f}]")
                else:
                    log.append(f"'{c}': {n_out} extreme outlier(s) detected (kept; switch to 'cap' to limit them)")

    df = df.reset_index(drop=True)
    stats.update(rows_after=len(df), cols_after=df.shape[1],
                 missing_after=int(df.isna().sum().sum()), cells_after=int(df.size))
    if not log:
        log.append("Data was already clean. No changes were needed.")
    return df, log, stats

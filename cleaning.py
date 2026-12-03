
"""Cleaning pipeline: raw/messy DataFrame -> (clean DataFrame, log lines, stats)."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd


NULL_TOKENS = {
    "", "na", "n/a", "nan", "null", "none", "nil", "-", "--",
    "?", "missing", "#n/a", "undefined", "not available"
}

BOOL_MAP = {
    "true": True,
    "false": False,
    "yes": True,
    "no": False,
    "y": True,
    "n": False
}

DATE_RE = (
    r"^\s*(\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?"
    r"|[A-Za-z]{3,9}\.? \d{1,2},? \d{4}|\d{1,2} [A-Za-z]{3,9}\.? \d{4})\s*$"
)


def _is_text(s: pd.Series) -> bool:
    return (
        s.dtype == object
        or pd.api.types.is_string_dtype(s)
    )


def _obj(s: pd.Series) -> pd.Series:
    """Convert string-like series to object with np.nan for missing."""
    return s.astype(object).where(s.notna(), np.nan)


def _to_numeric(s: pd.Series) -> pd.Series:
    """Convert formatted numeric strings into numeric values."""
    t = s.astype("string").str.strip()

    t = t.str.replace(
        r"^\((.*)\)$", r"-\1", regex=True
    )

    t = t.str.replace(
        r"[,\s$€£₹%]", "", regex=True
    )

    return pd.to_numeric(
        _obj(t), errors="coerce"
    ).astype("float64")


def _fix_header(df: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    cols = list(df.columns)

    unnamed = sum(
        c is None
        or str(c).strip() == ""
        or str(c).lower().startswith("unnamed")
        for c in cols
    )

    if cols and unnamed / len(cols) >= 0.5:
        for i in range(min(len(df), 15)):
            row = df.iloc[i]

            if row.notna().mean() >= 0.5:
                df = df.iloc[i + 1:].copy()

                df.columns = [
                    str(v).strip() if pd.notna(v) else ""
                    for v in row.values
                ]

                log.append(
                    f"Header row was not on line 1: "
                    f"promoted row {i + 1} to column names"
                )

                return df

    return df


def _normalize_columns(cols) -> list[str]:
    """Standardise column names and prevent duplicate names."""
    seen: dict[str, int] = {}
    out = []

    for c in cols:
        name = re.sub(
            r"[^0-9a-zA-Z]+",
            "_",
            str(c if c is not None else "")
        ).strip("_").lower() or "column"

        n = seen.get(name, 0)
        seen[name] = n + 1

        out.append(
            name if n == 0 else f"{name}_{n + 1}"
        )

    return out


def _validate_sales(df: pd.DataFrame, log: list[str], stats: dict):
    """
    Validate common retail sales calculations.

    Formula:
    quantity * unit_price * (1 - discount_pct / 100)

    This only reports mismatches. It does not overwrite sales.
    """

    required = {
        "quantity",
        "unit_price",
        "discount_pct",
        "sales"
    }

    if not required.issubset(df.columns):
        stats["sales_mismatches"] = None
        return

    quantity = pd.to_numeric(
        df["quantity"], errors="coerce"
    )

    unit_price = pd.to_numeric(
        df["unit_price"], errors="coerce"
    )

    discount = pd.to_numeric(
        df["discount_pct"], errors="coerce"
    )

    sales = pd.to_numeric(
        df["sales"], errors="coerce"
    )

    valid = (
        quantity.notna()
        & unit_price.notna()
        & discount.notna()
        & sales.notna()
        & discount.between(0, 100)
        & (quantity >= 0)
        & (unit_price >= 0)
        & (sales >= 0)
    )

    expected = (
        quantity
        * unit_price
        * (1 - discount / 100)
    )

    tolerance = np.maximum(
        expected.abs() * 0.01,
        0.01
    )

    inconsistent = valid & (
        (sales - expected).abs() > tolerance
    )

    mismatch_count = int(inconsistent.sum())

    stats["sales_mismatches"] = mismatch_count

    if mismatch_count:
        log.append(
            f"Sales validation: found {mismatch_count} "
            "row(s) with inconsistent sales calculations. "
            "Original sales values were preserved."
        )
    else:
        log.append(
            "Sales validation: no calculation mismatches found."
        )


def clean_dataframe(
    df: pd.DataFrame,
    missing: str = "auto",
    outliers: str = "flag",
    drop_duplicates: bool = True,
    max_missing_col: float = 0.6
):
    """
    Clean a DataFrame.

    missing:
        'auto'      -> median for numbers, Unknown for text
        'drop_rows' -> remove rows containing missing values
        'keep'      -> preserve missing values

    outliers:
        'flag' -> detect and report outliers
        'cap'  -> cap outliers using 1.5 x IQR fences
        'off'  -> skip outlier detection

    drop_duplicates:
        True  -> remove duplicate rows
        False -> preserve duplicate rows

    max_missing_col:
        Remove columns whose missing-value percentage
        exceeds this threshold.
    """

    log: list[str] = []

    df = df.copy()

    stats = {
        "rows_before": len(df),
        "cols_before": df.shape[1],
        "duplicates_removed": 0,
        "outliers_detected": 0,
        "outliers_capped": 0,
        "sales_mismatches": None
    }

    # Validate options
    missing = str(missing).strip().lower()
    outliers = str(outliers).strip().lower()

    if missing not in {"auto", "drop_rows", "keep"}:
        log.append(
            f"Unknown missing-value strategy '{missing}'. "
            "Using 'auto'."
        )
        missing = "auto"

    if outliers not in {"flag", "cap", "off"}:
        log.append(
            f"Unknown outlier strategy '{outliers}'. "
            "Using 'flag'."
        )
        outliers = "flag"

    max_missing_col = float(max_missing_col)

    if not 0 <= max_missing_col <= 1:
        raise ValueError(
            "max_missing_col must be between 0 and 1."
        )

    # Handle completely empty input
    if df.empty or df.shape[1] == 0:
        stats.update(
            rows_after=len(df),
            cols_after=df.shape[1],
            missing_before=0,
            missing_after=0,
            cells_before=0,
            cells_after=0
        )

        log.append("The uploaded dataset is empty.")

        return df, log, stats

    # Fix header
    df = _fix_header(df, log)

    # Standardise column names
    old = list(df.columns)

    df.columns = _normalize_columns(df.columns)

    n_renamed = sum(
        str(a) != b
        for a, b in zip(old, df.columns)
    )

    if n_renamed:
        log.append(
            f"Standardised {n_renamed} column name(s) to snake_case"
        )

    # Remove completely empty rows and columns
    shape = df.shape

    df = (
        df.dropna(how="all")
        .dropna(axis=1, how="all")
    )

    if df.shape[0] < shape[0]:
        log.append(
            f"Removed {shape[0] - df.shape[0]} "
            "completely empty row(s)"
        )

    if df.shape[1] < shape[1]:
        log.append(
            f"Removed {shape[1] - df.shape[1]} "
            "completely empty column(s)"
        )

    # Clean text and placeholders
    n_tokens = 0

    for c in df.columns:
        if _is_text(df[c]):
            s = (
                df[c]
                .astype("string")
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )

            is_null = (
                s.str.lower()
                .isin(NULL_TOKENS)
                & s.notna()
            ).fillna(False)

            n_tokens += int(is_null.sum())

            df[c] = _obj(s.mask(is_null))

    if n_tokens:
        log.append(
            f"Converted {n_tokens} placeholder value(s) "
            "to proper missing values"
        )

    stats["missing_before"] = int(
        df.isna().sum().sum()
    )

    stats["cells_before"] = int(df.size)

    # Type inference
    for c in list(df.columns):
        s = df[c]

        if not _is_text(s):
            continue

        nn = s.dropna()

        if nn.empty:
            continue

        strs = nn.astype(str)
        low = strs.str.lower()

        # Boolean conversion
        if low.isin(BOOL_MAP).all():
            df[c] = (
                s.map(
                    lambda v: BOOL_MAP.get(str(v).lower())
                    if pd.notna(v)
                    else pd.NA
                )
                .astype("boolean")
            )

            log.append(
                f"'{c}': converted to true/false"
            )

            continue

        # Numeric conversion
        if not strs.str.match(r"^0\d+$").any():
            num = _to_numeric(s)

            if num.notna().sum() / len(nn) >= 0.9:
                lost = int(
                    s.notna().sum() - num.notna().sum()
                )

                if (
                    num.notna().all()
                    and (num % 1 == 0).all()
                ):
                    num = num.astype("int64")

                df[c] = num

                msg = (
                    f"'{c}': converted text to numbers"
                )

                if strs.str.contains(
                    r"[,$€£₹%]"
                ).any():
                    msg += (
                        " (stripped currency symbols "
                        "and thousands separators)"
                    )

                if lost:
                    msg += (
                        f"; {lost} unreadable value(s) "
                        "set to missing"
                    )

                log.append(msg)

                continue

        # Date conversion
        if strs.str.match(DATE_RE).mean() >= 0.8:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                try:
                    dt = pd.to_datetime(
                        s,
                        errors="coerce",
                        format="mixed"
                    )
                except (TypeError, ValueError):
                    dt = pd.to_datetime(
                        s,
                        errors="coerce"
                    )

            if dt.notna().sum() / len(nn) >= 0.9:
                df[c] = dt

                log.append(
                    f"'{c}': parsed as dates"
                )

    # Harmonise inconsistent text labels
    for c in df.columns:
        s = df[c]

        if not _is_text(s):
            continue

        nn = s.dropna()

        if nn.empty:
            continue

        if not (
            nn.nunique() <= 50
            or nn.nunique() / len(nn) < 0.5
        ):
            continue

        key = s.str.lower()

        canon = s.groupby(key).agg(
            lambda x: x.value_counts().idxmax()
        )

        new = key.map(canon).where(s.notna())

        changed = int(
            (s.notna() & (new != s)).sum()
        )

        if changed:
            df[c] = new

            log.append(
                f"'{c}': unified {changed} "
                "inconsistently written label(s)"
            )

    # Remove duplicate rows
    if drop_duplicates:
        n = len(df)

        df = df.drop_duplicates()

        stats["duplicates_removed"] = n - len(df)

        if n > len(df):
            log.append(
                f"Removed {n - len(df)} duplicate row(s)"
            )

    # Remove mostly empty columns
    ratio = df.isna().mean()

    sparse = [
        c for c in df.columns
        if ratio[c] > max_missing_col
    ]

    if sparse:
        df = df.drop(columns=sparse)

        log.append(
            f"Dropped {len(sparse)} mostly-empty "
            f"column(s) (> {int(max_missing_col * 100)}% missing): "
            f"{', '.join(sparse)}"
        )

    # Handle missing values
    if missing == "drop_rows":
        n = len(df)

        df = df.dropna()

        log.append(
            f"Dropped {n - len(df)} row(s) "
            "containing missing values"
        )

    elif missing == "auto":
        for c in df.columns:
            n_na = int(df[c].isna().sum())

            if not n_na:
                continue

            if (
                pd.api.types.is_bool_dtype(df[c])
                or pd.api.types.is_datetime64_any_dtype(df[c])
            ):
                log.append(
                    f"'{c}': {n_na} missing value(s) retained "
                    "(automatic filling not applied to boolean/date columns)"
                )
                continue

            if pd.api.types.is_numeric_dtype(df[c]):
                median = df[c].median()

                if pd.notna(median):
                    df[c] = df[c].fillna(median)

                    log.append(
                        f"'{c}': filled {n_na} missing "
                        "value(s) with the median"
                    )
            else:
                df[c] = df[c].fillna("Unknown")

                log.append(
                    f"'{c}': filled {n_na} missing "
                    "value(s) with 'Unknown'"
                )

    elif missing == "keep":
        log.append(
            "Missing values were preserved as requested"
        )

    # Outlier detection and handling
    if outliers != "off":
        for c in df.columns:
            s = df[c]

            if (
                pd.api.types.is_bool_dtype(s)
                or not pd.api.types.is_numeric_dtype(s)
                or s.nunique(dropna=True) <= 10
            ):
                continue

            valid = s.dropna()

            if len(valid) < 4:
                continue

            q1 = valid.quantile(0.25)
            q3 = valid.quantile(0.75)

            iqr = q3 - q1

            if not np.isfinite(iqr) or iqr <= 0:
                continue

            # Standard 1.5 x IQR fences
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr

            mask = (
                s.notna()
                & ((s < lo) | (s > hi))
            )

            n_out = int(mask.sum())

            if n_out == 0:
                continue

            stats["outliers_detected"] += n_out

            if outliers == "cap":
                df[c] = s.clip(
                    lower=lo,
                    upper=hi
                )

                stats["outliers_capped"] += n_out

                log.append(
                    f"'{c}': capped {n_out} outlier(s) "
                    f"to [{lo:,.2f}, {hi:,.2f}]"
                )

            else:
                log.append(
                    f"'{c}': detected {n_out} outlier(s); "
                    "values retained. Select 'cap' to limit them."
                )

    # Validate sales calculations
    _validate_sales(df, log, stats)

    # Finalise dataset
    df = df.reset_index(drop=True)

    stats.update(
        rows_after=len(df),
        cols_after=df.shape[1],
        missing_after=int(df.isna().sum().sum()),
        cells_after=int(df.size)
    )

    if not log:
        log.append(
            "Data was already clean. No changes were needed."
        )

    return df, log, stats

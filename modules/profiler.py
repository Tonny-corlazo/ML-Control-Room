"""modules/profiler.py — Schema-agnostic column profiling.

Inspects columns by data shape/dtype, never by hardcoded column names.
"""
import re
import pandas as pd
import numpy as np
from collections import Counter


def profile_columns(df: pd.DataFrame) -> dict:
    """Return a profile dict for every column in df."""
    profiles = {}
    n = len(df)

    for col in df.columns:
        s = df[col]
        n_unique = s.nunique(dropna=True)
        n_missing = int(s.isna().sum())
        dtype = _classify_dtype(s)

        is_identity = (n_unique == n and n > 10) or (n_unique > 0.95 * n and n > 20)
        is_constant = n_unique <= 1
        is_high_card = dtype in ("categorical", "text") and n_unique > 20
        is_date_like = dtype == "date"
        has_prefix, prefix_preview = (
            _detect_prefix(s) if dtype in ("categorical", "text") else (False, [])
        )

        numeric_stats = None
        if dtype == "numeric":
            numeric_stats = {
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.min()),
                "max": float(s.max()),
                "median": float(s.median()),
                "n_outliers": int(_count_outliers(s)),
            }

        profiles[col] = {
            "dtype": dtype,
            "n_unique": int(n_unique),
            "n_missing": n_missing,
            "missing_pct": round(100 * n_missing / n, 1) if n else 0.0,
            "is_identity": bool(is_identity),
            "is_constant": bool(is_constant),
            "is_high_cardinality": bool(is_high_card),
            "is_date_like": bool(is_date_like),
            "likely_has_prefix": bool(has_prefix),
            "prefix_preview": prefix_preview,
            "numeric_stats": numeric_stats,
            "sample_values": s.dropna().head(3).tolist(),
        }
    return profiles


def _classify_dtype(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
        if _looks_like_date(s):
            return "date"
        return "categorical"
    return "text"


def _looks_like_date(s: pd.Series) -> bool:
    sample = s.dropna().head(50)
    if len(sample) < 3:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce")
        return parsed.notna().mean() > 0.7
    except Exception:
        return False


def _detect_prefix(s: pd.Series):
    """Detect leading alphabetic/word prefixes like 'Mr.', 'C85', 'PC 17599'.
    Detect prefixes ONLY if there is meaningful suffix after them."""

    sample = s.dropna().astype(str).head(200)
    if len(sample) < 10:
        return False, []

    prefixes = []
    suffix_lengths = []
    for v in sample:
        m = re.match(r"^([A-Za-z]+[A-Za-z./]*)(.*)", v)
        if m:
            prefixes.append(m.group(1)[:8])
            suffix_lengths.append(len(m.group(2).strip()))
        else:
            prefixes.append("")
            suffix_lengths.append(0)

    #Only flag if prefixes exists AND suffixes are non-trivial
    avg_suffix = np.mean(suffix_lengths)
    if avg_suffix < 2:
        return False, []
    from collections import Counter
    counts = Counter(prefixes)
    top = counts.most_common(6)
    if len(counts) <= 20 and top and top[0][1] / len(sample) > 0.25:
        return True, [p for p, _ in top if p]
    return False, []

def _count_outliers(s: pd.Series) -> int:
    if s.count() < 10:
        return 0
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((s < lower) | (s > upper)).sum())
"""
trust.py

Data Trust grade — the scorecard over the raw upload, computed before
any cleaning. Four sub-scores (completeness, timestamp integrity, sensor
plausibility, duplicates) combine into a 0–100 score and an A–F grade
with a plain-English fix list.

Weights, grade bounds and per-schema plausibility bounds live in
config.py: this module contains no thresholds of its own.
"""

from __future__ import annotations

import pandas as pd

import config

SUBSCORE_KEYS = ("completeness", "timestamps", "plausibility", "duplicates")


def grade_for_score(score: float) -> str:
    """
    Map a 0–100 trust score to its letter grade.

    Parameters:
        score (float): weighted mean of the sub-scores, 0–100

    Returns:
        str: the first letter in config.TRUST_GRADE_BOUNDS whose
            threshold the score meets (A is best, F is worst)
    """
    for letter, threshold in config.TRUST_GRADE_BOUNDS:
        if score >= threshold:
            return letter
    return config.TRUST_GRADE_BOUNDS[-1][0]


def _clamp(value: float) -> float:
    """
    Clamp a percentage into the closed 0–100 range and round to 1 dp.

    Parameters:
        value (float): raw percentage

    Returns:
        float: value bounded to [0.0, 100.0], rounded to one decimal
    """
    return round(max(0.0, min(100.0, value)), 1)


def _parsed_timestamps(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """
    Best-effort strict parse of the schema's datetime column.

    Tries the registered primary format, then each alternate, and keeps
    the format that parsed the most rows (never a mixed parse).

    Parameters:
        df (pd.DataFrame): raw upload
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        pd.Series: parsed timestamps with unparseable rows as NaT

    Assumptions:
        - The datetime column exists (ingest validates that first).
    """
    col = cfg["datetime_col"]
    if col not in df.columns or df.empty:
        return pd.Series(dtype="datetime64[ns]")
    if pd.api.types.is_datetime64_any_dtype(df[col]):
        return df[col]
    raw = df[col].astype(str).str.strip()
    formats = [cfg["date_format"], *cfg.get("alternate_date_formats", [])]
    best = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    best_count = -1
    for fmt in formats:
        candidate = pd.to_datetime(raw, format=fmt, errors="coerce")
        count = int(candidate.notna().sum())
        if count > best_count:
            best, best_count = candidate, count
        if count == len(df):
            break
    return best


def _score_completeness(df: pd.DataFrame, cfg: dict) -> tuple[float, int, list[str]]:
    """
    Score the share of non-empty cells across the schema's required columns.

    Parameters:
        df (pd.DataFrame): raw upload
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        tuple: (sub-score, empty-cell count, column names with empties)
    """
    cols = [c for c in cfg["required_columns"] if c in df.columns]
    total = len(df) * len(cols)
    if total == 0:
        return 100.0, 0, []
    nulls_per_col = df[cols].isna().sum()
    empty_cols = [c for c in cols if int(nulls_per_col.get(c, 0)) > 0]
    empty_cells = int(nulls_per_col.sum())
    return _clamp(100.0 * (1.0 - empty_cells / total)), empty_cells, empty_cols


def _score_timestamps(
    df: pd.DataFrame, cfg: dict
) -> tuple[float, float, int, int]:
    """
    Score timestamp integrity: parse rate × share of the expected grid.

    Parameters:
        df (pd.DataFrame): raw upload
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        tuple: (sub-score, parse fraction, missing intervals, expected intervals)
    """
    if df.empty:
        return 100.0, 1.0, 0, 0
    parsed = _parsed_timestamps(df, cfg)
    parse_fraction = float(parsed.notna().mean())
    valid = parsed.dropna()
    if valid.empty:
        return 0.0, parse_fraction, 0, 0
    unique = valid.drop_duplicates().sort_values()
    interval_minutes = int(cfg.get("interval_minutes") or 1)
    span = unique.max() - unique.min()
    expected = int(span / pd.Timedelta(minutes=interval_minutes)) + 1
    present = int(len(unique))
    coverage = min(1.0, present / expected) if expected > 0 else 1.0
    missing = max(0, expected - present)
    return _clamp(100.0 * parse_fraction * coverage), parse_fraction, missing, expected


def _score_plausibility(
    df: pd.DataFrame, cfg: dict
) -> tuple[float, int, list[str]]:
    """
    Score the share of numeric values inside the registry's physical bounds.

    Parameters:
        df (pd.DataFrame): raw upload
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        tuple: (sub-score, out-of-bounds count, offending column names)
    """
    bounds = cfg.get("trust", {}).get("bounds", {})
    total = 0
    bad = 0
    offending: list[str] = []
    for col, (low, high) in bounds.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        total += int(len(series))
        mask = pd.Series(False, index=series.index)
        if low is not None:
            mask |= series < low
        if high is not None:
            mask |= series > high
        col_bad = int(mask.sum())
        if col_bad:
            bad += col_bad
            offending.append(col)
    if total == 0:
        return 100.0, 0, []
    return _clamp(100.0 * (1.0 - bad / total)), bad, offending


def _score_duplicates(df: pd.DataFrame) -> tuple[float, int]:
    """
    Score the share of rows that are exact duplicates.

    Parameters:
        df (pd.DataFrame): raw upload

    Returns:
        tuple: (sub-score, duplicate-row count)
    """
    if df.empty:
        return 100.0, 0
    dupes = int(df.duplicated().sum())
    return _clamp(100.0 * (1.0 - dupes / len(df))), dupes


def assess_trust(df: pd.DataFrame, schema: str) -> dict:
    """
    Grade the trustworthiness of a raw upload before any cleaning.

    Parameters:
        df (pd.DataFrame): raw upload as loaded (or merged) by ingest
        schema (str): registered schema name in config.SCHEMA_REGISTRY

    Returns:
        dict: {'schema', 'rows', 'score', 'grade', 'subscores',
            'findings'} where 'findings' is a plain-English fix list
            capped at config.TRUST_FINDING_LIMIT lines

    Assumptions:
        - df passed ingest validation (required columns are present)
    """
    cfg = config.SCHEMA_REGISTRY[schema]

    completeness, empty_cells, empty_cols = _score_completeness(df, cfg)
    timestamps, parse_fraction, missing_intervals, _expected = _score_timestamps(df, cfg)
    plausibility, bad_values, bad_cols = _score_plausibility(df, cfg)
    duplicates, dupes = _score_duplicates(df)

    subscores = {
        "completeness": completeness,
        "timestamps": timestamps,
        "plausibility": plausibility,
        "duplicates": duplicates,
    }
    score = round(
        sum(subscores[key] * config.TRUST_WEIGHTS[key] for key in SUBSCORE_KEYS),
        1,
    )

    findings: list[str] = []
    if parse_fraction < 1.0:
        findings.append(
            f"Only {parse_fraction:.0%} of timestamps parsed under the "
            "registered date format — fix the timestamp column."
        )
    if missing_intervals > 0:
        findings.append(
            f"{missing_intervals:,} intervals are missing from the "
            f"{cfg.get('interval_minutes')}-minute grid — check for gaps "
            "in the export."
        )
    if empty_cells > 0:
        listed = ", ".join(empty_cols[:3])
        findings.append(
            f"{empty_cells:,} empty cells in {len(empty_cols)} column(s) "
            f"({listed}) — fill or drop them."
        )
    if dupes > 0:
        findings.append(
            f"{dupes:,} exact duplicate rows — remove them before the "
            "next export."
        )
    if bad_values > 0:
        listed = ", ".join(bad_cols[:3])
        findings.append(
            f"{bad_values:,} values outside the plausible range "
            f"({listed}) — check the sensor or the unit."
        )
    if not findings:
        findings.append(
            "No issues found — the upload matches the schema contract."
        )

    return {
        "schema": schema,
        "rows": int(len(df)),
        "score": score,
        "grade": grade_for_score(score),
        "subscores": subscores,
        "findings": findings[: config.TRUST_FINDING_LIMIT],
    }


def combine_trust(results: list[dict]) -> dict | None:
    """
    Combine per-file trust results (batch mode) into one scorecard.

    Sub-scores are row-weighted; the score and grade are recomputed
    from the combined sub-scores.

    Parameters:
        results (list[dict]): assess_trust outputs, one per source file

    Returns:
        dict | None: combined result, or None when the list is empty

    Assumptions:
        - Every entry has the shape returned by assess_trust
    """
    entries = [r for r in results if r]
    if not entries:
        return None
    if len(entries) == 1:
        return entries[0]

    total_rows = sum(int(r.get("rows", 0)) for r in entries) or 1
    subscores = {
        key: round(
            sum(r["subscores"][key] * int(r.get("rows", 0)) for r in entries)
            / total_rows,
            1,
        )
        for key in SUBSCORE_KEYS
    }
    score = round(
        sum(subscores[key] * config.TRUST_WEIGHTS[key] for key in SUBSCORE_KEYS),
        1,
    )
    findings: list[str] = []
    for entry in entries:
        for finding in entry.get("findings", []):
            if finding not in findings:
                findings.append(finding)
    return {
        "schema": entries[0].get("schema"),
        "rows": total_rows,
        "score": score,
        "grade": grade_for_score(score),
        "subscores": subscores,
        "findings": findings[: config.TRUST_FINDING_LIMIT],
    }

"""
test_trust.py

Tests for the Data Trust grade: sub-score maths, grade bounds, the
plain-English fix list, batch combination, and the scorecard in both
report formats.
"""

import openpyxl
import pytest

import config
import export
import html_export
import trust


def test_grade_bounds_cover_the_scale_and_descend():
    """Bounds in config are descending and span A (best) to F (worst)."""
    thresholds = [threshold for _, threshold in config.TRUST_GRADE_BOUNDS]
    assert thresholds == sorted(thresholds, reverse=True)
    assert thresholds[-1] == 0.0
    letters = [letter for letter, _ in config.TRUST_GRADE_BOUNDS]
    assert letters[0] == "A" and letters[-1] == "F"


def test_weights_sum_to_one():
    """Weights combine the four sub-scores into one 0–100 score."""
    assert sum(config.TRUST_WEIGHTS.values()) == pytest.approx(1.0)
    assert set(config.TRUST_WEIGHTS) == set(config.TRUST_SUBSCORE_LABELS)


@pytest.mark.parametrize(
    "score,letter",
    [(100.0, "A"), (90.0, "A"), (89.9, "B"), (80.0, "B"),
     (70.0, "C"), (60.0, "D"), (59.9, "F"), (0.0, "F")],
)
def test_grade_for_score(score, letter):
    """Each threshold maps to its letter, boundaries included."""
    assert trust.grade_for_score(score) == letter


def test_clean_upload_scores_a(wind_df):
    """A clean synthetic wind upload has no issues and grades A."""
    result = trust.assess_trust(wind_df, "wind")
    assert result["grade"] == "A"
    assert result["score"] == 100.0
    assert all(v == 100.0 for v in result["subscores"].values())
    assert result["findings"] == [
        "No issues found — the upload matches the schema contract."
    ]


def test_dirty_upload_lowers_completeness_and_duplicates(wind_df_with_issues):
    """Duplicates and blanks must cost points and appear in the fix list."""
    result = trust.assess_trust(wind_df_with_issues, "wind")
    assert result["subscores"]["completeness"] < 100.0
    assert result["subscores"]["duplicates"] < 100.0
    joined = " ".join(result["findings"]).lower()
    assert "duplicate" in joined
    assert "empty" in joined


def test_implausible_values_lower_plausibility(wind_df):
    """A value outside the registry bounds is flagged in plain English."""
    df = wind_df.copy()
    df.loc[3, config.COL_WIND_SPEED] = 99.0
    result = trust.assess_trust(df, "wind")
    assert result["subscores"]["plausibility"] < 100.0
    assert any("plausible" in finding for finding in result["findings"])


def test_missing_intervals_lower_timestamp_integrity(wind_df):
    """Gaps in the cadence grid are counted as missing intervals."""
    df = wind_df.drop(index=[5, 6, 7]).reset_index(drop=True)
    result = trust.assess_trust(df, "wind")
    assert result["subscores"]["timestamps"] < 100.0
    assert any("intervals are missing" in f for f in result["findings"])


def test_combine_trust_weights_subscores_by_rows(wind_df):
    """Batch combination is row-weighted and recomputes score and grade."""
    good = trust.assess_trust(wind_df, "wind")
    df = wind_df.copy()
    df.loc[0, config.COL_WIND_SPEED] = 99.0
    bad = trust.assess_trust(df, "wind")
    combined = trust.combine_trust([good, bad])
    assert combined["rows"] == good["rows"] + bad["rows"]
    assert combined["subscores"]["plausibility"] < 100.0
    assert combined["subscores"]["plausibility"] > bad["subscores"]["plausibility"]
    assert combined["grade"] in {"A", "B", "C", "D", "F"}
    assert trust.combine_trust([]) is None


def test_html_scorecard_shows_grade_subscores_and_fix_list(wind_df_with_issues):
    """The Trust block renders grade, sub-scores and the plain-English list."""
    result = trust.assess_trust(wind_df_with_issues, "wind")
    block = html_export._render_trust_scorecard(result)
    assert 'id="trust"' in block
    assert result["grade"] in block
    assert f"{result['score']:.1f}" in block
    assert "What to fix first" in block
    for label in config.TRUST_SUBSCORE_LABELS.values():
        assert label in block


def test_excel_summary_carries_the_trust_grade(wind_df, wind_harness, tmp_path):
    """The Summary sheet shows the Data Trust grade and every sub-score."""
    build, output_dir, _ = wind_harness
    clean_df, run_id, results, chart_paths = build(wind_df)
    result = trust.assess_trust(wind_df, "wind")
    path = export.export(
        clean_df, results, chart_paths, [run_id], tmp_path, "wind",
        trust=result,
    )
    wb = openpyxl.load_workbook(path)
    summary = wb["Summary"]
    cells = {
        cell.value
        for row in summary.iter_rows()
        for cell in row
        if cell.value is not None
    }
    assert "Data Trust Grade" in cells
    assert any(
        isinstance(value, str) and value.startswith(f"{result['grade']} (score ")
        for value in cells
    )
    for label in config.TRUST_SUBSCORE_LABELS.values():
        assert label in cells


def test_trust_bounds_exist_for_every_schema():
    """Each registered schema declares plausibility bounds for its sensors."""
    for name, cfg in config.SCHEMA_REGISTRY.items():
        bounds = cfg.get("trust", {}).get("bounds")
        assert bounds, f"{name} has no trust bounds"
        for low, high in bounds.values():
            assert low is None or isinstance(low, float)
            assert high is None or isinstance(high, float)
            if low is not None and high is not None:
                assert low < high

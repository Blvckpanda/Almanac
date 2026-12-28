"""
test_forecast_benchmark.py

Tests for the benchmark helper functions in
scripts/run_forecast_benchmark.py — formatting, the skill-gate verdict,
Markdown rendering and regression detection. The backtest itself is
exercised end-to-end by the Forecast benchmark workflow.
"""

import copy

import scripts.run_forecast_benchmark as bench


def _results() -> dict:
    """A tiny two-horizon benchmark result: one passing, one failing gate."""
    return {
        "app_version": "test",
        "cases": [
            {
                "key": "wind",
                "label": "Wind turbine SCADA (Kaggle)",
                "schema": "wind",
                "dataset": "data/turbine.csv",
                "rows": 100,
                "interval_minutes": 10,
                "horizons": [
                    {
                        "steps": 6, "interval_minutes": 10, "nmae": 0.1,
                        "nrmse": 0.2, "skill_score_mae": 0.05,
                        "pinball_p10": 1.0, "pinball_p50": 0.5,
                        "pinball_p90": 1.0, "coverage": 0.8,
                        "n_predictions": 50,
                    },
                    {
                        "steps": 36, "interval_minutes": 10, "nmae": 0.2,
                        "nrmse": 0.3, "skill_score_mae": -0.02,
                        "pinball_p10": 2.0, "pinball_p50": 1.0,
                        "pinball_p90": 2.0, "coverage": 0.7,
                        "n_predictions": 50,
                    },
                ],
            }
        ],
    }


def test_format_horizon_and_gate_verdict():
    """Horizon labels are hours + steps; the gate verdict is a plain yes/no."""
    assert bench.format_horizon(6, 10) == "1.0 h (6 steps)"
    assert bench.format_horizon(96, 15) == "24.0 h (96 steps)"
    assert bench.gate_verdict(0.05) == "passes"
    assert bench.gate_verdict(0.0) == "no better"
    assert bench.gate_verdict(-0.1) == "no better"


def test_render_markdown_states_pass_and_fail_horizons():
    """The table carries every metric and names where the gate passes."""
    md = bench.render_markdown(_results())
    assert "# Forecast benchmark" in md
    assert "| Horizon | nMAE | nRMSE | Skill vs persistence |" in md
    assert "1.0 h (6 steps)" in md
    assert "passes" in md
    assert "no better" in md
    assert "**Skill gate passes:** 1.0 h (6 steps)." in md
    assert "**No better than persistence:** 6.0 h (36 steps)" in md


def test_compare_benchmark_flags_regression_and_drift():
    """A lower skill score is a regression; a changed metric is drift."""
    fresh = _results()
    assert bench.compare_benchmark(fresh, fresh) == []

    regressed = copy.deepcopy(fresh)
    regressed["cases"][0]["horizons"][0]["skill_score_mae"] = 0.01
    issues = bench.compare_benchmark(fresh, regressed)
    assert any("SKILL REGRESSION" in issue for issue in issues)

    drifted = copy.deepcopy(fresh)
    drifted["cases"][0]["horizons"][0]["nmae"] = 0.11
    issues = bench.compare_benchmark(fresh, drifted)
    assert any("nmae changed" in issue for issue in issues)


def test_compare_benchmark_flags_missing_cases_and_horizons():
    """A new horizon or a missing dataset case is reported as stale."""
    fresh = _results()
    new_case = copy.deepcopy(fresh["cases"][0])
    new_case["key"] = "solar_weather"
    fresh["cases"].append(new_case)
    issues = bench.compare_benchmark(_results(), fresh)
    assert any("missing from the committed table" in issue for issue in issues)

    extra_horizon = copy.deepcopy(fresh)
    extra_horizon["cases"][0]["horizons"].append(
        {**extra_horizon["cases"][0]["horizons"][0], "steps": 144}
    )
    issues = bench.compare_benchmark(_results(), extra_horizon)
    assert any("new horizon" in issue for issue in issues)

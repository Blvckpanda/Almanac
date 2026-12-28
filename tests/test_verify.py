"""
test_verify.py

Tests for report provenance: the proof block in the HTML report, the
method note appendix, and --verify recomputing the fingerprint from the
inputs and parameters.
"""

import pipeline


def _write_csv(wind_df, tmp_path):
    """Write the synthetic wind frame to a CSV the pipeline can read."""
    path = tmp_path / "turbine.csv"
    wind_df.to_csv(path, index=False)
    return path


def _build_report(wind_df, tmp_path):
    """Run the pipeline on the CSV and return (csv_path, report_path)."""
    csv_path = _write_csv(wind_df, tmp_path)
    result = pipeline.run_from_paths(
        csv_path,
        "wind",
        tmp_path / "out",
        fmt="html",
        log_path=tmp_path / "quality.log",
    )
    return csv_path, result.report_paths["html"]


def test_report_carries_proof_payload_and_method_note(wind_df, tmp_path):
    """The HTML report embeds the proof JSON, the Proof table and the method note."""
    _csv, report = _build_report(wind_df, tmp_path)
    html = report.read_text(encoding="utf-8")
    assert 'id="almanac-proof"' in html
    assert "Report fingerprint" in html
    assert "Generated at" in html
    assert 'id="method"' in html
    assert "Method note" in html
    assert "IEC 61400-12-1" in html
    assert "--verify" in html


def test_verify_report_round_trip(wind_df, tmp_path):
    """A report verifies against the inputs and parameters that made it."""
    csv_path, report = _build_report(wind_df, tmp_path)
    ok, issues = pipeline.verify_report(report, csv_path, "wind")
    assert ok, issues


def test_verify_report_detects_wrong_parameters(wind_df, tmp_path):
    """A different tariff no longer matches the report's parameters."""
    csv_path, report = _build_report(wind_df, tmp_path)
    ok, issues = pipeline.verify_report(report, csv_path, "wind", tariff=0.99)
    assert not ok
    assert any("Parameters differ" in issue for issue in issues)


def test_verify_report_detects_changed_dataset(wind_df, tmp_path):
    """Editing the CSV changes the dataset fingerprint and fails the check."""
    csv_path, report = _build_report(wind_df, tmp_path)
    csv_path.write_text(
        csv_path.read_text(encoding="utf-8").replace("100.0", "101.0"), encoding="utf-8"
    )
    ok, issues = pipeline.verify_report(report, csv_path, "wind")
    assert not ok
    assert any("Dataset fingerprint differs" in issue for issue in issues)


def test_verify_report_without_proof_block():
    """A report without a proof block fails cleanly."""
    html = "<html><body>no proof here</body></html>"
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "report.html"
        path.write_text(html, encoding="utf-8")
        ok, issues = pipeline.verify_report(path, path, "wind")
        assert not ok
        assert any("proof block" in issue for issue in issues)

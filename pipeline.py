"""
pipeline.py

Shared orchestration facade for the Energy Operations Data Dashboard.
Covers the full processing chain:

    LOAD → MERGE (when weather contract applies) → CLEAN → ANALYSE
    → DETECT → VISUALISE → EXPORT

Provides clean entry points for both CLI (main.py) and UI callers
(such as Streamlit), supporting file paths, in-memory DataFrames,
folder batch runs, and post-clean execution. Returns a structured
PipelineResult dataclass containing cleaned data, analysis frames,
chart paths, report paths, run IDs, and captured stage messages.

Silent by default when log=None: all stage messages are collected in
PipelineResult.messages without writing to stdout. Callers such as
main.py pass log=print to stream progress to the terminal.
"""

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import analyse
import clean
import config
import detect
import export
import findings
import fleet
import html_export
import ingest
import trust
import visualise

# The single definition of the post-clean stage sequence. pipeline.py
# drives it via run_post_clean; main.py re-exports it and tests drive
# it via conftest's wind_harness so the tested chain cannot drift from
# the shipped chain.
POST_CLEAN_STAGES = (analyse.analyse, detect.detect, visualise.visualise)

VALID_FORMATS = frozenset({"excel", "html", "both"})


@dataclass
class PipelineResult:
    """
    Structured output returned by every pipeline facade entry point.

    Attributes:
        clean_df (pd.DataFrame): cleaned SCADA DataFrame used downstream
        results (dict[str, pd.DataFrame]): analysis and anomaly frames
            keyed by stage result name (including 'anomalies')
        chart_paths (list[Path]): generated .png chart paths in order
        report_paths (dict[str, Path]): written report file paths keyed
            by format ('excel' and/or 'html')
        run_ids (list[str]): quality-log UUIDs associated with this run
        messages (list[str]): ordered stage notices emitted during the run
    """

    clean_df: pd.DataFrame
    results: dict[str, pd.DataFrame]
    chart_paths: list[Path]
    report_paths: dict[str, Path] = field(default_factory=dict)
    run_ids: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)


def dataset_fingerprint(paths: list[Path]) -> str:
    """
    Return a short, stable SHA-256 fingerprint of the input file bytes.

    Every Proof block carries this fingerprint so a report can be tied
    back to the exact dataset that produced it.

    Parameters:
        paths (list[Path]): input files in a fixed order

    Returns:
        str: first 16 hex characters of the SHA-256 over the file bytes,
            prefixed with "sha256:"
    """
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return "sha256:" + digest.hexdigest()[:16]


def report_fingerprint(dataset_fp: str | None, params: dict) -> str:
    """
    Return the report fingerprint: dataset fingerprint plus parameters.

    Parameters:
        dataset_fp (str | None): dataset fingerprint string
        params (dict): the parameters that shaped the run

    Returns:
        str: "sha256:" + first 16 hex characters of the canonical JSON hash
    """
    payload = json.dumps(
        {"dataset": dataset_fp, "params": params}, sort_keys=True
    )
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def verify_report(
    report_path: Path,
    file_path: Path,
    schema: str,
    weather_file: Path | None = None,
    dc_scale: float = 1.0,
    tariff: float | None = None,
    currency: str | None = None,
    forecast_steps: int | None = None,
) -> tuple[bool, list[str]]:
    """
    Recompute a report's fingerprint from the inputs and check it.

    Parameters:
        report_path (Path): the HTML report carrying the proof block
        file_path (Path): the primary SCADA CSV used for the report
        schema (str): schema name used for the report
        weather_file (Path | None): weather CSV when the schema needs one
        dc_scale (float): explicit DC multiplier used
        tariff (float | None): tariff used (defaults to config)
        currency (str | None): currency code used (defaults to config)
        forecast_steps (int | None): forecast horizon used, if any

    Returns:
        tuple[bool, list[str]]: (verified, list of plain-English issues)

    Assumptions:
        - report_path is a report produced by this pipeline version.
    """
    text = Path(report_path).read_text(encoding="utf-8")
    marker = 'id="almanac-proof">'
    issues: list[str] = []
    if marker not in text:
        return False, ["No proof block found in the report."]
    raw = text.split(marker, 1)[1].split("</script>", 1)[0]
    try:
        proof = json.loads(raw)
    except json.JSONDecodeError:
        return False, ["The proof block is not valid JSON."]

    paths = [Path(file_path)]
    if weather_file is not None:
        paths.append(Path(weather_file))
    dataset_fp = dataset_fingerprint(paths)
    params = {
        "schema": schema,
        "dc_scale": float(dc_scale),
        "tariff": round(
            float(config.DEFAULT_TARIFF_PER_KWH if tariff is None else tariff), 4
        ),
        "currency": (
            config.DEFAULT_CURRENCY if currency is None else currency
        ).upper(),
        "forecast_steps": forecast_steps,
    }
    if proof.get("dataset_fingerprint") != dataset_fp:
        issues.append(
            f"Dataset fingerprint differs: report {proof.get('dataset_fingerprint')}"
            f" vs recomputed {dataset_fp}"
        )
    if proof.get("parameters") != params:
        issues.append(
            f"Parameters differ: report {proof.get('parameters')} vs {params}"
        )
    recomputed = report_fingerprint(dataset_fp, params)
    if proof.get("report_fingerprint") != recomputed:
        issues.append(
            f"Report fingerprint differs: report {proof.get('report_fingerprint')}"
            f" vs recomputed {recomputed}"
        )
    return (not issues), issues


def _make_emitter(
    messages: list[str],
    log: Callable[[str], None] | None,
) -> Callable[[str], None]:
    """
    Build a message sink that appends every message to messages and
    forwards it to log when provided.

    Parameters:
        messages (list[str]): mutable collector list for stage notices
        log (Callable[[str], None] | None): optional external logger
            (for example print); None suppresses stdout emission

    Returns:
        Callable[[str], None]: callback accepting one message string

    Assumptions:
        - messages is a list owned by the active pipeline invocation
    """

    def _emit(message: str) -> None:
        """Record message in messages and optionally forward to log."""
        messages.append(message)
        if log is not None:
            log(message)

    return _emit


def validate_schema_name(schema: str) -> dict:
    """
    Validate that schema exists in config.SCHEMA_REGISTRY and return
    its configuration dictionary.

    Parameters:
        schema (str): schema name to look up

    Returns:
        dict: registry configuration dictionary for schema

    Raises:
        SystemExit: if schema is not present in config.SCHEMA_REGISTRY
    """
    if schema not in config.SCHEMA_REGISTRY:
        valid = ", ".join(sorted(config.SCHEMA_REGISTRY.keys()))
        raise SystemExit(
            f"Error: Unknown schema '{schema}'. Valid schemas: {valid}."
        )
    return config.SCHEMA_REGISTRY[schema]


def validate_format(fmt: str) -> None:
    """
    Validate the requested output report format before running stages.

    Parameters:
        fmt (str): requested format ('excel', 'html', or 'both')

    Returns:
        None

    Raises:
        SystemExit: if fmt is not one of VALID_FORMATS
    """
    if fmt not in VALID_FORMATS:
        raise SystemExit(
            f"Error: Unknown report format '{fmt}'. "
            "Valid formats: excel, html, both."
        )


def validate_dc_scale(dc_scale: float, schema: str) -> None:
    """
    Validate dc_scale before loading any CSV files so single and batch
    runs fail fast with a plain-English error.

    Parameters:
        dc_scale (float): explicit multiplier for DC power
        schema (str): active schema name in config.SCHEMA_REGISTRY

    Returns:
        None

    Raises:
        SystemExit: if dc_scale is non-finite/non-positive or supplied
            for a schema without a DC power column
    """
    cfg = validate_schema_name(schema)
    if (
        isinstance(dc_scale, bool)
        or not isinstance(dc_scale, (int, float))
        or not math.isfinite(dc_scale)
        or dc_scale <= 0
    ):
        raise SystemExit(
            f"Error: --dc-scale must be a finite positive number "
            f"(got {dc_scale})."
        )
    if dc_scale != 1.0 and "dc_power_col" not in cfg:
        raise SystemExit(
            f"Error: --dc-scale is only valid for schemas with a DC power "
            f"column; '{schema}' does not declare one."
        )


def validate_weather_args(schema: str, has_weather: bool) -> None:
    """
    Validate whether a weather input matches the schema's registry
    contract.

    Parameters:
        schema (str): active schema name in config.SCHEMA_REGISTRY
        has_weather (bool): True when a weather file or DataFrame was
            supplied by the caller

    Returns:
        None

    Raises:
        SystemExit: if a two-file schema omits weather data or a
            single-file schema receives weather data
    """
    cfg = validate_schema_name(schema)
    needs_weather = "weather_required_columns" in cfg
    if needs_weather and not has_weather:
        raise SystemExit(
            f"Error: --schema {schema} requires --weather-file <path> "
            "with the plant-level weather sensor CSV."
        )
    if has_weather and not needs_weather:
        raise SystemExit(
            f"Error: --weather-file is only valid for schemas that "
            f"accept a weather file; '{schema}' does not."
        )


def _format_load_summary(df: pd.DataFrame) -> str:
    """
    Format the [LOAD] stage summary line shared by path, frame, and
    batch entry points.

    Parameters:
        df (pd.DataFrame): validated raw DataFrame

    Returns:
        str: formatted [LOAD] line
    """
    return f"[LOAD] {len(df):,} rows × {len(df.columns)} columns"


def _format_clean_summary(rows_before: int, rows_after: int) -> str:
    """
    Format the [CLEAN] stage summary line shared by path, frame, and
    batch entry points.

    Parameters:
        rows_before (int): row count before cleaning
        rows_after (int): row count after cleaning

    Returns:
        str: formatted [CLEAN] line
    """
    dropped = rows_before - rows_after
    return (
        f"[CLEAN] {rows_before:,} rows in → "
        f"{rows_after:,} rows clean ({dropped:,} dropped)"
    )


def run_post_clean(
    clean_df: pd.DataFrame,
    run_ids: str | list[str],
    schema: str,
    output_dir: Path,
    *,
    fmt: str = "both",
    log_path: Path | None = None,
    log: Callable[[str], None] | None = None,
    messages: list[str] | None = None,
    on_analyse: Callable[[dict[str, pd.DataFrame]], None] | None = None,
    forecast_steps: int | None = None,
    provenance: dict | None = None,
    trust: dict | None = None,
    tariff: float | None = None,
    currency: str | None = None,
) -> PipelineResult:
    """
    Run the shared post-clean stages: ANALYSE → DETECT → VISUALISE → EXPORT.

    This is the pipeline boundary for run IDs: whichever shape the
    caller passes (a single UUID string or a list from batch mode) is
    normalised here — exactly once — into a list[str] passed to both
    exporters.

    Parameters:
        clean_df (pd.DataFrame): clean DataFrame (single file or batch-
            concatenated with a source_file column)
        run_ids (str | list[str]): this run's UUID, or the list of
            per-file UUIDs in batch mode
        schema (str): a schema name from config.SCHEMA_REGISTRY
        output_dir (Path): directory to write charts and reports into
        fmt (str): report format — "excel", "html", or "both"
        log_path (Path | None): optional quality-log path override;
            defaults to config.LOG_PATH when None
        log (Callable[[str], None] | None): optional message sink
            (e.g. print). When None, no stdout is emitted.
        messages (list[str] | None): optional pre-populated collector
            list from upstream LOAD/CLEAN stages
        on_analyse (Callable[[dict[str, pd.DataFrame]], None] | None):
            optional hook invoked immediately after [ANALYSE] so CLI
            callers can print head previews without polluting library
            output

    Returns:
        PipelineResult: structured pipeline output with results, paths,
            run_ids, and captured stage messages

    Raises:
        SystemExit: with a plain-English message if any stage fails

    Assumptions:
        - clean_df has passed clean.clean() for schema
    """
    validate_schema_name(schema)
    validate_format(fmt)

    target_dir = Path(output_dir)
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise SystemExit(
            f"Error: Could not create output directory '{target_dir}': {e}"
        ) from e
    charts_dir = target_dir / "charts"

    normalised_ids: list[str] = (
        [run_ids] if isinstance(run_ids, str) else list(run_ids)
    )
    msg_list: list[str] = [] if messages is None else messages
    emit = _make_emitter(msg_list, log)

    analyse_fn, detect_fn, visualise_fn = POST_CLEAN_STAGES

    # ── ANALYSE ───────────────────────────────────────────────────
    try:
        results = analyse_fn(clean_df, schema, log=emit)
        emit("[ANALYSE]")
        if on_analyse is not None:
            on_analyse(results)
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Unexpected error during analysis: {e}") from e

    # ── DETECT ────────────────────────────────────────────────────
    try:
        results["anomalies"] = detect_fn(
            clean_df, schema, results=results, log=emit
        )
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(
            f"Unexpected error during anomaly detection: {e}"
        ) from e

    # ── PRICE THE FINDINGS ────────────────────────────────────────
    tariff_value = (
        config.DEFAULT_TARIFF_PER_KWH if tariff is None else float(tariff)
    )
    if tariff_value < 0:
        raise SystemExit("Error: --tariff must be zero or positive.")
    currency_value = (
        config.DEFAULT_CURRENCY if currency is None else str(currency)
    ).upper()
    results["anomalies"] = findings.price_ledger(
        results["anomalies"], tariff_value
    )
    if not clean_df.empty and "source_file" in clean_df.columns:
        results["fleet"] = fleet.build_fleet(
            clean_df, results["anomalies"], schema, currency_value
        )

    # ── FORECAST (optional) ───────────────────────────────────────
    forecast_info: dict | None = None
    if forecast_steps is not None:
        try:
            import forecasting
            from forecasting import ingest as forecast_ingest
            from forecasting import schemas as forecast_schemas

            if schema not in forecasting.config.SCHEMA_REGISTRY:
                supported = ", ".join(sorted(forecasting.config.SCHEMA_REGISTRY))
                raise SystemExit(
                    f"Error: --forecast is not available for schema '{schema}'. "
                    f"Forecastable schemas: {supported}."
                )
            emit(
                f"[FORECAST] Chronological backtest, horizon={forecast_steps} "
                f"step(s) at the schema's cadence..."
            )
            forecast_config = forecast_schemas.ForecastConfig(
                schema_name=schema, horizon_steps=forecast_steps, dc_scale=1.0
            )
            canonical_df = forecast_ingest.to_canonical_frame(
                clean_df, schema_name=schema, dc_scale=1.0, log=emit
            )
            forecast_result = forecasting.run_backtest(
                canonical_df,
                schema_name=schema,
                forecast_config=forecast_config,
                log=emit,
            )
            forecast_summary = forecast_result.metrics_summary
            forecast_info = {
                "horizon_steps": forecast_steps,
                "metrics": forecast_summary,
                "n_predictions": int(forecast_summary["n_predictions"]),
            }
            emit(
                f"[FORECAST] Complete: nMAE={forecast_summary['nmae']:.4f}, "
                f"Skill(MAE) vs persistence={forecast_summary['skill_score_mae']:.4f}"
            )
        except SystemExit:
            raise
        except Exception as e:
            raise SystemExit(f"Unexpected error during forecasting: {e}") from e

    # ── VISUALISE ─────────────────────────────────────────────────
    try:
        chart_paths = visualise_fn(results, schema, charts_dir=charts_dir)
        emit("[VISUALISE]")
        for path in chart_paths:
            emit(f"  Chart saved → {path}")
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Unexpected error during visualisation: {e}") from e

    # ── EXPORT ────────────────────────────────────────────────────
    report_paths: dict[str, Path] = {}
    try:
        emit("[EXPORT]")
        if fmt in ("excel", "both"):
            report_path = export.export(
                clean_df=clean_df,
                results=results,
                chart_paths=chart_paths,
                run_ids=normalised_ids,
                output_dir=target_dir,
                schema=schema,
                log_path=log_path,
                trust=trust,
                currency=currency_value,
                provenance=provenance,
            )
            report_paths["excel"] = report_path
            emit(f"Report saved → {report_path}")
        if fmt in ("html", "both"):
            html_path = html_export.export_html(
                clean_df=clean_df,
                results=results,
                chart_paths=chart_paths,
                schema=schema,
                output_dir=target_dir,
                run_ids=normalised_ids,
                log_path=log_path,
                forecast=forecast_info,
                provenance=provenance,
                trust=trust,
                tariff=tariff_value,
                currency=currency_value,
            )
            report_paths["html"] = html_path
            emit(f"Report saved → {html_path}")
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Unexpected error during export: {e}") from e

    return PipelineResult(
        clean_df=clean_df,
        results=results,
        chart_paths=chart_paths,
        report_paths=report_paths,
        run_ids=normalised_ids,
        messages=msg_list,
    )


def run_from_frames(
    raw_df: pd.DataFrame,
    schema: str,
    output_dir: Path,
    *,
    weather_df: pd.DataFrame | None = None,
    fmt: str = "both",
    dc_scale: float = 1.0,
    log_path: Path | None = None,
    log: Callable[[str], None] | None = None,
    on_analyse: Callable[[dict[str, pd.DataFrame]], None] | None = None,
    forecast_steps: int | None = None,
    tariff: float | None = None,
    currency: str | None = None,
) -> PipelineResult:
    """
    Run the full pipeline starting from in-memory DataFrame(s).

    Designed for callers holding parsed DataFrames or uploaded files
    (such as a web UI) without requiring an intermediate CSV on disk.
    Does not mutate raw_df or weather_df.

    Stages: VALIDATE → MERGE (when weather contract applies) → CLEAN →
    ANALYSE → DETECT → VISUALISE → EXPORT

    Parameters:
        raw_df (pd.DataFrame): primary SCADA DataFrame
        schema (str): a schema name from config.SCHEMA_REGISTRY
        output_dir (Path): directory to write charts and reports into
        weather_df (pd.DataFrame | None): optional plant-level weather
            DataFrame; required when the schema declares a weather contract
        fmt (str): report format — "excel", "html", or "both"
        dc_scale (float): explicit multiplier for DC power (default 1.0)
        log_path (Path | None): optional quality-log path override
        log (Callable[[str], None] | None): optional message sink
            (e.g. print). When None, no stdout is emitted.
        on_analyse (Callable[[dict[str, pd.DataFrame]], None] | None):
            optional post-analyse hook

    Returns:
        PipelineResult: structured pipeline output

    Raises:
        SystemExit: with a plain-English message if validation or any
            stage fails
    """
    validate_schema_name(schema)
    validate_format(fmt)
    validate_dc_scale(dc_scale, schema)
    validate_weather_args(schema, weather_df is not None)
    provenance: dict | None = None

    messages: list[str] = []
    emit = _make_emitter(messages, log)

    try:
        ingest.validate_schema(raw_df, schema)
        emit(_format_load_summary(raw_df))
        work_df = raw_df
        if weather_df is not None:
            ingest.validate_schema(weather_df, schema, role="weather")
            emit(_format_load_summary(weather_df))
            work_df = ingest.merge_solar_weather(
                raw_df, weather_df, schema, log=emit
            )
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Unexpected error during ingestion: {e}") from e

    trust_result = trust.assess_trust(work_df, schema)
    emit(
        f"[TRUST] Data trust grade {trust_result['grade']} "
        f"({trust_result['score']:.1f}/100)"
    )

    try:
        rows_before = len(work_df)
        clean_df, run_id = clean.clean(
            work_df,
            schema,
            dc_scale=dc_scale,
            log_path=log_path,
            log=emit,
        )
        emit(_format_clean_summary(rows_before, len(clean_df)))
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Unexpected error during cleaning: {e}") from e

    return run_post_clean(
        clean_df,
        run_id,
        schema,
        output_dir,
        fmt=fmt,
        log_path=log_path,
        log=log,
        messages=messages,
        on_analyse=on_analyse,
        forecast_steps=forecast_steps,
        provenance=provenance,
        trust=trust_result,
        tariff=tariff,
        currency=currency,
    )


def run_from_paths(
    file_path: Path,
    schema: str,
    output_dir: Path,
    *,
    weather_file: Path | None = None,
    fmt: str = "both",
    dc_scale: float = 1.0,
    log_path: Path | None = None,
    log: Callable[[str], None] | None = None,
    on_analyse: Callable[[dict[str, pd.DataFrame]], None] | None = None,
    forecast_steps: int | None = None,
    tariff: float | None = None,
    currency: str | None = None,
) -> PipelineResult:
    """
    Run the full pipeline starting from CSV file path(s).

    Validates arguments before touching disk so invalid combinations fail
    fast. Loads and validates the primary file before loading any
    weather file, matching the CLI's fail-fast and stdout order.

    Stages: LOAD → MERGE (when weather_file supplied) → CLEAN → ANALYSE
    → DETECT → VISUALISE → EXPORT

    Parameters:
        file_path (Path): path to the primary SCADA CSV file
        schema (str): a schema name from config.SCHEMA_REGISTRY
        output_dir (Path): directory to write charts and reports into
        weather_file (Path | None): plant-level weather sensor CSV,
            required only when the schema declares a weather contract
        fmt (str): report format — "excel", "html", or "both"
        dc_scale (float): explicit multiplier for DC power (default 1.0)
        log_path (Path | None): optional quality-log path override
        log (Callable[[str], None] | None): optional message sink
            (e.g. print). When None, no stdout is emitted.
        on_analyse (Callable[[dict[str, pd.DataFrame]], None] | None):
            optional post-analyse hook

    Returns:
        PipelineResult: structured pipeline output

    Raises:
        SystemExit: with a plain-English message if loading, validation,
            or any stage fails
    """
    validate_schema_name(schema)
    validate_format(fmt)
    validate_dc_scale(dc_scale, schema)
    validate_weather_args(schema, weather_file is not None)

    fingerprint_paths = [Path(file_path)]
    if weather_file is not None:
        fingerprint_paths.append(Path(weather_file))
    try:
        fingerprint: str | None = dataset_fingerprint(fingerprint_paths)
    except OSError:
        fingerprint = None
    params = {
        "schema": schema,
        "dc_scale": float(dc_scale),
        "tariff": round(
            float(config.DEFAULT_TARIFF_PER_KWH if tariff is None else tariff), 4
        ),
        "currency": (
            config.DEFAULT_CURRENCY if currency is None else currency
        ).upper(),
        "forecast_steps": forecast_steps,
    }
    provenance: dict = {
        "app": config.APP_NAME,
        "version": config.APP_VERSION,
        "dataset_fingerprint": fingerprint,
        "parameters": params,
        "report_fingerprint": report_fingerprint(fingerprint, params),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    messages: list[str] = []
    emit = _make_emitter(messages, log)

    try:
        raw_df = ingest.load_csv(Path(file_path))
        ingest.validate_schema(raw_df, schema)
        emit(_format_load_summary(raw_df))
        if weather_file is not None:
            weather_df = ingest.load_csv(Path(weather_file))
            ingest.validate_schema(weather_df, schema, role="weather")
            emit(_format_load_summary(weather_df))
            raw_df = ingest.merge_solar_weather(
                raw_df, weather_df, schema, log=emit
            )
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Unexpected error during ingestion: {e}") from e

    trust_result = trust.assess_trust(raw_df, schema)
    emit(
        f"[TRUST] Data trust grade {trust_result['grade']} "
        f"({trust_result['score']:.1f}/100)"
    )

    try:
        rows_before = len(raw_df)
        clean_df, run_id = clean.clean(
            raw_df,
            schema,
            dc_scale=dc_scale,
            log_path=log_path,
            log=emit,
        )
        emit(_format_clean_summary(rows_before, len(clean_df)))
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"Unexpected error during cleaning: {e}") from e

    return run_post_clean(
        clean_df,
        run_id,
        schema,
        output_dir,
        fmt=fmt,
        log_path=log_path,
        log=log,
        messages=messages,
        on_analyse=on_analyse,
        forecast_steps=forecast_steps,
        provenance=provenance,
        trust=trust_result,
        tariff=tariff,
        currency=currency,
    )


def run_batch(
    folder_path: Path,
    schema: str,
    output_dir: Path,
    *,
    fmt: str = "both",
    dc_scale: float = 1.0,
    log_path: Path | None = None,
    log: Callable[[str], None] | None = None,
    on_analyse: Callable[[dict[str, pd.DataFrame]], None] | None = None,
    forecast_steps: int | None = None,
    tariff: float | None = None,
    currency: str | None = None,
) -> PipelineResult:
    """
    Run the pipeline on all .csv files in a folder and export one
    consolidated report.

    Processes each CSV through ingest and clean independently. Files
    that fail ingestion or cleaning are skipped with a [SKIP] notice
    without aborting remaining files. Every surviving file's run_id is
    carried into the consolidated report.

    Parameters:
        folder_path (Path): directory containing SCADA CSV files
        schema (str): a schema name from config.SCHEMA_REGISTRY
        output_dir (Path): directory to write consolidated reports and
            charts into
        fmt (str): report format — "excel", "html", or "both"
        dc_scale (float): explicit multiplier for DC power (default 1.0)
        log_path (Path | None): optional quality-log path override
        log (Callable[[str], None] | None): optional message sink
            (e.g. print). When None, no stdout is emitted.
        on_analyse (Callable[[dict[str, pd.DataFrame]], None] | None):
            optional post-analyse hook

    Returns:
        PipelineResult: structured pipeline output for the consolidated run

    Raises:
        SystemExit: if the schema is two-file, validation fails, folder
            is missing/empty, or zero files survive cleaning
    """
    cfg = validate_schema_name(schema)
    validate_format(fmt)

    if "weather_required_columns" in cfg:
        raise SystemExit(
            f"Error: Batch mode is not supported for '{schema}'. "
            "Run one generation file at a time with --file and "
            "--weather-file."
        )

    validate_dc_scale(dc_scale, schema)

    folder = Path(folder_path)
    if not folder.exists():
        raise SystemExit(f"Error: Folder not found — {folder}")

    csv_files = sorted(folder.glob("*.csv"))
    if not csv_files:
        raise SystemExit(f"Error: No .csv files found in {folder}")

    messages: list[str] = []
    emit = _make_emitter(messages, log)
    emit(f"[BATCH] Found {len(csv_files)} CSV file(s) in {folder}")

    cleaned_frames: list[pd.DataFrame] = []
    run_ids: list[str] = []
    trust_results: list[dict] = []

    for csv_path in csv_files:
        emit(f"\n[BATCH] Processing: {csv_path.name}")

        # ── LOAD (per file) ───────────────────────────────────────
        try:
            raw_df = ingest.load_csv(csv_path)
            ingest.validate_schema(raw_df, schema)
            emit(_format_load_summary(raw_df))
            trust_results.append(trust.assess_trust(raw_df, schema))
        except SystemExit as e:
            emit(f"[SKIP] {csv_path.name} — {e}")
            continue
        except Exception as e:
            emit(
                f"[SKIP] {csv_path.name} — "
                f"Unexpected error during ingestion: {e}"
            )
            continue

        # ── CLEAN (per file) ──────────────────────────────────────
        try:
            rows_before = len(raw_df)
            clean_df, run_id = clean.clean(
                raw_df,
                schema,
                dc_scale=dc_scale,
                log_path=log_path,
                log=emit,
            )
            emit(_format_clean_summary(rows_before, len(clean_df)))
            run_ids.append(run_id)
        except SystemExit as e:
            emit(f"[SKIP] {csv_path.name} — {e}")
            continue
        except Exception as e:
            emit(
                f"[SKIP] {csv_path.name} — "
                f"Unexpected error during cleaning: {e}"
            )
            continue

        clean_df = clean_df.copy()
        clean_df.insert(0, "source_file", csv_path.name)
        cleaned_frames.append(clean_df)

    if not cleaned_frames:
        raise SystemExit(
            "Error: No files were successfully processed. "
            "Check the [SKIP] messages above for details."
        )

    trust_result = trust.combine_trust(trust_results)
    if trust_result is not None:
        emit(
            f"[TRUST] Combined data trust grade {trust_result['grade']} "
            f"({trust_result['score']:.1f}/100)"
        )
    emit(f"\n[BATCH] Concatenating {len(cleaned_frames)} cleaned file(s)...")
    consolidated_df = pd.concat(cleaned_frames, ignore_index=True)
    emit(
        f"[BATCH] Consolidated: {len(consolidated_df):,} total rows "
        f"from {len(run_ids)} file(s)"
    )
    provenance: dict | None = None

    return run_post_clean(
        consolidated_df,
        run_ids,
        schema,
        output_dir,
        fmt=fmt,
        log_path=log_path,
        log=log,
        messages=messages,
        on_analyse=on_analyse,
        forecast_steps=forecast_steps,
        provenance=provenance,
        trust=trust_result,
        tariff=tariff,
        currency=currency,
    )

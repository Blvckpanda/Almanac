"""
cli.py

Thin argparse CLI boundary over ingest and pipeline. Translates boundary
validation errors into plain-English SystemExit messages without raw tracebacks.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from forecasting import config, ingest, pipeline, schemas


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser for energy-forecast.

    Returns:
        argparse.ArgumentParser: Configured CLI parser.

    Assumptions:
        - Choices are derived directly from config.SCHEMA_REGISTRY.
    """
    parser = argparse.ArgumentParser(
        prog="energy-forecast",
        description=(
            "Probabilistic wind and solar power generation forecasting "
            "aligned with energy-data-dashboard schemas."
        ),
    )
    parser.add_argument(
        "--schema",
        required=True,
        choices=sorted(config.SCHEMA_REGISTRY),
        help="Input dataset schema (wind, solar, or solar_weather).",
    )
    parser.add_argument(
        "--file",
        required=True,
        type=Path,
        help="Path to the primary SCADA generation CSV file.",
    )
    parser.add_argument(
        "--weather-file",
        type=Path,
        default=None,
        help="Path to the plant weather sensor CSV (required for solar_weather).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=config.DEFAULT_HORIZON_STEPS,
        help=f"Forecast lead time in cadence steps (default: {config.DEFAULT_HORIZON_STEPS}).",
    )
    parser.add_argument(
        "--dc-scale",
        type=float,
        default=1.0,
        help="Explicit multiplier applied to solar DC_POWER (default: 1.0).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=config.DEFAULT_N_SPLITS,
        help=f"Number of chronological TimeSeriesSplit folds (default: {config.DEFAULT_N_SPLITS}).",
    )
    parser.add_argument(
        "--nameplate-kw",
        type=float,
        default=None,
        help="Optional documented site nameplate capacity in kW.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    CLI entrypoint for energy-forecast.

    Parameters:
        argv (Sequence[str] | None): Optional argument list (defaults to sys.argv[1:]).

    Returns:
        int: Exit status code (0 on success).

    Assumptions:
        - Raises plain-English SystemExit on validation or I/O errors.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        schema_cfg = config.get_schema_config(args.schema)
        forecast_cfg = schemas.ForecastConfig(
            schema_name=args.schema,
            horizon_steps=args.horizon,
            dc_scale=args.dc_scale,
            n_splits=args.n_splits,
        )
        site = None
        if args.nameplate_kw is not None:
            site = schemas.SiteMetadata(
                site_id=args.file.stem,
                asset_type=schema_cfg["asset_type"],
                nameplate_kw=args.nameplate_kw,
            )

        canonical_df = ingest.ingest_from_paths(
            file_path=args.file,
            schema_name=args.schema,
            weather_path=args.weather_file,
            dc_scale=args.dc_scale,
            log=print,
        )
        result = pipeline.run_backtest(
            canonical_df,
            schema_name=args.schema,
            site=site,
            forecast_config=forecast_cfg,
            log=print,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"Error: {exc}") from None

    summary = result.metrics_summary
    print(
        f"Summary ({args.schema}, horizon={args.horizon}): "
        f"MAE={summary['mae']:.2f} kW, nMAE={summary['nmae']:.4f}, "
        f"nRMSE={summary['nrmse']:.4f}, Skill(MAE)={summary['skill_score_mae']:.4f}, "
        f"Coverage={summary['coverage']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

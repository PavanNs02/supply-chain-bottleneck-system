"""End-to-end pipeline runner: data build -> demand forecaster -> risk classifier -> simulation."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from src import config
from src.data.features import build_all as build_features
from src.models.demand_forecaster import train_all as train_demand_forecaster
from src.models.risk_classifier import train_all as train_risk_classifier
from src.simulation.engine import run_simulation
from src.simulation.metrics import (
    echelon_bullwhip,
    node_utilization,
    save_simulation_outputs,
)
from src.simulation.network_graph import build_network, load_edge_delay_params

LOGGER = logging.getLogger("supply_chain_pipeline")


def _configure_logging() -> None:
    """Configure structured console logging for pipeline stages."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def _run_stage(name: str, fn: Callable[[], object]) -> float:
    """Execute one pipeline stage with timing and error logging."""
    LOGGER.info("Starting stage: %s", name)
    t0 = time.perf_counter()
    try:
        fn()
    except FileNotFoundError as exc:
        elapsed = time.perf_counter() - t0
        LOGGER.error("Stage '%s' failed after %.2fs (missing file): %s", name, elapsed, exc)
        raise
    except Exception:
        elapsed = time.perf_counter() - t0
        LOGGER.exception("Stage '%s' failed after %.2fs.", name, elapsed)
        raise
    elapsed = time.perf_counter() - t0
    LOGGER.info("Completed stage: %s in %.2fs", name, elapsed)
    return elapsed


def run_pipeline(
    raw_path: Path | None = None,
    cv_splits: int | None = None,
    sim_days: int = config.SIM_DAYS,
    skip_data: bool = False,
) -> dict[str, float]:
    """Run all pipeline stages sequentially and return per-stage durations (seconds).

    Stages:
        1. ``data_build``: Load, clean, and engineer daily demand & order tables.
        2. ``demand_forecaster``: Train multi-horizon LightGBM models (7, 14, 30d).
        3. ``risk_classifier``: Train XGBoost late-delivery classifier & export edge delays.
        4. ``baseline_simulation``: Run SimPy 3-echelon baseline simulation & save metrics.
    """
    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    # Pre-flight input check for clearer upfront failure
    expected_raw = raw_path if raw_path is not None else config.RAW_DIR / config.RAW_CSV_NAME
    if not skip_data and not expected_raw.is_file():
        raise FileNotFoundError(
            f"Required raw dataset missing at '{expected_raw}'. "
            f"Place '{config.RAW_CSV_NAME}' in '{config.RAW_DIR}' or pass --raw-path."
        )

    if not skip_data:
        timings["data_build"] = _run_stage(
            "data_build",
            lambda: build_features(raw_path=raw_path),
        )
    else:
        for req_name in ("daily_demand.parquet", "orders_clean.parquet"):
            req_path = config.PROCESSED_DIR / req_name
            if not req_path.is_file():
                raise FileNotFoundError(
                    f"--skip-data was set, but processed file '{req_path}' does not exist. "
                    "Run without --skip-data first."
                )
        LOGGER.info("Skipping stage: data_build (--skip-data enabled)")

    timings["demand_forecaster"] = _run_stage(
        "demand_forecaster",
        lambda: train_demand_forecaster(cv_splits=cv_splits),
    )

    timings["risk_classifier"] = _run_stage(
        "risk_classifier",
        lambda: train_risk_classifier(),
    )

    def _run_baseline_sim() -> None:
        edge_params = load_edge_delay_params()
        forecast_path = config.OUTPUTS_DIR / "demand_forecast.parquet"
        if not forecast_path.is_file():
            raise FileNotFoundError(
                f"Forecast file missing at '{forecast_path}'. "
                "Cannot run baseline simulation."
            )
        demand_df = pd.read_parquet(forecast_path)
        scenario = config.Scenario()
        graph = build_network(edge_params)
        event_log, node_stats = run_simulation(
            graph=graph,
            demand_series=demand_df,
            scenario=scenario,
            days=sim_days,
            seed=config.RANDOM_SEED,
        )
        util = node_utilization(event_log, graph, days=sim_days, scenario=scenario)
        bwr = echelon_bullwhip(event_log, days=sim_days)
        combined = {
            "scenario": {
                "demand_multiplier": scenario.demand_multiplier,
                "warehouse_throughput_multiplier": scenario.warehouse_throughput_multiplier,
                "standard_class_delay_days": scenario.standard_class_delay_days,
                "target_market": scenario.target_market,
                "days": sim_days,
            },
            "nodes": {
                node: {**u_info, **node_stats.get(node, {})}
                for node, u_info in util.items()
            },
            "bullwhip": bwr,
        }
        save_simulation_outputs(event_log, combined)

    timings["baseline_simulation"] = _run_stage("baseline_simulation", _run_baseline_sim)

    timings["total"] = time.perf_counter() - total_start
    LOGGER.info(
        "Full pipeline finished in %.2fs | Breakdown: %s",
        timings["total"],
        ", ".join(f"{k}={v:.2f}s" for k, v in timings.items() if k != "total"),
    )
    return timings


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the end-to-end Supply Chain Bottleneck System pipeline."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=None,
        help="Optional override path to DataCoSupplyChainDataset.csv.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=3,
        help="Number of TimeSeriesSplit CV folds for demand forecasting (default: 3).",
    )
    parser.add_argument(
        "--sim-days",
        type=int,
        default=config.SIM_DAYS,
        help=f"Simulation horizon in days (default: {config.SIM_DAYS}).",
    )
    parser.add_argument(
        "--skip-data",
        action="store_true",
        help="Skip raw CSV ingestion/feature generation if processed Parquets already exist.",
    )
    return parser.parse_args()


def main() -> int:
    _configure_logging()
    args = _parse_args()
    try:
        run_pipeline(
            raw_path=args.raw_path,
            cv_splits=args.cv_splits,
            sim_days=args.sim_days,
            skip_data=args.skip_data,
        )
        return 0
    except FileNotFoundError as exc:
        LOGGER.error("Pipeline aborted: %s", exc)
        return 1
    except Exception as exc:
        LOGGER.error("Pipeline failed unexpectedly: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())

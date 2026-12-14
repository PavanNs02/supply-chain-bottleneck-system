"""End-to-end tests for root-level run_pipeline.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from run_pipeline import main as pipeline_main
from run_pipeline import run_pipeline
from src import config


def _make_pipeline_synthetic_csv(path: Path, n_days: int = 110) -> None:
    """Write a synthetic DataCo-compatible CSV covering all 5 markets."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    start = pd.Timestamp("2017-01-01")
    rows: list[dict[str, object]] = []

    for offset in range(n_days):
        day = start + pd.Timedelta(days=offset)
        for market in config.MARKETS:
            for mode, sched, p_late in (
                ("Standard Class", 4, 0.35),
                ("First Class", 1, 0.90),
            ):
                is_late = int(rng.random() < p_late)
                real_days = sched + (1 if is_late else 0)
                rows.append(
                    {
                        "order date (DateOrders)": day.strftime("%m/%d/%Y 10:00"),
                        "shipping date (DateOrders)": (
                            day + pd.Timedelta(days=real_days)
                        ).strftime("%m/%d/%Y 10:00"),
                        "Market": market,
                        "Category Name": "Cleats",
                        "Order Region": f"{market}_Region",
                        "Shipping Mode": mode,
                        "Days for shipping (real)": real_days,
                        "Days for shipment (scheduled)": sched,
                        "Late_delivery_risk": is_late,
                        "Order Item Quantity": int(rng.integers(1, 6)),
                    }
                )

    pd.DataFrame(rows).to_csv(path, index=False, encoding=config.ENCODING)


def test_run_pipeline_missing_raw_fails_clearly(tmp_path: Path) -> None:
    """Missing raw CSV raises FileNotFoundError with actionable message."""
    missing_csv = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="DataCoSupplyChainDataset.csv"):
        run_pipeline(raw_path=missing_csv)


def test_run_pipeline_end_to_end_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run all 4 pipeline stages end-to-end against isolated temp directories."""
    raw_csv = tmp_path / "raw" / config.RAW_CSV_NAME
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    _make_pipeline_synthetic_csv(raw_csv, n_days=110)

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    mod_dir = tmp_path / "models_saved"

    monkeypatch.setattr(config, "RAW_DIR", raw_csv.parent)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUTS_DIR", out_dir)
    monkeypatch.setattr(config, "MODELS_DIR", mod_dir)
    monkeypatch.setattr(
        config,
        "LGBM_DEFAULT_PARAMS",
        {**config.LGBM_DEFAULT_PARAMS, "n_estimators": 15, "min_child_samples": 5},
    )
    monkeypatch.setattr(
        config,
        "XGB_DEFAULT_PARAMS",
        {**config.XGB_DEFAULT_PARAMS, "n_estimators": 15, "max_depth": 4},
    )

    timings = run_pipeline(raw_path=raw_csv, cv_splits=None, sim_days=20)

    assert {"data_build", "demand_forecaster", "risk_classifier", "baseline_simulation", "total"} == set(
        timings.keys()
    )
    assert (proc_dir / "daily_demand.parquet").is_file()
    assert (proc_dir / "orders_clean.parquet").is_file()
    assert (out_dir / "demand_forecast.parquet").is_file()
    assert (out_dir / "edge_delay_params.json").is_file()
    assert (out_dir / "simulation_log.parquet").is_file()
    assert (out_dir / "node_metrics.json").is_file()
    assert (mod_dir / "risk_xgb.joblib").is_file()
    assert (mod_dir / "demand_h7.joblib").is_file()

    # Verify CLI main() returns 1 on missing file
    monkeypatch.setattr("sys.argv", ["run_pipeline.py", "--raw-path", str(tmp_path / "nope.csv")])
    assert pipeline_main() == 1


def test_pipeline_runs_with_use_web_traffic_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pipeline completes cleanly when USE_WEB_TRAFFIC=False and excludes web features from model."""
    import json

    raw_csv = tmp_path / "raw" / config.RAW_CSV_NAME
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    _make_pipeline_synthetic_csv(raw_csv, n_days=110)

    proc_dir = tmp_path / "processed"
    out_dir = tmp_path / "outputs"
    mod_dir = tmp_path / "models_saved"

    monkeypatch.setattr(config, "RAW_DIR", raw_csv.parent)
    monkeypatch.setattr(config, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(config, "OUTPUTS_DIR", out_dir)
    monkeypatch.setattr(config, "MODELS_DIR", mod_dir)
    monkeypatch.setattr(config, "USE_WEB_TRAFFIC", False)
    monkeypatch.setattr(
        config,
        "LGBM_DEFAULT_PARAMS",
        {**config.LGBM_DEFAULT_PARAMS, "n_estimators": 15, "min_child_samples": 5},
    )
    monkeypatch.setattr(
        config,
        "XGB_DEFAULT_PARAMS",
        {**config.XGB_DEFAULT_PARAMS, "n_estimators": 15, "max_depth": 4},
    )

    timings = run_pipeline(raw_path=raw_csv, cv_splits=None, sim_days=15)
    assert timings["total"] > 0
    metrics = json.loads((mod_dir / "demand_metrics.json").read_text(encoding="utf-8"))
    assert metrics["use_web_traffic"] is False
    assert "web_page_views_lag1" not in metrics["feature_columns"]

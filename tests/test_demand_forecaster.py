"""Unit and smoke tests for multi-horizon LightGBM demand forecasting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.features import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
)
from src.models.demand_forecaster import (
    build_horizon_dataset,
    chronological_split,
    compute_smape,
    predict,
    train_all,
)


def _make_synthetic_daily_demand(n_days: int = 120) -> pd.DataFrame:
    """Build a synthetic continuous daily demand table across two markets/categories."""
    dates = pd.date_range("2017-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(config.RANDOM_SEED)
    rows: list[dict[str, object]] = []

    for market, base in [("Europe", 25.0), ("USCA", 15.0)]:
        for category, offset in [("Cleats", 5.0), ("Fishing", 2.0)]:
            for idx, d in enumerate(dates):
                seasonal = 4.0 * np.sin(2.0 * np.pi * (idx % 7) / 7.0)
                val = max(0, int(round(base + offset + seasonal + rng.normal(0.0, 1.5))))
                rows.append(
                    {
                        "date": d,
                        "market": market,
                        "category": category,
                        "orders": val,
                    }
                )

    df = pd.DataFrame(rows)
    df["market"] = df["market"].astype("string")
    df["category"] = df["category"].astype("string")
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_calendar_features(df)
    return df


def test_chronological_split_strict_ordering_and_validation() -> None:
    """chronological_split never shuffles and enforces max(train_date) < min(val_date)."""
    dates = pd.date_range("2017-01-01", periods=100, freq="D")
    # Deliberately pass unsorted dates to verify chronological sorting
    df = pd.DataFrame(
        {
            "date": dates[::-1],
            "market": "Europe",
            "orders": np.arange(100),
        }
    )

    train_df, val_df = chronological_split(df, test_fraction=0.20)

    assert len(train_df) == 80
    assert len(val_df) == 20
    assert train_df["date"].max() < val_df["date"].min()
    assert train_df["date"].is_monotonic_increasing
    assert val_df["date"].is_monotonic_increasing

    with pytest.raises(ValueError, match="test_fraction"):
        chronological_split(df, test_fraction=1.2)

    single_date_df = pd.DataFrame({"date": [pd.Timestamp("2017-01-01")] * 5, "orders": [1] * 5})
    with pytest.raises(ValueError, match="at least 2 distinct dates"):
        chronological_split(single_date_df)


def test_compute_smape_edge_cases() -> None:
    """sMAPE handles all-zero, partial-zero, exact match, and empty arrays cleanly."""
    assert compute_smape(np.array([0.0, 0.0]), np.array([0.0, 0.0])) == 0.0
    assert compute_smape(np.array([10.0, 20.0]), np.array([10.0, 20.0])) == 0.0
    assert compute_smape(np.array([], dtype=float), np.array([], dtype=float)) == 0.0
    # One exact zero pair (0%) + one zero-vs-positive pair (200%) -> mean 100%
    assert np.isclose(compute_smape(np.array([0.0, 0.0]), np.array([0.0, 10.0])), 100.0)


def test_build_horizon_dataset_aligns_target_without_cross_group_leak() -> None:
    """Target y_true equals orders at t+h within the same (market, category) group."""
    daily = _make_synthetic_daily_demand(n_days=50)
    h7 = build_horizon_dataset(daily, horizon=7)

    sample = h7[(h7["market"] == "Europe") & (h7["category"] == "Cleats")].iloc[0]
    future_row = daily[
        (daily["market"] == "Europe")
        & (daily["category"] == "Cleats")
        & (daily["date"] == sample["date"] + pd.Timedelta(days=7))
    ].iloc[0]

    assert sample["target_date"] == future_row["date"]
    assert sample["y_true"] == future_row["orders"]


def test_train_all_and_predict_smoke(tmp_path: Path) -> None:
    """Smoke test: train_all persists models/metrics/forecasts/SHAP and predict forecasts."""
    daily = _make_synthetic_daily_demand(n_days=130)
    daily_path = tmp_path / "daily_demand.parquet"
    models_dir = tmp_path / "models_saved"
    outputs_dir = tmp_path / "outputs"
    daily.to_parquet(daily_path, index=False)

    fast_params = {
        **config.LGBM_DEFAULT_PARAMS,
        "n_estimators": 20,
        "min_child_samples": 5,
    }

    metrics, forecast_df = train_all(
        daily_demand_path=daily_path,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        horizons=[7, 14, 30],
        lgbm_params=fast_params,
        cv_splits=2,
    )

    # Check artifacts
    for h in (7, 14, 30):
        assert (models_dir / f"demand_h{h}.joblib").is_file()
        assert str(h) in metrics["horizons"]
        h_info = metrics["horizons"][str(h)]
        assert {"rmse", "mae", "smape"}.issubset(h_info["model"].keys())
        assert {"rmse", "mae", "smape"}.issubset(h_info["naive_seasonal"].keys())
        assert "Europe" in h_info["per_market"]
        assert "USCA" in h_info["per_market"]
        assert h_info["time_series_cv"]["n_splits"] == 2

    assert (models_dir / "demand_metrics.json").is_file()
    assert (outputs_dir / "demand_forecast.parquet").is_file()
    assert (outputs_dir / "shap_demand.png").is_file()
    assert list(forecast_df.columns) == [
        "date",
        "market",
        "category",
        "horizon",
        "y_pred",
        "y_true",
    ]

    # Smoke-test predict() for 35 days (> max horizon 30 to exercise rollout)
    preds = predict(
        market="Europe",
        category="Cleats",
        start_date="2017-05-01",
        days=35,
        history_df=daily,
        models_dir=models_dir,
    )
    assert len(preds) == 35
    assert list(preds.columns) == ["date", "market", "category", "y_pred"]
    assert (preds["y_pred"] >= 0.0).all()
    assert preds["date"].is_monotonic_increasing

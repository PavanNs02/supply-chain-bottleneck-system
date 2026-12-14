"""Unit and smoke tests for XGBoost late-delivery risk classifier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.features import add_route_delay_features
from src.data.loader import clean
from src.models.risk_classifier import (
    FEATURE_COLUMNS,
    FORBIDDEN_LEAKAGE_COLUMNS,
    chronological_split,
    get_edge_delay,
    prepare_features,
    train_all,
)


def _make_synthetic_orders_clean(n_days: int = 80) -> pd.DataFrame:
    """Create a synthetic cleaned orders DataFrame matching orders_clean.parquet schema."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    start = pd.Timestamp("2017-01-01")
    rows: list[dict[str, object]] = []

    for offset in range(n_days):
        day = start + pd.Timedelta(days=offset)
        for market in ("Europe", "USCA"):
            for mode, sched, p_late in (
                ("Standard Class", 4, 0.4),
                ("First Class", 1, 0.9),
                ("Second Class", 2, 0.75),
                ("Same Day", 0, 0.45),
            ):
                is_late = int(rng.random() < p_late)
                real_days = sched + (int(rng.integers(1, 3)) if is_late else 0)
                rows.append(
                    {
                        "Order Date (DateOrders)": day.strftime("%m/%d/%Y 11:00"),
                        "shipping date (DateOrders)": (
                            day + pd.Timedelta(days=real_days)
                        ).strftime("%m/%d/%Y 11:00"),
                        "Market": market,
                        "Category Name": "Cleats",
                        "Order Region": "Western Europe" if market == "Europe" else "US Center",
                        "Shipping Mode": mode,
                        "Days for shipping (real)": real_days,
                        "Days for shipment (scheduled)": sched,
                        "Late_delivery_risk": is_late,
                        "Order Item Quantity": int(rng.integers(1, 5)),
                    }
                )

    return add_route_delay_features(clean(pd.DataFrame(rows)))


def test_no_leakage_columns_in_features() -> None:
    """Enforce that days_real, lead_time_delta, and other post-shipment columns are excluded."""
    assert not (set(FEATURE_COLUMNS) & FORBIDDEN_LEAKAGE_COLUMNS)
    assert "days_for_shipping_real" not in FEATURE_COLUMNS
    assert "days_real" not in FEATURE_COLUMNS
    assert "lead_time_delta" not in FEATURE_COLUMNS

    orders = _make_synthetic_orders_clean(n_days=10)
    feats_base = prepare_features(orders)
    assert not (set(feats_base.columns) & FORBIDDEN_LEAKAGE_COLUMNS)

    # Mutating target-leaking columns must have zero effect on extracted features
    orders_mutated = orders.copy()
    orders_mutated["days_for_shipping_real"] = 999
    orders_mutated["lead_time_delta"] = 999
    orders_mutated["late_delivery_risk"] = 1 - orders_mutated["late_delivery_risk"]
    feats_mutated = prepare_features(orders_mutated)
    pd.testing.assert_frame_equal(feats_base, feats_mutated)


def test_chronological_split_orders() -> None:
    """chronological_split preserves time order and asserts max(train) < min(val)."""
    orders = _make_synthetic_orders_clean(n_days=30)
    train_df, val_df = chronological_split(orders, test_fraction=0.20)
    assert len(train_df) > 0
    assert len(val_df) > 0
    assert train_df["order_date"].max() < val_df["order_date"].min()


def test_train_all_and_get_edge_delay_smoke(tmp_path: Path) -> None:
    """Smoke test: train_all writes risk_xgb.joblib, edge_delay_params.json, and shap_risk.png."""
    orders = _make_synthetic_orders_clean(n_days=60)
    orders_path = tmp_path / "orders_clean.parquet"
    models_dir = tmp_path / "models_saved"
    outputs_dir = tmp_path / "outputs"
    orders.to_parquet(orders_path, index=False)

    fast_xgb = {
        **config.XGB_DEFAULT_PARAMS,
        "n_estimators": 20,
        "max_depth": 4,
    }

    metrics, edge_params = train_all(
        orders_path=orders_path,
        models_dir=models_dir,
        outputs_dir=outputs_dir,
        xgb_params=fast_xgb,
    )

    assert (models_dir / "risk_xgb.joblib").is_file()
    assert (models_dir / "risk_metrics.json").is_file()
    assert (outputs_dir / "edge_delay_params.json").is_file()
    assert (outputs_dir / "shap_risk.png").is_file()

    assert {"roc_auc", "pr_auc", "f1", "confusion_matrix", "calibration"}.issubset(
        metrics.keys()
    )
    assert "scale_pos_weight" in metrics
    assert {"brier_score", "ece", "mean_predicted_prob", "empirical_positive_rate"}.issubset(
        metrics["calibration"].keys()
    )

    # Verify exact README schema for edge_delay_params.json across all MARKETS x SHIPPING_MODES
    loaded_json = json.loads((outputs_dir / "edge_delay_params.json").read_text(encoding="utf-8"))
    assert loaded_json == edge_params
    for market in config.MARKETS:
        assert market in loaded_json
        for mode in config.SHIPPING_MODES:
            entry = loaded_json[market][mode]
            assert set(entry.keys()) == {"p_late", "mean_delay_days", "std_delay_days"}
            assert 0.0 <= entry["p_late"] <= 1.0
            assert entry["mean_delay_days"] >= 0.0
            assert entry["std_delay_days"] >= 0.0

    # Verify get_edge_delay helper with extra_delay_days
    base_delay = get_edge_delay(
        "Europe",
        "Standard Class",
        extra_delay_days=0,
        params_path=outputs_dir / "edge_delay_params.json",
    )
    shocked_delay = get_edge_delay(
        "Europe",
        "Standard Class",
        extra_delay_days=3,
        params_path=outputs_dir / "edge_delay_params.json",
    )
    assert np.isclose(shocked_delay["mean_delay_days"], base_delay["mean_delay_days"] + 3.0)
    assert shocked_delay["p_late"] == base_delay["p_late"]
    assert shocked_delay["std_delay_days"] == base_delay["std_delay_days"]

    with pytest.raises(KeyError):
        get_edge_delay("Mars", "Standard Class", params=loaded_json)
    with pytest.raises(KeyError):
        get_edge_delay("Europe", "Teleport", params=loaded_json)

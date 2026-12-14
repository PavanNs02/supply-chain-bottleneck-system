"""Unit and integration tests for network graph, SimPy engine, and bottleneck metrics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.simulation.engine import run_simulation
from src.simulation.metrics import (
    bullwhip_ratio,
    echelon_bullwhip,
    node_utilization,
    save_simulation_outputs,
)
from src.simulation.network_graph import build_network, load_edge_delay_params

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _ensure_forecast_fixture() -> pd.DataFrame:
    """Load or build the synthetic demand_forecast.parquet fixture."""
    fixture_path = FIXTURES_DIR / "demand_forecast.parquet"
    if fixture_path.is_file():
        return pd.read_parquet(fixture_path)

    dates = pd.date_range("2017-01-01", periods=30, freq="D")
    base_rates = {
        "Africa": 140.0,
        "Europe": 180.0,
        "LATAM": 240.0,
        "Pacific Asia": 100.0,
        "USCA": 60.0,
    }
    rows = [
        {
            "date": d,
            "market": m,
            "category": "All",
            "horizon": 7,
            "y_pred": rate,
            "y_true": rate,
        }
        for m, rate in base_rates.items()
        for d in dates
    ]
    df = pd.DataFrame(rows)
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(fixture_path, index=False)
    return df


def test_build_network_structure_and_attributes() -> None:
    """build_network creates 3 echelons with calibrated node and edge attributes."""
    params = load_edge_delay_params(FIXTURES_DIR / "edge_delay_params.json")
    graph = build_network(params)

    suppliers = [n for n, d in graph.nodes(data=True) if d["echelon"] == "supplier"]
    warehouses = [n for n, d in graph.nodes(data=True) if d["echelon"] == "warehouse"]
    markets = [n for n, d in graph.nodes(data=True) if d["echelon"] == "customer_market"]

    assert len(suppliers) == 3
    assert len(warehouses) == len(config.MARKETS)
    assert len(markets) == len(config.MARKETS)

    wh_eu = graph.nodes["Warehouse_Europe"]
    assert wh_eu["capacity"] == config.ECHELON_CAPACITY["warehouse"]
    assert wh_eu["max_inventory"] == config.MAX_INVENTORY["warehouse"]
    assert wh_eu["reorder_s"] == config.REORDER_PARAMS["warehouse"]["s"]
    assert wh_eu["reorder_S"] == config.REORDER_PARAMS["warehouse"]["S"]
    assert wh_eu["initial_inventory"] == config.REORDER_PARAMS["warehouse"]["S"]

    edge_data = graph.get_edge_data("Warehouse_Europe", "Market_Europe")
    assert edge_data["p_late"] == params["Europe"]["Standard Class"]["p_late"]
    assert edge_data["transit_mean"] == params["Europe"]["Standard Class"]["mean_delay_days"]
    assert edge_data["shipping_mode"] == "Standard Class"


def test_node_utilization_hand_computed_rho_and_statuses() -> None:
    """Verify exact rho = lambda / mu and green/amber/red bottleneck classification."""
    params = load_edge_delay_params(FIXTURES_DIR / "edge_delay_params.json")
    graph = build_network(params, markets=["Europe", "LATAM", "USCA"])

    # Set known capacity mu = 100/day across all three warehouses for hand calculation
    for m in ("Europe", "LATAM", "USCA"):
        graph.nodes[f"Warehouse_{m}"]["capacity"] = 100.0

    # Over 10 days:
    # - Europe receives 500 -> lambda = 50 -> rho = 0.50 -> green (<0.7)
    # - LATAM receives 800  -> lambda = 80 -> rho = 0.80 -> amber (0.7-0.85)
    # - USCA receives 900   -> lambda = 90 -> rho = 0.90 -> red (>0.85, Critical Bottleneck)
    log = pd.DataFrame(
        [
            {"day": 0, "node": "Warehouse_Europe", "event_type": "order_arrived", "qty": 500},
            {"day": 9, "node": "Warehouse_LATAM", "event_type": "order_arrived", "qty": 800},
            {"day": 5, "node": "Warehouse_USCA", "event_type": "order_arrived", "qty": 900},
        ]
    )

    util = node_utilization(log, graph, days=10)

    assert np.isclose(util["Warehouse_Europe"]["utilization"], 0.50)
    assert util["Warehouse_Europe"]["status"] == "green"
    assert util["Warehouse_Europe"]["is_bottleneck"] is False

    assert np.isclose(util["Warehouse_LATAM"]["utilization"], 0.80)
    assert util["Warehouse_LATAM"]["status"] == "amber"
    assert util["Warehouse_LATAM"]["is_bottleneck"] is False

    assert np.isclose(util["Warehouse_USCA"]["utilization"], 0.90)
    assert util["Warehouse_USCA"]["status"] == "red"
    assert util["Warehouse_USCA"]["is_bottleneck"] is True
    assert util["Warehouse_USCA"]["label"] == "Critical Bottleneck"


def test_bullwhip_ratio_batching_and_zero_variance_guard() -> None:
    """Verify BWR > 1 under order-batching and safe handling of zero demand variance."""
    # Zero variance guard
    assert bullwhip_ratio([10.0, 10.0, 10.0], [5.0, 5.0, 5.0]) == 0.0
    assert np.isinf(bullwhip_ratio([0.0, 100.0, 0.0], [5.0, 5.0, 5.0]))

    # Known hand-crafted batching: smooth demand (48-52), spiky batched orders (0 or 500)
    demand = [50, 52, 48, 50, 51, 49, 50, 52, 48, 50]
    batched_orders = [0, 0, 0, 0, 250, 0, 0, 0, 0, 250]
    assert bullwhip_ratio(batched_orders, demand) > 1.0

    # End-to-end SimPy (s, S) batching yields BWR > 1 on steady forecast
    params = load_edge_delay_params(FIXTURES_DIR / "edge_delay_params.json")
    graph = build_network(params)
    forecast_df = _ensure_forecast_fixture()
    log, _ = run_simulation(graph, forecast_df, config.Scenario(), days=60, seed=42)
    bwr = echelon_bullwhip(log, days=60)
    assert bwr["overall_bwr"] is not None
    assert bwr["overall_bwr"] > 1.0


def test_simulation_determinism_with_fixed_seed() -> None:
    """Two runs with the same seed produce bit-identical logs and node stats."""
    params = load_edge_delay_params(FIXTURES_DIR / "edge_delay_params.json")
    forecast_df = _ensure_forecast_fixture()
    scenario = config.Scenario(standard_class_delay_days=1)

    log1, stats1 = run_simulation(build_network(params), forecast_df, scenario, days=30, seed=123)
    log2, stats2 = run_simulation(build_network(params), forecast_df, scenario, days=30, seed=123)

    pd.testing.assert_frame_equal(log1, log2)
    assert stats1 == stats2


def test_demand_surge_increases_utilization_monotonically(tmp_path: Path) -> None:
    """A +40% demand surge increases utilization monotonically across warehouses."""
    params = load_edge_delay_params(FIXTURES_DIR / "edge_delay_params.json")
    forecast_df = _ensure_forecast_fixture()

    g_base = build_network(params)
    g_surge = build_network(params)

    log_base, _ = run_simulation(
        g_base, forecast_df, config.Scenario(demand_multiplier=1.0), days=45, seed=42
    )
    log_surge, _ = run_simulation(
        g_surge, forecast_df, config.Scenario(demand_multiplier=1.4), days=45, seed=42
    )

    u_base = node_utilization(log_base, g_base, days=45)
    u_surge = node_utilization(log_surge, g_surge, days=45)

    for market in config.MARKETS:
        wh = f"Warehouse_{market}"
        assert u_surge[wh]["utilization"] > u_base[wh]["utilization"]

    # Also verify save_simulation_outputs contract
    bwr = echelon_bullwhip(log_surge, days=45)
    log_path, json_path = save_simulation_outputs(
        log_surge,
        {"nodes": u_surge, "bullwhip": bwr},
        outputs_dir=tmp_path,
    )
    assert log_path.is_file()
    assert json_path.is_file()
    saved_metrics = json.loads(json_path.read_text(encoding="utf-8"))
    for wh in [f"Warehouse_{m}" for m in config.MARKETS]:
        assert "utilization" in saved_metrics["nodes"][wh]
        assert "BWR" in saved_metrics["nodes"][wh]

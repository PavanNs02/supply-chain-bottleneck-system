"""Tests for dashboard computation helpers, synthetic fallback mode, and Streamlit app."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src import config
from src.dashboard.helpers import (
    build_ablation_summary_table,
    build_comparison_bar_figure,
    build_demand_forecast_figure,
    build_network_figure,
    build_node_summary_table,
    build_scenario_comparison_df,
    build_shap_bar_figure,
    build_web_traffic_orders_figure,
    compute_tiered_positions,
    load_data_dictionary_bundle,
    load_demand_bundle,
    load_risk_shap_importance,
    load_simulation_baseline,
    load_web_traffic_ablation,
    run_what_if_scenario,
    utilization_color,
)


def test_dashboard_synthetic_fallback_when_outputs_missing(tmp_path: Path) -> None:
    """Dashboard loaders fall back cleanly to labeled synthetic demo data when files are absent."""
    empty_proc = tmp_path / "processed"
    empty_out = tmp_path / "outputs"
    empty_mod = tmp_path / "models_saved"
    empty_proc.mkdir()
    empty_out.mkdir()
    empty_mod.mkdir()

    demand_bundle = load_demand_bundle(
        processed_dir=empty_proc, outputs_dir=empty_out, models_dir=empty_mod
    )
    assert demand_bundle["is_demo"] is True
    assert len(demand_bundle["demo_sources"]) == 3
    assert not demand_bundle["daily_demand"].empty
    assert not demand_bundle["demand_forecast"].empty

    shap_df, shap_is_demo = load_risk_shap_importance(
        models_dir=empty_mod, processed_dir=empty_proc
    )
    assert shap_is_demo is True
    assert {"feature", "mean_abs_shap"}.issubset(shap_df.columns)

    sim_base = load_simulation_baseline(outputs_dir=empty_out, processed_dir=empty_proc)
    assert sim_base["is_demo"] is True
    assert "nodes" in sim_base["node_metrics"]


def test_tiered_layout_colors_and_figures(tmp_path: Path) -> None:
    """Verify tiered coordinates, traffic-light colors, and Plotly figure builders."""
    empty = tmp_path / "empty"
    empty.mkdir()

    demand_bundle = load_demand_bundle(empty, empty, empty)
    sim_base = load_simulation_baseline(empty, empty)
    shap_df, shap_demo = load_risk_shap_importance(empty, empty)

    pos = compute_tiered_positions(sim_base["graph"])
    for node_id, attrs in sim_base["graph"].nodes(data=True):
        x, _ = pos[node_id]
        if attrs["echelon"] == "supplier":
            assert x == 0.0
        elif attrs["echelon"] == "warehouse":
            assert x == 1.0
        elif attrs["echelon"] == "customer_market":
            assert x == 2.0

    assert utilization_color(0.50, "warehouse") == "#22c55e"
    assert utilization_color(0.75, "warehouse") == "#f59e0b"
    assert utilization_color(0.92, "warehouse") == "#ef4444"

    fig_dem = build_demand_forecast_figure(
        demand_bundle["daily_demand"],
        demand_bundle["demand_forecast"],
        market="Europe",
        category="Cleats",
        horizon=7,
    )
    assert len(fig_dem.data) == 2

    fig_shap = build_shap_bar_figure(shap_df, is_demo=shap_demo)
    assert len(fig_shap.data) == 1

    fig_net = build_network_figure(sim_base["graph"], sim_base["node_metrics"])
    assert len(fig_net.data) == 2

    summary_df = build_node_summary_table(sim_base["node_metrics"])
    assert not summary_df.empty

    # Run a what-if surge scenario and verify comparison builders
    scen_res = run_what_if_scenario(
        sim_base["edge_params"],
        sim_base["forecast_df"],
        config.Scenario(demand_multiplier=1.6, warehouse_throughput_multiplier=0.7),
        days=20,
        seed=42,
    )
    comp_df = build_scenario_comparison_df(sim_base["node_metrics"], scen_res["node_metrics"])
    assert not comp_df.empty
    fig_comp = build_comparison_bar_figure(comp_df)
    assert len(fig_comp.data) == 2


def test_streamlit_app_renders_and_runs_what_if() -> None:
    """Smoke-test Streamlit AppTest rendering all tabs and triggering Run Simulation."""
    app_path = Path(__file__).resolve().parent.parent / "src" / "dashboard" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception

    # Click the sidebar 'Run Simulation' button and re-run
    run_buttons = [b for b in at.button if b.label == "Run Simulation"]
    assert len(run_buttons) == 1
    run_buttons[0].click().run(timeout=30)
    assert not at.exception


def test_dashboard_uses_real_pipeline_outputs_when_present() -> None:
    """When real pipeline artifacts exist on disk, dashboard loaders report is_demo=False."""
    required = [
        config.PROCESSED_DIR / "daily_demand.parquet",
        config.PROCESSED_DIR / "orders_clean.parquet",
        config.OUTPUTS_DIR / "demand_forecast.parquet",
        config.OUTPUTS_DIR / "edge_delay_params.json",
        config.OUTPUTS_DIR / "simulation_log.parquet",
        config.OUTPUTS_DIR / "node_metrics.json",
        config.MODELS_DIR / "demand_metrics.json",
        config.MODELS_DIR / "risk_xgb.joblib",
    ]
    if not all(p.is_file() for p in required):
        return

    demand_bundle = load_demand_bundle()
    _, shap_is_demo = load_risk_shap_importance()
    sim_base = load_simulation_baseline()

    assert demand_bundle["is_demo"] is False
    assert shap_is_demo is False
    assert sim_base["is_demo"] is False

    dict_bundle = load_data_dictionary_bundle()
    assert dict_bundle["is_demo"] is False
    assert len(dict_bundle["dictionary"]) == 52

    ablation = load_web_traffic_ablation()
    assert ablation is not None
    abl_df = build_ablation_summary_table(ablation)
    assert len(abl_df) == 3

    # Overlapping market/category returns figure; non-overlapping returns None
    fig_overlap = build_web_traffic_orders_figure(
        demand_bundle["daily_demand"], market="Europe", category="Cleats"
    )
    assert fig_overlap is not None
    fig_no_overlap = build_web_traffic_orders_figure(
        demand_bundle["daily_demand"], market="USCA", category="Cleats"
    )
    assert fig_no_overlap is None

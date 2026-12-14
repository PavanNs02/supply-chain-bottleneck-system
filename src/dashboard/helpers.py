"""Pure computation, data-loading, synthetic fallback, and Plotly figure helpers for the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
import shap
from plotly.subplots import make_subplots

from src import config
from src.data.loader import load_data_dictionary
from src.models.risk_classifier import _encode_categoricals, prepare_features
from src.simulation.engine import run_simulation
from src.simulation.metrics import echelon_bullwhip, node_utilization
from src.simulation.network_graph import build_network


# ---------------------------------------------------------------------------
# Synthetic Demo Fallbacks (used only when upstream artifacts are missing)
# ---------------------------------------------------------------------------
def _synthetic_daily_demand() -> pd.DataFrame:
    """Generate synthetic historical daily demand across markets and categories."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    dates = pd.date_range("2017-01-01", periods=120, freq="D")
    categories = ["Cleats", "Fishing", "Camping & Hiking"]
    base_map = {
        "Africa": 35.0,
        "Europe": 55.0,
        "LATAM": 70.0,
        "Pacific Asia": 30.0,
        "USCA": 20.0,
    }
    rows: list[dict[str, Any]] = []
    for market in config.MARKETS:
        for cat_idx, cat in enumerate(categories):
            base = base_map[market] - cat_idx * 5.0
            for day_idx, dt in enumerate(dates):
                seasonal = 6.0 * np.sin(2.0 * np.pi * (day_idx % 7) / 7.0)
                qty = max(0, int(round(base + seasonal + rng.normal(0.0, 3.0))))
                rows.append(
                    {
                        "date": dt,
                        "market": market,
                        "category": cat,
                        "orders": qty,
                    }
                )
    return pd.DataFrame(rows)


def _synthetic_demand_forecast(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic multi-horizon forecast rows from historical daily demand."""
    rng = np.random.default_rng(config.RANDOM_SEED + 1)
    max_date = pd.to_datetime(daily_df["date"]).max()
    cutoff = max_date - pd.Timedelta(days=29)
    tail = daily_df[pd.to_datetime(daily_df["date"]) >= cutoff].copy()

    frames: list[pd.DataFrame] = []
    for h in config.FORECAST_HORIZONS:
        noise = rng.normal(0.0, 2.5 + 0.1 * h, size=len(tail))
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.to_datetime(tail["date"]),
                    "market": tail["market"].astype(str),
                    "category": tail["category"].astype(str),
                    "horizon": int(h),
                    "y_pred": np.clip(tail["orders"].to_numpy(dtype=float) + noise, 0.0, None),
                    "y_true": tail["orders"].to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _synthetic_demand_metrics() -> dict[str, Any]:
    """Generate synthetic demand evaluation metrics matching demand_metrics.json schema."""
    horizons: dict[str, Any] = {}
    for idx, h in enumerate(config.FORECAST_HORIZONS):
        rmse = 7.5 + idx * 1.6
        mae = 3.2 + idx * 0.8
        smape = 28.0 + idx * 4.0
        per_market = {}
        for m in config.MARKETS:
            per_market[m] = {
                "n_val": 90,
                "model": {"rmse": rmse, "mae": mae, "smape": smape},
                "naive_seasonal": {"rmse": rmse * 1.12, "mae": mae * 1.15, "smape": smape * 1.10},
                "improvement_pct": {
                    "rmse_improvement_pct": 10.7,
                    "mae_improvement_pct": 13.0,
                    "smape_improvement_pct": 9.1,
                },
            }
        horizons[str(h)] = {
            "model": {"rmse": rmse, "mae": mae, "smape": smape},
            "naive_seasonal": {"rmse": rmse * 1.12, "mae": mae * 1.15, "smape": smape * 1.10},
            "improvement_pct": {
                "rmse_improvement_pct": 10.7,
                "mae_improvement_pct": 13.0,
                "smape_improvement_pct": 9.1,
            },
            "per_market": per_market,
        }
    return {"horizons": horizons}


def _synthetic_edge_delay_params() -> dict[str, dict[str, dict[str, float]]]:
    """Return synthetic calibrated edge delay params for all markets and shipping modes."""
    template = {
        "Standard Class": {"p_late": 0.35, "mean_delay_days": 1.5, "std_delay_days": 0.5},
        "First Class": {"p_late": 0.95, "mean_delay_days": 1.0, "std_delay_days": 0.0},
        "Second Class": {"p_late": 0.74, "mean_delay_days": 2.5, "std_delay_days": 1.1},
        "Same Day": {"p_late": 0.42, "mean_delay_days": 1.0, "std_delay_days": 0.0},
    }
    return {m: {k: dict(v) for k, v in template.items()} for m in config.MARKETS}


def _synthetic_shap_importance() -> pd.DataFrame:
    """Return synthetic SHAP feature importances when risk model/orders are unavailable."""
    return pd.DataFrame(
        [
            {"feature": "shipping_mode", "mean_abs_shap": 1.42},
            {"feature": "days_for_shipment_scheduled", "mean_abs_shap": 0.96},
            {"feature": "route_delay_rate", "mean_abs_shap": 0.48},
            {"feature": "order_region", "mean_abs_shap": 0.21},
            {"feature": "market", "mean_abs_shap": 0.14},
            {"feature": "order_month", "mean_abs_shap": 0.09},
            {"feature": "order_day_of_week", "mean_abs_shap": 0.06},
            {"feature": "order_item_quantity", "mean_abs_shap": 0.03},
        ]
    )


# ---------------------------------------------------------------------------
# Artifact Loaders (with transparent fallback flag)
# ---------------------------------------------------------------------------
def load_demand_bundle(
    processed_dir: Path | None = None,
    outputs_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Load daily demand, forecasts, and metrics, falling back to synthetic demo data."""
    p_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir
    o_dir = config.OUTPUTS_DIR if outputs_dir is None else outputs_dir
    m_dir = config.MODELS_DIR if models_dir is None else models_dir

    daily_path = p_dir / "daily_demand.parquet"
    forecast_path = o_dir / "demand_forecast.parquet"
    metrics_path = m_dir / "demand_metrics.json"

    demo_sources: list[str] = []

    if daily_path.is_file():
        avail_cols = set(pq.read_schema(daily_path).names)
        wanted = [
            c
            for c in ("date", "market", "category", "orders", "web_page_views_lag1", "has_web_data")
            if c in avail_cols
        ]
        daily_df = pd.read_parquet(daily_path, columns=wanted)
        daily_df["date"] = pd.to_datetime(daily_df["date"])
    else:
        daily_df = _synthetic_daily_demand()
        demo_sources.append("daily_demand.parquet")

    if forecast_path.is_file():
        forecast_df = pd.read_parquet(forecast_path)
        forecast_df["date"] = pd.to_datetime(forecast_df["date"])
    else:
        forecast_df = _synthetic_demand_forecast(daily_df)
        demo_sources.append("demand_forecast.parquet")

    if metrics_path.is_file():
        with metrics_path.open("r", encoding="utf-8") as fh:
            metrics = json.load(fh)
    else:
        metrics = _synthetic_demand_metrics()
        demo_sources.append("demand_metrics.json")

    return {
        "daily_demand": daily_df,
        "demand_forecast": forecast_df,
        "demand_metrics": metrics,
        "is_demo": len(demo_sources) > 0,
        "demo_sources": demo_sources,
    }


def load_data_dictionary_bundle(raw_dir: Path | None = None) -> dict[str, Any]:
    """Load DescriptionDataCoSupplyChain.csv or a minimal fallback dictionary."""
    r_dir = config.RAW_DIR if raw_dir is None else raw_dir
    dict_path = r_dir / config.RAW_DESCRIPTION_CSV_NAME
    if dict_path.is_file():
        return {"dictionary": load_data_dictionary(dict_path), "is_demo": False}

    fallback = pd.DataFrame(
        [
            {"FIELDS": "Market", "DESCRIPTION": "Market to where the order is delivered (Africa, Europe, LATAM, Pacific Asia, USCA)."},
            {"FIELDS": "Category Name", "DESCRIPTION": "Description of the product category."},
            {"FIELDS": "Shipping Mode", "DESCRIPTION": "Standard Class, First Class, Second Class, Same Day."},
            {"FIELDS": "Late_delivery_risk", "DESCRIPTION": "1 if delivery is late, 0 if on time."},
            {"FIELDS": "Days for shipping (real)", "DESCRIPTION": "Actual shipping days of the purchased product."},
            {"FIELDS": "Days for shipment (scheduled)", "DESCRIPTION": "Scheduled delivery days of the purchased product."},
        ]
    )
    return {"dictionary": fallback, "is_demo": True}


def load_web_traffic_ablation(outputs_dir: Path | None = None) -> dict[str, Any] | None:
    """Load saved web-traffic ablation comparison JSON if present."""
    o_dir = config.OUTPUTS_DIR if outputs_dir is None else outputs_dir
    ablation_path = o_dir / "web_traffic_ablation.json"
    if not ablation_path.is_file():
        return None
    with ablation_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_ablation_summary_table(ablation: dict[str, Any]) -> pd.DataFrame:
    """Format web-traffic ablation results into a compact comparison table."""
    rows: list[dict[str, Any]] = []
    for h_str, entry in sorted(ablation.get("horizons", {}).items(), key=lambda kv: int(kv[0])):
        base = entry.get("without_web_traffic", {})
        web = entry.get("with_web_traffic", {})
        rows.append(
            {
                "Horizon (d)": int(h_str),
                "Base RMSE": round(float(base.get("rmse", 0.0)), 3),
                "Web RMSE": round(float(web.get("rmse", 0.0)), 3),
                "Delta RMSE": round(float(entry.get("delta_rmse", 0.0)), 4),
                "Base MAE": round(float(base.get("mae", 0.0)), 3),
                "Web MAE": round(float(web.get("mae", 0.0)), 3),
                "Base sMAPE (%)": round(float(base.get("smape", 0.0)), 2),
                "Web sMAPE (%)": round(float(web.get("smape", 0.0)), 2),
                "Base WAPE (%)": round(float(base.get("wape", 0.0)), 2),
                "Web WAPE (%)": round(float(web.get("wape", 0.0)), 2),
            }
        )
    return pd.DataFrame(rows)


def build_web_traffic_orders_figure(
    daily_df: pd.DataFrame,
    market: str,
    category: str,
) -> go.Figure | None:
    """Build dual-axis chart of category page views vs. orders when web logs overlap the slice."""
    if "has_web_data" not in daily_df.columns or "web_page_views_lag1" not in daily_df.columns:
        return None

    sub = daily_df[
        (daily_df["market"].astype(str) == market)
        & (daily_df["category"].astype(str) == category)
        & (daily_df["has_web_data"].astype(bool))
    ].sort_values("date")

    if sub.empty:
        return None

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=sub["date"],
            y=sub["web_page_views_lag1"],
            name="Category Page Views (t-1)",
            marker_color="rgba(99, 102, 241, 0.45)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=sub["date"],
            y=sub["orders"],
            mode="lines+markers",
            name="Daily Orders (t)",
            line=dict(color="#0f766e", width=2),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title=f"Storefront Page Views (Category-Level, t-1) vs. Orders — {market} / {category}",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    fig.update_yaxes(title_text="Category Page Views (t-1)", secondary_y=False)
    fig.update_yaxes(title_text="Orders (Units/Day)", secondary_y=True)
    return fig


def load_risk_shap_importance(
    models_dir: Path | None = None,
    processed_dir: Path | None = None,
    max_samples: int = 500,
) -> tuple[pd.DataFrame, bool]:
    """Compute top mean(|SHAP|) features for the XGBoost risk classifier, or return demo data."""
    m_dir = config.MODELS_DIR if models_dir is None else models_dir
    p_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir

    model_path = m_dir / "risk_xgb.joblib"
    orders_path = p_dir / "orders_clean.parquet"
    if not model_path.is_file() or not orders_path.is_file():
        return _synthetic_shap_importance(), True

    bundle = joblib.load(model_path)
    orders_df = pd.read_parquet(orders_path)
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])
    # Use tail 20% chronologically to mirror validation distribution
    cutoff = orders_df["order_date"].quantile(1.0 - config.TEST_FRACTION)
    val_slice = orders_df[orders_df["order_date"] > cutoff]
    if val_slice.empty:
        val_slice = orders_df

    sample_df = (
        val_slice.sample(n=min(max_samples, len(val_slice)), random_state=config.RANDOM_SEED)
    )
    X_raw = prepare_features(sample_df)
    X_encoded, _ = _encode_categoricals(X_raw, bundle.get("category_levels"))

    explainer = shap.TreeExplainer(bundle["model"])
    shap_values = explainer.shap_values(X_encoded)
    mean_abs = np.abs(np.asarray(shap_values, dtype=np.float64)).mean(axis=0)

    importance_df = (
        pd.DataFrame({"feature": X_encoded.columns.tolist(), "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return importance_df, False


def load_simulation_baseline(
    outputs_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Load network params, demand series, and baseline simulation metrics (with demo fallback)."""
    o_dir = config.OUTPUTS_DIR if outputs_dir is None else outputs_dir
    p_dir = config.PROCESSED_DIR if processed_dir is None else processed_dir

    params_path = o_dir / "edge_delay_params.json"
    forecast_path = o_dir / "demand_forecast.parquet"
    node_metrics_path = o_dir / "node_metrics.json"
    sim_log_path = o_dir / "simulation_log.parquet"

    demo_sources: list[str] = []

    if params_path.is_file():
        with params_path.open("r", encoding="utf-8") as fh:
            edge_params = json.load(fh)
    else:
        edge_params = _synthetic_edge_delay_params()
        demo_sources.append("edge_delay_params.json")

    graph = build_network(edge_params)

    if forecast_path.is_file():
        forecast_df = pd.read_parquet(forecast_path)
    else:
        daily_df = (
            pd.read_parquet(p_dir / "daily_demand.parquet", columns=["date", "market", "category", "orders"])
            if (p_dir / "daily_demand.parquet").is_file()
            else _synthetic_daily_demand()
        )
        forecast_df = _synthetic_demand_forecast(daily_df)
        demo_sources.append("demand_forecast.parquet")

    if node_metrics_path.is_file() and sim_log_path.is_file():
        with node_metrics_path.open("r", encoding="utf-8") as fh:
            node_metrics = json.load(fh)
        sim_log = pd.read_parquet(sim_log_path)
    else:
        demo_sources.append("node_metrics.json / simulation_log.parquet")
        sim_log, node_stats = run_simulation(
            graph=graph,
            demand_series=forecast_df,
            scenario=config.Scenario(),
            days=config.SIM_DAYS,
            seed=config.RANDOM_SEED,
        )
        util = node_utilization(sim_log, graph, days=config.SIM_DAYS)
        bwr = echelon_bullwhip(sim_log, days=config.SIM_DAYS)
        node_metrics = {
            "scenario": {
                "demand_multiplier": 1.0,
                "warehouse_throughput_multiplier": 1.0,
                "standard_class_delay_days": 0,
                "target_market": None,
                "days": config.SIM_DAYS,
            },
            "nodes": {
                n: {**u, **node_stats.get(n, {}), "BWR": bwr["overall_bwr"]}
                for n, u in util.items()
            },
            "bullwhip": bwr,
        }

    return {
        "edge_params": edge_params,
        "graph": graph,
        "forecast_df": forecast_df,
        "sim_log": sim_log,
        "node_metrics": node_metrics,
        "is_demo": len(demo_sources) > 0,
        "demo_sources": demo_sources,
    }


def run_what_if_scenario(
    edge_params: dict[str, dict[str, dict[str, float]]],
    forecast_df: pd.DataFrame,
    scenario: config.Scenario,
    days: int = config.SIM_DAYS,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Execute a fresh SimPy simulation for ``scenario`` and return graph + metrics."""
    graph = build_network(edge_params)
    sim_log, node_stats = run_simulation(
        graph=graph,
        demand_series=forecast_df,
        scenario=scenario,
        days=days,
        seed=seed,
    )
    util = node_utilization(sim_log, graph, days=days, scenario=scenario)
    bwr = echelon_bullwhip(sim_log, days=days)
    node_metrics = {
        "scenario": {
            "demand_multiplier": scenario.demand_multiplier,
            "warehouse_throughput_multiplier": scenario.warehouse_throughput_multiplier,
            "standard_class_delay_days": scenario.standard_class_delay_days,
            "target_market": scenario.target_market,
            "days": days,
        },
        "nodes": {
            n: {**u, **node_stats.get(n, {}), "BWR": bwr["overall_bwr"]}
            for n, u in util.items()
        },
        "bullwhip": bwr,
    }
    return {
        "graph": graph,
        "sim_log": sim_log,
        "node_metrics": node_metrics,
    }


# ---------------------------------------------------------------------------
# Tabular Summaries & Plotly Chart Builders
# ---------------------------------------------------------------------------
def build_demand_forecast_figure(
    daily_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    market: str,
    category: str,
    horizon: int,
) -> go.Figure:
    """Build a Plotly line chart of historical demand vs. forecast with shaded forecast window."""
    hist = daily_df[
        (daily_df["market"].astype(str) == market)
        & (daily_df["category"].astype(str) == category)
    ].sort_values("date")

    fcst = forecast_df[
        (forecast_df["market"].astype(str) == market)
        & (forecast_df["category"].astype(str) == category)
        & (forecast_df["horizon"] == int(horizon))
    ].sort_values("date")

    fig = go.Figure()
    if not hist.empty:
        fig.add_trace(
            go.Scatter(
                x=hist["date"],
                y=hist["orders"],
                mode="lines",
                name="Historical Demand (Actual)",
                line=dict(color="#1f77b4", width=2),
            )
        )

    if not fcst.empty:
        fig.add_trace(
            go.Scatter(
                x=fcst["date"],
                y=fcst["y_pred"],
                mode="lines",
                name=f"LightGBM Forecast (h={horizon}d)",
                line=dict(color="#ff7f0e", width=2.5, dash="dot"),
            )
        )
        x0 = pd.to_datetime(fcst["date"]).min()
        x1 = pd.to_datetime(fcst["date"]).max()
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(255, 127, 14, 0.12)",
            layer="below",
            line_width=0,
            annotation_text="Forecast Window",
            annotation_position="top left",
        )

    fig.update_layout(
        title=f"Daily Demand vs. {horizon}-Day Forecast — {market} / {category}",
        xaxis_title="Date",
        yaxis_title="Orders (Units/Day)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def build_shap_bar_figure(shap_df: pd.DataFrame, is_demo: bool = False) -> go.Figure:
    """Build a horizontal Plotly bar chart of top SHAP features for late-delivery risk."""
    ordered = shap_df.sort_values("mean_abs_shap", ascending=True).tail(10)
    title_suffix = " (Synthetic Demo)" if is_demo else ""
    fig = go.Figure(
        go.Bar(
            x=ordered["mean_abs_shap"],
            y=ordered["feature"],
            orientation="h",
            marker_color="#6366f1",
            text=[f"{v:.3f}" for v in ordered["mean_abs_shap"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Top SHAP Features for Late-Delivery Risk (XGBoost){title_suffix}",
        xaxis_title="Mean |SHAP Value| (Impact on Log-Odds)",
        yaxis_title="Feature",
        margin=dict(l=20, r=40, t=50, b=20),
    )
    return fig


def compute_tiered_positions(graph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    """Assign deterministic tiered (x, y) coordinates: Suppliers left, Warehouses mid, Markets right."""
    by_tier: dict[int, list[str]] = {2: [], 1: [], 0: []}
    for node_id, attrs in graph.nodes(data=True):
        tier = int(attrs.get("tier", 1))
        by_tier.setdefault(tier, []).append(str(node_id))

    x_map = {2: 0.0, 1: 1.0, 0: 2.0}
    positions: dict[str, tuple[float, float]] = {}

    for tier, x_coord in x_map.items():
        nodes = sorted(by_tier.get(tier, []))
        n = len(nodes)
        if n == 1:
            ys = [0.5]
        elif n > 1:
            ys = np.linspace(0.9, 0.1, n).tolist()
        else:
            ys = []
        for node_id, y_coord in zip(nodes, ys):
            positions[node_id] = (x_coord, float(y_coord))
    return positions


def utilization_color(rho: float | None, echelon: str) -> str:
    """Map utilization rho to green / amber / red traffic-light color."""
    if echelon == "customer_market" or rho is None:
        return "#64748b"
    if rho > config.BOTTLENECK_THRESHOLD:
        return "#ef4444"
    if rho >= 0.7:
        return "#f59e0b"
    return "#22c55e"


def build_network_figure(
    graph: nx.DiGraph,
    node_metrics: dict[str, Any],
    title: str = "Multi-Echelon Supply Chain Network",
) -> go.Figure:
    """Build an interactive Plotly directed node-link figure from the NetworkX graph."""
    positions = compute_tiered_positions(graph)
    nodes_info = node_metrics.get("nodes", {})

    fig = go.Figure()

    # Draw directed edges + mid-edge arrow markers
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    arrow_annotations: list[dict[str, Any]] = []

    for u, v, e_attrs in graph.edges(data=True):
        x0, y0 = positions[u]
        x1, y1 = positions[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        arrow_annotations.append(
            dict(
                ax=x0 + 0.15 * (x1 - x0),
                ay=y0 + 0.15 * (y1 - y0),
                x=x0 + 0.85 * (x1 - x0),
                y=y0 + 0.85 * (y1 - y0),
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1.4,
                arrowcolor="#94a3b8",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1.5, color="#cbd5e1"),
            hoverinfo="none",
            showlegend=False,
        )
    )

    # Nodes
    node_x: list[float] = []
    node_y: list[float] = []
    node_sizes: list[float] = []
    node_colors: list[str] = []
    node_texts: list[str] = []
    node_hovers: list[str] = []

    for node_id, attrs in graph.nodes(data=True):
        x_val, y_val = positions[node_id]
        echelon = str(attrs.get("echelon", ""))
        m_info = nodes_info.get(node_id, {})

        rho = m_info.get("utilization")
        inventory = m_info.get(
            "ending_inventory", attrs.get("initial_inventory", 0)
        )
        backlog = m_info.get("ending_backlog", 0)
        status = m_info.get("label", "Demand Sink" if echelon == "customer_market" else "Healthy")

        # Scale node size smoothly with inventory
        inv_val = max(0.0, float(inventory or 0.0))
        if echelon == "warehouse":
            size = 24.0 + min(30.0, inv_val / 65.0)
        elif echelon == "supplier":
            size = 30.0
        else:
            size = 22.0

        node_x.append(x_val)
        node_y.append(y_val)
        node_sizes.append(size)
        node_colors.append(utilization_color(rho, echelon))
        node_texts.append(node_id.replace("Warehouse_", "WH: ").replace("Market_", "Mkt: ").replace("Supplier_Hub_", "Sup "))

        rho_str = f"{rho:.3f}" if rho is not None else "N/A"
        node_hovers.append(
            f"<b>{node_id}</b><br>"
            f"Echelon: {echelon}<br>"
            f"Status: {status}<br>"
            f"Utilization (rho): {rho_str}<br>"
            f"Inventory: {int(inv_val):,}<br>"
            f"Backlog: {int(backlog):,}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_texts,
            textposition="bottom center",
            hovertext=node_hovers,
            hoverinfo="text",
            marker=dict(
                size=node_sizes,
                color=node_colors,
                line=dict(width=2, color="#1e293b"),
            ),
            showlegend=False,
        )
    )

    fig.update_layout(
        title=title,
        annotations=arrow_annotations
        + [
            dict(x=0.0, y=1.04, text="<b>Tier 2: Suppliers</b>", showarrow=False, xref="x", yref="paper"),
            dict(x=1.0, y=1.04, text="<b>Tier 1: Warehouses</b>", showarrow=False, xref="x", yref="paper"),
            dict(x=2.0, y=1.04, text="<b>Tier 0: Markets</b>", showarrow=False, xref="x", yref="paper"),
        ],
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.35, 2.35]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.05, 1.05]),
        height=540,
        margin=dict(l=20, r=20, t=70, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_node_summary_table(node_metrics: dict[str, Any]) -> pd.DataFrame:
    """Create a sorted DataFrame of node utilization, inventory, backlog, and bottleneck flags."""
    rows: list[dict[str, Any]] = []
    for node_id, info in node_metrics.get("nodes", {}).items():
        rows.append(
            {
                "Node": node_id,
                "Echelon": info.get("echelon", ""),
                "Market": info.get("market", ""),
                "Lambda (orders/day)": round(float(info.get("lambda_per_day", 0.0)), 2),
                "Capacity (orders/day)": round(float(info.get("mu_per_day", 0.0)), 1),
                "Utilization (rho)": round(float(info.get("utilization", 0.0)), 3),
                "Status": info.get("status", "green"),
                "Bottleneck": bool(info.get("is_bottleneck", False)),
                "Ending Inventory": int(info.get("ending_inventory", 0)),
                "Ending Backlog": int(info.get("ending_backlog", 0)),
                "Mean Wait (days)": round(float(info.get("mean_wait_days", 0.0)), 2),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Utilization (rho)", ascending=False).reset_index(drop=True)
    return df


def build_scenario_comparison_df(
    baseline_metrics: dict[str, Any],
    scenario_metrics: dict[str, Any],
) -> pd.DataFrame:
    """Compare baseline vs. scenario node utilization and backlog side-by-side."""
    base_nodes = baseline_metrics.get("nodes", {})
    scen_nodes = scenario_metrics.get("nodes", {})
    all_nodes = sorted(set(base_nodes.keys()) | set(scen_nodes.keys()))

    rows: list[dict[str, Any]] = []
    for node in all_nodes:
        b = base_nodes.get(node, {})
        s = scen_nodes.get(node, {})
        b_rho = float(b.get("utilization", 0.0))
        s_rho = float(s.get("utilization", 0.0))
        b_back = int(b.get("ending_backlog", 0))
        s_back = int(s.get("ending_backlog", 0))
        rows.append(
            {
                "Node": node,
                "Echelon": s.get("echelon", b.get("echelon", "")),
                "Baseline Rho": round(b_rho, 3),
                "Scenario Rho": round(s_rho, 3),
                "Delta Rho": round(s_rho - b_rho, 3),
                "Baseline Backlog": b_back,
                "Scenario Backlog": s_back,
                "Delta Backlog": s_back - b_back,
                "Scenario Status": s.get("status", "green"),
            }
        )
    return pd.DataFrame(rows)


def build_comparison_bar_figure(comp_df: pd.DataFrame) -> go.Figure:
    """Build grouped bar chart comparing baseline vs. scenario utilization per node."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Baseline",
            x=comp_df["Node"],
            y=comp_df["Baseline Rho"],
            marker_color="#64748b",
        )
    )
    fig.add_trace(
        go.Bar(
            name="What-If Scenario",
            x=comp_df["Node"],
            y=comp_df["Scenario Rho"],
            marker_color="#ef4444",
        )
    )
    fig.add_hline(
        y=config.BOTTLENECK_THRESHOLD,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text=f"Bottleneck Threshold ({config.BOTTLENECK_THRESHOLD:.2f})",
    )
    fig.update_layout(
        title="Baseline vs. Scenario Node Utilization (rho)",
        xaxis_title="Network Node",
        yaxis_title="Utilization (rho)",
        barmode="group",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig

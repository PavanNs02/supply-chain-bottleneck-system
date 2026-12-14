"""Streamlit interactive dashboard for supply chain demand, risk, and bottleneck simulation."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Ensure project root is importable when running `streamlit run src/dashboard/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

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
    load_data_dictionary_bundle,
    load_demand_bundle,
    load_risk_shap_importance,
    load_simulation_baseline,
    load_web_traffic_ablation,
    run_what_if_scenario,
)


@st.cache_data(show_spinner=False)
def _cached_demand_bundle() -> dict[str, Any]:
    return load_demand_bundle()


@st.cache_resource(show_spinner=False)
def _cached_risk_shap() -> tuple[Any, bool]:
    return load_risk_shap_importance()


@st.cache_data(show_spinner=False)
def _cached_simulation_baseline() -> dict[str, Any]:
    return load_simulation_baseline()


@st.cache_data(show_spinner=False)
def _cached_data_dictionary() -> dict[str, Any]:
    return load_data_dictionary_bundle()


@st.cache_data(show_spinner=False)
def _cached_ablation() -> dict[str, Any] | None:
    return load_web_traffic_ablation()


def _field_help_lookup(dict_df: Any) -> dict[str, str]:
    """Build case-insensitive field description lookup for inline UI tooltips."""
    if dict_df is None or dict_df.empty:
        return {}
    return {
        str(row["FIELDS"]).strip().lower(): str(row["DESCRIPTION"]).strip()
        for _, row in dict_df.iterrows()
    }


def _render_demand_and_risk_tab(field_help: dict[str, str]) -> None:
    """Tab 1: Demand & Risk Analytics."""
    st.subheader("Demand Forecasting & Late-Delivery Risk Analytics")

    try:
        bundle = _cached_demand_bundle()
    except Exception as exc:
        st.error(f"Could not load demand analytics data: {exc}")
        return

    if bundle["is_demo"]:
        st.warning(
            "Using clearly labeled **synthetic demo data** because upstream artifact(s) "
            f"were not found: {', '.join(bundle['demo_sources'])}."
        )

    daily_df = bundle["daily_demand"]
    forecast_df = bundle["demand_forecast"]
    metrics = bundle["demand_metrics"]

    # Selectors with field tooltips from Data Dictionary
    col_m, col_c, col_h = st.columns(3)
    markets = sorted(daily_df["market"].astype(str).unique().tolist())
    with col_m:
        selected_market = st.selectbox(
            "Market",
            markets,
            index=0,
            help=field_help.get("market", "Market to where the order is delivered."),
        )

    categories = sorted(
        daily_df[daily_df["market"].astype(str) == selected_market]["category"]
        .astype(str)
        .unique()
        .tolist()
    )
    with col_c:
        selected_category = st.selectbox(
            "Category",
            categories,
            index=0,
            help=field_help.get("category name", "Description of the product category."),
        )

    horizons = sorted(
        int(h) for h in forecast_df["horizon"].unique().tolist()
    ) or list(config.FORECAST_HORIZONS)
    with col_h:
        selected_horizon = st.selectbox(
            "Forecast Horizon (days)",
            horizons,
            index=0,
            help="Multi-horizon LightGBM forecast offset (7, 14, or 30 days ahead).",
        )

    # Metric cards (RMSE, MAE, sMAPE for selected horizon & market)
    h_info = metrics.get("horizons", {}).get(str(selected_horizon), {})
    m_entry = h_info.get("per_market", {}).get(selected_market, {})
    m_scores = m_entry.get("model", h_info.get("model", {}))
    m_imp = m_entry.get("improvement_pct", h_info.get("improvement_pct", {}))

    c1, c2, c3 = st.columns(3)
    c1.metric(
        f"RMSE ({selected_market}, {selected_horizon}d)",
        f"{m_scores.get('rmse', 0.0):.2f}",
        delta=f"{m_imp.get('rmse_improvement_pct', 0.0):+.1f}% vs naive",
        help="Root Mean Squared Error over Order Item Quantity daily aggregates.",
    )
    c2.metric(
        f"MAE ({selected_market}, {selected_horizon}d)",
        f"{m_scores.get('mae', 0.0):.2f}",
        delta=f"{m_imp.get('mae_improvement_pct', 0.0):+.1f}% vs naive",
        help="Mean Absolute Error (units/day).",
    )
    c3.metric(
        f"sMAPE ({selected_market}, {selected_horizon}d)",
        f"{m_scores.get('smape', 0.0):.1f}%",
        delta=f"{m_imp.get('smape_improvement_pct', 0.0):+.1f}% vs naive",
        help="Symmetric Mean Absolute Percentage Error (zero-safe).",
    )

    fig_demand = build_demand_forecast_figure(
        daily_df=daily_df,
        forecast_df=forecast_df,
        market=selected_market,
        category=selected_category,
        horizon=selected_horizon,
    )
    st.plotly_chart(fig_demand, width="stretch")

    # Page views vs. orders chart (only when web logs overlap selected market/category)
    fig_web = build_web_traffic_orders_figure(daily_df, selected_market, selected_category)
    if fig_web is not None:
        st.plotly_chart(fig_web, width="stretch")
        st.caption(
            "Storefront access logs (`tokenized_access_logs.csv`, 2017-09-01 to 2018-01-31) "
            "are aggregated at the category level only and lagged by 1 day."
        )
    else:
        st.caption(
            f"Storefront clickstream logs (2017-09-01 to 2018-01-31) do not overlap the "
            f"selected `{selected_market} / {selected_category}` period."
        )

    # Web traffic ablation comparison table
    ablation = _cached_ablation()
    if ablation is not None:
        st.markdown("#### Web Traffic Feature Ablation (`USE_WEB_TRAFFIC = "
                    f"{config.USE_WEB_TRAFFIC}`)")
        st.caption(ablation.get("decision_note", ""))
        ablation_df = build_ablation_summary_table(ablation)
        if not ablation_df.empty:
            st.dataframe(ablation_df, width="stretch", hide_index=True)

    st.divider()

    try:
        shap_df, shap_is_demo = _cached_risk_shap()
        if shap_is_demo:
            st.info(
                "Showing **synthetic demo SHAP feature importances** "
                "(train `python -m src.models.risk_classifier` for real model SHAP values)."
            )
        st.caption(
            f"Target `Late_delivery_risk`: {field_help.get('late_delivery_risk', '1 if late, 0 if on time.')}"
        )
        st.plotly_chart(build_shap_bar_figure(shap_df, is_demo=shap_is_demo), width="stretch")
    except Exception as exc:
        st.error(f"Could not render late-delivery risk SHAP chart: {exc}")


def _render_network_tab(baseline: dict[str, Any]) -> None:
    """Tab 2: Multi-Echelon Network."""
    st.subheader("Multi-Echelon Supply Chain Network & Bottlenecks")

    if baseline["is_demo"]:
        st.warning(
            "Using clearly labeled **synthetic demo simulation data** because upstream "
            f"artifact(s) were not found: {', '.join(baseline['demo_sources'])}."
        )

    node_metrics = baseline["node_metrics"]
    bwr_val = node_metrics.get("bullwhip", {}).get("overall_bwr")
    summary_df = build_node_summary_table(node_metrics)
    bottlenecks_df = summary_df[summary_df["Bottleneck"]] if not summary_df.empty else summary_df

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "Bullwhip Ratio (BWR)",
        f"{bwr_val:.2f}" if bwr_val is not None else "N/A",
        help="Var(Orders placed to supplier) / Var(Customer demand) across daily aggregates.",
    )
    k2.metric(
        "Critical Bottlenecks (rho > 0.85)",
        f"{len(bottlenecks_df)}",
    )
    peak_rho = float(summary_df["Utilization (rho)"].max()) if not summary_df.empty else 0.0
    k3.metric("Peak Node Utilization (rho)", f"{peak_rho:.3f}")

    st.plotly_chart(
        build_network_figure(
            baseline["graph"],
            node_metrics,
            title="Baseline 3-Echelon Network (Node Size = Inventory, Color = Utilization rho)",
        ),
        width="stretch",
    )

    st.markdown("#### Critical Bottlenecks (`rho > 0.85`)")
    if bottlenecks_df.empty:
        st.success("No Critical Bottlenecks detected in the current baseline network.")
    else:
        st.dataframe(bottlenecks_df, width="stretch", hide_index=True)

    with st.expander("All Network Nodes Utilization & Inventory Summary"):
        st.dataframe(summary_df, width="stretch", hide_index=True)


def _render_what_if_tab(baseline: dict[str, Any], field_help: dict[str, str]) -> None:
    """Tab 3: What-If Simulator."""
    st.subheader("What-If Stress-Test Simulator")
    st.markdown(
        "Adjust demand surge, warehouse throughput, and Standard Class transit delays in the "
        "sidebar, then click **Run Simulation** to compare against baseline."
    )

    with st.sidebar:
        st.header("What-If Scenario Controls")
        surge_pct = st.slider(
            "Demand Surge (%)",
            min_value=0,
            max_value=100,
            value=40,
            step=5,
            help="Scales Order Item Quantity arrival rate at Tier 0 markets.",
        )
        market_options = ["All Markets", *config.MARKETS]
        selected_target = st.selectbox(
            "Target Market",
            market_options,
            index=0,
            help=field_help.get("market", "Target regional market for isolating shocks."),
        )
        throughput_pct = st.slider(
            "Warehouse Throughput Change (%)",
            min_value=-50,
            max_value=0,
            value=0,
            step=5,
            help="Reduces Tier 1 regional warehouse capacity (orders/day).",
        )
        std_delay_days = st.slider(
            "Standard Class Extra Delay (days)",
            min_value=0,
            max_value=7,
            value=0,
            step=1,
            help=field_help.get("shipping mode", "Additional transit days on Standard Class edges."),
        )
        run_clicked = st.button("Run Simulation", type="primary", width="stretch")

    if run_clicked:
        target_market = None if selected_target == "All Markets" else selected_target
        scenario = config.Scenario(
            demand_multiplier=1.0 + surge_pct / 100.0,
            warehouse_throughput_multiplier=1.0 + throughput_pct / 100.0,
            standard_class_delay_days=int(std_delay_days),
            target_market=target_market,
        )
        try:
            with st.spinner("Running SimPy multi-echelon discrete-event simulation..."):
                result = run_what_if_scenario(
                    edge_params=baseline["edge_params"],
                    forecast_df=baseline["forecast_df"],
                    scenario=scenario,
                    days=config.SIM_DAYS,
                    seed=config.RANDOM_SEED,
                )
            st.session_state["what_if_result"] = result
            st.session_state["what_if_scenario"] = scenario
        except Exception as exc:
            st.error(f"Simulation failed: {exc}")
            return

    if "what_if_result" not in st.session_state:
        st.info("Configure parameters in the sidebar and click **Run Simulation** to run a scenario.")
        return

    scen_res = st.session_state["what_if_result"]
    scen_obj: config.Scenario = st.session_state["what_if_scenario"]
    base_metrics = baseline["node_metrics"]
    scen_metrics = scen_res["node_metrics"]

    base_bwr = base_metrics.get("bullwhip", {}).get("overall_bwr") or 0.0
    scen_bwr = scen_metrics.get("bullwhip", {}).get("overall_bwr") or 0.0

    comp_df = build_scenario_comparison_df(base_metrics, scen_metrics)
    base_backlog_total = int(comp_df["Baseline Backlog"].sum())
    scen_backlog_total = int(comp_df["Scenario Backlog"].sum())
    base_peak_rho = float(comp_df["Baseline Rho"].max()) if not comp_df.empty else 0.0
    scen_peak_rho = float(comp_df["Scenario Rho"].max()) if not comp_df.empty else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Peak Utilization (rho)",
        f"{scen_peak_rho:.3f}",
        delta=f"{scen_peak_rho - base_peak_rho:+.3f} vs baseline",
        delta_color="inverse",
    )
    m2.metric(
        "Total Ending Backlog",
        f"{scen_backlog_total:,}",
        delta=f"{scen_backlog_total - base_backlog_total:+,} units",
        delta_color="inverse",
    )
    m3.metric(
        "Bullwhip Ratio (BWR)",
        f"{scen_bwr:.2f}",
        delta=f"{scen_bwr - base_bwr:+.2f} vs baseline",
        delta_color="inverse",
    )

    st.caption(
        f"Active Scenario — demand x{scen_obj.demand_multiplier:.2f}, "
        f"warehouse throughput x{scen_obj.warehouse_throughput_multiplier:.2f}, "
        f"Standard Class +{scen_obj.standard_class_delay_days}d, "
        f"target market: {scen_obj.target_market or 'All Markets'}"
    )

    st.plotly_chart(build_comparison_bar_figure(comp_df), width="stretch")
    st.plotly_chart(
        build_network_figure(
            scen_res["graph"],
            scen_metrics,
            title="Updated Supply Chain Network Under What-If Scenario",
        ),
        width="stretch",
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)


def _render_data_dictionary_tab(dict_bundle: dict[str, Any]) -> None:
    """Tab 4: Searchable DataCo Data Dictionary."""
    st.subheader("DataCo Supply Chain Data Dictionary")
    if dict_bundle["is_demo"]:
        st.info(
            "Showing fallback data dictionary (`DescriptionDataCoSupplyChain.csv` not found in `data/raw/`)."
        )
    else:
        st.caption(
            "Loaded from `DescriptionDataCoSupplyChain.csv` (52 documented fields; "
            "`Order Zipcode` is present in `DataCoSupplyChainDataset.csv` without a dictionary row)."
        )

    dict_df = dict_bundle["dictionary"]
    query = st.text_input(
        "Search fields or descriptions",
        value="",
        placeholder="Type e.g. shipping, market, late, quantity...",
    ).strip()

    if query:
        mask = dict_df["FIELDS"].str.contains(query, case=False, na=False) | dict_df[
            "DESCRIPTION"
        ].str.contains(query, case=False, na=False)
        filtered = dict_df[mask]
    else:
        filtered = dict_df

    st.caption(f"Showing {len(filtered)} of {len(dict_df)} fields")
    st.dataframe(filtered, width="stretch", hide_index=True)


def main() -> None:
    """Render the multi-tab Supply Chain Bottleneck Analytics Streamlit dashboard."""
    st.set_page_config(
        page_title="Supply Chain Bottleneck System",
        layout="wide",
    )
    st.title("Supply Chain Bottleneck & Risk Analytics")

    try:
        baseline = _cached_simulation_baseline()
        dict_bundle = _cached_data_dictionary()
        field_help = _field_help_lookup(dict_bundle["dictionary"])
    except Exception as exc:
        st.error(f"Failed to initialize dashboard data: {exc}")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Demand & Risk Analytics",
            "Multi-Echelon Network",
            "What-If Simulator",
            "Data Dictionary",
        ]
    )

    with tab1:
        _render_demand_and_risk_tab(field_help)
    with tab2:
        _render_network_tab(baseline)
    with tab3:
        _render_what_if_tab(baseline, field_help)
    with tab4:
        _render_data_dictionary_tab(dict_bundle)


if __name__ == "__main__":
    main()

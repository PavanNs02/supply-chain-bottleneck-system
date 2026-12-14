"""SimPy discrete-event simulation engine for the multi-echelon supply chain."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np
import pandas as pd
import simpy

from src import config
from src.simulation.metrics import (
    bullwhip_ratio,
    echelon_bullwhip,
    node_utilization,
    save_simulation_outputs,
)
from src.simulation.network_graph import build_network, load_edge_delay_params


@dataclass
class _WarehouseState:
    """Mutable inventory and SimPy resource state for a Tier 1 warehouse."""

    node_id: str
    market: str
    supplier_id: str
    edge_attrs: dict[str, Any]
    effective_capacity: float
    resource: simpy.Resource
    max_inventory: int
    reorder_s: int
    reorder_S: int
    on_hand: int
    on_order: int = 0
    pending_demand: int = 0
    backlog: int = 0
    total_arrivals: int = 0
    total_fulfilled: int = 0
    stockout_events: int = 0
    busy_time: float = 0.0
    wait_times: list[float] = field(default_factory=list)
    max_queue_length: int = 0
    stock_signal: simpy.Event | None = None


@dataclass
class _SupplierState:
    """Mutable SimPy resource and production stats for a Tier 2 supplier hub."""

    node_id: str
    effective_capacity: float
    resource: simpy.Resource
    lead_time_mean: float
    lead_time_std: float
    total_orders: int = 0
    total_fulfilled: int = 0
    busy_time: float = 0.0
    wait_times: list[float] = field(default_factory=list)
    max_queue_length: int = 0


def _sample_lognormal_days(
    rng: np.random.Generator,
    mean_days: float,
    std_days: float,
) -> float:
    """Draw a positive lead time (days) from a lognormal matching ``mean`` and ``std``."""
    if mean_days <= 0.0:
        return 0.0
    if std_days <= 0.0:
        return float(mean_days)
    variance = std_days**2
    sigma2 = np.log(1.0 + variance / (mean_days**2))
    mu = np.log(mean_days) - 0.5 * sigma2
    sigma = np.sqrt(sigma2)
    return float(rng.lognormal(mean=mu, sigma=sigma))


def _sample_transit_delay(
    rng: np.random.Generator,
    edge_attrs: Mapping[str, Any],
    extra_std_class_delay: int,
) -> float:
    """Sample stochastic edge transit delay including Standard Class scenario shock."""
    p_late = float(edge_attrs.get("p_late", 0.0))
    mean_delay = float(edge_attrs.get("transit_mean", 0.0))
    std_delay = float(edge_attrs.get("transit_std", 0.0))

    # Base 1-day physical transit plus stochastic lateness when late event occurs
    delay = 1.0
    if rng.random() < p_late:
        extra = rng.normal(mean_delay, std_delay) if std_delay > 0.0 else mean_delay
        delay += max(0.0, float(extra))

    if str(edge_attrs.get("shipping_mode", "")) == "Standard Class":
        delay += float(extra_std_class_delay)
    return max(0.0, delay)


def _prepare_demand_lookup(
    demand_series: pd.DataFrame | Mapping[str, Sequence[float]],
    markets: list[str],
    days: int,
) -> dict[str, list[float]]:
    """Normalize input forecast DataFrame or mapping into per-market daily arrays."""
    lookup: dict[str, list[float]] = {}

    if isinstance(demand_series, Mapping):
        for market in markets:
            vals = list(demand_series.get(market, [0.0]))
            if not vals:
                vals = [0.0]
            lookup[market] = [max(0.0, float(vals[d % len(vals)])) for d in range(days)]
        return lookup

    df = demand_series.copy()
    if "horizon" in df.columns:
        min_h = df["horizon"].min()
        df = df[df["horizon"] == min_h]

    value_col = "y_pred" if "y_pred" in df.columns else "orders"
    df["date"] = pd.to_datetime(df["date"])
    agg = (
        df.groupby(["market", "date"], as_index=False)[value_col]
        .sum()
        .sort_values(["market", "date"], kind="mergesort")
    )

    for market in markets:
        m_vals = agg[agg["market"].astype(str) == market][value_col].tolist()
        if not m_vals:
            m_vals = [0.0]
        lookup[market] = [max(0.0, float(m_vals[d % len(m_vals)])) for d in range(days)]
    return lookup


def run_simulation(
    graph: nx.DiGraph,
    demand_series: pd.DataFrame | Mapping[str, Sequence[float]],
    scenario: config.Scenario | None = None,
    days: int = config.SIM_DAYS,
    seed: int = config.RANDOM_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run a SimPy discrete-event supply chain simulation over ``days`` days.

    Args:
        graph: 3-echelon ``networkx.DiGraph`` constructed by ``build_network``.
        demand_series: Forecast DataFrame (``date, market, [category], y_pred``)
            or mapping ``{market: [daily_y_pred, ...]}``.
        scenario: Stress-test ``Scenario`` configuration (defaults to baseline).
        days: Simulation horizon in days.
        seed: Random seed for reproducible stochastic draws.

    Returns:
        Tuple of ``(event_log_df, node_stats)``.
    """
    active_scenario = config.Scenario() if scenario is None else scenario
    rng = np.random.default_rng(seed)
    env = simpy.Environment()

    events: list[dict[str, Any]] = []

    def log_event(
        node: str,
        market: str,
        echelon: str,
        event_type: str,
        qty: int,
        queue_length: int,
        inventory: int,
        backlog: int = 0,
        wait_days: float = 0.0,
    ) -> None:
        events.append(
            {
                "time": float(env.now),
                "day": int(min(days - 1, max(0, int(env.now)))),
                "node": node,
                "market": market,
                "echelon": echelon,
                "event_type": event_type,
                "qty": int(qty),
                "queue_length": int(queue_length),
                "inventory": int(inventory),
                "backlog": int(backlog),
                "wait_days": float(wait_days),
            }
        )

    # Initialize supplier and warehouse states from graph attributes
    suppliers: dict[str, _SupplierState] = {}
    warehouses: dict[str, _WarehouseState] = {}
    market_to_wh: dict[str, str] = {}

    for node_id, attrs in graph.nodes(data=True):
        echelon = attrs.get("echelon")
        if echelon == "supplier":
            suppliers[node_id] = _SupplierState(
                node_id=node_id,
                effective_capacity=max(1.0, float(attrs.get("capacity", 450.0))),
                resource=simpy.Resource(env, capacity=1),
                lead_time_mean=float(
                    attrs.get("lead_time_mean", config.SUPPLIER_LEAD_TIME_MEAN_DAYS)
                ),
                lead_time_std=float(
                    attrs.get("lead_time_std", config.SUPPLIER_LEAD_TIME_STD_DAYS)
                ),
            )
        elif echelon == "warehouse":
            market = str(attrs["market"])
            base_cap = float(attrs.get("capacity", config.ECHELON_CAPACITY["warehouse"]))
            applies_to_market = (
                active_scenario.target_market is None
                or active_scenario.target_market == market
            )
            mult = (
                active_scenario.warehouse_throughput_multiplier
                if applies_to_market
                else 1.0
            )
            eff_cap = max(1.0, base_cap * mult)

            in_edges = list(graph.in_edges(node_id, data=True))
            if not in_edges:
                raise ValueError(f"Warehouse {node_id!r} has no upstream supplier edge.")
            sup_id, _, edge_attrs = in_edges[0]

            wh_state = _WarehouseState(
                node_id=node_id,
                market=market,
                supplier_id=sup_id,
                edge_attrs=dict(edge_attrs),
                effective_capacity=eff_cap,
                resource=simpy.Resource(env, capacity=1),
                max_inventory=int(attrs.get("max_inventory", config.MAX_INVENTORY["warehouse"])),
                reorder_s=int(attrs.get("reorder_s", config.REORDER_PARAMS["warehouse"]["s"])),
                reorder_S=int(attrs.get("reorder_S", config.REORDER_PARAMS["warehouse"]["S"])),
                on_hand=int(attrs.get("initial_inventory", config.REORDER_PARAMS["warehouse"]["S"])),
                stock_signal=env.event(),
            )
            warehouses[node_id] = wh_state
            market_to_wh[market] = node_id

    markets = sorted(market_to_wh.keys())
    demand_lookup = _prepare_demand_lookup(demand_series, markets, days)

    def replenishment_process(wh: _WarehouseState, order_qty: int) -> Any:
        """Process a replenishment order through supplier production and edge transit."""
        sup = suppliers[wh.supplier_id]
        sup.total_orders += order_qty
        arrival_t = env.now
        q_len = len(sup.resource.queue) + (1 if sup.resource.count > 0 else 0)
        sup.max_queue_length = max(sup.max_queue_length, q_len)

        log_event(
            node=sup.node_id,
            market=wh.market,
            echelon="supplier",
            event_type="replenishment_ordered",
            qty=order_qty,
            queue_length=q_len,
            inventory=wh.on_hand,
            backlog=wh.backlog,
        )

        with sup.resource.request() as req:
            yield req
            wait_t = env.now - arrival_t
            sup.wait_times.append(wait_t)
            service_t = order_qty / sup.effective_capacity
            prod_lt = _sample_lognormal_days(rng, sup.lead_time_mean, sup.lead_time_std)
            sup.busy_time += service_t
            yield env.timeout(service_t + prod_lt)

        sup.total_fulfilled += order_qty

        applies = (
            active_scenario.target_market is None
            or active_scenario.target_market == wh.market
        )
        extra_delay = active_scenario.standard_class_delay_days if applies else 0
        transit_t = _sample_transit_delay(rng, wh.edge_attrs, extra_delay)
        yield env.timeout(transit_t)

        # Deliver replenishment to warehouse
        wh.on_order = max(0, wh.on_order - order_qty)
        wh.on_hand = min(wh.max_inventory, wh.on_hand + order_qty)

        log_event(
            node=wh.node_id,
            market=wh.market,
            echelon="warehouse",
            event_type="replenishment_arrived",
            qty=order_qty,
            queue_length=len(wh.resource.queue),
            inventory=wh.on_hand,
            backlog=wh.backlog,
            wait_days=env.now - arrival_t,
        )

        # Wake any waiting backordered fulfillment process
        if wh.stock_signal is not None and not wh.stock_signal.triggered:
            wh.stock_signal.succeed()
            wh.stock_signal = env.event()

    def maybe_trigger_reorder(wh: _WarehouseState) -> None:
        """Apply continuous-review (s, S) inventory replenishment policy."""
        inv_position = wh.on_hand + wh.on_order - wh.pending_demand
        if inv_position <= wh.reorder_s:
            order_qty = min(
                wh.max_inventory - wh.on_hand - wh.on_order,
                wh.reorder_S - inv_position,
            )
            order_qty = max(0, int(order_qty))
            if order_qty > 0:
                wh.on_order += order_qty
                env.process(replenishment_process(wh, order_qty))

    def fulfill_order_process(wh: _WarehouseState, qty: int) -> Any:
        """Fulfill a customer order batch at regional warehouse ``wh``."""
        wh.total_arrivals += qty
        wh.pending_demand += qty
        arrival_t = env.now
        q_len = len(wh.resource.queue) + (1 if wh.resource.count > 0 else 0)
        wh.max_queue_length = max(wh.max_queue_length, q_len)

        log_event(
            node=wh.node_id,
            market=wh.market,
            echelon="warehouse",
            event_type="order_arrived",
            qty=qty,
            queue_length=q_len,
            inventory=wh.on_hand,
            backlog=wh.backlog,
        )
        maybe_trigger_reorder(wh)

        with wh.resource.request() as req:
            yield req

            remaining = qty
            if wh.on_hand < remaining:
                shortfall = remaining - wh.on_hand
                wh.backlog += shortfall
                wh.stockout_events += 1
                log_event(
                    node=wh.node_id,
                    market=wh.market,
                    echelon="warehouse",
                    event_type="stockout_backorder",
                    qty=shortfall,
                    queue_length=len(wh.resource.queue),
                    inventory=wh.on_hand,
                    backlog=wh.backlog,
                )
                maybe_trigger_reorder(wh)

                # Wait until replenishment brings sufficient stock (or simulation ends)
                while wh.on_hand < remaining:
                    if wh.stock_signal is None:
                        wh.stock_signal = env.event()
                    yield wh.stock_signal

                wh.backlog = max(0, wh.backlog - shortfall)

            wh.on_hand -= remaining
            wh.pending_demand = max(0, wh.pending_demand - remaining)
            maybe_trigger_reorder(wh)

            service_t = remaining / wh.effective_capacity
            wh.busy_time += service_t
            yield env.timeout(service_t)

        wait_t = env.now - arrival_t
        wh.wait_times.append(wait_t)
        wh.total_fulfilled += qty

        log_event(
            node=wh.node_id,
            market=wh.market,
            echelon="warehouse",
            event_type="order_fulfilled",
            qty=qty,
            queue_length=len(wh.resource.queue),
            inventory=wh.on_hand,
            backlog=wh.backlog,
            wait_days=wait_t,
        )

    def market_demand_generator(market: str) -> Any:
        """Generate daily Tier 0 customer demand and dispatch to regional warehouse."""
        wh = warehouses[market_to_wh[market]]
        mkt_node = f"Market_{market}"
        applies = (
            active_scenario.target_market is None
            or active_scenario.target_market == market
        )
        d_mult = active_scenario.demand_multiplier if applies else 1.0

        for day in range(days):
            mean_demand = demand_lookup[market][day] * d_mult
            qty = int(rng.poisson(lam=mean_demand)) if mean_demand > 0.0 else 0

            log_event(
                node=mkt_node,
                market=market,
                echelon="customer_market",
                event_type="customer_demand",
                qty=qty,
                queue_length=0,
                inventory=0,
            )

            if qty > 0:
                env.process(fulfill_order_process(wh, qty))

            yield env.timeout(1.0)

    for market in markets:
        env.process(market_demand_generator(market))

    env.run(until=float(days))

    event_log = pd.DataFrame(events)
    if event_log.empty:
        event_log = pd.DataFrame(
            columns=[
                "time",
                "day",
                "node",
                "market",
                "echelon",
                "event_type",
                "qty",
                "queue_length",
                "inventory",
                "backlog",
                "wait_days",
            ]
        )

    node_stats: dict[str, Any] = {}
    for wh_id, wh in warehouses.items():
        node_stats[wh_id] = {
            "echelon": "warehouse",
            "market": wh.market,
            "effective_capacity": wh.effective_capacity,
            "arrival_rate": wh.total_arrivals / float(days),
            "total_arrivals": wh.total_arrivals,
            "total_fulfilled": wh.total_fulfilled,
            "busy_time_days": wh.busy_time,
            "mean_wait_days": float(np.mean(wh.wait_times)) if wh.wait_times else 0.0,
            "max_wait_days": float(np.max(wh.wait_times)) if wh.wait_times else 0.0,
            "max_queue_length": wh.max_queue_length,
            "ending_inventory": wh.on_hand,
            "ending_backlog": wh.backlog,
            "stockout_events": wh.stockout_events,
        }

    for sup_id, sup in suppliers.items():
        node_stats[sup_id] = {
            "echelon": "supplier",
            "market": "Global",
            "effective_capacity": sup.effective_capacity,
            "arrival_rate": sup.total_orders / float(days),
            "total_arrivals": sup.total_orders,
            "total_fulfilled": sup.total_fulfilled,
            "busy_time_days": sup.busy_time,
            "mean_wait_days": float(np.mean(sup.wait_times)) if sup.wait_times else 0.0,
            "max_wait_days": float(np.max(sup.wait_times)) if sup.wait_times else 0.0,
            "max_queue_length": sup.max_queue_length,
        }

    return event_log, node_stats


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the ``python -m src.simulation.engine`` demo."""
    parser = argparse.ArgumentParser(
        description="Run baseline and stress-test SimPy supply chain simulation demo."
    )
    parser.add_argument(
        "--days",
        type=int,
        default=config.SIM_DAYS,
        help=f"Simulation horizon in days (default: {config.SIM_DAYS}).",
    )
    parser.add_argument(
        "--demand-multiplier",
        type=float,
        default=1.0,
        help="Scenario demand multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--warehouse-multiplier",
        type=float,
        default=1.0,
        help="Scenario warehouse throughput multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--std-delay",
        type=int,
        default=0,
        help="Extra Standard Class transit delay days (default: 0).",
    )
    parser.add_argument(
        "--target-market",
        type=str,
        default=None,
        help="Optional target market for scenario shock.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI demo entrypoint executing simulation and persisting metrics/logs."""
    args = _parse_args()
    params = load_edge_delay_params()
    forecast_path = config.OUTPUTS_DIR / "demand_forecast.parquet"
    if not forecast_path.is_file():
        raise FileNotFoundError(
            f"Demand forecast not found at '{forecast_path}'. "
            "Run `python -m src.models.demand_forecaster` first."
        )
    demand_df = pd.read_parquet(forecast_path)

    scenario = config.Scenario(
        demand_multiplier=args.demand_multiplier,
        warehouse_throughput_multiplier=args.warehouse_multiplier,
        standard_class_delay_days=args.std_delay,
        target_market=args.target_market,
    )
    graph = build_network(params)
    event_log, node_stats = run_simulation(
        graph=graph,
        demand_series=demand_df,
        scenario=scenario,
        days=args.days,
        seed=config.RANDOM_SEED,
    )

    util = node_utilization(event_log, graph, days=args.days, scenario=scenario)
    bwr = echelon_bullwhip(event_log, days=args.days)

    combined_metrics = {
        "scenario": {
            "demand_multiplier": scenario.demand_multiplier,
            "warehouse_throughput_multiplier": scenario.warehouse_throughput_multiplier,
            "standard_class_delay_days": scenario.standard_class_delay_days,
            "target_market": scenario.target_market,
            "days": args.days,
        },
        "nodes": {
            node: {**u_info, **node_stats.get(node, {})}
            for node, u_info in util.items()
        },
        "bullwhip": bwr,
    }
    save_simulation_outputs(event_log, combined_metrics)

    print(
        f"Simulation complete ({args.days}d, {len(event_log):,} events) | "
        f"Overall BWR={bwr['overall_bwr']:.2f}"
    )
    for node_id, info in sorted(util.items()):
        print(
            f"  {node_id:<20s} | rho={info['utilization']:.3f} | "
            f"status={info['status']:<5s} | {info['label']}"
        )


if __name__ == "__main__":
    main()

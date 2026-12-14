"""Bottleneck utilization, Bullwhip Ratio (BWR), and simulation output persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src import config

_WAREHOUSE_ARRIVAL_EVENTS: frozenset[str] = frozenset({"order_arrived", "arrival", "demand"})
_SUPPLIER_ARRIVAL_EVENTS: frozenset[str] = frozenset(
    {"replenishment_ordered", "order_arrived", "arrival"}
)
_MARKET_DEMAND_EVENTS: frozenset[str] = frozenset({"customer_demand"})


def _utilization_status(rho: float) -> tuple[str, str]:
    """Classify utilization ``rho`` into traffic-light status and bottleneck label."""
    if rho > config.BOTTLENECK_THRESHOLD:
        return "red", "Critical Bottleneck"
    if rho >= 0.7:
        return "amber", "Elevated"
    return "green", "Healthy"


def node_utilization(
    log: pd.DataFrame,
    graph: nx.DiGraph,
    days: int | None = None,
    scenario: config.Scenario | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-node utilization ``rho_i = lambda_i / mu_i`` and bottleneck flags.

    Args:
        log: Simulation event log DataFrame containing ``node``, ``event_type``,
            ``qty``, and ``day`` (or ``time``).
        graph: Supply chain ``networkx.DiGraph`` with node ``capacity`` and
            ``echelon`` attributes.
        days: Simulation horizon in days. Inferred from ``log`` if omitted.
        scenario: Optional ``Scenario`` so scaled warehouse capacities are
            reflected in ``mu_i``.

    Returns:
        Mapping ``{node_id: {echelon, lambda_per_day, mu_per_day, utilization,
        is_bottleneck, status, label}}`` for warehouse and supplier nodes.
    """
    if days is not None:
        total_days = max(1, int(days))
    elif not log.empty and "day" in log.columns:
        total_days = max(1, int(log["day"].max()) + 1)
    elif not log.empty and "time" in log.columns:
        total_days = max(1, int(np.ceil(float(log["time"].max()))))
    else:
        total_days = 1

    active_scenario = config.Scenario() if scenario is None else scenario
    results: dict[str, dict[str, Any]] = {}

    for node_id, attrs in graph.nodes(data=True):
        echelon = str(attrs.get("echelon", ""))
        if echelon not in ("warehouse", "supplier"):
            continue

        base_mu = float(attrs.get("capacity", 0.0))
        if echelon == "warehouse":
            market = str(attrs.get("market", ""))
            applies = (
                active_scenario.target_market is None
                or active_scenario.target_market == market
            )
            mu = base_mu * (active_scenario.warehouse_throughput_multiplier if applies else 1.0)
            allowed_events = _WAREHOUSE_ARRIVAL_EVENTS
        else:
            mu = base_mu
            allowed_events = _SUPPLIER_ARRIVAL_EVENTS

        if log.empty:
            total_qty = 0.0
        else:
            mask = (log["node"].astype(str) == str(node_id)) & (
                log["event_type"].astype(str).isin(allowed_events)
            )
            total_qty = float(log.loc[mask, "qty"].sum())

        lam = total_qty / float(total_days)
        rho = (lam / mu) if mu > 0.0 else 0.0
        status, label = _utilization_status(rho)

        results[str(node_id)] = {
            "echelon": echelon,
            "market": str(attrs.get("market", "")),
            "lambda_per_day": float(lam),
            "mu_per_day": float(mu),
            "utilization": float(rho),
            "is_bottleneck": bool(rho > config.BOTTLENECK_THRESHOLD),
            "status": status,
            "label": label,
        }

    return results


def bullwhip_ratio(
    orders_to_supplier: pd.Series | np.ndarray | list[float],
    customer_demand: pd.Series | np.ndarray | list[float],
) -> float:
    """Compute Bullwhip Ratio: ``Var(orders placed to supplier) / Var(customer demand)``.

    Uses sample variance (``ddof=1``) on daily aggregates and guards against
    zero demand variance.

    Args:
        orders_to_supplier: Daily aggregate order quantities placed to suppliers.
        customer_demand: Daily aggregate customer demand quantities.

    Returns:
        Bullwhip variance ratio (``0.0`` if both variances are zero or length < 2;
        ``float('inf')`` if demand variance is zero while supplier order variance > 0).
    """
    ord_arr = np.asarray(orders_to_supplier, dtype=np.float64)
    dem_arr = np.asarray(customer_demand, dtype=np.float64)

    if ord_arr.size < 2 or dem_arr.size < 2:
        return 0.0

    var_orders = float(np.var(ord_arr, ddof=1))
    var_demand = float(np.var(dem_arr, ddof=1))

    if var_demand == 0.0:
        return 0.0 if var_orders == 0.0 else float("inf")
    return float(var_orders / var_demand)


def echelon_bullwhip(
    log: pd.DataFrame,
    days: int | None = None,
) -> dict[str, Any]:
    """Compute daily variance and Bullwhip amplification across supply chain echelons.

    Args:
        log: Simulation event log DataFrame.
        days: Total simulation days so zero-order days are included in daily variance.

    Returns:
        Dictionary with daily variances at Tier 0 (customer), Tier 1 (warehouse
        arrivals), Tier 2 (orders to supplier), per-echelon amplification ratios,
        and ``overall_bwr`` (``BWR``).
    """
    if days is not None:
        total_days = max(1, int(days))
    elif not log.empty and "day" in log.columns:
        total_days = max(1, int(log["day"].max()) + 1)
    else:
        total_days = 1

    full_days = pd.RangeIndex(0, total_days, name="day")

    def _daily_series(event_types: frozenset[str]) -> pd.Series:
        if log.empty:
            return pd.Series(0.0, index=full_days)
        sub = log[log["event_type"].astype(str).isin(event_types)]
        if sub.empty:
            return pd.Series(0.0, index=full_days)
        daily = sub.groupby("day")["qty"].sum()
        return daily.reindex(full_days, fill_value=0.0).astype(np.float64)

    tier0_demand = _daily_series(_MARKET_DEMAND_EVENTS)
    tier1_warehouse = _daily_series(frozenset({"order_arrived"}))
    tier2_supplier = _daily_series(frozenset({"replenishment_ordered"}))

    overall_bwr = bullwhip_ratio(tier2_supplier.to_numpy(), tier0_demand.to_numpy())
    tier1_amp = bullwhip_ratio(tier1_warehouse.to_numpy(), tier0_demand.to_numpy())
    tier2_over_tier1 = bullwhip_ratio(tier2_supplier.to_numpy(), tier1_warehouse.to_numpy())

    return {
        "overall_bwr": None if np.isinf(overall_bwr) else float(overall_bwr),
        "tier0_demand_var": float(np.var(tier0_demand.to_numpy(), ddof=1))
        if total_days >= 2
        else 0.0,
        "tier1_warehouse_var": float(np.var(tier1_warehouse.to_numpy(), ddof=1))
        if total_days >= 2
        else 0.0,
        "tier2_supplier_var": float(np.var(tier2_supplier.to_numpy(), ddof=1))
        if total_days >= 2
        else 0.0,
        "per_echelon_amplification": {
            "tier1_warehouse_to_tier0": None
            if np.isinf(tier1_amp)
            else float(tier1_amp),
            "tier2_supplier_to_tier1": None
            if np.isinf(tier2_over_tier1)
            else float(tier2_over_tier1),
            "tier2_supplier_to_tier0": None
            if np.isinf(overall_bwr)
            else float(overall_bwr),
        },
    }


def save_simulation_outputs(
    event_log: pd.DataFrame,
    node_metrics: dict[str, Any],
    outputs_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Persist ``simulation_log.parquet`` and ``node_metrics.json`` to ``outputs_dir``.

    Ensures each node entry in ``node_metrics.json`` exposes ``utilization`` and
    ``BWR`` keys per the README data contract.
    """
    out_dir = Path(outputs_dir) if outputs_dir is not None else config.OUTPUTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "simulation_log.parquet"
    metrics_path = out_dir / "node_metrics.json"

    # Surface BWR at node level as well to match the README node_metrics contract
    overall_bwr = node_metrics.get("bullwhip", {}).get("overall_bwr")
    nodes = node_metrics.get("nodes", {})
    for info in nodes.values():
        info.setdefault("BWR", overall_bwr)

    event_log.to_parquet(log_path, index=False)
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(node_metrics, fh, indent=2)

    return log_path, metrics_path

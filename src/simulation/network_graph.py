"""Multi-echelon supply chain network graph construction using NetworkX."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from src import config

DEFAULT_SUPPLIER_HUBS: tuple[str, ...] = (
    "Supplier_Hub_1",
    "Supplier_Hub_2",
    "Supplier_Hub_3",
)

# Map each regional warehouse market to a primary Tier 2 supplier hub
_MARKET_TO_SUPPLIER: dict[str, str] = {
    "USCA": "Supplier_Hub_1",
    "LATAM": "Supplier_Hub_1",
    "Europe": "Supplier_Hub_2",
    "Africa": "Supplier_Hub_2",
    "Pacific Asia": "Supplier_Hub_3",
}


def load_edge_delay_params(
    path: str | Path | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Load calibrated edge delay parameters from JSON.

    Args:
        path: Optional override path to ``edge_delay_params.json``. Defaults to
            ``config.OUTPUTS_DIR / "edge_delay_params.json"``.

    Returns:
        Nested dictionary ``{market: {shipping_mode: {p_late, mean_delay_days, std_delay_days}}}``.
    """
    json_path = (
        Path(path)
        if path is not None
        else config.OUTPUTS_DIR / "edge_delay_params.json"
    )
    if not json_path.is_file():
        raise FileNotFoundError(
            f"Edge delay parameters not found at '{json_path}'. "
            "Run `python -m src.models.risk_classifier` first."
        )
    with json_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_network(
    params: dict[str, dict[str, dict[str, float]]] | None = None,
    markets: list[str] | None = None,
    supplier_hubs: tuple[str, ...] = DEFAULT_SUPPLIER_HUBS,
    replenishment_mode: str = "Standard Class",
    fulfillment_mode: str = "Standard Class",
) -> nx.DiGraph:
    """Build a 3-echelon directed supply chain network graph.

    Echelons:
        - Tier 2 (``echelon="supplier"``): Global supplier hubs.
        - Tier 1 (``echelon="warehouse"``): One regional warehouse per market.
        - Tier 0 (``echelon="customer_market"``): One customer market sink per market.

    Args:
        params: Edge delay parameters matching ``edge_delay_params.json``.
            If ``None``, loads from ``config.OUTPUTS_DIR / "edge_delay_params.json"``.
        markets: Optional list of market names (defaults to ``config.MARKETS``).
        supplier_hubs: Names of Tier 2 supplier hub nodes.
        replenishment_mode: Shipping mode assigned to Supplier -> Warehouse edges.
        fulfillment_mode: Primary shipping mode assigned to Warehouse -> Market edges.

    Returns:
        ``networkx.DiGraph`` populated with node capacity/inventory/(s, S)
        attributes and calibrated edge transit delay attributes.
    """
    edge_params = load_edge_delay_params() if params is None else params
    active_markets = list(config.MARKETS if markets is None else markets)

    graph = nx.DiGraph()

    # Tier 2: Supplier hubs
    for hub in supplier_hubs:
        graph.add_node(
            hub,
            echelon="supplier",
            tier=2,
            market="Global",
            capacity=float(config.ECHELON_CAPACITY["supplier"]),
            max_inventory=0,
            reorder_s=0,
            reorder_S=0,
            initial_inventory=0,
            lead_time_mean=float(config.SUPPLIER_LEAD_TIME_MEAN_DAYS),
            lead_time_std=float(config.SUPPLIER_LEAD_TIME_STD_DAYS),
        )

    wh_capacity = float(config.ECHELON_CAPACITY["warehouse"])
    wh_max_inv = int(config.MAX_INVENTORY["warehouse"])
    wh_s = int(config.REORDER_PARAMS["warehouse"]["s"])
    wh_S = int(config.REORDER_PARAMS["warehouse"]["S"])

    for idx, market in enumerate(active_markets):
        wh_node = f"Warehouse_{market}"
        mkt_node = f"Market_{market}"

        # Tier 1: Regional warehouse
        graph.add_node(
            wh_node,
            echelon="warehouse",
            tier=1,
            market=market,
            capacity=wh_capacity,
            max_inventory=wh_max_inv,
            reorder_s=wh_s,
            reorder_S=wh_S,
            initial_inventory=wh_S,
        )

        # Tier 0: Customer market
        graph.add_node(
            mkt_node,
            echelon="customer_market",
            tier=0,
            market=market,
            capacity=float(config.ECHELON_CAPACITY["carrier"]),
            max_inventory=0,
            reorder_s=0,
            reorder_S=0,
            initial_inventory=0,
        )

        market_modes = edge_params.get(market, {})
        rep_stats: dict[str, Any] = market_modes.get(
            replenishment_mode,
            {"p_late": 0.35, "mean_delay_days": 1.5, "std_delay_days": 0.5},
        )
        ful_stats: dict[str, Any] = market_modes.get(
            fulfillment_mode,
            {"p_late": 0.35, "mean_delay_days": 1.5, "std_delay_days": 0.5},
        )

        hub = _MARKET_TO_SUPPLIER.get(market, supplier_hubs[idx % len(supplier_hubs)])
        if hub not in graph:
            hub = supplier_hubs[idx % len(supplier_hubs)]

        # Supplier -> Warehouse replenishment edge
        graph.add_edge(
            hub,
            wh_node,
            edge_type="replenishment",
            market=market,
            shipping_mode=replenishment_mode,
            p_late=float(rep_stats["p_late"]),
            transit_mean=float(rep_stats["mean_delay_days"]),
            transit_std=float(rep_stats["std_delay_days"]),
        )

        # Warehouse -> Customer Market fulfillment edge
        graph.add_edge(
            wh_node,
            mkt_node,
            edge_type="fulfillment",
            market=market,
            shipping_mode=fulfillment_mode,
            p_late=float(ful_stats["p_late"]),
            transit_mean=float(ful_stats["mean_delay_days"]),
            transit_std=float(ful_stats["std_delay_days"]),
        )

    return graph

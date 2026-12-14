"""Central configuration, path constants, model hyperparameters, and simulation settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parent.parent
RAW_DIR: Path = ROOT / "data" / "raw"
PROCESSED_DIR: Path = ROOT / "data" / "processed"
OUTPUTS_DIR: Path = ROOT / "data" / "outputs"
MODELS_DIR: Path = ROOT / "models_saved"

# ---------------------------------------------------------------------------
# Dataset Constants
# ---------------------------------------------------------------------------
RAW_CSV_NAME: str = "DataCoSupplyChainDataset.csv"
RAW_DESCRIPTION_CSV_NAME: str = "DescriptionDataCoSupplyChain.csv"
RAW_ACCESS_LOGS_CSV_NAME: str = "tokenized_access_logs.csv"
ENCODING: str = "latin-1"

# Disabled after web_traffic_ablation.json showed 0.0000 RMSE improvement on the
# global chronological split (access logs start 2017-09-01, after 2016-12 train cutoff).
USE_WEB_TRAFFIC: bool = False

# Explicit mapping from normalized (stripped, case-folded) access-log Category
# values to canonical DataCo `Category Name` values (32 of 33 log categories;
# "featured shops" has no matching DataCo category).
ACCESS_LOG_CATEGORY_MAP: dict[str, str] = {
    "accessories": "Accessories",
    "as seen on  tv!": "As Seen on  TV!",
    "baseball & softball": "Baseball & Softball",
    "basketball": "Basketball",
    "boxing & mma": "Boxing & MMA",
    "camping & hiking": "Camping & Hiking",
    "cardio equipment": "Cardio Equipment",
    "cleats": "Cleats",
    "electronics": "Electronics",
    "fishing": "Fishing",
    "fitness accessories": "Fitness Accessories",
    "girls' apparel": "Girls' Apparel",
    "golf apparel": "Golf Apparel",
    "golf bags & carts": "Golf Bags & Carts",
    "golf balls": "Golf Balls",
    "golf gloves": "Golf Gloves",
    "golf shoes": "Golf Shoes",
    "hockey": "Hockey",
    "hunting & shooting": "Hunting & Shooting",
    "indoor outdoor games": "Indoor/Outdoor Games",
    "kids' golf clubs": "Kids' Golf Clubs",
    "lacrosse": "Lacrosse",
    "men's footwear": "Men's Footwear",
    "men's golf clubs": "Men's Golf Clubs",
    "shop by sport": "Shop By Sport",
    "soccer": "Soccer",
    "strength training": "Strength Training",
    "tennis & racquet": "Tennis & Racquet",
    "trade-in": "Trade-In",
    "water sports": "Water Sports",
    "women's apparel": "Women's Apparel",
    "women's golf clubs": "Women's Golf Clubs",
}

UNMATCHED_ACCESS_LOG_CATEGORIES: tuple[str, ...] = ("featured shops",)

MARKETS: list[str] = [
    "Africa",
    "Europe",
    "LATAM",
    "Pacific Asia",
    "USCA",
]

SHIPPING_MODES: list[str] = [
    "Standard Class",
    "First Class",
    "Second Class",
    "Same Day",
]

# ---------------------------------------------------------------------------
# Feature Engineering & Train/Test Split Constants
# ---------------------------------------------------------------------------
FORECAST_HORIZONS: list[int] = [7, 14, 30]
LAG_DAYS: list[int] = [7, 14, 28]
ROLLING_WINDOWS: list[int] = [7, 30]

TEST_FRACTION: float = 0.20
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Model Default Hyperparameters
# ---------------------------------------------------------------------------
LGBM_DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}

XGB_DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "tree_method": "hist",
}

# ---------------------------------------------------------------------------
# Discrete-Event Simulation Defaults
# ---------------------------------------------------------------------------
BOTTLENECK_THRESHOLD: float = 0.85

# Processing capacity (orders/day) per supply-chain echelon
ECHELON_CAPACITY: dict[str, int] = {
    "supplier": 450,
    "warehouse": 350,
    "distribution_center": 300,
    "carrier": 320,
}

# Maximum on-hand inventory capacity (units/orders) at stocking echelons
MAX_INVENTORY: dict[str, int] = {
    "warehouse": 2000,
    "distribution_center": 1200,
}

# Continuous-review (s, S) reorder policy parameters per stocking echelon:
# when inventory position drops to or below `s`, order up to `S`.
REORDER_PARAMS: dict[str, dict[str, int]] = {
    "warehouse": {"s": 600, "S": 1600},
    "distribution_center": {"s": 350, "S": 1000},
}

SUPPLIER_LEAD_TIME_MEAN_DAYS: float = 4.0
SUPPLIER_LEAD_TIME_STD_DAYS: float = 1.2
SIM_DAYS: int = 90


@dataclass(frozen=True)
class Scenario:
    """Stress-test and what-if scenario configuration for supply chain simulation.

    Attributes:
        demand_multiplier: Multiplicative scaling factor applied to baseline daily
            order arrival rates (e.g., 1.25 simulates a 25% demand surge).
        warehouse_throughput_multiplier: Multiplicative scaling factor applied to
            warehouse processing capacity (e.g., 0.70 simulates a 30% slowdown).
        standard_class_delay_days: Additional deterministic transit delay (in days)
            injected onto ``Standard Class`` shipping edges.
        target_market: Optional market name from ``MARKETS`` to isolate the shock.
            When ``None``, the scenario applies globally across all markets.
    """

    demand_multiplier: float = 1.0
    warehouse_throughput_multiplier: float = 1.0
    standard_class_delay_days: int = 0
    target_market: str | None = None

    def __post_init__(self) -> None:
        if self.demand_multiplier < 0.0:
            raise ValueError("demand_multiplier must be non-negative.")
        if self.warehouse_throughput_multiplier <= 0.0:
            raise ValueError("warehouse_throughput_multiplier must be positive.")
        if self.standard_class_delay_days < 0:
            raise ValueError("standard_class_delay_days must be non-negative.")
        if self.target_market is not None and self.target_market not in MARKETS:
            raise ValueError(
                f"target_market must be one of {MARKETS} or None, got {self.target_market!r}."
            )

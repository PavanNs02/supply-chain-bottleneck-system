"""Feature engineering for daily demand forecasting, order-level risk, and web traffic."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src import config
from src.data.loader import clean, load_access_logs, load_raw

LOGGER = logging.getLogger(__name__)

_SHIPPING_MODE_MAP: dict[str, int] = {
    mode: idx for idx, mode in enumerate(config.SHIPPING_MODES)
}

WEB_TRAFFIC_FEATURE_COLS: tuple[str, ...] = (
    "web_page_views_lag1",
    "web_unique_ips_lag1",
    "web_page_views_roll7",
    "web_page_views_roll30",
    "web_unique_ips_roll7",
    "web_unique_ips_roll30",
    "has_web_data",
)


def build_daily_demand(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order quantities to a continuous daily calendar per (market, category).

    Each ``(market, category)`` pair is reindexed across its own continuous daily
    date range ``[min_date, max_date]`` with missing days filled as ``0``.

    Args:
        orders: Cleaned order-level DataFrame containing ``order_date``,
            ``market``, ``category_name`` (or ``category``), and
            ``order_item_quantity``.

    Returns:
        DataFrame sorted by ``(market, category, date)`` with columns
        ``["date", "market", "category", "orders"]``.
    """
    cat_col = "category_name" if "category_name" in orders.columns else "category"
    if cat_col not in orders.columns:
        raise ValueError("orders DataFrame must contain 'category_name' or 'category'.")

    df = orders[["order_date", "market", cat_col, "order_item_quantity"]].copy()
    df["date"] = pd.to_datetime(df["order_date"]).dt.floor("D")
    df = df.rename(columns={cat_col: "category"})

    grouped = (
        df.groupby(["market", "category", "date"], as_index=False)[
            "order_item_quantity"
        ]
        .sum()
        .rename(columns={"order_item_quantity": "orders"})
    )

    frames: list[pd.DataFrame] = []
    for (market, category), grp in grouped.groupby(["market", "category"], sort=True):
        full_dates = pd.date_range(grp["date"].min(), grp["date"].max(), freq="D")
        reindexed = (
            grp.set_index("date")[["orders"]]
            .reindex(full_dates, fill_value=0)
            .rename_axis("date")
            .reset_index()
        )
        reindexed["market"] = str(market)
        reindexed["category"] = str(category)
        frames.append(reindexed[["date", "market", "category", "orders"]])

    if not frames:
        return pd.DataFrame(columns=["date", "market", "category", "orders"])

    daily = pd.concat(frames, ignore_index=True)
    daily["market"] = daily["market"].astype("string")
    daily["category"] = daily["category"].astype("string")
    daily["orders"] = daily["orders"].astype("int64")
    daily = daily.sort_values(["market", "category", "date"], kind="mergesort").reset_index(
        drop=True
    )
    return daily


def add_lag_features(
    df: pd.DataFrame,
    lags: Sequence[int] = config.LAG_DAYS,
    group_cols: Sequence[str] = ("market", "category"),
    target_col: str = "orders",
) -> pd.DataFrame:
    """Add leakage-free lagged demand features per group using ``groupby().shift()``.

    Args:
        df: Daily demand DataFrame sorted by ``group_cols`` and ``date``.
        lags: Lag offsets in days (defaults to ``config.LAG_DAYS``).
        group_cols: Grouping columns defining independent series.
        target_col: Target demand column to lag.

    Returns:
        Copy of ``df`` with ``lag_<k>`` columns appended.
    """
    out = df.sort_values([*group_cols, "date"], kind="mergesort").reset_index(drop=True)
    grouped = out.groupby(list(group_cols), sort=False)[target_col]
    for lag in lags:
        out[f"lag_{lag}"] = grouped.shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    windows: Sequence[int] = config.ROLLING_WINDOWS,
    group_cols: Sequence[str] = ("market", "category"),
    target_col: str = "orders",
) -> pd.DataFrame:
    """Add leakage-free rolling mean and std features shifted by 1 day per group.

    Because the target is shifted by 1 day prior to computing the rolling window,
    statistics at date ``t`` depend strictly on observations from dates ``< t``.

    Args:
        df: Daily demand DataFrame sorted by ``group_cols`` and ``date``.
        windows: Window sizes in days (defaults to ``config.ROLLING_WINDOWS``).
        group_cols: Grouping columns defining independent series.
        target_col: Target demand column.

    Returns:
        Copy of ``df`` with ``rolling_mean_<w>`` and ``rolling_std_<w>`` columns.
    """
    out = df.sort_values([*group_cols, "date"], kind="mergesort").reset_index(drop=True)
    shifted = out.groupby(list(group_cols), sort=False)[target_col].shift(1)

    for window in windows:
        rolling_obj = shifted.groupby(
            [out[col] for col in group_cols], sort=False
        ).rolling(window=window, min_periods=window)
        out[f"rolling_mean_{window}"] = rolling_obj.mean().reset_index(
            level=list(range(len(group_cols))), drop=True
        )
        out[f"rolling_std_{window}"] = rolling_obj.std(ddof=1).reset_index(
            level=list(range(len(group_cols))), drop=True
        )
    return out


def add_calendar_features(
    df: pd.DataFrame,
    date_col: str = "date",
) -> pd.DataFrame:
    """Add calendar indicators and cyclical sin/cos encodings from ``date_col``.

    Args:
        df: DataFrame containing a datetime column ``date_col``.
        date_col: Name of the datetime column.

    Returns:
        Copy of ``df`` with ``day_of_week``, ``month``, ``quarter``, and
        cyclical ``sin``/``cos`` columns.
    """
    out = df.copy()
    dt = pd.to_datetime(out[date_col]).dt

    out["day_of_week"] = dt.day_of_week.astype("int64")
    out["month"] = dt.month.astype("int64")
    out["quarter"] = dt.quarter.astype("int64")

    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0)
    out["month_sin"] = np.sin(2.0 * np.pi * (out["month"] - 1) / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * (out["month"] - 1) / 12.0)
    out["quarter_sin"] = np.sin(2.0 * np.pi * (out["quarter"] - 1) / 4.0)
    out["quarter_cos"] = np.cos(2.0 * np.pi * (out["quarter"] - 1) / 4.0)
    return out


def add_route_delay_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Add shipping mode encoding and leakage-free historical route delay features.

    Historical route delay rate is computed per ``(market, order_region,
    shipping_mode)`` over strictly prior dates (``date < t``) using daily
    cumulative sums and counts shifted by one date bucket. When a route has zero
    prior observations before date ``t``, it falls back to the global expanding
    delay rate strictly before date ``t`` (and ``0.0`` on the first date of the
    dataset).

    Args:
        orders: Cleaned order-level DataFrame.

    Returns:
        Chronologically sorted copy of ``orders`` with ``shipping_mode_encoded``,
        ``route_delay_rate``, and ``route_prior_orders``.
    """
    out = orders.sort_values("order_date", kind="mergesort").reset_index(drop=True)

    # Deterministic integer encoding for shipping_mode
    out["shipping_mode_encoded"] = (
        out["shipping_mode"].astype(str).map(_SHIPPING_MODE_MAP).fillna(-1).astype("int64")
    )

    out["_order_day"] = pd.to_datetime(out["order_date"]).dt.floor("D")
    route_cols = ["market", "order_region", "shipping_mode"]

    # Daily route-level totals so same-day orders share strictly prior history (< day)
    daily_route = (
        out.groupby([*route_cols, "_order_day"], as_index=False, sort=True)[
            "late_delivery_risk"
        ]
        .agg(_late_sum="sum", _order_cnt="count")
        .sort_values([*route_cols, "_order_day"], kind="mergesort")
    )
    daily_route["_cum_late_prior"] = (
        daily_route.groupby(route_cols, sort=False)["_late_sum"].cumsum()
        - daily_route["_late_sum"]
    )
    daily_route["route_prior_orders"] = (
        daily_route.groupby(route_cols, sort=False)["_order_cnt"].cumsum()
        - daily_route["_order_cnt"]
    ).astype("int64")

    # Global expanding prior strictly before each day as cold-start fallback
    daily_global = (
        out.groupby("_order_day", as_index=False, sort=True)["late_delivery_risk"]
        .agg(_g_late="sum", _g_cnt="count")
        .sort_values("_order_day", kind="mergesort")
    )
    daily_global["_g_late_prior"] = (
        daily_global["_g_late"].cumsum() - daily_global["_g_late"]
    )
    daily_global["_g_cnt_prior"] = (
        daily_global["_g_cnt"].cumsum() - daily_global["_g_cnt"]
    )
    daily_global["_global_prior_rate"] = np.where(
        daily_global["_g_cnt_prior"] > 0,
        daily_global["_g_late_prior"] / daily_global["_g_cnt_prior"],
        0.0,
    )

    daily_route = daily_route.merge(
        daily_global[["_order_day", "_global_prior_rate"]],
        on="_order_day",
        how="left",
    )
    daily_route["route_delay_rate"] = np.where(
        daily_route["route_prior_orders"] > 0,
        daily_route["_cum_late_prior"] / daily_route["route_prior_orders"],
        daily_route["_global_prior_rate"],
    )

    out = out.merge(
        daily_route[
            [*route_cols, "_order_day", "route_delay_rate", "route_prior_orders"]
        ],
        on=[*route_cols, "_order_day"],
        how="left",
    )
    out = out.drop(columns=["_order_day"])
    return out


def check_access_log_feasibility(
    orders: pd.DataFrame,
    logs: pd.DataFrame,
    min_overlap_days: int = 30,
    min_matched_categories: int = 3,
) -> dict[str, Any]:
    """Evaluate temporal overlap, category alignment, and lagged correlation with orders.

    Logs lack Market/region attributes, so all alignments and correlations are
    computed strictly at the ``(date, category)`` level without IP geolocation.

    Args:
        orders: Cleaned orders DataFrame containing ``order_date``,
            ``category_name``, and ``order_item_quantity``.
        logs: Cleaned access-log DataFrame from ``load_access_logs()``.
        min_overlap_days: Minimum overlapping calendar days required.
        min_matched_categories: Minimum mapped categories required.

    Returns:
        Dictionary summarizing date ranges, overlap days, category/department/
        product matches & non-matches, lagged correlations (0, 1, 3, 7 days),
        and ``is_feasible`` boolean.
    """
    cat_col = "category_name" if "category_name" in orders.columns else "category"
    ord_df = orders[["order_date", cat_col, "order_item_quantity"]].copy()
    ord_df["date"] = pd.to_datetime(ord_df["order_date"]).dt.floor("D")
    ord_df["category"] = ord_df[cat_col].astype(str).str.strip()

    log_df = logs.copy()
    log_df["date"] = pd.to_datetime(log_df["date"]).dt.floor("D")

    order_min = ord_df["date"].min()
    order_max = ord_df["date"].max()
    log_min = log_df["date"].min()
    log_max = log_df["date"].max()

    overlap_start = max(order_min, log_min)
    overlap_end = min(order_max, log_max)
    overlap_days = (
        int((overlap_end - overlap_start).days) + 1
        if pd.notna(overlap_start) and pd.notna(overlap_end) and overlap_end >= overlap_start
        else 0
    )

    ord_cat_set = {c.casefold(): c for c in ord_df["category"].dropna().unique()}
    log_cats_norm = sorted(log_df["category_normalized"].dropna().unique().tolist())

    matched_categories = sorted(
        {
            k: config.ACCESS_LOG_CATEGORY_MAP[k]
            for k in log_cats_norm
            if k in config.ACCESS_LOG_CATEGORY_MAP
            and config.ACCESS_LOG_CATEGORY_MAP[k].casefold() in ord_cat_set
        }.values()
    )
    unmatched_log_categories = [
        k for k in log_cats_norm if k not in config.ACCESS_LOG_CATEGORY_MAP
    ]

    # Check Department and Product overlap against DataCo Category Name
    dept_norm = (
        sorted(log_df["department_normalized"].dropna().unique().tolist())
        if "department_normalized" in log_df.columns
        else []
    )
    dept_matches = [d for d in dept_norm if d in ord_cat_set]
    dept_non_matches = [d for d in dept_norm if d not in ord_cat_set and d != ""]

    prod_norm = (
        sorted(log_df["product_normalized"].dropna().unique().tolist())
        if "product_normalized" in log_df.columns
        else []
    )
    prod_matches = [p for p in prod_norm if p in ord_cat_set]

    # Lagged correlation on continuous overlap grid across active categories
    lag_correlations: dict[str, float | None] = {}
    active_overlap_categories = 0
    if overlap_days > 0 and matched_categories:
        pv = (
            log_df.dropna(subset=["category"])
            .groupby(["date", "category"], as_index=False)
            .size()
            .rename(columns={"size": "page_views"})
        )
        ov = ord_df[(ord_df["date"] >= overlap_start) & (ord_df["date"] <= overlap_end)]
        ord_cat = (
            ov.groupby(["date", "category"], as_index=False)["order_item_quantity"]
            .sum()
            .rename(columns={"order_item_quantity": "orders"})
        )
        common_cats = sorted(set(pv["category"].astype(str)) & set(ord_cat["category"].astype(str)))
        active_overlap_categories = len(common_cats)
        if common_cats:
            grid_dates = pd.date_range(overlap_start, overlap_end, freq="D")
            grid = pd.MultiIndex.from_product(
                [grid_dates, common_cats], names=["date", "category"]
            ).to_frame(index=False)
            merged = (
                grid.merge(pv, on=["date", "category"], how="left")
                .merge(ord_cat, on=["date", "category"], how="left")
                .fillna({"page_views": 0.0, "orders": 0.0})
                .sort_values(["category", "date"], kind="mergesort")
            )
            for lag in (0, 1, 3, 7):
                shifted_pv = merged.groupby("category", sort=False)["page_views"].shift(lag)
                valid = pd.DataFrame({"pv": shifted_pv, "ord": merged["orders"]}).dropna()
                if len(valid) >= 3 and valid["pv"].std() > 0 and valid["ord"].std() > 0:
                    lag_correlations[f"lag_{lag}d"] = float(valid["pv"].corr(valid["ord"]))
                else:
                    lag_correlations[f"lag_{lag}d"] = None
    else:
        for lag in (0, 1, 3, 7):
            lag_correlations[f"lag_{lag}d"] = None

    is_feasible = (
        overlap_days >= min_overlap_days
        and len(matched_categories) >= min_matched_categories
    )
    reasons: list[str] = []
    if overlap_days < min_overlap_days:
        reasons.append(
            f"overlapping days ({overlap_days}) < minimum ({min_overlap_days})"
        )
    if len(matched_categories) < min_matched_categories:
        reasons.append(
            f"matched categories ({len(matched_categories)}) < minimum ({min_matched_categories})"
        )

    return {
        "is_feasible": is_feasible,
        "skip_reason": "; ".join(reasons) if reasons else None,
        "order_date_range": [str(order_min.date()), str(order_max.date())],
        "log_date_range": [str(log_min.date()), str(log_max.date())],
        "overlap_days": overlap_days,
        "overlap_range": (
            [str(overlap_start.date()), str(overlap_end.date())]
            if overlap_days > 0
            else None
        ),
        "matched_categories": matched_categories,
        "unmatched_log_categories": unmatched_log_categories,
        "department_matches": dept_matches,
        "department_non_matches": dept_non_matches,
        "product_matches": prod_matches,
        "product_total_unique": len([p for p in prod_norm if p != ""]),
        "active_overlap_categories": active_overlap_categories,
        "lag_correlations": lag_correlations,
        "granularity_note": "Logs have no Market/region column; features are Category-level only (no IP geolocation).",
    }


def format_feasibility_report(report: dict[str, Any]) -> str:
    """Format an access-log feasibility report as readable multi-line text."""
    lines = [
        "=== Access Log Feasibility Report ===",
        f"Orders range       : {report['order_date_range'][0]} -> {report['order_date_range'][1]}",
        f"Access logs range  : {report['log_date_range'][0]} -> {report['log_date_range'][1]}",
        f"Overlapping days   : {report['overlap_days']} ({report['overlap_range']})",
        f"Matched categories : {len(report['matched_categories'])} ({', '.join(report['matched_categories'][:8])}{'...' if len(report['matched_categories']) > 8 else ''})",
        f"Unmatched log cats : {report['unmatched_log_categories']}",
        f"Dept matches/non   : {len(report['department_matches'])} matched / {report['department_non_matches']} non-matched",
        f"Product matches    : {len(report['product_matches'])} / {report['product_total_unique']}",
        f"Granularity        : {report['granularity_note']}",
        f"Lag correlations   : {report['lag_correlations']}",
        f"Feasible           : {report['is_feasible']}"
        + (f" (SKIPPED: {report['skip_reason']})" if report["skip_reason"] else ""),
    ]
    return "\n".join(lines)


def build_web_traffic_features(logs: pd.DataFrame) -> pd.DataFrame:
    """Aggregate category-level daily page views and unique IPs with strict 1-day lag.

    To guarantee zero future leakage, every feature for date ``t`` is computed
    strictly from logs on dates ``< t``:
        - ``web_page_views_lag1`` and ``web_unique_ips_lag1`` shift daily counts
          by 1 calendar day over ``[min_log_date, max_log_date + 1 day]``.
        - ``web_page_views_roll7`` / ``_roll30`` and ``web_unique_ips_roll7`` /
          ``_roll30`` compute 7-day and 30-day rolling means on those shifted
          series.
        - ``has_web_data`` is ``True`` only when prior-day log coverage exists
          (``web_page_views_lag1`` was non-null before zero-filling).

    Args:
        logs: Cleaned access-log DataFrame returned by ``load_access_logs()``.

    Returns:
        DataFrame with ``date``, ``category``, and ``WEB_TRAFFIC_FEATURE_COLS``.
    """
    valid = logs.dropna(subset=["category"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["date", "category", *WEB_TRAFFIC_FEATURE_COLS])

    valid["date"] = pd.to_datetime(valid["date"]).dt.floor("D")
    valid["category"] = valid["category"].astype(str)

    daily = (
        valid.groupby(["category", "date"], as_index=False)
        .agg(
            page_views=("ip", "count"),
            unique_ips=("ip", "nunique"),
        )
        .sort_values(["category", "date"], kind="mergesort")
    )

    min_date = daily["date"].min()
    # Include max_date + 1 day so prior-day logs at max_date propagate cleanly to max_date + 1
    # without altering any date <= max_date if later logs are appended.
    full_dates = pd.date_range(min_date, daily["date"].max() + pd.Timedelta(days=1), freq="D")

    frames: list[pd.DataFrame] = []
    for category, grp in daily.groupby("category", sort=True):
        reindexed = (
            grp.set_index("date")[["page_views", "unique_ips"]]
            .reindex(full_dates, fill_value=0.0)
            .rename_axis("date")
            .reset_index()
        )
        reindexed["category"] = str(category)

        # Strict 1-day shift: row at date t only sees logs from dates <= t - 1
        pv_shifted = reindexed["page_views"].shift(1)
        ip_shifted = reindexed["unique_ips"].shift(1)

        reindexed["has_web_data"] = pv_shifted.notna()
        reindexed["web_page_views_lag1"] = pv_shifted.fillna(0.0).astype(np.float64)
        reindexed["web_unique_ips_lag1"] = ip_shifted.fillna(0.0).astype(np.float64)
        reindexed["web_page_views_roll7"] = (
            pv_shifted.rolling(window=7, min_periods=1).mean().fillna(0.0).astype(np.float64)
        )
        reindexed["web_page_views_roll30"] = (
            pv_shifted.rolling(window=30, min_periods=1).mean().fillna(0.0).astype(np.float64)
        )
        reindexed["web_unique_ips_roll7"] = (
            ip_shifted.rolling(window=7, min_periods=1).mean().fillna(0.0).astype(np.float64)
        )
        reindexed["web_unique_ips_roll30"] = (
            ip_shifted.rolling(window=30, min_periods=1).mean().fillna(0.0).astype(np.float64)
        )
        frames.append(reindexed[["date", "category", *WEB_TRAFFIC_FEATURE_COLS]])

    web_df = pd.concat(frames, ignore_index=True)
    web_df["category"] = web_df["category"].astype("string")
    web_df["has_web_data"] = web_df["has_web_data"].astype(bool)
    return web_df


def merge_web_traffic_features(
    daily_demand: pd.DataFrame,
    web_features: pd.DataFrame,
) -> pd.DataFrame:
    """Left-merge category-level web traffic features onto ``daily_demand``."""
    out = daily_demand.copy()
    if web_features.empty:
        for col in WEB_TRAFFIC_FEATURE_COLS:
            out[col] = False if col == "has_web_data" else 0.0
        return out

    out["category_str"] = out["category"].astype(str)
    wf = web_features.copy()
    wf["category_str"] = wf["category"].astype(str)
    wf = wf.drop(columns=["category"])

    merged = out.merge(wf, on=["date", "category_str"], how="left").drop(
        columns=["category_str"]
    )
    for col in WEB_TRAFFIC_FEATURE_COLS:
        if col == "has_web_data":
            merged[col] = merged[col].fillna(False).astype(bool)
        else:
            merged[col] = merged[col].fillna(0.0).astype(np.float64)
    return merged


def build_all(
    raw_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    access_logs_path: str | Path | None = None,
    include_web_traffic: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full data cleaning and feature-engineering pipeline.

    Writes ``daily_demand.parquet`` and ``orders_clean.parquet`` to
    ``output_dir`` (defaults to ``config.PROCESSED_DIR``). When
    ``include_web_traffic`` is ``True`` and access logs exist and pass
    feasibility checks, merges lagged category-level web traffic features into
    ``daily_demand.parquet`` (model inclusion is gated separately by
    ``config.USE_WEB_TRAFFIC``).

    Args:
        raw_path: Optional override path for the raw CSV file.
        output_dir: Optional override directory for processed Parquet outputs.
        access_logs_path: Optional override path for ``tokenized_access_logs.csv``.
        include_web_traffic: Whether to merge feasible web-traffic columns into
            ``daily_demand.parquet``.

    Returns:
        Tuple of ``(daily_demand, orders_clean)`` DataFrames.
    """
    target_dir = Path(output_dir) if output_dir is not None else config.PROCESSED_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw(raw_path)
    orders_clean = clean(raw_df)
    orders_clean = add_route_delay_features(orders_clean)

    daily_demand = build_daily_demand(orders_clean)
    daily_demand = add_lag_features(daily_demand)
    daily_demand = add_rolling_features(daily_demand)
    daily_demand = add_calendar_features(daily_demand)

    resolved_logs = (
        Path(access_logs_path)
        if access_logs_path is not None
        else config.RAW_DIR / config.RAW_ACCESS_LOGS_CSV_NAME
    )

    if include_web_traffic and resolved_logs.is_file():
        logs_df = load_access_logs(resolved_logs)
        feasibility = check_access_log_feasibility(orders_clean, logs_df)
        LOGGER.info("\n%s", format_feasibility_report(feasibility))
        if feasibility["is_feasible"]:
            web_df = build_web_traffic_features(logs_df)
            daily_demand = merge_web_traffic_features(daily_demand, web_df)
        else:
            LOGGER.warning(
                "Skipping web traffic features: %s", feasibility["skip_reason"]
            )
    elif include_web_traffic:
        LOGGER.info(
            "Access logs CSV not found at '%s'; skipping web traffic features.",
            resolved_logs,
        )

    daily_demand.to_parquet(target_dir / "daily_demand.parquet", index=False)
    orders_clean.to_parquet(target_dir / "orders_clean.parquet", index=False)

    return daily_demand, orders_clean


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ``python -m src.data.features``."""
    parser = argparse.ArgumentParser(
        description="Build processed daily demand and cleaned order feature tables."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=None,
        help="Optional path to raw DataCo CSV (defaults to config.RAW_DIR / config.RAW_CSV_NAME).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory for Parquet files (defaults to config.PROCESSED_DIR).",
    )
    parser.add_argument(
        "--access-logs-path",
        type=Path,
        default=None,
        help="Optional path to tokenized_access_logs.csv.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for building processed datasets."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = _parse_args()
    daily_demand, orders_clean = build_all(
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        access_logs_path=args.access_logs_path,
    )
    out_dir = args.output_dir if args.output_dir is not None else config.PROCESSED_DIR
    print(
        f"Saved daily_demand.parquet ({len(daily_demand):,} rows) and "
        f"orders_clean.parquet ({len(orders_clean):,} rows) to '{out_dir}'."
    )


if __name__ == "__main__":
    main()

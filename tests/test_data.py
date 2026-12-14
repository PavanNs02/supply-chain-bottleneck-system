"""Unit tests for data loading, cleaning, and leakage-free feature engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.features import (
    WEB_TRAFFIC_FEATURE_COLS,
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    add_route_delay_features,
    build_all,
    build_daily_demand,
    build_web_traffic_features,
    check_access_log_feasibility,
)
from src.data.loader import (
    clean,
    load_access_logs,
    load_data_dictionary,
    load_raw,
    validate_schema,
)


def _make_synthetic_orders(n_days: int = 45) -> pd.DataFrame:
    """Create a synthetic DataCo-schema DataFrame spanning ``n_days`` with gaps."""
    start = pd.Timestamp("2017-01-01")
    rows: list[dict[str, object]] = []

    for offset in range(n_days):
        # Leave deliberate gaps at day 5 and day 12 for continuous-calendar testing
        if offset in (5, 12):
            continue
        day = start + pd.Timedelta(days=offset)
        # Group 1: Europe / Cleats (two orders on same day to test aggregation)
        rows.append(
            {
                "Order Date (DateOrders)": day.strftime("%m/%d/%Y 10:15"),
                "shipping date (DateOrders)": (day + pd.Timedelta(days=3)).strftime(
                    "%m/%d/%Y 10:15"
                ),
                "Market": "Europe",
                "Category Name": "Cleats",
                "Order Region": "Western Europe",
                "Shipping Mode": "Standard Class",
                "Days for shipping (real)": 4 if offset % 2 == 0 else 2,
                "Days for shipment (scheduled)": 3,
                "Late_delivery_risk": 1 if offset % 2 == 0 else 0,
                "Order Item Quantity": offset + 1,
            }
        )
        rows.append(
            {
                "Order Date (DateOrders)": day.strftime("%m/%d/%Y 16:30"),
                "shipping date (DateOrders)": (day + pd.Timedelta(days=2)).strftime(
                    "%m/%d/%Y 16:30"
                ),
                "Market": "Europe",
                "Category Name": "Cleats",
                "Order Region": "Western Europe",
                "Shipping Mode": "First Class",
                "Days for shipping (real)": 2,
                "Days for shipment (scheduled)": 1,
                "Late_delivery_risk": 1,
                "Order Item Quantity": 2,
            }
        )
        # Group 2: USCA / Fishing (independent group)
        rows.append(
            {
                "Order Date (DateOrders)": day.strftime("%m/%d/%Y 09:00"),
                "shipping date (DateOrders)": (day + pd.Timedelta(days=2)).strftime(
                    "%m/%d/%Y 09:00"
                ),
                "Market": "USCA",
                "Category Name": "Fishing",
                "Order Region": "US Center",
                "Shipping Mode": "Same Day",
                "Days for shipping (real)": 1,
                "Days for shipment (scheduled)": 1,
                "Late_delivery_risk": 0,
                "Order Item Quantity": (offset % 5) + 1,
            }
        )

    return pd.DataFrame(rows)


def test_load_raw_missing_file_raises_actionable_error(tmp_path: Path) -> None:
    """Missing CSV raises FileNotFoundError mentioning the path and placement."""
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="DataCoSupplyChainDataset.csv"):
        load_raw(missing)


def test_load_raw_uses_config_encoding(tmp_path: Path) -> None:
    """load_raw reads CSV using config.ENCODING (latin-1)."""
    csv_path = tmp_path / "sample.csv"
    df = _make_synthetic_orders(n_days=3)
    df.loc[0, "Order Region"] = "São Paulo"
    df.to_csv(csv_path, index=False, encoding=config.ENCODING)

    loaded = load_raw(csv_path)
    assert loaded.loc[0, "Order Region"] == "São Paulo"


def test_validate_schema_lists_missing_columns() -> None:
    """validate_schema raises ValueError naming missing required columns."""
    df = pd.DataFrame({"Market": ["Europe"], "Shipping Mode": ["Same Day"]})
    with pytest.raises(ValueError) as exc_info:
        validate_schema(df)

    msg = str(exc_info.value)
    assert "Missing required column(s)" in msg
    assert "Late_delivery_risk" in msg
    assert "Order Item Quantity" in msg


def test_clean_standardizes_deduplicates_imputes_and_computes_delta() -> None:
    """clean() standardizes column names, removes duplicates, imputes, and computes delta."""
    raw = _make_synthetic_orders(n_days=5)
    # Add an exact duplicate row and missing shipping values
    raw_with_dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    raw_with_dup.loc[1, "Shipping Mode"] = np.nan
    raw_with_dup.loc[2, "Days for shipping (real)"] = np.nan

    cleaned = clean(raw_with_dup)

    assert len(cleaned) == len(raw)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_date"])
    assert "lead_time_delta" in cleaned.columns
    assert not cleaned["shipping_mode"].isna().any()
    assert not cleaned["days_for_shipping_real"].isna().any()
    assert np.allclose(
        cleaned["lead_time_delta"],
        cleaned["days_for_shipping_real"] - cleaned["days_for_shipment_scheduled"],
    )


def test_continuous_calendar_and_no_nans_after_warmup() -> None:
    """Daily demand has a continuous calendar with zeros and no NaNs after 30-day warmup."""
    orders = clean(_make_synthetic_orders(n_days=45))
    daily = build_daily_demand(orders)
    daily = add_lag_features(daily)
    daily = add_rolling_features(daily)
    daily = add_calendar_features(daily)

    for (_, _), grp in daily.groupby(["market", "category"]):
        grp = grp.sort_values("date").reset_index(drop=True)
        expected_dates = pd.date_range(grp["date"].min(), grp["date"].max(), freq="D")
        assert len(grp) == len(expected_dates) == 45
        assert (grp["date"] == expected_dates).all()
        # Days 5 and 12 were omitted in synthetic orders -> zero-filled
        assert grp.loc[5, "orders"] == 0
        assert grp.loc[12, "orders"] == 0

        # Warm-up is max(LAG_DAYS + ROLLING_WINDOWS) = 30 days (indices 0..29)
        warmup = max(*config.LAG_DAYS, *config.ROLLING_WINDOWS)
        post_warmup = grp.iloc[warmup:]
        assert not post_warmup.isna().any().any()


def test_lag_and_rolling_correctness() -> None:
    """Lags and 1-day-shifted rolling stats match exact manual calculations."""
    orders = clean(_make_synthetic_orders(n_days=40))
    daily = build_daily_demand(orders)
    daily = add_lag_features(daily)
    daily = add_rolling_features(daily)

    eu = (
        daily[(daily["market"] == "Europe") & (daily["category"] == "Cleats")]
        .sort_values("date")
        .reset_index(drop=True)
    )

    idx = 35
    for lag in config.LAG_DAYS:
        assert eu.loc[idx, f"lag_{lag}"] == eu.loc[idx - lag, "orders"]

    for win in config.ROLLING_WINDOWS:
        prior_slice = eu.loc[idx - win : idx - 1, "orders"]
        assert np.isclose(eu.loc[idx, f"rolling_mean_{win}"], prior_slice.mean())
        assert np.isclose(eu.loc[idx, f"rolling_std_{win}"], prior_slice.std(ddof=1))


def test_no_leakage_daily_features_and_route_delay() -> None:
    """Modifying data at date t and later never alters features at or before date t."""
    base_raw = _make_synthetic_orders(n_days=40)
    perturbed_raw = base_raw.copy()

    cutoff_date = pd.Timestamp("2017-02-05")
    base_clean = clean(base_raw)
    pert_clean = clean(perturbed_raw)

    # Perturb orders strictly on/after cutoff_date
    mask_pert = pert_clean["order_date"].dt.floor("D") >= cutoff_date
    pert_clean.loc[mask_pert, "order_item_quantity"] += 500
    pert_clean.loc[mask_pert, "late_delivery_risk"] = (
        1 - pert_clean.loc[mask_pert, "late_delivery_risk"]
    )

    # 1. Check daily demand lag & rolling features at <= cutoff_date are unchanged
    base_daily = add_rolling_features(add_lag_features(build_daily_demand(base_clean)))
    pert_daily = add_rolling_features(add_lag_features(build_daily_demand(pert_clean)))

    feature_cols = [
        *(f"lag_{k}" for k in config.LAG_DAYS),
        *(f"rolling_mean_{w}" for w in config.ROLLING_WINDOWS),
        *(f"rolling_std_{w}" for w in config.ROLLING_WINDOWS),
    ]
    base_le = base_daily[base_daily["date"] <= cutoff_date].reset_index(drop=True)
    pert_le = pert_daily[pert_daily["date"] <= cutoff_date].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_le[feature_cols], pert_le[feature_cols])

    # 2. Check order-level route_delay_rate at <= cutoff_date is unchanged
    base_orders = add_route_delay_features(base_clean)
    pert_orders = add_route_delay_features(pert_clean)

    base_ord_le = base_orders[
        base_orders["order_date"].dt.floor("D") <= cutoff_date
    ].reset_index(drop=True)
    pert_ord_le = pert_orders[
        pert_orders["order_date"].dt.floor("D") <= cutoff_date
    ].reset_index(drop=True)
    pd.testing.assert_series_equal(
        base_ord_le["route_delay_rate"], pert_ord_le["route_delay_rate"]
    )
    pd.testing.assert_series_equal(
        base_ord_le["route_prior_orders"], pert_ord_le["route_prior_orders"]
    )

    # Verify post-cutoff features actually changed so the test is non-vacuous
    base_post = base_orders[base_orders["order_date"].dt.floor("D") > cutoff_date]
    pert_post = pert_orders[pert_orders["order_date"].dt.floor("D") > cutoff_date]
    assert not np.allclose(
        base_post["route_delay_rate"].to_numpy(),
        pert_post["route_delay_rate"].to_numpy(),
    )


def test_build_all_writes_parquets(tmp_path: Path) -> None:
    """build_all writes daily_demand.parquet and orders_clean.parquet to output_dir."""
    csv_path = tmp_path / "raw.csv"
    out_dir = tmp_path / "processed"
    _make_synthetic_orders(n_days=35).to_csv(
        csv_path, index=False, encoding=config.ENCODING
    )

    daily, orders = build_all(raw_path=csv_path, output_dir=out_dir)

    assert (out_dir / "daily_demand.parquet").is_file()
    assert (out_dir / "orders_clean.parquet").is_file()
    assert len(daily) > 0
    assert len(orders) > 0
    assert {"date", "market", "category", "orders"}.issubset(daily.columns)
    assert {"lead_time_delta", "shipping_mode", "late_delivery_risk"}.issubset(
        orders.columns
    )


def test_load_data_dictionary_and_schema_diff_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """load_data_dictionary strips FIELDS and validate_schema logs schema diffs without crashing."""
    dict_csv = tmp_path / "DescriptionDataCoSupplyChain.csv"
    pd.DataFrame(
        [
            {"FIELDS": " Market ", "DESCRIPTION": ":  Target market"},
            {"FIELDS": "Extra Dict Field", "DESCRIPTION": ":  Not in dataset"},
        ]
    ).to_csv(dict_csv, index=False, encoding=config.ENCODING)

    loaded_dict = load_data_dictionary(dict_csv)
    assert loaded_dict.loc[0, "FIELDS"] == "Market"
    assert loaded_dict.loc[0, "DESCRIPTION"] == "Target market"

    raw = _make_synthetic_orders(n_days=2)
    with caplog.at_level("WARNING"):
        validate_schema(raw, dictionary_df=loaded_dict)

    assert "missing from data dictionary" in caplog.text
    assert "missing from dataset" in caplog.text
    assert "Extra Dict Field" in caplog.text


def test_load_access_logs_parsing_and_normalization(tmp_path: Path) -> None:
    """load_access_logs builds datetimes from Date/Hour, deduplicates, drops empty categories, and maps."""
    logs_csv = tmp_path / "access_logs.csv"
    raw_logs = pd.DataFrame(
        [
            {
                "Product": "Prod A",
                "Category": "  Cleats ",
                "Date": "9/1/2017",
                "Month": "Sep",
                "Hour": 8,
                "Department": "Footwear",
                "ip": "1.1.1.1",
                "url": "/a",
            },
            # Exact duplicate row -> should be dropped
            {
                "Product": "Prod A",
                "Category": "  Cleats ",
                "Date": "9/1/2017",
                "Month": "Sep",
                "Hour": 8,
                "Department": "Footwear",
                "ip": "1.1.1.1",
                "url": "/a",
            },
            # Missing Category -> should be dropped
            {
                "Product": "Prod B",
                "Category": None,
                "Date": "9/1/2017 09:00",
                "Month": "Sep",
                "Hour": 9,
                "Department": "Apparel",
                "ip": "1.1.1.2",
                "url": "/b",
            },
            # Explicit mapped category
            {
                "Product": "Prod C",
                "Category": "INDOOR OUTDOOR GAMES",
                "Date": "9/2/2017 14:30",
                "Month": "Sep",
                "Hour": 14,
                "Department": "Outdoors",
                "ip": "1.1.1.3",
                "url": "/c",
            },
        ]
    )
    raw_logs.to_csv(logs_csv, index=False, encoding=config.ENCODING)

    parsed = load_access_logs(logs_csv)
    assert len(parsed) == 2
    assert parsed.loc[0, "timestamp"] == pd.Timestamp("2017-09-01 08:00:00")
    assert parsed.loc[0, "category"] == "Cleats"
    assert parsed.loc[1, "category_normalized"] == "indoor outdoor games"
    assert parsed.loc[1, "category"] == "Indoor/Outdoor Games"


def test_web_traffic_features_no_leakage(tmp_path: Path) -> None:
    """Altering or adding access logs on date t or later never changes features at <= t."""
    base_rows = []
    start = pd.Timestamp("2017-09-01")
    for offset in range(15):
        day = start + pd.Timedelta(days=offset)
        for ip_idx in range(offset + 1):
            base_rows.append(
                {
                    "Product": "P",
                    "Category": "Cleats",
                    "Date": day.strftime("%m/%d/%Y 10:00"),
                    "Month": "Sep",
                    "Hour": 10,
                    "Department": "Footwear",
                    "ip": f"10.0.0.{ip_idx}",
                    "url": "/cleats",
                }
            )

    base_csv = tmp_path / "base_logs.csv"
    pert_csv = tmp_path / "pert_logs.csv"
    base_df = pd.DataFrame(base_rows)
    base_df.to_csv(base_csv, index=False, encoding=config.ENCODING)

    # Perturb logs strictly on or after cutoff date 2017-09-10 (plus add future dates)
    cutoff = pd.Timestamp("2017-09-10")
    extra_rows = [
        {
            "Product": "P",
            "Category": "Cleats",
            "Date": (cutoff + pd.Timedelta(days=d)).strftime("%m/%d/%Y 12:00"),
            "Month": "Sep",
            "Hour": 12,
            "Department": "Footwear",
            "ip": f"192.168.1.{i}",
            "url": "/spike",
        }
        for d in (0, 2, 8)
        for i in range(50)
    ]
    pert_df = pd.concat([base_df, pd.DataFrame(extra_rows)], ignore_index=True)
    pert_df.to_csv(pert_csv, index=False, encoding=config.ENCODING)

    base_feat = build_web_traffic_features(load_access_logs(base_csv))
    pert_feat = build_web_traffic_features(load_access_logs(pert_csv))

    base_le = base_feat[base_feat["date"] <= cutoff].reset_index(drop=True)
    pert_le = pert_feat[pert_feat["date"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        base_le[["date", "category", *WEB_TRAFFIC_FEATURE_COLS]],
        pert_le[["date", "category", *WEB_TRAFFIC_FEATURE_COLS]],
    )

    # Confirm post-cutoff features DID change so test is non-vacuous
    base_gt = base_feat[base_feat["date"] == cutoff + pd.Timedelta(days=1)].reset_index(drop=True)
    pert_gt = pert_feat[pert_feat["date"] == cutoff + pd.Timedelta(days=1)].reset_index(drop=True)
    assert pert_gt.loc[0, "web_page_views_lag1"] > base_gt.loc[0, "web_page_views_lag1"]


def test_feasibility_gate_skips_insufficient_overlap(tmp_path: Path) -> None:
    """Feasibility check returns is_feasible=False when overlap < 30 days."""
    orders = clean(_make_synthetic_orders(n_days=40))  # 2017-01-01..2017-02-09
    logs_csv = tmp_path / "short_logs.csv"
    pd.DataFrame(
        [
            {
                "Product": "P",
                "Category": "Cleats",
                "Date": "2017-02-05 10:00",
                "Month": "Feb",
                "Hour": 10,
                "Department": "Footwear",
                "ip": "1.2.3.4",
                "url": "/c",
            }
        ]
    ).to_csv(logs_csv, index=False, encoding=config.ENCODING)

    report = check_access_log_feasibility(orders, load_access_logs(logs_csv))
    assert report["is_feasible"] is False
    assert report["overlap_days"] < 30
    assert report["skip_reason"] is not None

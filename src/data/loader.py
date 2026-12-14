"""Raw DataCo Supply Chain dataset loading, data dictionary, access logs, and cleaning."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from src import config

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "order date (DateOrders)",
    "Market",
    "Category Name",
    "Order Region",
    "Shipping Mode",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Late_delivery_risk",
    "Order Item Quantity",
)

# Canonical snake_case names for shipping-related attributes to impute
_CATEGORICAL_SHIPPING_COLS: tuple[str, ...] = (
    "shipping_mode",
    "delivery_status",
    "market",
    "order_region",
    "category_name",
)

_NUMERIC_SHIPPING_COLS: tuple[str, ...] = (
    "days_for_shipping_real",
    "days_for_shipment_scheduled",
    "late_delivery_risk",
    "order_item_quantity",
)

_ACCESS_LOG_REQUIRED_COLS: tuple[str, ...] = ("Category", "Date", "ip")


def _to_snake_case(column_name: str) -> str:
    """Convert a raw column name into clean snake_case.

    Strips DataCo's ``(DateOrders)`` suffix so date columns normalize cleanly to
    ``order_date`` and ``shipping_date``.
    """
    cleaned = re.sub(r"\(DateOrders\)", "", column_name, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", cleaned.strip())
    return cleaned.strip("_").lower()


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw DataCo Supply Chain CSV into a DataFrame.

    Args:
        path: Optional path to the CSV file. Defaults to
            ``config.RAW_DIR / config.RAW_CSV_NAME``.

    Returns:
        Raw DataFrame read with ``config.ENCODING``.

    Raises:
        FileNotFoundError: If the CSV file does not exist at the resolved path.
    """
    csv_path = Path(path) if path is not None else config.RAW_DIR / config.RAW_CSV_NAME
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset CSV not found at '{csv_path}'. "
            f"Place '{config.RAW_CSV_NAME}' inside '{config.RAW_DIR}' "
            "or pass an explicit file path to load_raw(path=...)."
        )
    return pd.read_csv(csv_path, encoding=config.ENCODING, low_memory=False)


def load_data_dictionary(path: str | Path | None = None) -> pd.DataFrame:
    """Load the DataCo data dictionary CSV (``DescriptionDataCoSupplyChain.csv``).

    Args:
        path: Optional path to the dictionary CSV. Defaults to
            ``config.RAW_DIR / config.RAW_DESCRIPTION_CSV_NAME``.

    Returns:
        DataFrame with stripped ``FIELDS`` and cleaned ``DESCRIPTION`` columns.

    Raises:
        FileNotFoundError: If the dictionary CSV does not exist.
    """
    dict_path = (
        Path(path)
        if path is not None
        else config.RAW_DIR / config.RAW_DESCRIPTION_CSV_NAME
    )
    if not dict_path.is_file():
        raise FileNotFoundError(
            f"Data dictionary CSV not found at '{dict_path}'. "
            f"Place '{config.RAW_DESCRIPTION_CSV_NAME}' inside '{config.RAW_DIR}' "
            "or pass an explicit file path to load_data_dictionary(path=...)."
        )

    df = pd.read_csv(dict_path, encoding=config.ENCODING)
    if "FIELDS" not in df.columns or "DESCRIPTION" not in df.columns:
        raise ValueError(
            f"Data dictionary must contain 'FIELDS' and 'DESCRIPTION' columns, got {list(df.columns)}."
        )

    out = df.copy()
    out["FIELDS"] = out["FIELDS"].astype(str).str.strip()
    out["DESCRIPTION"] = (
        out["DESCRIPTION"]
        .fillna("")
        .astype(str)
        .str.replace(r"^\s*:\s*", "", regex=True)
        .str.strip()
    )
    return out[["FIELDS", "DESCRIPTION"]].reset_index(drop=True)


def diff_schema_against_dictionary(
    df: pd.DataFrame,
    dictionary_df: pd.DataFrame,
) -> dict[str, list[str]]:
    """Compare dataset column names against dictionary ``FIELDS`` (case-insensitive).

    Args:
        df: Main raw DataCo DataFrame.
        dictionary_df: Data dictionary DataFrame with a ``FIELDS`` column.

    Returns:
        Dictionary with ``in_dataset_only`` and ``in_dictionary_only`` lists.
    """
    dataset_cols = {str(col).strip().lower(): str(col).strip() for col in df.columns}
    dict_cols = {
        str(field).strip().lower(): str(field).strip()
        for field in dictionary_df["FIELDS"].dropna()
    }

    in_dataset_only = [
        orig for key, orig in dataset_cols.items() if key not in dict_cols
    ]
    in_dictionary_only = [
        orig for key, orig in dict_cols.items() if key not in dataset_cols
    ]
    return {
        "in_dataset_only": sorted(in_dataset_only),
        "in_dictionary_only": sorted(in_dictionary_only),
    }


def validate_schema(
    df: pd.DataFrame,
    dictionary_df: pd.DataFrame | None = None,
    check_dictionary: bool = True,
) -> None:
    """Validate required DataCo columns and log discrepancies against the data dictionary.

    Matching is case-insensitive on stripped column names so minor casing
    differences (such as ``Order Date (DateOrders)`` vs
    ``order date (DateOrders)``) are accepted. When ``dictionary_df`` is
    provided (or found at ``config.RAW_DIR / config.RAW_DESCRIPTION_CSV_NAME``
    while ``check_dictionary=True``), columns present in one source but missing
    in the other are logged without raising.

    Args:
        df: Raw input DataFrame.
        dictionary_df: Optional preloaded data dictionary DataFrame.
        check_dictionary: Whether to load and compare against the default
            dictionary CSV when ``dictionary_df`` is ``None``.

    Raises:
        ValueError: If any required column is missing, listing all missing names.
    """
    existing_lower = {str(col).strip().lower() for col in df.columns}
    missing = [
        col for col in REQUIRED_COLUMNS if col.strip().lower() not in existing_lower
    ]
    if missing:
        raise ValueError(
            f"Missing required column(s) in dataset: {', '.join(missing)}"
        )

    active_dict = dictionary_df
    if active_dict is None and check_dictionary:
        default_dict_path = config.RAW_DIR / config.RAW_DESCRIPTION_CSV_NAME
        if default_dict_path.is_file():
            try:
                active_dict = load_data_dictionary(default_dict_path)
            except Exception as exc:
                LOGGER.warning("Could not load data dictionary for schema diff: %s", exc)

    if active_dict is not None:
        diff = diff_schema_against_dictionary(df, active_dict)
        if diff["in_dataset_only"]:
            LOGGER.warning(
                "Columns present in dataset but missing from data dictionary: %s",
                ", ".join(diff["in_dataset_only"]),
            )
        if diff["in_dictionary_only"]:
            LOGGER.warning(
                "Fields present in data dictionary but missing from dataset: %s",
                ", ".join(diff["in_dictionary_only"]),
            )


def load_access_logs(path: str | Path | None = None) -> pd.DataFrame:
    """Load and normalize storefront clickstream logs (``tokenized_access_logs.csv``).

    Steps performed:
        1. Read CSV using ``config.ENCODING`` (``latin-1``).
        2. Drop rows with missing/blank ``Category`` and drop exact duplicates.
        3. Parse a proper ``timestamp`` from ``Date`` (incorporating ``Hour`` if
           ``Date`` carries only a calendar date and ``Month`` when ``Date`` is
           missing), plus daily ``date`` (floored to midnight).
        4. Normalize category names (strip + casefold) and map to canonical DataCo
           ``Category Name`` values via ``config.ACCESS_LOG_CATEGORY_MAP``.

    Args:
        path: Optional path to the access logs CSV. Defaults to
            ``config.RAW_DIR / config.RAW_ACCESS_LOGS_CSV_NAME``.

    Returns:
        Cleaned access-log DataFrame with ``timestamp``, ``date``,
        ``category_normalized``, and ``category`` (mapped DataCo category or ``NaN``).

    Raises:
        FileNotFoundError: If the access logs CSV does not exist.
    """
    logs_path = (
        Path(path)
        if path is not None
        else config.RAW_DIR / config.RAW_ACCESS_LOGS_CSV_NAME
    )
    if not logs_path.is_file():
        raise FileNotFoundError(
            f"Access logs CSV not found at '{logs_path}'. "
            f"Place '{config.RAW_ACCESS_LOGS_CSV_NAME}' inside '{config.RAW_DIR}' "
            "or pass an explicit file path to load_access_logs(path=...)."
        )

    df = pd.read_csv(logs_path, encoding=config.ENCODING, low_memory=False)
    missing_cols = [c for c in _ACCESS_LOG_REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Access logs missing required column(s): {', '.join(missing_cols)}"
        )

    out = df.copy()
    out["Category"] = out["Category"].astype("string").str.strip()
    out = out[out["Category"].notna() & (out["Category"] != "")].copy()
    out = out.drop_duplicates().reset_index(drop=True)

    # Parse Date and incorporate Hour when Date has no explicit time component
    parsed_dt = pd.to_datetime(out["Date"], format="mixed", errors="coerce")
    if "Hour" in out.columns:
        hours = pd.to_numeric(out["Hour"], errors="coerce").fillna(0).astype("int64")
        has_date_only = (
            parsed_dt.notna()
            & (parsed_dt.dt.hour == 0)
            & (parsed_dt.dt.minute == 0)
            & (parsed_dt.dt.second == 0)
            & (hours > 0)
            & (hours <= 23)
        )
        parsed_dt = parsed_dt.where(~has_date_only, parsed_dt + pd.to_timedelta(hours, unit="h"))

    out["timestamp"] = parsed_dt
    out = out.dropna(subset=["timestamp"]).reset_index(drop=True)
    out["date"] = out["timestamp"].dt.floor("D")

    if "Department" in out.columns:
        out["department_normalized"] = (
            out["Department"].fillna("").astype(str).str.strip().str.casefold()
        )
    if "Product" in out.columns:
        out["product_normalized"] = (
            out["Product"].fillna("").astype(str).str.strip().str.casefold()
        )

    out["category_normalized"] = out["Category"].astype(str).str.strip().str.casefold()
    out["category"] = (
        out["category_normalized"].map(config.ACCESS_LOG_CATEGORY_MAP).astype("string")
    )
    out["ip"] = out["ip"].astype("string").str.strip()
    return out


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, standardize, deduplicate, and clean the raw DataCo DataFrame.

    Steps performed:
        1. Validate required raw schema.
        2. Standardize all column names to ``snake_case``.
        3. Drop exact duplicate rows.
        4. Parse ``order_date`` (and ``shipping_date`` if present) as datetimes.
        5. Impute missing shipping attributes (mode for categoricals, median for
           numerics).
        6. Compute ``lead_time_delta = days_for_shipping_real - days_for_shipment_scheduled``.

    Args:
        df: Raw DataFrame matching ``validate_schema``.

    Returns:
        Cleaned DataFrame with standardized ``snake_case`` columns.
    """
    validate_schema(df)

    cleaned = df.copy()
    cleaned.columns = [_to_snake_case(str(col)) for col in cleaned.columns]
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Parse datetime columns
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], errors="coerce")
    cleaned = cleaned.dropna(subset=["order_date"]).reset_index(drop=True)

    if "shipping_date" in cleaned.columns:
        cleaned["shipping_date"] = pd.to_datetime(
            cleaned["shipping_date"], errors="coerce"
        )

    # Impute missing categorical shipping attributes with mode
    for col in _CATEGORICAL_SHIPPING_COLS:
        if col in cleaned.columns:
            series = cleaned[col].astype("string")
            if series.isna().any():
                modes = series.mode(dropna=True)
                fill_val = str(modes.iloc[0]) if not modes.empty else "Unknown"
                series = series.fillna(fill_val)
            cleaned[col] = series

    # Coerce and impute missing numeric shipping attributes with median
    for col in _NUMERIC_SHIPPING_COLS:
        if col in cleaned.columns:
            numeric = pd.to_numeric(cleaned[col], errors="coerce")
            if numeric.isna().any():
                median_val = numeric.median()
                fill_num = 0.0 if pd.isna(median_val) else float(median_val)
                numeric = numeric.fillna(fill_num)
            cleaned[col] = numeric

    cleaned["late_delivery_risk"] = cleaned["late_delivery_risk"].round().astype("int64")
    cleaned["order_item_quantity"] = (
        cleaned["order_item_quantity"].round().astype("int64")
    )

    cleaned["lead_time_delta"] = (
        cleaned["days_for_shipping_real"] - cleaned["days_for_shipment_scheduled"]
    )

    cleaned = cleaned.sort_values("order_date", kind="mergesort").reset_index(drop=True)
    return cleaned

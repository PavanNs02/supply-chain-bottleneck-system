"""Multi-horizon LightGBM demand forecaster with chronological validation, ablation, and SHAP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from src import config
from src.data.features import (
    WEB_TRAFFIC_FEATURE_COLS,
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
)

CATEGORICAL_FEATURES: list[str] = ["market", "category"]

NUMERIC_FEATURES: list[str] = [
    "orders",
    *(f"lag_{lag}" for lag in config.LAG_DAYS),
    *(f"rolling_mean_{win}" for win in config.ROLLING_WINDOWS),
    *(f"rolling_std_{win}" for win in config.ROLLING_WINDOWS),
    "day_of_week",
    "month",
    "quarter",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "quarter_sin",
    "quarter_cos",
]

WEB_TRAFFIC_FEATURES: list[str] = list(WEB_TRAFFIC_FEATURE_COLS)

FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def compute_smape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Compute Symmetric Mean Absolute Percentage Error (sMAPE) in percent [0, 200].

    Handles zero denominators safely: when ``|y_true| + |y_pred| == 0``, the
    element-wise error contribution is defined as ``0.0``.

    Args:
        y_true: Ground-truth non-negative demand values.
        y_pred: Predicted demand values.

    Returns:
        Mean sMAPE percentage across all samples (``0.0`` if empty).
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.size == 0:
        return 0.0

    denom = np.abs(true_arr) + np.abs(pred_arr)
    diff = 2.0 * np.abs(pred_arr - true_arr)
    ratios = np.where(denom == 0.0, 0.0, diff / np.where(denom == 0.0, 1.0, denom))
    return float(100.0 * np.mean(ratios))


def compute_wape(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Compute Weighted Absolute Percentage Error (WAPE) in percent.

    Returns ``0.0`` when ``sum(|y_true|) == 0`` or empty.
    """
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.size == 0:
        return 0.0
    denom = float(np.sum(np.abs(true_arr)))
    if denom == 0.0:
        return 0.0
    return float(100.0 * np.sum(np.abs(true_arr - pred_arr)) / denom)


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute RMSE, MAE, sMAPE, and WAPE regression metrics."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.size == 0:
        return {"rmse": 0.0, "mae": 0.0, "smape": 0.0, "wape": 0.0}
    return {
        "rmse": float(root_mean_squared_error(true_arr, pred_arr)),
        "mae": float(mean_absolute_error(true_arr, pred_arr)),
        "smape": compute_smape(true_arr, pred_arr),
        "wape": compute_wape(true_arr, pred_arr),
    }


def _relative_improvement_pct(baseline: float, model_val: float) -> float:
    """Return percentage reduction from ``baseline`` to ``model_val``."""
    if baseline <= 0.0:
        return 0.0
    return float(((baseline - model_val) / baseline) * 100.0)


def _resolve_feature_columns(
    df: pd.DataFrame,
    use_web_traffic: bool | None = None,
) -> tuple[list[str], bool]:
    """Determine active feature columns based on ``USE_WEB_TRAFFIC`` and column availability."""
    flag = config.USE_WEB_TRAFFIC if use_web_traffic is None else use_web_traffic
    has_all_web = all(col in df.columns for col in WEB_TRAFFIC_FEATURES)
    include_web = bool(flag and has_all_web)
    cols = list(FEATURE_COLUMNS) + (WEB_TRAFFIC_FEATURES if include_web else [])
    return cols, include_web


def build_horizon_dataset(
    daily_demand: pd.DataFrame,
    horizon: int,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Construct supervised training rows for a specific forecast horizon ``h``.

    Target ``y_true`` is demand at ``t + h`` computed via per-group ``shift(-h)``,
    and ``target_date`` is the corresponding future date ``date + h days``. Rows
    with missing warm-up features or missing future targets are dropped.

    Args:
        daily_demand: Daily demand DataFrame with engineered features.
        horizon: Forecast horizon in days (e.g., 7, 14, or 30).
        feature_cols: Optional explicit feature columns to check for non-nulls.

    Returns:
        DataFrame with ``date``, ``target_date``, feature columns, and ``y_true``.
    """
    df = daily_demand.sort_values(["market", "category", "date"], kind="mergesort").copy()
    grouped = df.groupby(["market", "category"], sort=False)
    df["y_true"] = grouped["orders"].shift(-horizon)
    df["target_date"] = grouped["date"].shift(-horizon)

    active_feats = FEATURE_COLUMNS if feature_cols is None else feature_cols
    required = ["date", "target_date", "y_true", *active_feats]
    available_required = [col for col in required if col in df.columns]
    df = df.dropna(subset=available_required).reset_index(drop=True)
    df["y_true"] = df["y_true"].astype(np.float64)
    return df


def chronological_split(
    df: pd.DataFrame,
    test_fraction: float = config.TEST_FRACTION,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame chronologically without shuffling.

    Trains on the first ``1 - test_fraction`` portion of the timeline and
    validates on the final ``test_fraction`` portion, asserting strict temporal
    separation: ``max(train_date) < min(val_date)``.

    Args:
        df: Supervised DataFrame containing ``date_col``.
        test_fraction: Fraction of observations/time reserved for validation.
        date_col: Name of the timestamp column.

    Returns:
        Tuple of ``(train_df, val_df)``.

    Raises:
        ValueError: If ``test_fraction`` is not in ``(0, 1)`` or the dataset has
            fewer than 2 distinct dates.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")

    ordered = df.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    unique_dates = np.sort(ordered[date_col].unique())
    if len(unique_dates) < 2:
        raise ValueError("Need at least 2 distinct dates for a chronological split.")

    cutoff = ordered[date_col].quantile(1.0 - test_fraction)
    train_df = ordered[ordered[date_col] <= cutoff].copy()
    val_df = ordered[ordered[date_col] > cutoff].copy()

    # Fallback to unique-date boundary if quantile lands on max/min date
    if train_df.empty or val_df.empty:
        split_idx = max(1, min(len(unique_dates) - 1, int(len(unique_dates) * (1.0 - test_fraction))))
        cutoff = unique_dates[split_idx - 1]
        train_df = ordered[ordered[date_col] <= cutoff].copy()
        val_df = ordered[ordered[date_col] > cutoff].copy()

    assert train_df[date_col].max() < val_df[date_col].min(), (
        f"Chronological split violated: max(train_date)={train_df[date_col].max()} "
        f">= min(val_date)={val_df[date_col].min()}"
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def _encode_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    category_levels: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Prepare feature matrix with consistent pandas Categorical dtypes."""
    X = df[feature_cols].copy()
    levels: dict[str, list[str]] = {} if category_levels is None else dict(category_levels)

    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            vals = X[col].astype(str)
            if col not in levels:
                levels[col] = sorted(vals.unique().tolist())
            known = vals.where(vals.isin(levels[col]), other=pd.NA)
            X[col] = pd.Categorical(known, categories=levels[col])
    if "has_web_data" in X.columns:
        X["has_web_data"] = X["has_web_data"].astype(np.float64)
    return X, levels


def cross_validate_horizon(
    horizon_df: pd.DataFrame,
    n_splits: int = 3,
    params: dict[str, Any] | None = None,
    feature_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Run ``TimeSeriesSplit`` cross-validation over unique dates for one horizon.

    Args:
        horizon_df: Supervised DataFrame from ``build_horizon_dataset``.
        n_splits: Number of time-series CV folds.
        params: Optional LightGBM hyperparameter overrides.
        feature_cols: Optional list of feature columns.

    Returns:
        Dictionary containing per-fold metrics and mean CV metrics.
    """
    active_cols = FEATURE_COLUMNS if feature_cols is None else feature_cols
    model_params = dict(config.LGBM_DEFAULT_PARAMS if params is None else params)
    unique_dates = np.sort(horizon_df["date"].unique())
    if len(unique_dates) <= n_splits:
        raise ValueError(
            f"Not enough unique dates ({len(unique_dates)}) for n_splits={n_splits}."
        )

    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_results: list[dict[str, float]] = []

    for fold_idx, (train_date_idx, val_date_idx) in enumerate(splitter.split(unique_dates), start=1):
        train_dates = set(unique_dates[train_date_idx])
        val_dates = set(unique_dates[val_date_idx])

        tr = horizon_df[horizon_df["date"].isin(train_dates)]
        va = horizon_df[horizon_df["date"].isin(val_dates)]
        assert tr["date"].max() < va["date"].min()

        X_tr, cat_levels = _encode_features(tr, active_cols)
        X_va, _ = _encode_features(va, active_cols, cat_levels)

        model = lgb.LGBMRegressor(**model_params)
        model.fit(
            X_tr,
            tr["y_true"],
            categorical_feature=CATEGORICAL_FEATURES,
        )
        preds = np.clip(model.predict(X_va), 0.0, None)
        fold_metrics = compute_metrics(va["y_true"], preds)
        fold_metrics["fold"] = float(fold_idx)
        fold_results.append(fold_metrics)

    return {
        "n_splits": n_splits,
        "folds": fold_results,
        "mean_rmse": float(np.mean([f["rmse"] for f in fold_results])),
        "mean_mae": float(np.mean([f["mae"] for f in fold_results])),
        "mean_smape": float(np.mean([f["smape"] for f in fold_results])),
        "mean_wape": float(np.mean([f["wape"] for f in fold_results])),
    }


def _save_shap_summary(
    model: lgb.LGBMRegressor,
    X_val: pd.DataFrame,
    output_path: Path,
    max_samples: int = 1000,
) -> Path:
    """Compute SHAP values on a validation sample and save summary beeswarm plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(X_val) > max_samples:
        X_sample = X_val.sample(n=max_samples, random_state=config.RANDOM_SEED)
    else:
        X_sample = X_val.copy()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def run_web_traffic_ablation(
    daily_demand_path: str | Path | None = None,
    outputs_dir: str | Path | None = None,
    horizons: list[int] | None = None,
    lgbm_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare LightGBM with vs. without web traffic features on identical chronological splits.

    Saves comparison metrics (RMSE, MAE, sMAPE, WAPE per horizon) to
    ``data/outputs/web_traffic_ablation.json``.
    """
    in_path = (
        Path(daily_demand_path)
        if daily_demand_path is not None
        else config.PROCESSED_DIR / "daily_demand.parquet"
    )
    if not in_path.is_file():
        raise FileNotFoundError(f"Daily demand Parquet not found at '{in_path}'.")

    o_dir = Path(outputs_dir) if outputs_dir is not None else config.OUTPUTS_DIR
    o_dir.mkdir(parents=True, exist_ok=True)

    daily_df = pd.read_parquet(in_path)
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    has_web_cols = all(col in daily_df.columns for col in WEB_TRAFFIC_FEATURES)
    if not has_web_cols:
        raise ValueError(
            "daily_demand.parquet does not contain web traffic columns. "
            "Build features with USE_WEB_TRAFFIC=True first."
        )

    active_horizons = list(config.FORECAST_HORIZONS if horizons is None else horizons)
    model_params = dict(config.LGBM_DEFAULT_PARAMS if lgbm_params is None else lgbm_params)

    base_cols = list(FEATURE_COLUMNS)
    web_cols = list(FEATURE_COLUMNS) + WEB_TRAFFIC_FEATURES

    def _eval_split(df_slice: pd.DataFrame) -> dict[str, Any]:
        per_h: dict[str, Any] = {}
        for h in active_horizons:
            h_df = build_horizon_dataset(df_slice, horizon=h, feature_cols=web_cols)
            if len(h_df) < 20 or h_df["date"].nunique() < 2:
                continue
            train_df, val_df = chronological_split(h_df, test_fraction=config.TEST_FRACTION)

            # Baseline (without web traffic)
            X_tr_b, lvl_b = _encode_features(train_df, base_cols)
            X_va_b, _ = _encode_features(val_df, base_cols, lvl_b)
            m_base = lgb.LGBMRegressor(**model_params)
            m_base.fit(X_tr_b, train_df["y_true"], categorical_feature=CATEGORICAL_FEATURES)
            pred_base = np.clip(m_base.predict(X_va_b), 0.0, None)
            metrics_base = compute_metrics(val_df["y_true"], pred_base)

            # Augmented (with web traffic)
            X_tr_w, lvl_w = _encode_features(train_df, web_cols)
            X_va_w, _ = _encode_features(val_df, web_cols, lvl_w)
            m_web = lgb.LGBMRegressor(**model_params)
            m_web.fit(X_tr_w, train_df["y_true"], categorical_feature=CATEGORICAL_FEATURES)
            pred_web = np.clip(m_web.predict(X_va_w), 0.0, None)
            metrics_web = compute_metrics(val_df["y_true"], pred_web)

            per_h[str(h)] = {
                "n_train": int(len(train_df)),
                "n_val": int(len(val_df)),
                "train_has_web_rows": int(train_df["has_web_data"].sum()),
                "val_has_web_rows": int(val_df["has_web_data"].sum()),
                "without_web_traffic": metrics_base,
                "with_web_traffic": metrics_web,
                "delta_rmse": float(metrics_web["rmse"] - metrics_base["rmse"]),
                "delta_mae": float(metrics_web["mae"] - metrics_base["mae"]),
                "delta_smape": float(metrics_web["smape"] - metrics_base["smape"]),
                "delta_wape": float(metrics_web["wape"] - metrics_base["wape"]),
                "rmse_improved": bool(metrics_web["rmse"] < metrics_base["rmse"]),
            }
        return per_h

    global_results = _eval_split(daily_df)
    rmse_deltas = [v["delta_rmse"] for v in global_results.values()]
    mean_delta_rmse = float(np.mean(rmse_deltas)) if rmse_deltas else 0.0
    improves_rmse = bool(rmse_deltas and mean_delta_rmse < 0.0)

    # Secondary diagnostic: evaluate restricted to the active web-log window
    web_dates = daily_df.loc[daily_df["has_web_data"], "date"]
    overlap_results: dict[str, Any] = {}
    if not web_dates.empty:
        overlap_slice = daily_df[daily_df["date"] >= web_dates.min()].copy()
        overlap_results = _eval_split(overlap_slice)

    ablation_report: dict[str, Any] = {
        "horizons": global_results,
        "overlap_window_horizons": overlap_results,
        "mean_delta_rmse": mean_delta_rmse,
        "improves_validation_rmse": improves_rmse,
        "recommended_use_web_traffic": improves_rmse,
        "decision_note": (
            "Kept USE_WEB_TRAFFIC=True because web traffic features reduced mean validation RMSE."
            if improves_rmse
            else (
                "Set USE_WEB_TRAFFIC=False: web traffic features did not improve global validation RMSE "
                "(access logs begin 2017-09-01 after the 2016-12 global training cutoff, and did not "
                "improve overall validation RMSE)."
            )
        ),
    }

    with (o_dir / "web_traffic_ablation.json").open("w", encoding="utf-8") as fh:
        json.dump(ablation_report, fh, indent=2)

    return ablation_report


def train_all(
    daily_demand_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    outputs_dir: str | Path | None = None,
    horizons: list[int] | None = None,
    lgbm_params: dict[str, Any] | None = None,
    cv_splits: int | None = None,
    use_web_traffic: bool | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Train LightGBM demand models for all horizons, evaluate, explain, and persist.

    Args:
        daily_demand_path: Optional path to ``daily_demand.parquet``.
        models_dir: Optional directory for model ``.joblib`` and metrics JSON files.
        outputs_dir: Optional directory for ``demand_forecast.parquet`` and SHAP plot.
        horizons: Forecast horizons in days (defaults to ``config.FORECAST_HORIZONS``).
        lgbm_params: Optional LightGBM hyperparameter overrides.
        cv_splits: Optional number of ``TimeSeriesSplit`` CV folds to run.
        use_web_traffic: Optional override for ``config.USE_WEB_TRAFFIC``.

    Returns:
        Tuple of ``(metrics_report, forecast_df)``.
    """
    in_path = (
        Path(daily_demand_path)
        if daily_demand_path is not None
        else config.PROCESSED_DIR / "daily_demand.parquet"
    )
    if not in_path.is_file():
        raise FileNotFoundError(
            f"Daily demand Parquet not found at '{in_path}'. "
            "Run `python -m src.data.features` first."
        )

    m_dir = Path(models_dir) if models_dir is not None else config.MODELS_DIR
    o_dir = Path(outputs_dir) if outputs_dir is not None else config.OUTPUTS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)
    o_dir.mkdir(parents=True, exist_ok=True)

    daily_df = pd.read_parquet(in_path)
    daily_df["date"] = pd.to_datetime(daily_df["date"])

    active_feature_cols, web_included = _resolve_feature_columns(
        daily_df, use_web_traffic=use_web_traffic
    )
    active_horizons = list(config.FORECAST_HORIZONS if horizons is None else horizons)
    model_params = dict(config.LGBM_DEFAULT_PARAMS if lgbm_params is None else lgbm_params)

    metrics_report: dict[str, Any] = {
        "horizons": {},
        "test_fraction": config.TEST_FRACTION,
        "random_seed": config.RANDOM_SEED,
        "use_web_traffic": web_included,
        "feature_columns": active_feature_cols,
        "baseline_definition": "naive_seasonal (last observed orders at forecast origin t)",
    }
    forecast_frames: list[pd.DataFrame] = []
    shap_saved = False

    for h in active_horizons:
        horizon_df = build_horizon_dataset(
            daily_df, horizon=h, feature_cols=active_feature_cols
        )
        train_df, val_df = chronological_split(horizon_df, test_fraction=config.TEST_FRACTION)

        X_train, cat_levels = _encode_features(train_df, active_feature_cols)
        X_val, _ = _encode_features(val_df, active_feature_cols, cat_levels)
        y_train = train_df["y_true"]
        y_val = val_df["y_true"]

        model = lgb.LGBMRegressor(**model_params)
        model.fit(
            X_train,
            y_train,
            categorical_feature=CATEGORICAL_FEATURES,
        )

        y_pred = np.clip(model.predict(X_val), 0.0, None)
        # Naive seasonal baseline: orders at origin t (which is 7 days before t+7)
        y_naive = val_df["orders"].to_numpy(dtype=np.float64)

        overall_model = compute_metrics(y_val, y_pred)
        overall_naive = compute_metrics(y_val, y_naive)
        overall_improvement = {
            f"{m}_improvement_pct": _relative_improvement_pct(overall_naive[m], overall_model[m])
            for m in ("rmse", "mae", "smape", "wape")
        }

        per_market: dict[str, Any] = {}
        val_eval = val_df[["market", "y_true", "orders"]].copy()
        val_eval["y_pred"] = y_pred
        for market_name, m_grp in val_eval.groupby("market", sort=True):
            m_model = compute_metrics(m_grp["y_true"], m_grp["y_pred"])
            m_naive = compute_metrics(m_grp["y_true"], m_grp["orders"])
            per_market[str(market_name)] = {
                "n_val": int(len(m_grp)),
                "model": m_model,
                "naive_seasonal": m_naive,
                "improvement_pct": {
                    f"{m}_improvement_pct": _relative_improvement_pct(m_naive[m], m_model[m])
                    for m in ("rmse", "mae", "smape", "wape")
                },
            }

        horizon_entry: dict[str, Any] = {
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "train_date_range": [
                str(train_df["date"].min().date()),
                str(train_df["date"].max().date()),
            ],
            "val_date_range": [
                str(val_df["date"].min().date()),
                str(val_df["date"].max().date()),
            ],
            "model": overall_model,
            "naive_seasonal": overall_naive,
            "improvement_pct": overall_improvement,
            "per_market": per_market,
        }

        if cv_splits is not None and cv_splits >= 2:
            horizon_entry["time_series_cv"] = cross_validate_horizon(
                horizon_df,
                n_splits=cv_splits,
                params=model_params,
                feature_cols=active_feature_cols,
            )

        metrics_report["horizons"][str(h)] = horizon_entry

        bundle = {
            "model": model,
            "horizon": h,
            "feature_cols": active_feature_cols,
            "categorical_cols": CATEGORICAL_FEATURES,
            "category_levels": cat_levels,
        }
        joblib.dump(bundle, m_dir / f"demand_h{h}.joblib")

        if not shap_saved:
            _save_shap_summary(model, X_val, o_dir / "shap_demand.png")
            shap_saved = True

        pred_frame = pd.DataFrame(
            {
                "date": pd.to_datetime(val_df["target_date"]),
                "market": val_df["market"].astype("string"),
                "category": val_df["category"].astype("string"),
                "horizon": np.full(len(val_df), h, dtype="int64"),
                "y_pred": y_pred.astype(np.float64),
                "y_true": y_val.to_numpy(dtype=np.float64),
            }
        )
        forecast_frames.append(pred_frame)

    forecast_df = pd.concat(forecast_frames, ignore_index=True)
    forecast_df.to_parquet(o_dir / "demand_forecast.parquet", index=False)

    with (m_dir / "demand_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics_report, fh, indent=2)

    return metrics_report, forecast_df


def _load_model_bundles(models_dir: Path) -> dict[int, dict[str, Any]]:
    """Load persisted multi-horizon model bundles from ``models_dir``."""
    bundles: dict[int, dict[str, Any]] = {}
    for h in sorted(config.FORECAST_HORIZONS):
        path = models_dir / f"demand_h{h}.joblib"
        if path.is_file():
            bundles[h] = joblib.load(path)
    if not bundles:
        raise FileNotFoundError(
            f"No trained demand model bundles found in '{models_dir}'. "
            "Run `python -m src.models.demand_forecaster` first."
        )
    return bundles


def _select_horizon_for_offset(offset_days: int, available_horizons: list[int]) -> int:
    """Pick the smallest trained horizon >= ``offset_days`` (or largest available)."""
    for h in sorted(available_horizons):
        if offset_days <= h:
            return h
    return max(available_horizons)


def predict(
    market: str,
    category: str,
    start_date: str | pd.Timestamp,
    days: int,
    history_df: pd.DataFrame | None = None,
    models_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Forecast daily demand for ``(market, category)`` over ``days`` starting at ``start_date``.

    Uses strictly historical data prior to ``start_date`` (or the latest
    available historical window if ``start_date`` is beyond the historical end)
    and rolls forward recursively when ``days`` exceeds the maximum trained
    horizon.

    Args:
        market: Market name (e.g., ``"Europe"``).
        category: Product category name (e.g., ``"Cleats"``).
        start_date: First forecast date (inclusive).
        days: Number of daily forecast steps to generate.
        history_df: Optional preloaded ``daily_demand`` DataFrame.
        models_dir: Optional directory containing ``demand_h{h}.joblib`` bundles.

    Returns:
        DataFrame with columns ``["date", "market", "category", "y_pred"]``.
    """
    if days <= 0:
        return pd.DataFrame(columns=["date", "market", "category", "y_pred"])

    m_dir = Path(models_dir) if models_dir is not None else config.MODELS_DIR
    bundles = _load_model_bundles(m_dir)
    available_horizons = sorted(bundles.keys())

    if history_df is None:
        daily_path = config.PROCESSED_DIR / "daily_demand.parquet"
        if not daily_path.is_file():
            raise FileNotFoundError(
                f"Daily demand history not found at '{daily_path}'. "
                "Run `python -m src.data.features` first."
            )
        history_df = pd.read_parquet(daily_path)

    start_ts = pd.Timestamp(start_date).floor("D")
    slice_df = history_df[
        (history_df["market"].astype(str) == str(market))
        & (history_df["category"].astype(str) == str(category))
    ].copy()
    if slice_df.empty:
        raise ValueError(
            f"No historical demand found for market={market!r}, category={category!r}."
        )

    slice_df["date"] = pd.to_datetime(slice_df["date"]).dt.floor("D")
    slice_df = slice_df.sort_values("date", kind="mergesort")

    # Use strictly prior history when start_date falls inside history; if start_date
    # is after historical coverage, use all available history as the latest state.
    prior = slice_df[slice_df["date"] < start_ts]
    if prior.empty:
        prior = slice_df.iloc[:1].copy()
    history_window = prior[["date", "market", "category", "orders"]].copy()

    # Keep enough continuous trailing days to compute lag/rolling features
    max_lookback = max(*config.LAG_DAYS, *config.ROLLING_WINDOWS, *available_horizons) + 5
    anchor_date = history_window["date"].max()
    if (start_ts - anchor_date).days > 1:
        shift_delta = (start_ts - pd.Timedelta(days=1)) - anchor_date
        history_window["date"] = history_window["date"] + shift_delta

    history_window = history_window.tail(max_lookback).reset_index(drop=True)
    buf_dates = pd.date_range(
        history_window["date"].min(), start_ts - pd.Timedelta(days=1), freq="D"
    )
    buffer = (
        history_window.set_index("date")[["orders"]]
        .reindex(buf_dates)
        .ffill()
        .bfill()
        .fillna(0.0)
        .rename_axis("date")
        .reset_index()
    )
    buffer["market"] = str(market)
    buffer["category"] = str(category)

    fallback_mean = float(buffer["orders"].mean()) if not buffer.empty else 0.0
    predictions: list[dict[str, Any]] = []

    for step in range(days):
        target_date = start_ts + pd.Timedelta(days=step)
        offset = (target_date - (start_ts - pd.Timedelta(days=1))).days
        chosen_h = _select_horizon_for_offset(min(offset, max(available_horizons)), available_horizons)
        origin_date = target_date - pd.Timedelta(days=chosen_h)

        feat_buf = add_calendar_features(
            add_rolling_features(add_lag_features(buffer))
        )
        bundle = bundles[chosen_h]
        for col in bundle["feature_cols"]:
            if col not in feat_buf.columns:
                feat_buf[col] = False if col == "has_web_data" else 0.0

        origin_row = feat_buf[feat_buf["date"] == origin_date]

        if origin_row.empty or origin_row[NUMERIC_FEATURES].isna().any().any():
            valid_rows = feat_buf.dropna(subset=NUMERIC_FEATURES)
            if not valid_rows.empty:
                origin_row = valid_rows.tail(1)
                X_pred, _ = _encode_features(
                    origin_row, bundle["feature_cols"], bundle["category_levels"]
                )
                y_hat = float(np.clip(bundle["model"].predict(X_pred)[0], 0.0, None))
            else:
                y_hat = max(0.0, fallback_mean)
        else:
            X_pred, _ = _encode_features(
                origin_row, bundle["feature_cols"], bundle["category_levels"]
            )
            y_hat = float(np.clip(bundle["model"].predict(X_pred)[0], 0.0, None))

        predictions.append(
            {
                "date": target_date,
                "market": str(market),
                "category": str(category),
                "y_pred": y_hat,
            }
        )
        new_row = pd.DataFrame(
            [
                {
                    "date": target_date,
                    "market": str(market),
                    "category": str(category),
                    "orders": y_hat,
                }
            ]
        )
        buffer = pd.concat([buffer, new_row], ignore_index=True)

    result = pd.DataFrame(predictions)
    result["market"] = result["market"].astype("string")
    result["category"] = result["category"].astype("string")
    return result


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ``python -m src.models.demand_forecaster``."""
    parser = argparse.ArgumentParser(
        description="Train multi-horizon LightGBM demand forecasters and generate forecasts."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Optional path to daily_demand.parquet.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=None,
        help="Optional number of TimeSeriesSplit CV folds (e.g., 3).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run web-traffic feature ablation and write data/outputs/web_traffic_ablation.json.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training and saving demand forecasting artifacts."""
    args = _parse_args()
    if args.ablation:
        ablation = run_web_traffic_ablation(daily_demand_path=args.input_path)
        print(ablation["decision_note"])
        for h_str, row in ablation["horizons"].items():
            print(
                f"  h={h_str}d | base RMSE={row['without_web_traffic']['rmse']:.3f}, "
                f"web RMSE={row['with_web_traffic']['rmse']:.3f} (delta={row['delta_rmse']:+.4f})"
            )

    metrics, forecast_df = train_all(
        daily_demand_path=args.input_path,
        cv_splits=args.cv_splits,
    )
    print(
        f"Saved demand_forecast.parquet ({len(forecast_df):,} rows, "
        f"use_web_traffic={metrics['use_web_traffic']})."
    )
    for h_str, info in metrics["horizons"].items():
        m = info["model"]
        imp = info["improvement_pct"]
        print(
            f"Horizon {h_str}d | RMSE={m['rmse']:.3f} ({imp['rmse_improvement_pct']:+.1f}% vs naive), "
            f"MAE={m['mae']:.3f} ({imp['mae_improvement_pct']:+.1f}%), "
            f"sMAPE={m['smape']:.2f}%, WAPE={m['wape']:.2f}%"
        )


if __name__ == "__main__":
    main()

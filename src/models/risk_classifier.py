"""XGBoost late-delivery risk classifier, SHAP explainability, and edge delay calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from src import config

TARGET_COLUMN: str = "late_delivery_risk"

CATEGORICAL_FEATURES: list[str] = [
    "shipping_mode",
    "market",
    "order_region",
]

NUMERIC_FEATURES: list[str] = [
    "days_for_shipment_scheduled",
    "route_delay_rate",
    "order_month",
    "order_day_of_week",
    "order_item_quantity",
]

FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Target-leaking post-shipment columns MUST NEVER be included in FEATURE_COLUMNS:
# `days_for_shipping_real` (days_real), `lead_time_delta`, `delivery_status`, and
# `shipping_date` are only observed after fulfillment and directly determine the target.
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "days_for_shipping_real",
        "days_real",
        "lead_time_delta",
        "delivery_status",
        "shipping_date",
        "late_delivery_risk",
    }
)

assert not (set(FEATURE_COLUMNS) & FORBIDDEN_LEAKAGE_COLUMNS), (
    "Target-leaking columns detected in FEATURE_COLUMNS!"
)


def prepare_features(orders: pd.DataFrame) -> pd.DataFrame:
    """Derive model-ready order-level features without post-shipment target leakage.

    Args:
        orders: Cleaned order-level DataFrame (from ``orders_clean.parquet``).

    Returns:
        DataFrame containing strictly the pre-shipment ``FEATURE_COLUMNS``.
    """
    required = {
        "order_date",
        "shipping_mode",
        "market",
        "order_region",
        "days_for_shipment_scheduled",
        "route_delay_rate",
        "order_item_quantity",
    }
    missing = sorted(required - set(orders.columns))
    if missing:
        raise ValueError(f"Missing required column(s) for risk features: {', '.join(missing)}")

    order_dt = pd.to_datetime(orders["order_date"]).dt
    features = pd.DataFrame(
        {
            "shipping_mode": orders["shipping_mode"].astype(str),
            "market": orders["market"].astype(str),
            "order_region": orders["order_region"].astype(str),
            "days_for_shipment_scheduled": pd.to_numeric(
                orders["days_for_shipment_scheduled"], errors="coerce"
            ).astype(np.float64),
            "route_delay_rate": pd.to_numeric(
                orders["route_delay_rate"], errors="coerce"
            ).astype(np.float64),
            "order_month": order_dt.month.astype("int64"),
            "order_day_of_week": order_dt.day_of_week.astype("int64"),
            "order_item_quantity": pd.to_numeric(
                orders["order_item_quantity"], errors="coerce"
            ).astype(np.float64),
        },
        index=orders.index,
    )
    assert not (set(features.columns) & FORBIDDEN_LEAKAGE_COLUMNS)
    return features[FEATURE_COLUMNS]


def chronological_split(
    df: pd.DataFrame,
    test_fraction: float = config.TEST_FRACTION,
    date_col: str = "order_date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split orders chronologically without shuffling, asserting strict time separation.

    Args:
        df: Order-level DataFrame containing ``date_col``.
        test_fraction: Final fraction of timeline reserved for validation.
        date_col: Timestamp column name.

    Returns:
        Tuple of ``(train_df, val_df)`` with ``max(train_date) < min(val_date)``.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}.")

    ordered = df.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    unique_ts = np.sort(ordered[date_col].unique())
    if len(unique_ts) < 2:
        raise ValueError("Need at least 2 distinct timestamps for chronological split.")

    cutoff = ordered[date_col].quantile(1.0 - test_fraction)
    train_df = ordered[ordered[date_col] <= cutoff].copy()
    val_df = ordered[ordered[date_col] > cutoff].copy()

    if train_df.empty or val_df.empty:
        split_idx = max(1, min(len(unique_ts) - 1, int(len(unique_ts) * (1.0 - test_fraction))))
        cutoff = unique_ts[split_idx - 1]
        train_df = ordered[ordered[date_col] <= cutoff].copy()
        val_df = ordered[ordered[date_col] > cutoff].copy()

    assert train_df[date_col].max() < val_df[date_col].min(), (
        f"Chronological split violated: max(train)={train_df[date_col].max()} "
        f">= min(val)={val_df[date_col].min()}"
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def _encode_categoricals(
    features_df: pd.DataFrame,
    category_levels: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Apply consistent pandas Categorical dtypes for XGBoost hist categorical splits."""
    X = features_df.copy()
    levels: dict[str, list[str]] = {} if category_levels is None else dict(category_levels)

    for col in CATEGORICAL_FEATURES:
        vals = X[col].astype(str)
        if col not in levels:
            levels[col] = sorted(vals.unique().tolist())
        known = vals.where(vals.isin(levels[col]), other=pd.NA)
        X[col] = pd.Categorical(known, categories=levels[col])
    return X, levels


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, F1, confusion matrix, and probability calibration stats."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    y_hat = (y_p >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_t)) >= 2
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both_classes else 0.0
    pr_auc = float(average_precision_score(y_t, y_p)) if has_both_classes else 0.0
    f1 = float(f1_score(y_t, y_hat, zero_division=0))
    cm = confusion_matrix(y_t, y_hat, labels=[0, 1]).tolist()

    brier = float(brier_score_loss(y_t, y_p))
    prob_true, prob_pred = calibration_curve(y_t, y_p, n_bins=n_bins, strategy="uniform")

    # Compute Expected Calibration Error (ECE) across uniform bins
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        if high == 1.0:
            mask = (y_p >= low) & (y_p <= high)
        else:
            mask = (y_p >= low) & (y_p < high)
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "confusion_matrix": cm,
        "calibration": {
            "brier_score": brier,
            "ece": float(ece),
            "mean_predicted_prob": float(np.mean(y_p)),
            "empirical_positive_rate": float(np.mean(y_t)),
            "prob_true_bins": [float(v) for v in prob_true],
            "prob_pred_bins": [float(v) for v in prob_pred],
        },
    }


def _save_shap_summary(
    model: xgb.XGBClassifier,
    X_val: pd.DataFrame,
    output_path: Path,
    max_samples: int = 1000,
) -> Path:
    """Compute SHAP values on a validation sample and save summary plot."""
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


def build_edge_delay_params(
    orders_all: pd.DataFrame,
    val_df: pd.DataFrame,
    val_probs: np.ndarray,
    all_probs: np.ndarray,
) -> dict[str, dict[str, dict[str, float]]]:
    """Construct ``edge_delay_params.json`` structure per ``(market, shipping_mode)``.

    Uses out-of-sample validation predicted ``P(late)`` where available for a
    ``(market, shipping_mode)`` pair, falling back to full-dataset model
    predictions when a market is absent from the validation time window (e.g.,
    ``Africa`` and ``USCA`` in DataCo). Empirical ``mean_delay_days`` and
    ``std_delay_days`` are computed from ``lead_time_delta`` on late orders
    (``late_delivery_risk == 1``).

    Args:
        orders_all: Complete cleaned order-level DataFrame.
        val_df: Chronological validation DataFrame.
        val_probs: Model predicted probabilities aligned to ``val_df``.
        all_probs: Model predicted probabilities aligned to ``orders_all``.

    Returns:
        Nested dictionary ``{market: {shipping_mode: {p_late, mean_delay_days, std_delay_days}}}``.
    """
    val_pred_df = pd.DataFrame(
        {
            "market": val_df["market"].astype(str).values,
            "shipping_mode": val_df["shipping_mode"].astype(str).values,
            "p_late": np.asarray(val_probs, dtype=np.float64),
        }
    )
    all_pred_df = pd.DataFrame(
        {
            "market": orders_all["market"].astype(str).values,
            "shipping_mode": orders_all["shipping_mode"].astype(str).values,
            "p_late": np.asarray(all_probs, dtype=np.float64),
        }
    )

    late_orders = orders_all[orders_all[TARGET_COLUMN] == 1].copy()
    late_orders["market"] = late_orders["market"].astype(str)
    late_orders["shipping_mode"] = late_orders["shipping_mode"].astype(str)

    global_late_mean = (
        float(late_orders["lead_time_delta"].mean()) if not late_orders.empty else 0.0
    )
    global_late_std = (
        float(late_orders["lead_time_delta"].std(ddof=1))
        if len(late_orders) > 1
        else 0.0
    )

    markets = sorted(set(config.MARKETS) | set(orders_all["market"].astype(str).unique()))
    modes = list(config.SHIPPING_MODES)
    for m_extra in orders_all["shipping_mode"].astype(str).unique():
        if m_extra not in modes:
            modes.append(m_extra)

    edge_params: dict[str, dict[str, dict[str, float]]] = {}
    for market in markets:
        edge_params[market] = {}
        for mode in modes:
            val_slice = val_pred_df[
                (val_pred_df["market"] == market)
                & (val_pred_df["shipping_mode"] == mode)
            ]
            if not val_slice.empty:
                p_late = float(val_slice["p_late"].mean())
            else:
                all_slice = all_pred_df[
                    (all_pred_df["market"] == market)
                    & (all_pred_df["shipping_mode"] == mode)
                ]
                if not all_slice.empty:
                    p_late = float(all_slice["p_late"].mean())
                else:
                    mode_slice = all_pred_df[all_pred_df["shipping_mode"] == mode]
                    p_late = (
                        float(mode_slice["p_late"].mean())
                        if not mode_slice.empty
                        else float(all_pred_df["p_late"].mean())
                    )

            late_slice = late_orders[
                (late_orders["market"] == market)
                & (late_orders["shipping_mode"] == mode)
            ]
            if late_slice.empty:
                late_slice = late_orders[late_orders["shipping_mode"] == mode]

            if not late_slice.empty:
                mean_delay = float(late_slice["lead_time_delta"].mean())
                std_delay = (
                    float(late_slice["lead_time_delta"].std(ddof=1))
                    if len(late_slice) > 1
                    else 0.0
                )
            else:
                mean_delay = global_late_mean
                std_delay = global_late_std

            if np.isnan(std_delay):
                std_delay = 0.0

            edge_params[market][mode] = {
                "p_late": float(np.clip(p_late, 0.0, 1.0)),
                "mean_delay_days": max(0.0, float(mean_delay)),
                "std_delay_days": max(0.0, float(std_delay)),
            }

    return edge_params


def get_edge_delay(
    market: str,
    shipping_mode: str,
    extra_delay_days: float = 0,
    params: dict[str, dict[str, dict[str, float]]] | None = None,
    params_path: str | Path | None = None,
) -> dict[str, float]:
    """Return delay distribution parameters for a ``(market, shipping_mode)`` edge.

    Args:
        market: Market name (e.g., ``"Europe"``).
        shipping_mode: Shipping tier (e.g., ``"Standard Class"``).
        extra_delay_days: Optional deterministic scenario delay added to
            ``mean_delay_days`` (e.g., ``Scenario.standard_class_delay_days``).
        params: Optional preloaded ``edge_delay_params`` dict to avoid disk reads.
        params_path: Optional override path for ``edge_delay_params.json``.

    Returns:
        Dictionary with keys ``p_late``, ``mean_delay_days``, ``std_delay_days``.
    """
    if params is None:
        json_path = (
            Path(params_path)
            if params_path is not None
            else config.OUTPUTS_DIR / "edge_delay_params.json"
        )
        if not json_path.is_file():
            raise FileNotFoundError(
                f"Edge delay parameters not found at '{json_path}'. "
                "Run `python -m src.models.risk_classifier` first."
            )
        with json_path.open("r", encoding="utf-8") as fh:
            params = json.load(fh)

    if market not in params:
        raise KeyError(f"Unknown market {market!r} in edge_delay_params.")
    if shipping_mode not in params[market]:
        raise KeyError(
            f"Unknown shipping_mode {shipping_mode!r} for market {market!r} in edge_delay_params."
        )

    entry = params[market][shipping_mode]
    return {
        "p_late": float(entry["p_late"]),
        "mean_delay_days": max(0.0, float(entry["mean_delay_days"]) + float(extra_delay_days)),
        "std_delay_days": float(entry["std_delay_days"]),
    }


def train_all(
    orders_path: str | Path | None = None,
    models_dir: str | Path | None = None,
    outputs_dir: str | Path | None = None,
    xgb_params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, float]]]]:
    """Train XGBoost late-delivery risk classifier, explain, and persist artifacts.

    Args:
        orders_path: Optional path to ``orders_clean.parquet``.
        models_dir: Optional directory for ``risk_xgb.joblib`` and ``risk_metrics.json``.
        outputs_dir: Optional directory for ``edge_delay_params.json`` and ``shap_risk.png``.
        xgb_params: Optional XGBoost hyperparameter overrides.

    Returns:
        Tuple of ``(metrics_report, edge_delay_params)``.
    """
    in_path = (
        Path(orders_path)
        if orders_path is not None
        else config.PROCESSED_DIR / "orders_clean.parquet"
    )
    if not in_path.is_file():
        raise FileNotFoundError(
            f"Cleaned orders Parquet not found at '{in_path}'. "
            "Run `python -m src.data.features` first."
        )

    m_dir = Path(models_dir) if models_dir is not None else config.MODELS_DIR
    o_dir = Path(outputs_dir) if outputs_dir is not None else config.OUTPUTS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)
    o_dir.mkdir(parents=True, exist_ok=True)

    orders_df = pd.read_parquet(in_path)
    orders_df["order_date"] = pd.to_datetime(orders_df["order_date"])

    train_df, val_df = chronological_split(orders_df, test_fraction=config.TEST_FRACTION)

    X_train_raw = prepare_features(train_df)
    X_val_raw = prepare_features(val_df)
    X_all_raw = prepare_features(orders_df)

    X_train, cat_levels = _encode_categoricals(X_train_raw)
    X_val, _ = _encode_categoricals(X_val_raw, cat_levels)
    X_all, _ = _encode_categoricals(X_all_raw, cat_levels)

    y_train = train_df[TARGET_COLUMN].astype(np.int64)
    y_val = val_df[TARGET_COLUMN].astype(np.int64)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    params = dict(config.XGB_DEFAULT_PARAMS if xgb_params is None else xgb_params)
    params["scale_pos_weight"] = scale_pos_weight
    params["enable_categorical"] = True
    params.setdefault("eval_metric", "logloss")

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    all_probs = model.predict_proba(X_all)[:, 1]

    metrics = compute_classification_metrics(y_val, val_probs)
    metrics_report: dict[str, Any] = {
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "train_date_range": [
            str(train_df["order_date"].min()),
            str(train_df["order_date"].max()),
        ],
        "val_date_range": [
            str(val_df["order_date"].min()),
            str(val_df["order_date"].max()),
        ],
        "scale_pos_weight": scale_pos_weight,
        "feature_columns": FEATURE_COLUMNS,
        **metrics,
    }

    _save_shap_summary(model, X_val, o_dir / "shap_risk.png")

    bundle = {
        "model": model,
        "feature_cols": FEATURE_COLUMNS,
        "categorical_cols": CATEGORICAL_FEATURES,
        "category_levels": cat_levels,
        "scale_pos_weight": scale_pos_weight,
    }
    joblib.dump(bundle, m_dir / "risk_xgb.joblib")

    edge_params = build_edge_delay_params(orders_df, val_df, val_probs, all_probs)
    with (o_dir / "edge_delay_params.json").open("w", encoding="utf-8") as fh:
        json.dump(edge_params, fh, indent=2)

    with (m_dir / "risk_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics_report, fh, indent=2)

    return metrics_report, edge_params


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ``python -m src.models.risk_classifier``."""
    parser = argparse.ArgumentParser(
        description="Train XGBoost late-delivery risk classifier and export edge delay params."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Optional path to orders_clean.parquet.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training risk classifier and saving edge delay parameters."""
    args = _parse_args()
    metrics, edge_params = train_all(orders_path=args.input_path)
    cal = metrics["calibration"]
    print(
        f"Saved risk_xgb.joblib & edge_delay_params.json ({len(edge_params)} markets).\n"
        f"ROC-AUC={metrics['roc_auc']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, "
        f"F1={metrics['f1']:.4f}, Brier={cal['brier_score']:.4f}, ECE={cal['ece']:.4f}\n"
        f"Confusion Matrix: {metrics['confusion_matrix']}"
    )


if __name__ == "__main__":
    main()

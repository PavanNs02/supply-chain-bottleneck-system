# Supply Chain Bottleneck System

End-to-end demand forecasting, late-delivery risk classification, calibrated multi-echelon discrete-event simulation, and interactive bottleneck analytics built on the DataCo Smart Supply Chain dataset.

## Architecture

```mermaid
flowchart LR
    RAW["DataCo CSV (data/raw/)"] --> LOADER["src/data/loader.py<br/>Schema + Cleaning"]
    LOADER --> FEAT["src/data/features.py<br/>Lags, Rolling, Route Delay"]
    FEAT --> DD["processed/daily_demand.parquet"]
    FEAT --> OC["processed/orders_clean.parquet"]
    DD --> LGBM["src/models/demand_forecaster.py<br/>LightGBM (7, 14, 30d)"]
    OC --> XGB["src/models/risk_classifier.py<br/>XGBoost + SHAP"]
    LGBM --> FCST["outputs/demand_forecast.parquet"]
    XGB --> EDGE["outputs/edge_delay_params.json"]
    FCST --> SIM["src/simulation/engine.py<br/>SimPy + NetworkX"]
    EDGE --> SIM
    SIM --> MET["src/simulation/metrics.py<br/>Utilization rho + BWR"]
    MET --> LOGS["outputs/simulation_log.parquet<br/>outputs/node_metrics.json"]
    FCST --> APP["src/dashboard/app.py<br/>Streamlit 3-Tab UI"]
    LOGS --> APP
```

## Project Structure

```text
supply-chain-bottleneck-system/
├── data/
│   ├── raw/                        # Raw CSV input (gitignored; keep .gitkeep)
│   ├── processed/                  # Cleaned & feature-engineered Parquet tables
│   └── outputs/                    # Model predictions, SHAP plots, simulation logs, metrics
├── models_saved/                   # Serialized LightGBM/XGBoost bundles & metrics JSON
├── notebooks/
│   ├── 01_eda_dataco.ipynb
│   └── 02_model_experiments.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, constants, model defaults, Scenario config
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py
│   │   └── features.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── demand_forecaster.py
│   │   └── risk_classifier.py
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── network_graph.py
│   │   ├── engine.py
│   │   └── metrics.py
│   └── dashboard/
│       ├── __init__.py
│       ├── helpers.py
│       └── app.py
├── tests/
│   ├── fixtures/
│   ├── test_data.py
│   ├── test_demand_forecaster.py
│   ├── test_risk_classifier.py
│   ├── test_simulation.py
│   ├── test_dashboard.py
│   └── test_pipeline.py
├── run_pipeline.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Place the raw CSV files in `data/raw/` (all three are gitignored):

| Raw File (`data/raw/`) | Role in Pipeline |
| :--- | :--- |
| `DataCoSupplyChainDataset.csv` | Primary order-level and shipping dataset (180,519 rows, 53 columns) used for demand forecasting, late-delivery risk modeling, and simulation calibration. |
| `DescriptionDataCoSupplyChain.csv` | Data dictionary (52 `FIELDS` / `DESCRIPTION` rows) used to audit schema completeness in `validate_schema()`, document EDA, and power the dashboard's searchable **Data Dictionary** tab and field tooltips. |
| `tokenized_access_logs.csv` | Storefront clickstream logs (469,977 raw / 466,728 deduplicated events) parsed by `load_access_logs()` into strictly lagged category-level page-view and unique-IP features (`has_web_data`, `web_*`) in `daily_demand.parquet`, gated by `USE_WEB_TRAFFIC`. |

## How to Run

### Full Pipeline (Recommended)
Runs data preparation, multi-horizon demand forecasting, late-delivery risk modeling, and baseline discrete-event simulation sequentially with per-stage timing:

```bash
python run_pipeline.py
```

Optional flags: `--cv-splits 3` (default), `--sim-days 90`, `--skip-data`, `--raw-path <path>`.

### Individual Stages & Dashboard

```bash
# 1. Clean raw orders & engineer features
python -m src.data.features

# 2. Train 7/14/30-day LightGBM demand forecasters + SHAP summary
python -m src.models.demand_forecaster --cv-splits 3

# 3. Train XGBoost late-delivery risk classifier + export edge_delay_params.json
python -m src.models.risk_classifier

# 4. Run 90-day baseline SimPy simulation (supports --demand-multiplier, --target-market, etc.)
python -m src.simulation.engine

# 5. Launch interactive Streamlit dashboard
streamlit run src/dashboard/app.py

# 6. Run test suite
pytest -v
```

## Data Contracts

All pipeline stages exchange typed Parquet and JSON artifacts under `data/processed/` and `data/outputs/`.

### 1. `data/processed/daily_demand.parquet`
Daily aggregated order demand and time-series features per `(date, market, category)` slice.

| Column | Type | Description |
| :--- | :--- | :--- |
| `date` | `datetime64[ns]` | Order date (daily granularity) |
| `market` | `string` | Regional market (`Africa`, `Europe`, `LATAM`, `Pacific Asia`, `USCA`) |
| `category` | `string` | Product category name |
| `orders` | `int64` | Total daily order count for the `(date, market, category)` tuple |
| Engineered features | `float64` / `int64` | Calendar (`day_of_week`, `month`, `quarter`, `dow_sin`/`cos`, `month_sin`/`cos`, `quarter_sin`/`cos`), lags (`lag_7`, `lag_14`, `lag_28`), shifted rolling stats (`rolling_mean_7`, `rolling_std_7`, `rolling_mean_30`, `rolling_std_30`), plus strictly prior-day category web traffic features (`web_page_views_lag1`, `web_unique_ips_lag1`, `web_page_views_roll7`/`30`, `web_unique_ips_roll7`/`30`, `has_web_data`) when access logs are present |

### 2. `data/processed/orders_clean.parquet`
Cleaned order-level table used for delivery-risk modeling and edge delay calibration (all column names standardized to `snake_case`).

| Column | Type | Description |
| :--- | :--- | :--- |
| `lead_time_delta` | `float64` / `int64` | Difference between actual shipping days and scheduled shipping days (`days_for_shipping_real - days_for_shipment_scheduled`) |
| `shipping_mode` | `string` | Order shipping tier (`Standard Class`, `First Class`, `Second Class`, `Same Day`) |
| `late_delivery_risk` | `int64` | Binary target indicator (`1` = late delivery, `0` = on time) |
| Order & route features | mixed | Cleaned order timestamps (`order_date`, `shipping_date`), `market`, `category_name`, `order_region`, `shipping_mode_encoded`, `route_delay_rate`, `route_prior_orders` |

### 3. `data/outputs/demand_forecast.parquet`
Multi-horizon out-of-sample demand predictions generated by `demand_forecaster.py` (alongside `models_saved/demand_h{h}.joblib`, `models_saved/demand_metrics.json`, and `data/outputs/shap_demand.png`).

| Column | Type | Description |
| :--- | :--- | :--- |
| `date` | `datetime64[ns]` | Target forecast date (`t + horizon`) |
| `market` | `string` | Regional market |
| `category` | `string` | Product category name |
| `horizon` | `int64` | Forecast horizon in days (`7`, `14`, or `30`) |
| `y_pred` | `float64` | Predicted daily order volume |
| `y_true` | `float64` | Actual daily order volume on the target date |

### 4. `data/outputs/edge_delay_params.json`
Empirical shipping-edge delay distributions parameterized by market and shipping mode for the network simulation.

```json
{
  "<market>": {
    "<shipping_mode>": {
      "p_late": 0.57,
      "mean_delay_days": 1.85,
      "std_delay_days": 0.92
    }
  }
}
```

- `p_late` (`float`): Predicted probability of delayed delivery on the `(market, shipping_mode)` edge.
- `mean_delay_days` (`float`): Empirical mean positive delay in days when a shipment is late.
- `std_delay_days` (`float`): Empirical standard deviation of delay in days when a shipment is late.

### 5. `data/outputs/simulation_log.parquet` and `data/outputs/node_metrics.json`
Outputs produced by the SimPy discrete-event supply chain simulation (`engine.py` and `metrics.py`).

- **`data/outputs/simulation_log.parquet`**: Event-level simulation trace (`time`, `day`, `node`, `market`, `echelon`, `event_type`, `qty`, `queue_length`, `inventory`, `backlog`, `wait_days`) across `SIM_DAYS`.
- **`data/outputs/node_metrics.json`**: Per-node bottleneck summary keyed by node identifier, including `utilization` ($\rho_i = \lambda_i / \mu_i$, flagged as `Critical Bottleneck` when $\rho_i > 0.85$) and `BWR` (Bullwhip Ratio).

## Results Summary

### Demand Forecasting (LightGBM, Chronological 80/20 Split)

| Horizon | LGBM RMSE | Naive RMSE | RMSE vs. Naive | LGBM MAE | Naive MAE | MAE vs. Naive | LGBM sMAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7 days | 8.879 | 9.687 | +8.3% | 3.679 | 4.129 | +10.9% | 132.09% |
| 14 days | 10.291 | 10.363 | +0.7% | 4.180 | 4.406 | +5.1% | 135.80% |
| 30 days | 12.601 | 12.364 | -1.9% | 5.146 | 5.172 | +0.5% | 126.57% |

### Clickstream Feasibility & Web-Traffic Ablation (`tokenized_access_logs.csv`)

- **Feasibility Result (`PASS`)**: Access logs span `2017-09-01` to `2018-01-31` (**153 overlapping days** with DataCo orders); **32 of 33** log categories map explicitly to DataCo `Category Name` (`31` exact case-insensitive matches + `indoor outdoor games` → `Indoor/Outdoor Games`; `featured shops` unmatched; `Department` and `Product` have 0 direct `Category Name` matches). Logs lack Market/region, so features are Category-level only. Continuous-calendar pooled Pearson correlations (`page_views(t-lag)` vs. `orders(t)`) across 26 active overlap categories: `lag 0d = 0.2236`, `lag 1d = 0.2262`, `lag 3d = 0.2384`, `lag 7d = 0.2409`.
- **Ablation Result (`data/outputs/web_traffic_ablation.json`)**: Because access logs begin `2017-09-01` (9 months after the global 80/20 chronological training cutoffs of `2016-11-24`–`2016-12-15`), `train_has_web_rows = 0` on the global split and LightGBM validation RMSE is unchanged (`delta_rmse = 0.0000` at 7d/14d/30d; WAPE = `39.88%` / `45.19%` / `54.43%`). Per the ablation rule, `USE_WEB_TRAFFIC` is set to **`False`** in `src/config.py`.

### Late-Delivery Risk Classification (XGBoost, Chronological 80/20 Split)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| ROC-AUC | 0.7230 | 144,416 train / 36,103 validation orders |
| PR-AUC | 0.7901 | `scale_pos_weight = 0.8224` |
| F1 Score | 0.6616 | Threshold `0.50` |
| Brier Score / ECE | 0.2019 / 0.0467 | Mean pred `0.5255` vs. empirical positive rate `0.5465` |

### Simulation Bottlenecks & Bullwhip Ratio (90-Day Horizon)

| Scenario | Peak Node | Peak $\rho$ | Status | Overall BWR |
| :--- | :--- | :---: | :--- | :---: |
| Baseline (`Scenario()`) | `Warehouse_LATAM` | 0.587 | `green` (Healthy) | 8.64 |
| LATAM Stress Test (+80% demand, -30% throughput, +2d Standard Class) | `Warehouse_LATAM` | 1.508 | `red` (Critical Bottleneck) | 2.27 |

## Limitations

- **Calibrated Simulation, Not Factory Telemetry**: The SimPy network uses capacities, `(s, S)` inventory bounds, and lognormal supplier lead times calibrated from `src/config.py` and DataCo order-level delay parameters—not live WMS/ERP or observed factory telemetry.
- **Heterogeneous Market Timelines in DataCo**: Individual markets in `DataCoSupplyChainDataset.csv` span different historical windows (e.g., `Africa` and `USCA` end in January 2017, whereas `Pacific Asia` runs through January 2018). Consequently, global order-level validation covers `Europe`, `LATAM`, and `Pacific Asia`, and `edge_delay_params.json` falls back to full-dataset model probabilities for `Africa` and `USCA`.
- **Zero-Inflated Daily sMAPE**: Many `(market, category)` slices contain frequent zero-order days where small positive LightGBM predictions yield 200% element-wise sMAPE against exact-zero naive persistence, even when RMSE and MAE improve substantially.
- **Order-Date Historical Aggregation**: `route_delay_rate` aggregates `late_delivery_risk` strictly prior to `order_date` (`< t`), which prevents future order-date leakage in tabular splits but assumes prior orders' delivery outcomes are observable before `shipping_date` completes.

## Team Module Ownership

| Module / Directory | Responsibility |
| :--- | :--- |
| `src/config.py`, `run_pipeline.py` | Shared configuration, data contracts, `Scenario` schema, end-to-end orchestration |
| `src/data/` (`loader.py`, `features.py`) | Raw DataCo ingestion, schema validation, cleaning, leakage-free lag/rolling/route features |
| `src/models/` (`demand_forecaster.py`, `risk_classifier.py`) | Multi-horizon LightGBM forecasting, XGBoost risk classification, SHAP & `edge_delay_params.json` |
| `src/simulation/` (`network_graph.py`, `engine.py`, `metrics.py`) | 3-echelon NetworkX topology, SimPy discrete-event engine, utilization $\rho$ & Bullwhip Ratio |
| `src/dashboard/` (`helpers.py`, `app.py`) | Streamlit 4-tab analytics UI (including Data Dictionary), Plotly visuals, and What-If stress simulator |

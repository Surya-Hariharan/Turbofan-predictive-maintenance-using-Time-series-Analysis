# Turbofan Predictive Maintenance — Time Series Analysis

> **Remaining Useful Life (RUL) forecasting** for NASA CMAPSS turbofan engines using a multi-stage time-series analysis and deep learning pipeline.

---

## Table of Contents

- [Overview](#overview)
- [Project Architecture](#project-architecture)
- [Dataset](#dataset)
- [Environment Setup](#environment-setup)
- [Configuration](#configuration)
- [Pipeline Stages](#pipeline-stages)
- [Module Reference](#module-reference)
- [Models](#models)
- [Running the Project](#running-the-project)
- [Outputs](#outputs)
- [License](#license)

---

## Overview

This project implements a rigorous, multi-stage pipeline for **predictive maintenance** of aircraft turbofan engines. It is built around the [NASA CMAPSS dataset](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository) and covers the full ML lifecycle:

| Stage | Description |
|-------|-------------|
| **Part 1** | Data ingestion & split (train / val / test) |
| **Part 2** | Pre-processing, stationarity diagnostics, ACF/PACF, structural breaks |
| **Part 3** | Feature engineering, Health Index construction, GARCH / SARIMAX / Kalman modelling |
| **Part 4** | Deep learning RUL regression (LSTM, CNN-LSTM) + transfer learning across sub-datasets |
| **Part 5** | Evaluation — NASA asymmetric score, RMSE, residual analysis |

---

## Project Architecture

```
.
├── configs/                    # YAML configuration files
│   ├── data_config.yaml        # Dataset paths, pre-processing & stationarity params
│   ├── model_config.yaml       # Model hyperparameters
│   └── training_config.yaml    # Training schedule (epochs, lr, etc.)
│
├── data/                       # Dataset root (contents git-ignored)
│   ├── raw/                    # Raw CMAPSS .txt files (train_FD00*.txt, …)
│   ├── processed/              # Pre-processed CSVs produced by Part 2
│   └── scalers/                # Fitted StandardScaler .pkl files
│
├── experiments/                # All run artefacts (git-ignored)
│   └── part2_diagnostics/      # Stationarity tables, ACF/PACF + break plots
│
├── model/                      # KGAT graph model definitions & training scripts
│   ├── kgat.py
│   ├── layers.py
│   ├── loader.py
│   ├── train.py
│   ├── evaluate.py
│   └── recommend.py
│
├── models/                     # Saved model weights (git-ignored, stubs kept)
│   ├── lstm/
│   ├── garch/
│   ├── kalman/
│   └── sarimax/
│
├── scripts/                    # CLI pipeline runners
│   ├── run_part2_pipeline.py   # Main Part 2 orchestrator
│   ├── run_kgat_pipeline.py    # KGAT training/evaluation runner
│   ├── preprocess.py           # Standalone preprocessing helper
│   ├── split_data.py           # Train/val/test split utility
│   └── build_kg.py             # Knowledge graph construction for KGAT
│
├── src/                        # Core library
│   ├── analysis/               # Time-series diagnostic modules
│   │   ├── stationarity.py     # ADF, KPSS, PP tests + ARCH-LM
│   │   ├── acf_pacf.py         # ACF/PACF, Ljung-Box, periodogram
│   │   └── structural_breaks.py# CUSUM + Bai-Perron detection
│   │
│   ├── data/                   # Data I/O and preprocessing
│   │   ├── ingestion.py        # CMAPSS loader (load_cmapss)
│   │   ├── preprocessing.py    # Sensor removal, imputation, scaling, RUL
│   │   ├── windowing.py        # Sliding window sequence builder
│   │   ├── augmentation.py     # Time-series augmentation helpers
│   │   ├── verify_data.py      # Sanity checks on loaded data
│   │   └── kgat_loader.py      # Knowledge graph data loader
│   │
│   ├── features/               # Feature engineering
│   │   ├── health_index.py     # PCA-based Health Index construction
│   │   ├── feature_engineering.py
│   │   └── scaling.py
│   │
│   ├── models/                 # Model definitions
│   │   ├── deep_learning/
│   │   │   ├── lstm_model.py   # Vanilla LSTM for RUL regression
│   │   │   ├── cnn_lstm_model.py
│   │   │   └── trainer.py      # PyTorch training loop
│   │   ├── tsa/
│   │   │   ├── garch_model.py  # GARCH(p,q) volatility model
│   │   │   └── sarimax_model.py
│   │   ├── kalman/
│   │   │   └── kalman_filter.py
│   │   └── transfer_learning/
│   │       ├── pretrain.py
│   │       └── finetune.py
│   │
│   ├── evaluation/             # Metrics & analysis
│   │   ├── metrics.py          # RMSE, MAE wrappers
│   │   ├── nasa_score.py       # Asymmetric NASA scoring function
│   │   ├── stationarity_tests.py
│   │   ├── structural_breaks.py
│   │   ├── residual_analysis.py
│   │   └── acf_pacf_analysis.py
│   │
│   ├── pipeline/               # High-level pipeline orchestrators
│   │   ├── train_pipeline.py
│   │   ├── inference_pipeline.py
│   │   └── evaluate_pipeline.py
│   │
│   ├── api/                    # (Planned) FastAPI inference server
│   │   ├── main.py
│   │   ├── routes.py
│   │   ├── schema.py
│   │   └── utils.py
│   │
│   └── dashboard/              # (Planned) Plotly Dash monitoring dashboard
│       ├── app.py
│       └── utils.py
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── LICENSE
```

---

## Dataset

The project uses the **CMAPSS** (Commercial Modular Aero-Propulsion System Simulation) dataset published by NASA.

| Sub-dataset | Operating conditions | Fault modes | Train engines |
|-------------|----------------------|-------------|---------------|
| FD001       | 1                    | 1           | 100           |
| FD002       | 6                    | 1           | 260           |
| FD003       | 1                    | 2           | 100           |
| FD004       | 6                    | 2           | 249           |

**Download:** [NASA Prognostics Center Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)  
Place the extracted `.txt` files inside `data/raw/` or `data/raw/CMaps/`.

---

## Environment Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/Turbofan-predictive-maintenance-using-Time-series-Analysis.git
cd Turbofan-predictive-maintenance-using-Time-series-Analysis
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### Key dependencies

| Package | Purpose |
|---------|---------|
| `torch` | LSTM / CNN-LSTM deep learning models |
| `statsmodels` | ADF, KPSS, SARIMAX, ARIMA |
| `arch` | Phillips-Perron, GARCH |
| `pmdarima` | Auto-ARIMA order selection |
| `ruptures` | Structural break detection (PELT / Bai-Perron) |
| `scikit-learn` | K-Means, PCA, scalers |
| `shap` | Model explainability |
| `mlflow` | Experiment tracking |
| `joblib` | Scaler/model persistence |

---

## Configuration

All pipeline behaviour is driven by YAML files in `configs/`:

| File | Key sections |
|------|-------------|
| `data_config.yaml` | Dataset names, paths, pre-processing params, stationarity test settings, ACF/PACF config, structural break options, column schema |
| `model_config.yaml` | LSTM/CNN-LSTM layer sizes, GARCH orders, SARIMAX orders |
| `training_config.yaml` | Epochs, learning rate, batch size, early stopping |

---

## Pipeline Stages

### Part 2 — Pre-processing & Stationarity Diagnostics

The main orchestrator for this stage is `scripts/run_part2_pipeline.py`.

**Steps executed:**

1. **Constant sensor removal** — drops sensors with std < 0.01 (7 sensors for FD001)
2. **Missing value treatment** — linear interpolation (max gap = 5 cycles), then forward-fill
3. **Operating regime segmentation** — K-Means (k=6) on operational settings for FD002/FD004
4. **Normalisation** — per-regime StandardScaler (multi-regime) or global scaler (single-regime); scalers saved to `data/scalers/`
5. **RUL label construction** — piecewise-linear RUL, clipped at 125 cycles
6. **Health Index** — PCA (1 component) across retained sensors; sign-corrected to be negatively correlated with RUL
7. **Stationarity battery** — ADF + KPSS + Phillips-Perron on HI and all retained sensors
8. **ACF / PACF diagnostics** — plots for HI + top-4 sensors; Ljung-Box on ARIMA(1,1,1) residuals; periodogram
9. **Structural break detection** — CUSUM (on ARIMA residuals) + Bai-Perron (PELT)
10. **ARCH-LM test** — heteroskedasticity detection on ARIMA(1,1,1) residuals

---

## Running the Project

### Part 2 pipeline

```bash
# Run for FD001 (all steps including plots)
python scripts/run_part2_pipeline.py --dataset FD001

# Run for FD002 (skip plots for speed)
python scripts/run_part2_pipeline.py --dataset FD002 --skip-plots

# All options
python scripts/run_part2_pipeline.py --help
```

**Arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | `FD001` | Sub-dataset tag: FD001 · FD002 · FD003 · FD004 |
| `--data-dir` | `data/raw` | Path to raw CMAPSS `.txt` files |
| `--max-rul` | `125` | Piecewise-linear RUL cap |
| `--n-regimes` | `6` | K-Means clusters for multi-regime datasets |
| `--skip-plots` | `False` | Skip ACF/PACF and structural break plots |

### Data splitting

```bash
python scripts/split_data.py
```

### KGAT pipeline

```bash
python scripts/run_kgat_pipeline.py
```

---

## Outputs

| Path | Contents |
|------|----------|
| `data/processed/train_FD00*_preprocessed.csv` | Cleaned, normalised, RUL-labelled training data |
| `data/scalers/scaler_FD00*.pkl` | Fitted StandardScaler(s) |
| `experiments/part2_diagnostics/stationarity_table_FD00*.csv` | ADF / KPSS / PP results for every sensor |
| `experiments/part2_diagnostics/acf_pacf_*.png` | ACF/PACF plots |
| `experiments/part2_diagnostics/cusum_*.png` | CUSUM structural break plots |
| `experiments/part2_diagnostics/structural_breaks_*.png` | Bai-Perron breakpoint plots |
| `experiments/part2_diagnostics/periodogram_*.png` | Periodogram (dominant frequency) |
| `models/lstm/` | Saved LSTM checkpoint (`.pt`) |
| `models/garch/` | Saved GARCH model (`.pkl`) |

---

## Models

### GARCH — Volatility Modelling (`src/models/tsa/garch_model.py`)
Fits a GARCH(p, q) model on ARIMA residuals to capture heteroskedastic volatility in sensor degradation signals.

### SARIMAX (`src/models/tsa/sarimax_model.py`)
Seasonal ARIMA + exogenous variables for long-range trend modelling of the Health Index.

### Kalman Filter (`src/models/kalman/kalman_filter.py`)
State-space online smoothing for noisy sensor streams.

### LSTM / CNN-LSTM (`src/models/deep_learning/`)
PyTorch sequence models trained end-to-end on sliding windows to regress RUL directly. Transfer learning supported across FD sub-datasets via `pretrain.py` / `finetune.py`.

### KGAT (`model/kgat.py`)
Knowledge Graph Attention Network for graph-structured fault propagation modelling.

---

## License

[MIT License](LICENSE)

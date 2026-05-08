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
| **Part 1** | Data ingestion, preprocessing, scaling, RUL labels |
| **Part 2** | Stationarity diagnostics (ADF/KPSS/PP), ACF/PACF, structural breaks |
| **Part 3** | Feature engineering, Health Index (PCA), feature selection |
| **Part 4** | Deep learning: BiLSTM/CNN-LSTM training + transfer learning fine-tuning |
| **Part 5** | Evaluation: NASA asymmetric loss, RMSE, MAE, residual analysis |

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
│   ├── run_all.py              # Master orchestrator (START HERE)
│   ├── train.py                # BiLSTM/CNN-LSTM training CLI
│   ├── inference.py            # Generate predictions on test split
│   ├── run_part2_pipeline.py   # Diagnostics: stationarity/ACF/PACF/breaks
│   ├── run_kgat_pipeline.py    # KGAT model training (stub)
│   ├── preprocess.py           # Standalone preprocessing helper
│   ├── split_data.py           # Train/val/test split utility
│   └── build_kg.py             # Knowledge graph construction (TODO)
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
│   │   ├── __init__.py         # Exports: mae, rmse, nasa_score, etc.
│   │   ├── metrics.py          # RMSE, MAE wrappers
│   │   ├── nasa_score.py       # Asymmetric NASA scoring function
│   │   ├── acf_pacf_analysis.py # ACF/PACF diagnostics
│   │   ├── residual_analysis.py # Residual diagnostic plots
│   │   └── model_comparison.py  # Cross-model ranking & comparison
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

### Quick Start: Master Orchestrator (Recommended)

Run the entire pipeline end-to-end with a single command:

```bash
# Complete workflow: Part 2 → train → inference → dashboard
python scripts/run_all.py --dataset FD001

# Skip expensive steps (e.g., skip Part 2 diagnostics, skip dashboard)
python scripts/run_all.py --dataset FD001 --skip-part2 --skip-dashboard

# Custom hyperparameters
python scripts/run_all.py --dataset FD001 --epochs 100 --lr 0.0005 --use-kalman

# View all options
python scripts/run_all.py --help
```

**What `run_all.py` does:**
1. **Part 2 diagnostics** — Stationarity (ADF/KPSS/PP), ACF/PACF, structural breaks
2. **Training** — BiLSTM model with train/val split
3. **Inference** — Generate predictions on test split (saved to CSV)
4. **Dashboard** — Launch Plotly Dash for visualization

### Part 2 Pipeline (Optional Standalone)

Run diagnostics independently:

```bash
# Run for FD001 (includes stationarity, ACF/PACF, structural breaks)
python scripts/run_part2_pipeline.py --dataset FD001

# Skip plots for speed
python scripts/run_part2_pipeline.py --dataset FD001 --skip-plots
```

### Preprocessing & Data Splitting

```bash
# Standalone preprocessing (load, scale, save to CSV)
python scripts/preprocess.py --dataset FD001 --use-kalman

# Data splitting utility (show train/val/test partition)
python scripts/split_data.py --dataset FD001 --train-ratio 0.7
```

### BiLSTM training

```bash
# Train on FD001 with config defaults and save checkpoint/scaler/history
python scripts/train.py --dataset FD001

# Example override
python scripts/train.py --dataset FD002 --epochs 80 --use-kalman
```

**Output artifacts:**
- `models/lstm/bilstm_FD001.pt` — Model checkpoint (state_dict)
- `models/lstm/scaler_FD001.joblib` — Fitted StandardScaler
- `models/lstm/history_FD001.json` — Training history and validation metrics

### Inference & Dashboard

**Prediction generation:**
- `src/pipeline/inference_pipeline.py` — Core inference logic
- `scripts/inference.py` — CLI wrapper; generates test predictions to CSV
- Saves to `experiments/predictions/predictions_{model}_{dataset}.csv`

**Dashboard rendering:**
- `src/dashboard/app.py` — Plotly Dash web application
- Auto-loads real predictions if CSV exists
- Falls back to synthetic data if CSV missing
- **To display real data:** Always run `scripts/inference.py` before launching dashboard

**Note:** `run_all.py` orchestrates this automatically (train → inference → dashboard).

### Transfer Learning Fine-Tuning

Fine-tune a pre-trained baseline on a different dataset:

```bash
# Integration test: Pre-train on FD001, fine-tune on FD002
python -m pytest tests/test_transfer_learning_e2e.py -v
```

This test:
1. Trains a baseline BiLSTM on FD001
2. Fine-tunes it on FD002 with partial layer freezing
3. Compares transfer learning vs. scratch training
4. Reports improvement metrics

**Note:** For production use, import `compare_transfer_vs_scratch()` from `src.models.transfer_learning.finetune`.

### Knowledge Graph (KGAT) Pipeline

```bash
# Build knowledge graph (currently a stub—TODO: implement triplet generation)
python scripts/build_kg.py --dataset FD001

# Train KGAT model (currently a stub—awaits implementation)
python scripts/run_kgat_pipeline.py --dataset FD001
```

**Status:** KG triplet generation and KGAT training are stubbed pending domain knowledge integration.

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

The project implements multiple model families:

### Deep Learning Models
- **BiLSTM** (Bidirectional LSTM) - Primary RUL forecasting model
- **CNN-LSTM** - Hybrid convolutional + recurrent architecture
- **Transfer Learning** - Pre-train on FD001, fine-tune on other datasets

### Time Series Models
- **SARIMAX** - Seasonal ARIMA with exogenous regressors
- **GARCH** - Volatility modeling for sensor uncertainty
- **Kalman Filter** - State-space denoising

### Graph Models
- **KGAT** - Knowledge Graph Attention Networks (stubbed, awaiting implementation)

---

## Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/your-username/Turbofan-predictive-maintenance-using-Time-series-Analysis
cd Turbofan-predictive-maintenance-using-Time-series-Analysis

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Setup frontend (optional, for dashboard)
cd frontend
npm install  # or: bun install
cd ..
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your settings (optional for defaults)
```

### 3. Download Data

The project expects NASA CMAPSS data in `data/raw/`. Download from:
[NASA Prognostics Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)

Extract to:
```
data/raw/
├── train_FD001.txt
├── test_FD001.txt
├── RUL_FD001.txt
└── ... (other FD00x files)
```

### 4. Run Pipeline

```bash
# Execute full pipeline (data → preprocessing → training → evaluation)
python scripts/run_all.py --dataset FD001

# Or run individual components:
python scripts/preprocess.py --dataset FD001
python scripts/train.py --config configs/training_config.yaml
python scripts/inference.py --dataset FD001
```

### 5. View Results

```bash
# Dashboard
python src/dashboard/app.py
# Open http://localhost:8050

# API Server
python -m src.api.main
# API at http://localhost:8000
```

---

## Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Services available at:
# - Dashboard: http://localhost:8050
# - API: http://localhost:8000
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed deployment instructions.

---

## Project Features

✨ **Comprehensive Pipeline**
- Multi-stage time series analysis
- Deep learning with transfer learning
- Real-time predictions and monitoring

📊 **Rich Diagnostics**
- Stationarity tests (ADF, KPSS, Phillips-Perron)
- ACF/PACF analysis
- Structural break detection (CUSUM, Bai-Perron)
- Residual analysis

🎯 **Advanced Evaluation**
- NASA asymmetric scoring function
- RMSE, MAE, R² metrics
- Model comparison and ranking
- Experiment tracking with MLflow

🔧 **Production Ready**
- FastAPI for inference
- Plotly Dash dashboard
- Docker containerization
- Comprehensive error handling

---

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Citation

If you use this project in research, please cite:

```bibtex
@software{turbofan_rul_2026,
  title={Turbofan Predictive Maintenance: Time Series Analysis and Deep Learning},
  author={Surya, HA},
  year={2026},
  url={https://github.com/your-username/Turbofan-predictive-maintenance-using-Time-series-Analysis}
}
```

---

## References

- **NASA CMAPSS Dataset**: [Saxena & Goebel (2008)](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository)
- **BiLSTM for RUL**: [Li et al. (2018)](https://doi.org/10.1109/RELIABILITY.2018.8626814)
- **Stationarity Tests**: [Phillips & Perron (1988)](https://www.jstor.org/stable/1912280)
- **Structural Breaks**: [Bai & Perron (1998)](https://doi.org/10.1111/1468-0262.00104)

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- NASA Prognostics Center of Excellence for the CMAPSS dataset
- PyTorch, TensorFlow communities for deep learning frameworks
- Statsmodels for time series analysis tools
- Plotly & Dash for visualization

---

**Maintainer**: Surya HA  
**Last Updated**: May 2026

For issues, questions, or contributions, open an issue or pull request on GitHub.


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

---

## Architecture Notes & Design Decisions

### Pipeline Orchestration

**Entry points (in order of preference):**

1. **`scripts/run_all.py`** — **Recommended for new users**
   - Single command runs: Part 2 → train → inference → dashboard
   - Handles all orchestration and error recovery
   - Supports skip flags for individual stages

2. **Individual stage scripts** — For custom workflows
   - `scripts/train.py` — BiLSTM training with model/scaler/history persistence
   - `scripts/inference.py` — Generate test predictions to CSV
   - `scripts/run_part2_pipeline.py` — Diagnostics (stationarity, ACF/PACF, breaks)

3. **`src/pipeline/train_pipeline.py`** — Programmatic API
   - `run_training_pipeline()` — End-to-end training orchestrator
   - `prepare_data()` — Deprecated; use `run_training_pipeline()` instead
   - Returns dict with metrics, model path, scaler path

### Model-Loss Alignment
- **NASALoss** (`src/models/deep_learning/trainer.py`) and **nasa_score()** (`src/evaluation/nasa_score.py`) use identical asymmetric formulas
  - Ensures training loss and evaluation metric are aligned
  - Early predictions (d < 0) penalized less; late predictions (d ≥ 0) penalized more
  - Formula: `exp(-d/13) - 1` for early; `exp(d/10) - 1` for late

### CNN-LSTM Robustness
- **MaxPool1d uses padding=1** to handle odd sequence lengths gracefully
  - window_size=29 → floor((29+2-2)/2+1) = 15 timesteps (not 14)
  - Ensures no silent data loss for non-standard window sizes

### Inference & Dashboard
- **Prediction pipeline:** `src/pipeline/inference_pipeline.py` → `scripts/inference.py`
  - Generates prediction CSVs saved to `experiments/predictions/`
  - Dashboard auto-loads real predictions if CSV exists; falls back to synthetic otherwise
  - **To show real data in dashboard:** Always run inference before launching dashboard

### Scaler Persistence
- Fitted scalers saved alongside model checkpoints (joblib format)
- Critical for consistent test-time preprocessing
- Recommendation: Always load and apply scaler before inference

### Transfer Learning

**Fine-tuning workflow:**
- Pre-train on source dataset (e.g., FD001) via `scripts/train.py`
- Load baseline checkpoint in `compare_transfer_vs_scratch()` from `src.models.transfer_learning.finetune`
- Fine-tune with partial layer freezing on target dataset (e.g., FD002)
- Compare performance vs. scratch training
- Integration test: `tests/test_transfer_learning_e2e.py`

**Design notes:**
- `src/models/transfer_learning/pretrain.py` — Baseline pre-training utilities
- `src/models/transfer_learning/finetune.py` — Fine-tuning and comparison
- `freeze_layers` parameter controls which LSTM layers remain frozen

### Stationarity & Diagnostics (Part 2)

Orchestrated by `scripts/run_part2_pipeline.py` or `run_all.py --skip-part2` to disable.

**Stationarity tests** (`src/analysis/stationarity.py`):
- Augmented Dickey-Fuller (ADF)
- KPSS
- Phillips-Perron (PP)
- ARCH-LM for heteroskedasticity

**ACF/PACF diagnostics** (`src/evaluation/acf_pacf_analysis.py`):
- Autocorrelation & partial autocorrelation plots
- Ljung-Box test for white noise
- Periodogram for frequency content
- AR/MA order suggestions

**Structural breaks** (`src/analysis/structural_breaks.py`):
- CUSUM test on ARIMA residuals
- Bai-Perron (PELT) breakpoint detection
- Segmentation and change-point visualization

**Note:** All diagnostics are optional (Part 2 can be skipped via `--skip-part2` in `run_all.py`)



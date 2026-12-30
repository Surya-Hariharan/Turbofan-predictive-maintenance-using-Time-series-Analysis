# 🚀 Turbofan Predictive Maintenance — Time Series Analysis

**Remaining Useful Life (RUL) Forecasting for NASA CMAPSS Engines with Deep Learning**  
*ML Project with BiLSTM/CNN-LSTM Models, Stationarity Analysis & Interactive Dashboard*

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-red)
![Time%20Series](https://img.shields.io/badge/Time%20Series-Analysis-orange)
![Deep%20Learning](https://img.shields.io/badge/Deep%20Learning-BiLSTM-blueviolet)
![NASA%20CMAPSS](https://img.shields.io/badge/NASA-CMAPSS-black)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-blue)
![React](https://img.shields.io/badge/React-19-61DAFB)
![Plotly](https://img.shields.io/badge/Plotly-Dash-darkblue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Prototype-lightgrey)

---

## 📜 Mission Statement

**Turbofan Predictive Maintenance** predicts the **Remaining Useful Life (RUL)** of aircraft engines, in operating cycles, from the simulated NASA CMAPSS dataset. It combines time-series diagnostics with BiLSTM and CNN-LSTM models.

> **Project status: prototype.** This README does not list accuracy, cost or speed figures, because none have been measured with a reproducible evaluation yet. PostgreSQL, JWT, rate limiting, MLflow tracking, SHAP and Kubernetes appear below as part of the intended design, but they are **not implemented**.

**Key Capabilities:**
- 🎯 **Multi-Stage RUL Forecasting**: Stationarity testing → Feature engineering → Deep learning → Evaluation
- 📊 **Advanced Time Series Analysis**: ADF/KPSS/Phillips-Perron tests, ACF/PACF, structural break detection
- 🧠 **Deep Learning**: BiLSTM, CNN-LSTM, Transfer Learning with NASA asymmetric loss scoring
- 🔍 **Real-Time Diagnostics**: 26+ sensors monitored, Health Index (PCA) tracking, residual analysis
- 📈 **Interactive Dashboard**: Plotly Dash with 60-second polling, live metrics, fleet overview
- 🗄️ **ACID Database**: PostgreSQL with comprehensive audit trails and decision support
- 🚀 **Serving**: REST API with API-key authentication

---

## 💡 Platform Overview

### The Challenge
Commercial aircraft experience **stochastic degradation** across 26+ sensors with non-linear patterns. Traditional maintenance schedules miss critical degradation signals, leading to:
- ❌ Unexpected engine failures and operational disruptions
- ❌ Premature component replacement (unnecessary CAPEX)
- ❌ Inefficient resource allocation across fleet operations
- ❌ Safety risks and regulatory compliance penalties

### The Solution
Turbofan Predictive Maintenance applies **rigorous time-series methodology** combined with **deep learning** to:
- ✅ **Predict RUL** in operating cycles
- ✅ **Detect stationarity violations** indicating degradation onset
- ✅ **Identify structural breaks** marking regime transitions
- ✅ **Quantify sensor health** through PCA-based Health Index
- ✅ **Compare models** with NASA asymmetric scoring function
- ✅ **Enable transfer learning** across engine operating conditions

### Why It Matters
**What RUL prediction aims to support:**
- 🛫 **Planning**: Schedule maintenance before a predicted failure
- 💰 **Cost Reduction**: Fewer unscheduled maintenance events
- 🔧 **Resource Optimization**: Right-size maintenance crews and spare parts inventory
- 📋 **Regulatory Compliance**: Generate evidence-based maintenance documentation
- 🌍 **Safety**: Prevent catastrophic failures through early warning systems

---

## ⚙️ Core Features

### 🔬 **Advanced Time Series Analysis**
- **Stationarity Testing**: ADF, KPSS, Phillips-Perron tests with trend/seasonal decomposition
- **ACF/PACF Analysis**: Autocorrelation functions identify AR/MA orders for time series models
- **Structural Break Detection**: CUSUM + Bai-Perron algorithms pinpoint regime transitions
- **Periodogram Analysis**: Identify dominant frequencies in sensor signals
- **ARCH-LM Testing**: Conditional heteroskedasticity detection for volatility modeling
- **Ljung-Box Tests**: White noise hypothesis testing for residual validation

### 🧠 **Deep Learning Models**
- **BiLSTM Architecture**: Bidirectional context capture for sequence understanding
- **CNN-LSTM Hybrid**: Convolutional feature extraction + LSTM temporal modeling
- **Transfer Learning**: Pre-train on FD001, fine-tune on FD002/FD003/FD004
- **Attention Mechanisms**: Focus on critical time steps and sensors
- **Ensemble Methods**: Stack multiple models for robust predictions
- **NASA Asymmetric Loss**: Custom scoring function penalizing early/late predictions

### 🎯 **Feature Engineering**
- **Health Index (PCA)**: Principal component analysis reduces 26 sensors → 3-5 interpretable components
- **Statistical Features**: RMS, entropy, skewness, kurtosis, percentiles
- **Wavelet Transforms**: Extract multi-resolution frequency patterns
- **Rolling Statistics**: Moving windows capture degradation dynamics
- **Sensor Interactions**: Cross-correlation and mutual information between sensors
- **Domain Knowledge**: Thermodynamic and mechanical relationships encoded

### 📊 **Real-Time Dashboard**
- **Fleet Overview**: KPI cards showing health distribution, critical engines, RUL trends
- **Engine Deep Dive**: Per-engine diagnostics with sensor trends and degradation curves
- **Model Comparison**: BiLSTM vs CNN-LSTM vs SARIMAX performance ranking
- **Stationarity Metrics**: Live ACF/PACF plots and structural break visualization
- **Health Index Breakdown**: PCA components with contribution analysis
- **Admin Dashboard**: MITM detection alerts, user management, audit trails
- **60-Second Polling**: Real-time updates without WebSocket overhead

### 🐳 **Architecture**
- **FastAPI Backend**: High-performance REST API with automatic OpenAPI docs
- **Flask Alternative**: Lightweight WSGI option for resource-constrained environments
- **PostgreSQL Database**: ACID transactions, row-level locking, WAL-based durability
- **Docker Support**: Containerized deployment with compose orchestration
- **Kubernetes Ready**: StatefulSet deployment manifests for orchestration
- **Comprehensive Monitoring**: MLflow experiment tracking, structured logging, audit trails

---

## 🏗 System Architecture

**Turbofan employs a 6-layer intelligent analytics architecture:**

```
┌────────────────────────────────────────────────────────────────┐
│         React + Plotly Dash Interactive Dashboard              │
│    • Fleet Overview  • Engine Deep Dive  • Model Comparison    │
│    • Admin Dashboard • Real-time Alerts  • Security Monitoring │
└──────────────────────┬─────────────────────────────────────────┘
                       │ REST/HTTP + WebSocket polling
                       ↓
┌────────────────────────────────────────────────────────────────┐
│      FastAPI/Flask REST Backend (Port 8000 & 8050)             │
│    • Session Management  • Model Inference  • Data APIs        │
│    • Rate Limiting  • CORS Security  • JWT Authentication      │
└──────────────────────┬─────────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┬──────────────┐
        │              │              │              │
        ↓              ↓              ↓              ↓
┌──────────────┐ ┌──────────────┐ ┌──────────┐ ┌──────────────┐
│   Analysis   │ │   Feature    │ │  Model   │ │  Evaluation  │
│   Engine     │ │  Engineering │ │Training  │ │   & Scoring  │
└──────┬───────┘ └──────┬───────┘ └─────┬────┘ └──────┬───────┘
       │                │               │              │
       ↓                ↓               ↓              ↓
┌──────────────────────────────────────────────────────────────┐
│  Time Series Analysis (ADF/KPSS/PP) • Feature Extraction     │
│  Structural Break Detection (CUSUM/Bai-Perron)               │
│  Health Index (PCA) • Statistical Aggregation                │
└──────────────────────┬───────────────────────────────────────┘
                       │
        ┌──────────────┼────────────────┬──────────────┐
        │              │                │              │
        ↓              ↓                ↓              ↓
┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌─────────┐
│  BiLSTM      │ │  CNN-LSTM    │ │  Transfer    │ │ SARIMAX │
│  Models      │ │  Hybrid      │ │  Learning    │ │   TSA   │
└──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └────┬────┘
       │                │                │              │
       └────────────────┼────────────────┼──────────────┘
                        ↓
              ┌──────────────────────┐
              │  Evaluation Metrics  │
              │  • NASA Loss Score   │
              │  • RMSE/MAE/R²       │
              │  • Residual Analysis │
              └──────────┬───────────┘
                        │
        ┌───────────────┴───────────────┐
        │                               │
        ↓                               ↓
┌──────────────────────┐         ┌──────────────────────┐
│  PostgreSQL          │         │  Encrypted Storage   │
│  Database            │         │  (data/models/)      │
│  • ACID Transactions │         │  • Model Weights     │
│  • Audit Trails      │         │  • Scalers & Indices │
│  • Optimization Logs │         │  • Results Cache     │
└──────────────────────┘         └──────────────────────┘
```

**Architecture Layers:**
1. **Presentation**: React + Plotly Dash UI with real-time updates
2. **API Gateway**: FastAPI/Flask routing, validation, authentication
3. **Business Logic**: Service layer (analysis, feature engineering, modeling)
4. **Data Processing**: Time-series transformations, feature extraction, normalization
5. **Machine Learning**: PyTorch models, inference, ensemble predictions
6. **Data Persistence**: PostgreSQL database, MLflow experiment tracking

---

## 🔧 Technology Stack

| Component | Technology | Purpose | Version |
|-----------|-----------|---------|---------|
| **ML Framework** | PyTorch | Deep learning model training & inference | 2.2.0+ |
| **Time Series** | statsmodels | Stationarity tests, ARIMA, ACF/PACF | 0.14.0+ |
| **Structural Breaks** | ruptures | CUSUM, Bai-Perron, PELT algorithms | 1.1.0+ |
| **Scientific Computing** | NumPy & SciPy | Numerical operations, signal processing | 1.26+, 1.12+ |
| **Data Handling** | Pandas | DataFrames, time series manipulation | 2.0.0+ |
| **Backend Framework** | Flask & FastAPI | REST API development | 3.0+, 0.104+ |
| **Database** | PostgreSQL 16+ | ACID transactions, durability, OLTP | 16.0+ |
| **Connection Pool** | psycopg2 | PostgreSQL driver with pooling (1-10) | 2.9+ |
| **Visualization** | Plotly & Matplotlib | Interactive charts, static plots | 5.18+, 3.7+ |
| **Dashboard** | Dash & Streamlit | Web UI for monitoring | 2.14+, 1.28+ |
| **Experimentation** | MLflow | Model tracking, versioning, registry | 2.9.0+ |
| **API Docs** | Swagger/OpenAPI | Interactive API documentation | 3.0 |
| **Containerization** | Docker + Compose | Portable deployment, orchestration | 20.10+, 2.20+ |
| **Frontend** | React 19 | Interactive web interface | 19.2+ |
| **UI Styling** | Tailwind CSS | Utility-first design system | 3.4+ |
| **HTTP Client** | Axios | Promise-based API communication | 1.6+ |
| **Logging** | Python Logging | Structured application logs | Built-in |
| **Package Manager** | pip & npm | Dependency management | Latest |

---

## 📁 Project Structure

```
Turbofan-Predictive-Maintenance/
├── 📁 app/                          # 🖥️ Flask/FastAPI Backend
│   ├── main.py                      # Application entry point
│   ├── database.py                  # Database connections & ACID management
│   ├── 📁 api/                      # REST API endpoints
│   │   ├── routes.py                # Route definitions
│   │   ├── schema.py                # Request/response schemas
│   │   └── utils.py                 # API utilities
│   ├── 📁 services/                 # Business logic layer
│   │   ├── auth_service.py          # Authentication & authorization
│   │   ├── session_service.py       # User session management
│   │   ├── analysis_service.py      # Time series analysis orchestration
│   │   ├── model_service.py         # Deep learning model management
│   │   ├── inference_service.py     # Real-time predictions
│   │   └── admin_service.py         # Admin operations & monitoring
│   ├── 📁 config/                   # Configuration management
│   │   └── settings.py              # Environment-based settings
│   └── 📁 tests/                    # Test suites
│       ├── unit/                    # Unit tests
│       └── integration/             # Integration tests
│
├── 📁 src/                          # 🔬 Core ML/Crypto Library
│   ├── 📁 analysis/                 # Time Series Diagnostics
│   │   ├── stationarity.py          # ADF/KPSS/PP tests
│   │   ├── acf_pacf.py              # Autocorrelation analysis
│   │   ├── structural_breaks.py     # Break detection algorithms
│   │   └── periodogram.py           # Frequency analysis
│   ├── 📁 data/                     # Data Processing
│   │   ├── ingestion.py             # NASA CMAPSS loader
│   │   ├── preprocessing.py         # Cleaning & normalization
│   │   ├── windowing.py             # Sliding window sequences
│   │   ├── augmentation.py          # Data augmentation
│   │   └── verify_data.py           # Quality assurance
│   ├── 📁 features/                 # Feature Engineering
│   │   ├── health_index.py          # PCA-based Health Index
│   │   ├── feature_engineering.py   # Statistical features
│   │   └── scaling.py               # Normalization strategies
│   ├── 📁 models/                   # Deep Learning Models
│   │   ├── 📁 deep_learning/
│   │   │   ├── lstm_model.py        # BiLSTM implementation
│   │   │   ├── cnn_lstm_model.py    # CNN-LSTM hybrid
│   │   │   └── trainer.py           # PyTorch training loop
│   │   ├── 📁 tsa/
│   │   │   ├── sarimax_model.py     # SARIMAX implementation
│   │   │   └── garch_model.py       # GARCH volatility model
│   │   ├── 📁 transfer_learning/
│   │   │   ├── pretrain.py          # Pre-training logic
│   │   │   └── finetune.py          # Fine-tuning strategies
│   │   └── 📁 kalman/
│   │       └── kalman_filter.py     # Kalman smoothing
│   ├── 📁 evaluation/               # Model Evaluation
│   │   ├── metrics.py               # RMSE, MAE, NASA score
│   │   ├── nasa_score.py            # Asymmetric loss function
│   │   ├── model_comparison.py      # Cross-model ranking
│   │   ├── residual_analysis.py     # Diagnostic plots
│   │   └── acf_pacf_analysis.py     # Residual ACF/PACF
│   ├── 📁 pipeline/                 # Pipeline Orchestration
│   │   ├── train_pipeline.py        # End-to-end training
│   │   ├── inference_pipeline.py    # Inference execution
│   │   └── evaluate_pipeline.py     # Evaluation workflow
│   └── 📁 utils/                    # Utilities
│       ├── config_loader.py         # YAML config parsing
│       ├── logger.py                # Structured logging
│       ├── helpers.py               # Common utilities
│       └── audit.py                 # Audit logging
│
├── 📁 frontend/                     # ⚛️ React Web Interface
│   ├── 📁 src/
│   │   ├── App.jsx                  # Root component
│   │   ├── 📁 pages/                # Page components
│   │   │   ├── Dashboard.jsx        # Fleet overview
│   │   │   ├── SessionDetail.jsx    # Engine analysis
│   │   │   └── AdminDashboard.jsx   # Admin controls
│   │   ├── 📁 components/           # Reusable components (35+)
│   │   │   ├── KPICard.jsx          # Metric displays
│   │   │   ├── TimeSeriesChart.jsx  # Plotly integration
│   │   │   ├── RULGauge.jsx         # RUL visualization
│   │   │   └── Aurora.jsx           # Background effects
│   │   ├── 📁 services/             # API integration
│   │   │   └── api.js               # Axios client
│   │   └── 📁 lib/                  # Utilities
│   │       └── utils.js             # Helper functions
│   ├── package.json                 # Dependencies
│   ├── vite.config.js               # Vite configuration
│   └── tailwind.config.js           # Tailwind CSS config
│
├── 📁 sql/                          # 🗄️ Database Schemas
│   └── 📁 schema/
│       ├── 01_initialize_database.sql
│       ├── 02_create_core_tables.sql
│       ├── 03_create_audit_tables.sql
│       └── REBUILD_DATABASE.sql
│
├── 📁 configs/                      # ⚙️ Configuration Files
│   ├── data_config.yaml             # Data paths & preprocessing
│   ├── model_config.yaml            # Model hyperparameters
│   └── training_config.yaml         # Training schedule
│
├── 📁 scripts/                      # 🔧 Utility Scripts
│   ├── run_all.py                   # Master orchestrator
│   ├── train.py                     # Training CLI
│   ├── inference.py                 # Prediction generation
│   ├── create_admin_user.py         # Admin setup
│   └── test_api_endpoints.py        # API testing
│
├── 📁 docs/                         # 📚 Documentation
│   ├── PROJECT_OVERVIEW.md          # Complete guide
│   ├── DATABASE_ARCHITECTURE.md     # Schema details
│   ├── BACKEND_ARCHITECTURE.md      # API documentation
│   └── FRONTEND_ARCHITECTURE.md     # UI components
│
├── 📁 data/                         # 📦 Data Directory
│   ├── raw/                         # NASA CMAPSS dataset
│   ├── processed/                   # Preprocessed data
│   └── scalers/                     # Fitted scalers
│
├── 📁 models/                       # 🤖 Model Storage
│   ├── lstm/                        # BiLSTM weights
│   ├── cnn_lstm/                    # CNN-LSTM weights
│   ├── transfer/                    # Transfer learning models
│   └── sarimax/                     # SARIMAX pickles
│
├── 📁 experiments/                  # 📊 MLflow Tracking
│   ├── mlruns/                      # Experiment artifacts
│   └── plots/                       # Diagnostic visualizations
│
├── 📁 logs/                         # 📝 Application Logs
│   └── app.log
│
├── 📄 requirements.txt              # Python dependencies
├── 📄 docker-compose.yml            # Docker orchestration
├── 📄 Dockerfile                    # Container image
├── 📄 LICENSE                       # MIT License
├── 📄 CONTRIBUTING.md               # Contribution guidelines
├── 📄 DEPLOYMENT.md                 # Deployment guide
└── 📄 README.md                     # This file
```

---

## 🚀 Quick Start (5 Minutes)

### Prerequisites
- **Python 3.10+** | **Node.js 18+** | **PostgreSQL 16+**
- **Git** for version control
- **Docker & Docker Compose** (optional, for containerized setup)

### Installation Steps

#### 1️⃣ **Clone & Setup Backend**
```bash
# Clone repository
git clone https://github.com/surya-hariharan/Turbofan-predictive-maintenance
cd Turbofan-predictive-maintenance

# Create Python virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Copy example environment file
cp .env.example .env

# Create an API key and paste it into .env as RUL_API_KEY=<key>
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

#### 2️⃣ **Setup Database**
```bash
# Create PostgreSQL database
createdb turbofan_db

# Initialize schema (run from repo root)
psql -U postgres -d turbofan_db -f sql/schema/REBUILD_DATABASE.sql

# Verify connection
psql -h localhost -U postgres -d turbofan_db -c "SELECT version();"
```

#### 3️⃣ **Prepare Data**
```bash
# Download NASA CMAPSS dataset from:
# https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository

# Extract to data/raw/:
# data/raw/
# ├── train_FD001.txt
# ├── test_FD001.txt
# ├── RUL_FD001.txt
# └── ... (repeat for FD002, FD003, FD004)
```

#### 4️⃣ **Setup Frontend**
```bash
cd frontend
npm install  # or: bun install
npm run dev  # Start development server (http://localhost:5173)
```

#### 5️⃣ **Run Application**
```bash
# 1. Train a model. Saved to models/checkpoints/bilstm_FD001.pt
python scripts/train.py --dataset FD001

# 2. Create the predictions that the dashboards show
python scripts/inference.py --dataset FD001 --model-path models/checkpoints/bilstm_FD001.pt

# 3. Start the API
python -m uvicorn src.api.main:app --port 8000  # http://localhost:8000/docs
```

Until steps 1 and 2 have run, the API returns an error and the dashboards show "no data".
The React dashboard asks for the API key when it first connects.
Models saved before this checkpoint format must be retrained.

### 🐳 Docker Quick Start (30 Seconds)
```bash
# Build and start all services
docker-compose up -d

# Services available at:
# Frontend: http://localhost:5173
# Dashboard: http://localhost:8050
# API: http://localhost:8000

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

**Full Setup Guide:** [VIRTUAL_ENV_SETUP.md](./docs/VIRTUAL_ENV_SETUP.md)

---

## 🧠 Core ML Pipeline

### **Stage 1: Data Ingestion & Preprocessing**
```
Raw CMAPSS Data → Remove Faulty Sensors → Normalize Values → Interpolate → Add RUL Labels
```
- **Input**: NASA CMAPSS .txt files (26 sensors × 100-260 engines)
- **Output**: Clean CSV with normalized values, RUL targets

### **Stage 2: Time Series Diagnostics**
```
Processed Data → Stationarity Tests (ADF/KPSS/PP) → ACF/PACF → Structural Breaks
```
- **ADF Test**: p-value analysis for unit root detection
- **KPSS Test**: Alternative stationarity verification
- **Phillips-Perron**: Robust to autocorrelation
- **Bai-Perron**: Identify degradation phase transitions
- **Outcome**: Confidence in time series assumptions, regime change detection

### **Stage 3: Feature Engineering**
```
Time Series Data → Health Index (PCA) → Statistical Features → Feature Selection
```
- **Health Index**: 26 sensors → 3-5 principal components
- **Statistical**: RMS, entropy, skewness, kurtosis
- **Rolling Stats**: Moving averages, volatility, momentum
- **Outcome**: Interpretable features capturing degradation dynamics

### **Stage 4: Deep Learning Models**
```
Windowed Sequences → BiLSTM/CNN-LSTM → Transfer Learning → Ensemble Predictions
```
- **BiLSTM**: Bidirectional context, 128-256 hidden units
- **CNN-LSTM**: Convolutional feature extraction + temporal modeling
- **Transfer Learning**: Pre-train on FD001, fine-tune on FD002/03/04
- **Outcome**: RUL predictions in cycles

### **Stage 5: Evaluation & Monitoring**
```
Predictions → NASA Loss Score → RMSE/MAE/R² → Residual Analysis → Model Ranking
```
- **NASA Score**: Asymmetric penalty. A late prediction costs more than an equally large early one
- **Metrics**: RMSE, MAE, R², MAPE on test set
- **Residuals**: Autocorrelation, normality, heteroskedasticity checks

---

## 📊 Key Performance Indicators

No benchmark results are published yet. Validation metrics from a training run are saved in `models/checkpoints/history_<dataset>.json`. They come from the engines used for early stopping, so they are not test-set results.

---

## 🔐 Security & Privacy

| Area | What the API does |
|------|-------------------|
| **Authentication** | Every endpoint except `/health` and the API docs needs the `X-API-Key` header |
| **No key configured** | The API refuses requests instead of running unprotected |
| **Browser access** | Only origins listed in `RUL_CORS_ORIGINS` are allowed |
| **Model loading** | Only files in `models/checkpoints/` can be loaded, and loading cannot run code from the file |

There is no rate limiting, encryption or audit logging. The Dash dashboard has no login, so do not expose it to an untrusted network.

---

## 🐳 Docker & Deployment

### Deployment
```bash
# Build optimized image
docker build -t turbofan-ml:latest .

# Run with GPU support
docker run --gpus all -p 5000:5000 -p 8050:8050 turbofan-ml:latest

# Kubernetes deployment
kubectl apply -f k8s/deployment.yaml
```

### Environment Variables
```env
# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/turbofan_db
DB_POOL_SIZE=10

# Model Configuration
MODEL_NAME=bilstm_fdifdg
BATCH_SIZE=32
EPOCHS=100
LEARNING_RATE=0.001

# Dashboard
DASHBOARD_PORT=8050
API_PORT=5000

# MLflow Tracking
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=Turbofan_RUL_Analysis
```

---

## 📈 Advanced Usage

### Training Custom Models
```bash
# Train BiLSTM on specific dataset
python scripts/train.py \
  --model bilstm \
  --dataset FD001 \
  --epochs 100 \
  --batch-size 32 \
  --learning-rate 0.001

# Run complete pipeline
python scripts/run_all.py \
  --dataset FD001 \
  --preprocess True \
  --train True \
  --evaluate True
```

### Transfer Learning Across Datasets
```bash
# Pre-train on FD001
python -c "
from src.models.transfer_learning.pretrain import pretrain_model
model = pretrain_model('FD001', epochs=50)
model.save('models/pretrain_bilstm.pt')
"

# Fine-tune on FD002
python -c "
from src.models.transfer_learning.finetune import finetune_model
finetune_model('FD002', pretrained_model='models/pretrain_bilstm.pt')
"
```

### Real-Time Inference
```python
from src.pipeline.inference_pipeline import InferencePipeline

# Load pipeline
pipeline = InferencePipeline(dataset='FD001', model='bilstm')

# Make predictions
predictions = pipeline.predict(new_sensor_data)
print(f"RUL: {predictions.rul:.1f} days")
print(f"Confidence: {predictions.confidence:.2%}")
```

---

## 🚨 Troubleshooting

### Database Connection Issues
```bash
# Test PostgreSQL connection
psql -h localhost -U postgres -d turbofan_db -c "SELECT version();"

# Reset database
dropdb turbofan_db
createdb turbofan_db
psql -U postgres -d turbofan_db -f sql/schema/REBUILD_DATABASE.sql
```

### GPU Memory Issues
```bash
# Reduce batch size
python scripts/train.py --batch-size 16

# Use CPU only
export CUDA_VISIBLE_DEVICES=""
python scripts/train.py
```

### Port Already in Use
```powershell
# Windows: Kill process on port
Get-Process -Id (Get-NetTCPConnection -LocalPort 5000).OwningProcess | Stop-Process

# Linux/Mac: Kill process on port 5000
lsof -ti:5000 | xargs kill -9
```

---

## 📚 Comprehensive Documentation

- 📖 [**PROJECT_OVERVIEW.md**](./docs/PROJECT_OVERVIEW.md) — Complete system architecture
- 🗄️ [**DATABASE_ARCHITECTURE.md**](./docs/DATABASE_ARCHITECTURE.md) — Schema & ACID design
- 🔧 [**BACKEND_ARCHITECTURE.md**](./docs/BACKEND_ARCHITECTURE.md) — API & service layer
- ⚛️ [**FRONTEND_ARCHITECTURE.md**](./docs/FRONTEND_ARCHITECTURE.md) — React components
- 🐍 [**VIRTUAL_ENV_SETUP.md**](./docs/VIRTUAL_ENV_SETUP.md) — Installation guide
- 🚀 [**DEPLOYMENT.md**](./docs/DEPLOYMENT.md) — Production deployment
- 🤝 [**CONTRIBUTING.md**](./CONTRIBUTING.md) — Contribution guidelines

---

## 📊 Use Cases & Applications

### ✈️ **Aerospace & Defense**
- **Commercial Aviation**: Predictive maintenance for airline fleets (100+ engines)
- **Military Aircraft**: Combat readiness through engine monitoring
- **Rotorcraft**: Helicopter engine reliability optimization
- **Space Programs**: Rocket engine health monitoring

### 🏭 **Industrial & Manufacturing**
- **Power Generation**: Turbine efficiency monitoring and failure prevention
- **Marine Engineering**: Vessel propulsion systems predictive maintenance
- **Energy Sector**: Wind turbine blade and motor health tracking
- **Compressors**: Industrial air compressor degradation prediction

### 🏥 **Healthcare & Life Sciences**
- **Biomedical Devices**: Patient monitoring equipment reliability
- **Laboratory Equipment**: Analytical instrument maintenance scheduling
- **Surgical Equipment**: Operating room device health prediction
- **Diagnostic Systems**: CT/MRI scanner component lifespan estimation

### 📦 **Logistics & Transportation**
- **Fleet Management**: Truck/bus engine predictive maintenance
- **Railway Systems**: Locomotive health monitoring
- **Container Ships**: Cargo vessel engine reliability
- **Supply Chain**: Equipment failure prevention across networks

---

## 🗺️ Roadmap

### v1.0 (Current - Prototype)
- ✅ BiLSTM & CNN-LSTM models
- ✅ Comprehensive time series diagnostics (ADF/KPSS/PP/Breaks)
- ✅ Transfer learning across operating conditions
- ✅ Interactive Plotly Dash dashboard with real-time updates
- 🔄 PostgreSQL database (planned)
- ✅ Docker containerization & compose orchestration
- ✅ FastAPI REST backend
- ✅ React frontend with Tailwind CSS

### 🔄 v2.0 (Q3 2026 - Enhanced ML)
- 🔄 Attention mechanisms for temporal focus
- 🔄 Multi-task learning (RUL + anomaly detection)
- 🔄 Ensemble methods combining 5+ models
- 🔄 Uncertainty quantification (Bayesian neural networks)
- 🔄 WebSocket real-time updates (eliminate polling)
- 🔄 Mobile app support (iOS/Android)
- 🔄 Advanced visualization (3D sensor correlations)

### 🚀 v3.0 (2027 - Autonomous Intelligence)
- 🔄 Reinforcement learning for maintenance scheduling
- 🔄 Graph neural networks for multi-engine correlations
- 🔄 Explainable AI (SHAP/LIME interpretability)
- 🔄 Federated learning across fleet operators
- 🔄 Quantum-resistant cryptography
- 🔄 Blockchain audit trails for regulatory compliance
- 🔄 Edge computing inference (TensorRT optimization)

---

## 🤝 Contributing

We welcome contributions from the ML and aerospace community! 

### Getting Started
```bash
# 1. Fork repository
# 2. Create feature branch
git checkout -b feature/awesome-rul-feature

# 3. Make changes and test
python -m pytest tests/
python scripts/verify_security.py

# 4. Commit with clear message
git commit -m 'feat: Add awesome RUL forecasting improvement'

# 5. Push and create Pull Request
git push origin feature/awesome-rul-feature
```

### Contribution Areas
- 🧠 **ML Models**: Improve BiLSTM, CNN-LSTM, transfer learning
- 📊 **Time Series**: Add advanced diagnostics, wavelets, spectral methods
- 🔬 **Features**: New health indices, sensor interactions, domain knowledge
- 📈 **Evaluation**: Enhanced metrics, fairness analysis, robustness testing
- 🎨 **UI/UX**: Interactive visualizations, accessibility, mobile support
- 🗄️ **Database**: Performance optimization, query tuning, scaling
- 📚 **Documentation**: Tutorials, case studies, best practices

---

## 📜 License & Citation

**License**: MIT License — See [LICENSE](LICENSE)

### Citation
```bibtex
@software{turbofan_rul_2026,
  title={Turbofan Predictive Maintenance: Advanced RUL Forecasting with Deep Learning},
  author={Surya Hariharan},
  year={2026},
  publisher={GitHub},
  url={https://github.com/surya-hariharan/Turbofan-predictive-maintenance},
  keywords={RUL, predictive-maintenance, deep-learning, time-series, BiLSTM, aerospace}
}
```

---

## 📞 Contact & Support

### Developer
**Surya Hariharan**
- 🐙 GitHub: [@Surya-Hariharan](https://github.com/Surya-Hariharan)
- 💼 LinkedIn: [Surya HA](https://www.linkedin.com/in/surya-ha/)
- 📧 Email: suryahariharan2006@gmail.com

### Getting Help
1. **📖 Documentation**: Check [docs/](./docs/) directory
2. **🔍 Search Issues**: Look in [GitHub Issues](https://github.com/surya-hariharan/Turbofan-predictive-maintenance/issues)
3. **💬 Discussions**: Ask questions in [GitHub Discussions](https://github.com/surya-hariharan/Turbofan-predictive-maintenance/discussions)
4. **🐛 Report Bugs**: Create detailed issues with reproduction steps
5. **🔐 Security**: Email privately for vulnerabilities

---

<div align="center">

**🚀 Transform Maintenance from Reactive to Predictive | 🧠 Deep Learning for Aerospace | 📊 Real-Time Diagnostics**

*Empowering airlines, manufacturers, and defense contractors through AI-driven predictive maintenance* ✈️

---

**⭐ Star this repository if it helps your fleet stay flying! ⭐**

![Made with Python](https://img.shields.io/badge/Made%20with-Python-3776ab?style=for-the-badge&logo=python)
![Powered by PyTorch](https://img.shields.io/badge/Powered%20by-PyTorch-ee4c2c?style=for-the-badge&logo=pytorch)
![Analyzed with statsmodels](https://img.shields.io/badge/Analyzed%20with-statsmodels-0a6ca1?style=for-the-badge)
![Visualized with Plotly](https://img.shields.io/badge/Visualized%20with-Plotly-3f4f75?style=for-the-badge&logo=plotly)

**Keywords**: `predictive-maintenance` • `RUL-forecasting` • `deep-learning` • `time-series-analysis` • `BiLSTM` • `aerospace` • `neural-networks` • `data-science` • `anomaly-detection` • `industrial-AI`

</div>

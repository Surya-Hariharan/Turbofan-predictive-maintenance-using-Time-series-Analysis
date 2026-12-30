<div align="center">

# ✈️ Turbofan Remaining Useful Life

**How many flights does this engine have left?**<br>
Deep learning on NASA's C-MAPSS engine data, with a secured API and an interactive dashboard.

![Python-3.11%2B](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch-2.6%2B](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI-API](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![React-19](https://img.shields.io/badge/React-19-087EA4?style=flat-square&logo=react&logoColor=white)
![Data-NASA C--MAPSS](https://img.shields.io/badge/Data-NASA_C--MAPSS-0B3D91?style=flat-square&logo=nasa&logoColor=white)
![Status-Prototype](https://img.shields.io/badge/Status-Prototype-F47230?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-008A17?style=flat-square)](LICENSE)

[Results](#-results) · [Quick start](#-quick-start) · [How it works](#%EF%B8%8F-how-it-works) · [Dashboard and API](#%EF%B8%8F-dashboard-and-api) · [Limitations](#%EF%B8%8F-limitations)

<img src="results/figures/dashboard.png" width="820" alt="Dashboard with fleet totals, an engine list, and predicted against true RUL for one engine">

</div>

## 🎯 Results

Both networks cut the test error of a linear model by 27% to 36%. Neither network is clearly better than the other.

**Test RMSE in cycles, lower is better** (mean ± standard deviation over 3 seeds)

| Model | FD001 | FD002 | FD003 | FD004 |
|---|:---:|:---:|:---:|:---:|
| **BiLSTM + attention** | **14.3 ± 0.6** | **14.4 ± 0.2** | 15.3 ± 0.7 | 15.7 ± 0.4 |
| **CNN-LSTM + attention** | 14.5 ± 0.9 | 15.3 ± 0.8 | **14.7 ± 0.6** | **15.4 ± 0.5** |
| Ridge regression | 20.8 ± 0.1 | 21.0 ± 0.0 | 21.2 ± 0.6 | 23.9 ± 0.2 |
| Constant guess | 42.0 ± 0.2 | 45.0 ± 0.1 | 43.7 ± 0.4 | 45.6 ± 0.1 |

![Test RMSE of each model on each dataset](results/figures/model_comparison.png)

> [!NOTE]
> These are the official test engines, which training never sees. Each engine counts once, at its last recorded cycle, and true RUL is capped at 125 cycles as in training. The seeds were fixed in advance and none was dropped.

<details>
<summary><b>📋 MAE, R², NASA score and uncapped RMSE</b></summary>

| Dataset | Model | MAE | R² | NASA score | RMSE, uncapped |
|---|---|:---:|:---:|:---:|:---:|
| FD001 | BiLSTM | 10.1 ± 0.5 | 0.87 ± 0.01 | 414 ± 75 | 15.3 ± 0.6 |
| FD001 | CNN-LSTM | 10.6 ± 0.7 | 0.87 ± 0.02 | 437 ± 136 | 15.8 ± 0.8 |
| FD001 | Ridge regression | 16.5 ± 0.1 | 0.73 ± 0.00 | 1,214 ± 51 | 21.8 ± 0.0 |
| FD002 | BiLSTM | 10.8 ± 0.3 | 0.89 ± 0.00 | 1,144 ± 112 | 27.4 ± 0.6 |
| FD002 | CNN-LSTM | 11.2 ± 0.3 | 0.87 ± 0.01 | 1,110 ± 106 | 28.2 ± 0.8 |
| FD002 | Ridge regression | 17.1 ± 0.0 | 0.76 ± 0.00 | 3,008 ± 43 | 32.3 ± 0.0 |
| FD003 | BiLSTM | 10.4 ± 0.3 | 0.85 ± 0.01 | 822 ± 268 | 16.6 ± 0.6 |
| FD003 | CNN-LSTM | 9.7 ± 0.6 | 0.86 ± 0.01 | 542 ± 86 | 16.0 ± 0.5 |
| FD003 | Ridge regression | 16.9 ± 0.7 | 0.71 ± 0.02 | 1,555 ± 107 | 22.4 ± 0.5 |
| FD004 | BiLSTM | 11.0 ± 0.4 | 0.87 ± 0.01 | 1,571 ± 156 | 27.3 ± 0.0 |
| FD004 | CNN-LSTM | 10.7 ± 0.3 | 0.87 ± 0.01 | 1,326 ± 89 | 27.1 ± 0.5 |
| FD004 | Ridge regression | 19.3 ± 0.2 | 0.69 ± 0.00 | 4,333 ± 320 | 34.1 ± 0.2 |

The NASA score punishes late predictions more than early ones. It is a sum over engines, so compare it only within a dataset. "Uncapped" uses NASA's RUL values as published. It is much worse on FD002 and FD004, where many engines have more than 125 cycles left. Every run is in [`results/`](results).

</details>

<details>
<summary><b>🔍 Predictions for every test engine</b></summary>

![Predicted against true RUL for all test engines](results/figures/predicted_vs_true.png)

BiLSTM, seed 42. Predictions are closest near failure, which is when they matter most.

</details>

<details>
<summary><b>📉 Predictions over an engine's life</b></summary>

![Predicted and true RUL over time for three engines](results/figures/engine_trajectories.png)

These FD001 engines are the 25th, 50th and 75th percentile of the final error, not hand-picked. Predictions can swing sharply from one cycle to the next.

</details>

<details>
<summary><b>🩺 Time-series diagnostics</b></summary>

The health index combines all sensors into one number: about 1 for a new engine and about 0 at failure. It describes wear; the networks do not use it.

![Health index of all FD001 training engines falling towards failure](results/figures/health_index.png)

| Training engines | FD001 | FD002 | FD003 | FD004 |
|---|:---:|:---:|:---:|:---:|
| Correlation of health index with RUL | 0.83 | 0.83 | 0.72 | 0.69 |
| Non-stationary: ADF and KPSS agree | 100% | 99% | 95% | 76% |
| Unit root rejected by Phillips-Perron | 77% | 99% | 58% | 77% |
| ACF of the changes, lags 1 / 2 / 3 | −0.50 / 0.01 / 0.01 | −0.49 / −0.01 / −0.01 | −0.48 / −0.01 / 0.01 | −0.49 / 0.00 / 0.00 |
| PACF of the changes, lags 1 / 2 / 3 | −0.50 / −0.32 / −0.21 | −0.49 / −0.32 / −0.23 | −0.49 / −0.32 / −0.20 | −0.49 / −0.32 / −0.21 |
| Engines with at least one structural break | 100% | 100% | 100% | 98% |
| Median cycles left at the last break | 16 | 22 | 18 | 23 |

- **The wear trend is smooth, with noise on top.** The changes are negatively correlated at lag 1 and uncorrelated after that, while the PACF fades slowly. Independent noise around a smooth trend looks exactly like this.
- **The stationarity tests disagree.** ADF and KPSS call the index non-stationary for most engines, but Phillips-Perron often rejects a unit root. That fits a trend with noise better than a random walk.
- **Breaks are not sudden faults.** A gradual decline also registers as breaks, so nearly every engine has one.

</details>

## 🚀 Quick start

You need Python 3.11 or newer, and Node.js 22.13 or newer for the dashboard. A GPU is optional.

**1. Install**

```bash
git clone https://github.com/Surya-Hariharan/Turbofan-predictive-maintenance-using-Time-series-Analysis.git
cd Turbofan-predictive-maintenance-using-Time-series-Analysis
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # requirements-dev.txt adds tests and Jupyter
```

**2. Add the data.** Download [C-MAPSS from NASA](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) and put the `train_FD00x.txt`, `test_FD00x.txt` and `RUL_FD00x.txt` files in `data/raw/`.

**3. Train and score**

```bash
python scripts/train.py --dataset FD001 --model bilstm
python scripts/predict.py --dataset FD001 --model bilstm
```

Training one model on FD001 takes a few minutes without a GPU. Scores differ slightly between computers and PyTorch versions: this run gave a test RMSE of 13.6 on a GPU and 14.3 on a CPU.

| Command | What it does |
|---|---|
| `python scripts/benchmark.py --dataset FD001 FD002 FD003 FD004` | Reproduces the results table: all models, 3 seeds |
| `python scripts/analyze.py --dataset FD001` | Runs the time-series diagnostics |
| `python scripts/figures.py` | Redraws the figures, once all four benchmarks exist |
| `jupyter lab notebooks/Training_Pipeline.ipynb` | Walks through training step by step |
| `python -m pytest` | Runs the tests |

Add `--help` to any script for its options. All settings are in [`configs/config.yaml`](configs/config.yaml).

## ⚙️ How it works

```mermaid
flowchart LR
    A[(NASA C-MAPSS<br>sensor readings)]:::data --> B[Split by engine<br>80 / 20]:::prep
    B --> C[Scale per<br>flight condition]:::prep
    C --> D[30-cycle<br>windows]:::prep
    D --> E{{BiLSTM or<br>CNN-LSTM}}:::model
    E --> F[RUL and<br>error range]:::out
    F --> G[Benchmark]:::out
    F --> H[API]:::out --> I[Dashboard]:::out
    classDef data fill:#0B3D91,color:#fff,stroke:none
    classDef prep fill:#257DE0,color:#fff,stroke:none
    classDef model fill:#C2410C,color:#fff,stroke:none
    classDef out fill:#00795F,color:#fff,stroke:none
```

- **No leakage:** an engine is in training or validation, never both, and scaling is fitted on training engines only.
- **Flight conditions:** FD002 and FD004 mix six of them, so each is scaled separately.
- **Best epoch kept:** training stops after 10 epochs without improvement and restores the best weights.
- **One code path:** the benchmark, scripts, notebook and API share one `Predictor`, so an engine gets the same prediction everywhere.

<details>
<summary><b>📊 The four datasets</b></summary>

| | FD001 | FD002 | FD003 | FD004 |
|---|:---:|:---:|:---:|:---:|
| Training engines | 100 | 260 | 100 | 249 |
| Test engines | 100 | 259 | 100 | 248 |
| Flight conditions | 1 | 6 | 1 | 6 |
| Fault types | 1 | 1 | 2 | 2 |

</details>

<details>
<summary><b>📁 Project layout</b></summary>

```text
configs/config.yaml    every setting
data/raw/              NASA files (not in Git)
frontend/              React dashboard
models/checkpoints/    trained models (not in Git)
notebooks/             training walkthrough
results/               metrics, diagnostics and figures
scripts/               train, predict, benchmark, analyze, figures
src/analysis/          health index and statistical tests
src/api/               FastAPI service
src/data/              loading, checks, scaling and windows
src/models/            networks, training loop and Predictor
src/pipeline/          the steps behind each script
tests/                 pytest suite
```

</details>

## 🖥️ Dashboard and API

First train a model and run `predict.py`. Then copy `.env.example` to `.env` and set `RUL_API_KEY`; the file shows how to create a key.

```bash
uvicorn src.api.main:app           # API on http://localhost:8000
```

```bash
cd frontend                        # in a second terminal
npm install
npm run dev                        # dashboard on http://localhost:5173
```

Open the dashboard and enter the same key.

<details>
<summary><b>🔌 API endpoints</b></summary>

Every endpoint except `/health` needs the key in an `X-API-Key` header. Interactive documentation is at `http://localhost:8000/docs`.

| Endpoint | Returns |
|---|---|
| `GET /health` | Whether the API is up |
| `GET /models` | Trained models |
| `POST /predict` | RUL for new sensor readings |
| `GET /fleet` | All test engines, metrics and model comparison |
| `GET /fleet/{engine_id}` | One engine's predictions, health index and sensors |
| `GET /fleet/{engine_id}/export.csv` | The same predictions as CSV |

</details>

<details>
<summary><b>🐳 Run the API in Docker</b></summary>

After training, predicting and creating `.env`:

```bash
docker compose up --build
```

</details>

## ⚠️ Limitations

- **Simulated data.** C-MAPSS is a simulator. These results say nothing certain about real engines, and this project must not be used for maintenance decisions.
- **The error range is approximate.** It should hold 90% of errors. On the test engines it held 83% to 95%, depending on the run.
- **Capped at 125 cycles.** The model cannot tell a new engine from one with 125 cycles left.
- **Not tuned.** Hyperparameters are sensible defaults without a search.
- **Prototype serving.** The API uses one shared key and keeps engine history in memory, so it runs as a single process.

## 📚 Data and license

The code is under the [MIT License](LICENSE). The data is NASA's; please cite:

> A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation", *International Conference on Prognostics and Health Management*, 2008. [doi:10.1109/PHM.2008.4711414](https://doi.org/10.1109/PHM.2008.4711414)

<div align="center">

**Surya Hariharan** · [GitHub](https://github.com/Surya-Hariharan) · [LinkedIn](https://www.linkedin.com/in/surya-ha/) · [Email](mailto:suryahariharan2006@gmail.com)

</div>

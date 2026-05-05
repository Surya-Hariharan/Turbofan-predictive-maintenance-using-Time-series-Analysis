#!/usr/bin/env python
"""
Part 3 Pipeline Runner — Classical & Linear Time Series Models

Usage:
    python scripts/run_part3_pipeline.py --dataset FD001
    python scripts/run_part3_pipeline.py --dataset FD002
    python scripts/run_part3_pipeline.py --dataset FD001 --models arima,var,star
    python scripts/run_part3_pipeline.py --dataset FD001 --skip-regime

Steps executed:
    1. Load preprocessed data (from Part 2 output)
    2. Extract per-engine HI series (train: 1–80, eval: 81–100)
    3. §3.1  AR / MA / ARMA baseline
    4. §3.2  ARIMA — auto_arima + fit + forecast
    5. §3.3  SARIMA — seasonal period + grid search (multi-condition)
    6. §3.4  SARIMAX — exogenous op_settings (multi-condition)
    7. §3.5  VAR — top-4 sensors + Granger causality + IRF
    8. §3.6  Regime-switching — TAR, SETAR, STAR + fault detection
    9. Cross-model comparison table
   10. Save results to experiments/part3_models/

All output artefacts are saved to:
    experiments/part3_models/

Author: Turbofan RUL Forecasting Project
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ── repository root on sys.path ──────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

warnings.filterwarnings("ignore")

# ── project imports ──────────────────────────────────────────────────────────
from src.models.tsa.arma_models import (
    fit_ar, fit_ma, fit_arma, select_arma_order, plot_arma_forecast,
)
from src.models.tsa.sarimax_model import (
    auto_select_arima, fit_arima, fit_sarima, fit_sarimax,
    compare_arima_vs_sarima, plot_arima_forecast as plot_sarimax_forecast,
    estimate_seasonal_period,
)
from src.models.tsa.var_model import (
    select_var_sensors, fit_var,
    granger_causality_test, impulse_response,
    plot_granger_heatmap,
)
from src.models.tsa.regime_switching import (
    fit_tar, fit_setar, fit_star,
    detect_fault_initiation,
    plot_regime_forecast, plot_star_transition,
)
from src.evaluation.model_comparison import (
    build_comparison_table, rank_models,
    plot_forecast_comparison, print_comparison_table,
)


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
OP_SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]
ALL_MODELS = {"ar", "ma", "arma", "arima", "sarima", "sarimax", "var",
              "tar", "setar", "star"}

FORECAST_HORIZON = 30


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    bar = "─" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def _get_hi_series(df: pd.DataFrame, engine_id: int) -> pd.Series:
    """Extract Health Index series for a single engine."""
    engine_df = (
        df[df["engine_id"] == engine_id]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    return engine_df["health_index"].rename(f"HI_engine_{engine_id}")


def _get_engine_df(df: pd.DataFrame, engine_id: int) -> pd.DataFrame:
    """Extract full engine dataframe."""
    return (
        df[df["engine_id"] == engine_id]
        .sort_values("cycle")
        .reset_index(drop=True)
    )


def _is_multi_regime(df: pd.DataFrame) -> bool:
    """Check if dataset has multiple operating conditions."""
    op_std = df[OP_SETTINGS].std().sum() if all(c in df.columns for c in OP_SETTINGS) else 0
    return op_std > 0.01


def _get_retained_sensors(df: pd.DataFrame) -> list[str]:
    """Auto-detect retained sensor columns."""
    return [c for c in df.columns if c.startswith("sensor_")]


# ─────────────────────────────────────────────────────────────────────────────
# §3.1 — AR / MA / ARMA Baseline
# ─────────────────────────────────────────────────────────────────────────────

def run_arma_baseline(
    hi_series: pd.Series,
    experiments_dir: Path,
    engine_id: int,
) -> dict:
    """Run AR, MA, ARMA on a representative engine's HI."""
    _section("§3.1 — AR(p), MA(q), ARMA(p,q) Baseline")

    results = {}

    # AR(p) — select p from PACF (use p=2 as typical starting point)
    try:
        print("  Fitting AR(2) on differenced HI …")
        ar_result = fit_ar(hi_series, p=2, holdout=FORECAST_HORIZON, diff_order=1)
        print(f"    {ar_result.interpretation}")
        plot_arma_forecast(
            ar_result,
            save_path=experiments_dir / f"ar2_forecast_engine{engine_id}.png",
        )
        results["AR(2)"] = {
            "order": "(2,)", "aic": ar_result.aic, "bic": ar_result.bic,
            "rmse": ar_result.rmse,
            "ljung_box_ok": None,
            "forecast": ar_result.forecast,
            "actual": ar_result.actual_holdout,
        }
    except Exception as e:
        print(f"    AR(2) failed: {e}")

    # MA(q)
    try:
        print("  Fitting MA(2) …")
        ma_result = fit_ma(hi_series, q=2, holdout=FORECAST_HORIZON)
        print(f"    {ma_result.interpretation}")
        results["MA(2)"] = {
            "order": "(2,)", "aic": ma_result.aic, "bic": ma_result.bic,
            "rmse": ma_result.rmse,
            "ljung_box_ok": None,
            "forecast": ma_result.forecast,
            "actual": ma_result.actual_holdout,
        }
    except Exception as e:
        print(f"    MA(2) failed: {e}")

    # ARMA order selection
    try:
        print("  Selecting ARMA order via AIC grid search …")
        arma_order = select_arma_order(hi_series, p_max=5, q_max=3,
                                        diff_order=1, method="grid",
                                        holdout=FORECAST_HORIZON)
        best_p, best_q = arma_order["best_order"]
        print(f"    Best ARMA order: ({best_p},{best_q})  AIC={arma_order['best_aic']:.1f}")

        if arma_order["search_table"] is not None:
            top3 = arma_order["search_table"].head(3)
            print(f"    Top-3 orders:\n{top3.to_string(index=False)}")

        arma_result = fit_arma(hi_series, p=best_p, q=best_q,
                                holdout=FORECAST_HORIZON, diff_order=1)
        print(f"    {arma_result.interpretation}")
        plot_arma_forecast(
            arma_result,
            save_path=experiments_dir / f"arma_{best_p}_{best_q}_forecast_engine{engine_id}.png",
        )
        results[f"ARMA({best_p},{best_q})"] = {
            "order": f"({best_p},{best_q})", "aic": arma_result.aic,
            "bic": arma_result.bic, "rmse": arma_result.rmse,
            "ljung_box_ok": None,
            "forecast": arma_result.forecast,
            "actual": arma_result.actual_holdout,
        }
    except Exception as e:
        print(f"    ARMA selection failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# §3.2 — ARIMA
# ─────────────────────────────────────────────────────────────────────────────

def run_arima(
    hi_series: pd.Series,
    experiments_dir: Path,
    engine_id: int,
) -> dict:
    """Fit ARIMA with auto-order selection."""
    _section("§3.2 — ARIMA(p,d,q)")

    results = {}

    try:
        # Auto-select order
        print("  Running auto_arima for order selection …")
        auto_result = auto_select_arima(hi_series, start_p=1, max_p=6,
                                         start_q=0, max_q=4)
        order = auto_result["order"]
        print(f"    Selected order: ARIMA{order}  AIC={auto_result['aic']:.1f}")

        # Fit
        print(f"  Fitting ARIMA{order} …")
        arima_result = fit_arima(hi_series, order=order, holdout=FORECAST_HORIZON)
        print(f"    {arima_result.interpretation}")

        # Ljung-Box
        if arima_result.ljung_box is not None and not arima_result.ljung_box.empty:
            print(f"    Ljung-Box Q test:")
            print(f"    {arima_result.ljung_box.to_string(index=False)}")

        # Plot
        plot_sarimax_forecast(
            arima_result,
            save_path=experiments_dir / f"arima_forecast_engine{engine_id}.png",
        )

        lb_ok = True
        if arima_result.ljung_box is not None and not arima_result.ljung_box.empty:
            lb_ok = bool(arima_result.ljung_box["white_noise"].all())

        results[f"ARIMA{order}"] = {
            "order": str(order), "aic": arima_result.aic,
            "bic": arima_result.bic, "rmse": arima_result.rmse,
            "ljung_box_ok": lb_ok,
            "forecast": arima_result.forecast,
            "actual": arima_result.actual_holdout,
            "_result_obj": arima_result,
        }
    except Exception as e:
        print(f"    ARIMA failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# §3.3 — SARIMA
# ─────────────────────────────────────────────────────────────────────────────

def run_sarima(
    hi_series: pd.Series,
    arima_order: tuple,
    experiments_dir: Path,
    engine_id: int,
) -> dict:
    """Fit SARIMA with grid search over seasonal orders."""
    _section("§3.3 — SARIMA(p,d,q)(P,D,Q,s)")

    results = {}

    try:
        # Estimate seasonal period
        s = estimate_seasonal_period(hi_series)
        print(f"  Estimated seasonal period: s={s}")

        # Fit SARIMA
        print(f"  Grid searching SARIMA{arima_order}×(P,D,Q,{s}) …")
        sarima_result = fit_sarima(
            hi_series, order=arima_order, seasonal_order=None,
            holdout=FORECAST_HORIZON, grid_search=True,
        )
        so = sarima_result.seasonal_order
        print(f"    Best seasonal order: {so}")
        print(f"    {sarima_result.interpretation}")

        plot_sarimax_forecast(
            sarima_result,
            save_path=experiments_dir / f"sarima_forecast_engine{engine_id}.png",
        )

        lb_ok = True
        if sarima_result.ljung_box is not None and not sarima_result.ljung_box.empty:
            lb_ok = bool(sarima_result.ljung_box["white_noise"].all())

        results[f"SARIMA{arima_order}×{so}"] = {
            "order": f"{arima_order}×{so}",
            "aic": sarima_result.aic, "bic": sarima_result.bic,
            "rmse": sarima_result.rmse, "ljung_box_ok": lb_ok,
            "forecast": sarima_result.forecast,
            "actual": sarima_result.actual_holdout,
            "_result_obj": sarima_result,
        }
    except Exception as e:
        print(f"    SARIMA failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# §3.4 — SARIMAX
# ─────────────────────────────────────────────────────────────────────────────

def run_sarimax(
    engine_df: pd.DataFrame,
    arima_order: tuple,
    seasonal_order: tuple,
    experiments_dir: Path,
    engine_id: int,
) -> dict:
    """Fit SARIMAX with op_settings as exogenous regressors."""
    _section("§3.4 — SARIMAX (with exogenous regressors)")

    results = {}

    try:
        hi_series = engine_df["health_index"]
        exog = engine_df[OP_SETTINGS]

        print(f"  Fitting SARIMAX{arima_order}×{seasonal_order} + exog={OP_SETTINGS} …")
        sarimax_result = fit_sarimax(
            hi_series, exog=exog,
            order=arima_order, seasonal_order=seasonal_order,
            holdout=FORECAST_HORIZON,
        )
        print(f"    {sarimax_result.interpretation}")

        plot_sarimax_forecast(
            sarimax_result,
            save_path=experiments_dir / f"sarimax_forecast_engine{engine_id}.png",
        )

        lb_ok = True
        if sarimax_result.ljung_box is not None and not sarimax_result.ljung_box.empty:
            lb_ok = bool(sarimax_result.ljung_box["white_noise"].all())

        results[f"SARIMAX{arima_order}×{seasonal_order}"] = {
            "order": f"{arima_order}×{seasonal_order}+exog",
            "aic": sarimax_result.aic, "bic": sarimax_result.bic,
            "rmse": sarimax_result.rmse, "ljung_box_ok": lb_ok,
            "forecast": sarimax_result.forecast,
            "actual": sarimax_result.actual_holdout,
        }
    except Exception as e:
        print(f"    SARIMAX failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# §3.5 — VAR
# ─────────────────────────────────────────────────────────────────────────────

def run_var(
    df: pd.DataFrame,
    retained_sensors: list[str],
    experiments_dir: Path,
    engine_id: int,
) -> dict:
    """Fit VAR, run Granger causality, plot IRF."""
    _section("§3.5 — VAR (Vector AutoRegression)")

    results = {}

    try:
        # Select top-4 sensors
        top_sensors = select_var_sensors(df, retained_sensors, rul_col="rul", n=4)
        print(f"  Top-4 sensors for VAR: {top_sensors}")

        # Fit VAR
        print(f"  Fitting VAR on engine {engine_id} …")
        var_result = fit_var(
            df, sensor_cols=top_sensors,
            max_lags=10, ic="aic",
            holdout=FORECAST_HORIZON,
            sample_engine=engine_id,
        )
        print(f"    {var_result.interpretation}")

        avg_rmse = float(np.mean(list(var_result.rmse_per_sensor.values())))
        for sensor, rmse in var_result.rmse_per_sensor.items():
            print(f"      {sensor}: RMSE={rmse:.4f}")

        results[f"VAR({var_result.order})"] = {
            "order": str(var_result.order),
            "aic": var_result.aic, "bic": var_result.bic,
            "rmse": avg_rmse, "ljung_box_ok": None,
            "forecast": None, "actual": None,
        }

        # Granger causality
        print("\n  Granger Causality Tests:")
        granger_results = granger_causality_test(
            df, sensor_cols=top_sensors,
            max_lags=10, ic="aic",
            sample_engine=engine_id,
        )
        for gr in granger_results:
            if gr.is_significant:
                print(f"    ✓ {gr.interpretation}")

        if granger_results:
            plot_granger_heatmap(
                granger_results, sensor_cols=top_sensors,
                save_path=experiments_dir / f"granger_heatmap_engine{engine_id}.png",
            )
            print(f"  Granger heatmap saved.")

        # IRF
        print("  Computing Impulse Response Functions …")
        irf_data = impulse_response(
            df, sensor_cols=top_sensors,
            max_lags=10, ic="aic", periods=10,
            sample_engine=engine_id,
            save_path=experiments_dir / f"irf_engine{engine_id}.png",
        )
        print(f"  IRF plot saved. Shows shock propagation over 10 cycles.")

    except Exception as e:
        print(f"    VAR failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# §3.6 — Regime-Switching
# ─────────────────────────────────────────────────────────────────────────────

def run_regime_switching(
    hi_series: pd.Series,
    experiments_dir: Path,
    engine_id: int,
    run_models: set,
) -> dict:
    """Fit TAR, SETAR, STAR regime-switching models."""
    _section("§3.6 — Non-Linear Regime-Switching Models")

    results = {}

    # TAR
    if "tar" in run_models:
        try:
            print("  Fitting TAR (Threshold AR) …")
            tar_result = fit_tar(hi_series, p=2, max_delay=5, holdout=FORECAST_HORIZON)
            print(f"    {tar_result.interpretation}")
            plot_regime_forecast(
                tar_result,
                save_path=experiments_dir / f"tar_forecast_engine{engine_id}.png",
            )
            results["TAR"] = {
                "order": f"d={tar_result.delay},c={tar_result.threshold:.3f}",
                "aic": tar_result.aic, "bic": tar_result.bic,
                "rmse": tar_result.rmse, "ljung_box_ok": None,
                "forecast": tar_result.forecast,
                "actual": tar_result.actual_holdout,
            }
        except Exception as e:
            print(f"    TAR failed: {e}")

    # SETAR
    if "setar" in run_models:
        try:
            print("  Fitting SETAR (Self-Exciting TAR) …")
            setar_result = fit_setar(hi_series, p=2, max_delay=5,
                                      holdout=FORECAST_HORIZON)
            print(f"    {setar_result.interpretation}")
            plot_regime_forecast(
                setar_result,
                save_path=experiments_dir / f"setar_forecast_engine{engine_id}.png",
            )
            results["SETAR"] = {
                "order": f"d={setar_result.delay},c={setar_result.threshold:.3f}",
                "aic": setar_result.aic, "bic": setar_result.bic,
                "rmse": setar_result.rmse, "ljung_box_ok": None,
                "forecast": setar_result.forecast,
                "actual": setar_result.actual_holdout,
            }
        except Exception as e:
            print(f"    SETAR failed: {e}")

    # STAR
    if "star" in run_models:
        try:
            print("  Fitting STAR (Smooth Transition AR) …")
            star_result = fit_star(hi_series, p=2, max_delay=5,
                                    n_restarts=5, holdout=FORECAST_HORIZON)
            print(f"    {star_result.interpretation}")

            plot_regime_forecast(
                star_result,
                save_path=experiments_dir / f"star_forecast_engine{engine_id}.png",
            )
            plot_star_transition(
                hi_series, star_result,
                save_path=experiments_dir / f"star_transition_engine{engine_id}.png",
            )

            # Fault initiation detection
            fault_info = detect_fault_initiation(hi_series, star_result)
            print(f"    FAULT INITIATION: {fault_info['interpretation']}")

            results["STAR"] = {
                "order": f"d={star_result.delay},γ={star_result.gamma:.2f},"
                         f"c={star_result.threshold_c:.3f}",
                "aic": star_result.aic, "bic": star_result.bic,
                "rmse": star_result.rmse, "ljung_box_ok": None,
                "forecast": star_result.forecast,
                "actual": star_result.actual_holdout,
            }
        except Exception as e:
            print(f"    STAR failed: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_part3_pipeline(
    dataset: str = "FD001",
    processed_dir: Path = REPO_ROOT / "data" / "processed",
    experiments_dir: Path = REPO_ROOT / "experiments" / "part3_models",
    train_engines: tuple = (1, 80),
    eval_engines: tuple = (81, 100),
    forecast_horizon: int = 30,
    run_models: set | None = None,
    skip_regime: bool = False,
) -> dict:
    """Run the complete Part 3 classical TSA pipeline.

    Parameters
    ----------
    dataset : str
        Dataset tag (FD001, FD002, FD003, FD004).
    processed_dir : Path
        Directory with preprocessed CSVs from Part 2.
    experiments_dir : Path
        Output directory for plots and results.
    train_engines : tuple
        Engine ID range for training.
    eval_engines : tuple
        Engine ID range for evaluation.
    forecast_horizon : int
        Hold-out window size.
    run_models : set or None
        Subset of models to run. None = all.
    skip_regime : bool
        If True, skip regime-switching models (faster).

    Returns
    -------
    dict
        All results and comparison table.
    """
    global FORECAST_HORIZON
    FORECAST_HORIZON = forecast_horizon

    t0 = time.time()
    experiments_dir.mkdir(parents=True, exist_ok=True)

    if run_models is None:
        run_models = ALL_MODELS.copy()
    else:
        run_models = {m.lower() for m in run_models}

    sep = "═" * 70
    print(f"\n{sep}")
    print(f"  PART 3 — CLASSICAL & LINEAR TIME SERIES MODELS")
    print(f"  Dataset : {dataset}")
    print(f"  Models  : {', '.join(sorted(run_models))}")
    print(sep)

    # ── Load preprocessed data ───────────────────────────────────────────────
    csv_path = processed_dir / f"train_{dataset}_preprocessed.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Preprocessed data not found: {csv_path}\n"
            "Run Part 2 pipeline first: python scripts/run_part2_pipeline.py"
        )

    print(f"\n  Loading: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"  Loaded  : {len(df):,} rows × {len(df.columns)} columns  "
          f"| {df['engine_id'].nunique()} engines")

    # Resolve column name: 'rul' or 'RUL'
    if "rul" not in df.columns and "RUL" in df.columns:
        df = df.rename(columns={"RUL": "rul"})

    # Health Index column check
    hi_col = "health_index"
    if hi_col not in df.columns:
        raise ValueError(
            "health_index column not found. Run Part 2 pipeline with HI computation."
        )

    retained_sensors = _get_retained_sensors(df)
    is_multi = _is_multi_regime(df)
    print(f"  Multi-regime: {is_multi}")
    print(f"  Retained sensors: {len(retained_sensors)}")

    # ── Select representative engine ─────────────────────────────────────────
    train_mask = df["engine_id"].between(train_engines[0], train_engines[1])
    train_df = df[train_mask]

    # Use longest-trajectory engine from training set
    engine_id = int(
        train_df.groupby("engine_id")["cycle"].count().idxmax()
    )
    hi_series = _get_hi_series(train_df, engine_id)
    engine_df = _get_engine_df(train_df, engine_id)

    print(f"\n  Representative engine: {engine_id}  "
          f"({len(hi_series)} cycles)")

    # ── Collect all results ──────────────────────────────────────────────────
    all_results: dict = {}

    # §3.1 — AR / MA / ARMA
    if run_models & {"ar", "ma", "arma"}:
        sub_results = run_arma_baseline(hi_series, experiments_dir, engine_id)
        all_results.update(sub_results)

    # §3.2 — ARIMA
    arima_order = (1, 1, 1)  # default fallback
    arima_results = {}
    if "arima" in run_models:
        arima_results = run_arima(hi_series, experiments_dir, engine_id)
        all_results.update(arima_results)

        # Extract fitted order for SARIMA/SARIMAX
        for key, val in arima_results.items():
            if "_result_obj" in val:
                arima_order = val["_result_obj"].order
                break

    # §3.3 — SARIMA (applies to all datasets, seasonal period auto-estimated)
    sarima_results = {}
    if "sarima" in run_models:
        sarima_results = run_sarima(
            hi_series, arima_order, experiments_dir, engine_id,
        )
        all_results.update(sarima_results)

        # Compare ARIMA vs SARIMA
        if arima_results and sarima_results:
            arima_obj = None
            sarima_obj = None
            for val in arima_results.values():
                if "_result_obj" in val:
                    arima_obj = val["_result_obj"]
            for val in sarima_results.values():
                if "_result_obj" in val:
                    sarima_obj = val["_result_obj"]

            if arima_obj and sarima_obj:
                comp = compare_arima_vs_sarima(arima_obj, sarima_obj)
                print(f"\n  ARIMA vs SARIMA: winner = {comp['winner']}")
                print(f"    AIC diff (SARIMA - ARIMA) = {comp['aic_diff']:.1f}")
                print(f"    RMSE diff = {comp['rmse_diff']:.4f}")

    # §3.4 — SARIMAX (most useful for multi-condition datasets)
    if "sarimax" in run_models and is_multi:
        seasonal_order = (1, 1, 1, 6)  # default
        for val in sarima_results.values():
            if "_result_obj" in val:
                seasonal_order = val["_result_obj"].seasonal_order
                break

        sarimax_results = run_sarimax(
            engine_df, arima_order, seasonal_order,
            experiments_dir, engine_id,
        )
        all_results.update(sarimax_results)
    elif "sarimax" in run_models and not is_multi:
        print("\n  SARIMAX skipped — single operating condition (no exogenous benefit).")

    # §3.5 — VAR
    if "var" in run_models:
        var_results = run_var(
            train_df, retained_sensors, experiments_dir, engine_id,
        )
        all_results.update(var_results)

    # §3.6 — Regime-switching
    regime_models = run_models & {"tar", "setar", "star"}
    if regime_models and not skip_regime:
        regime_results = run_regime_switching(
            hi_series, experiments_dir, engine_id, regime_models,
        )
        all_results.update(regime_results)
    elif skip_regime:
        print("\n  Regime-switching models skipped (--skip-regime).")

    # ── Cross-model comparison ───────────────────────────────────────────────
    _section("CROSS-MODEL COMPARISON")

    # Strip internal _result_obj before comparison
    clean_results = {}
    for name, info in all_results.items():
        clean = {k: v for k, v in info.items() if not k.startswith("_")}
        clean_results[name] = clean

    comp_table = build_comparison_table(clean_results)
    ranked = rank_models(comp_table)
    print_comparison_table(ranked)

    # Save comparison table
    table_path = experiments_dir / f"model_comparison_{dataset}.csv"
    ranked.to_csv(table_path, index=False)
    print(f"\n  Comparison table saved: {table_path}")

    # Forecast overlay plot
    forecast_data = {
        name: info for name, info in clean_results.items()
        if info.get("forecast") is not None
    }
    if forecast_data:
        plot_forecast_comparison(
            forecast_data,
            title=f"Part 3 Model Comparison — Engine {engine_id} [{dataset}]",
            save_path=experiments_dir / f"forecast_comparison_{dataset}.png",
        )
        print(f"  Forecast comparison plot saved.")

    # ── Summary ──────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n{sep}")
    print(f"  ✓ Part 3 pipeline complete in {elapsed:.1f}s")
    print(f"  Output directory: {experiments_dir}")
    if not ranked.empty:
        print(f"  Best model: {ranked.iloc[0]['model']}")
    print(sep)

    return {
        "comparison_table": ranked,
        "all_results": clean_results,
        "experiments_dir": experiments_dir,
        "representative_engine": engine_id,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Part 3 — Classical & Linear Time Series Models"
    )
    parser.add_argument("--dataset", default="FD001",
                        help="Dataset tag: FD001, FD002, FD003, FD004")
    parser.add_argument("--models", default=None,
                        help="Comma-separated model list: ar,ma,arma,arima,"
                             "sarima,sarimax,var,tar,setar,star")
    parser.add_argument("--skip-regime", action="store_true",
                        help="Skip TAR/SETAR/STAR (faster)")
    parser.add_argument("--forecast-horizon", type=int, default=30,
                        help="Hold-out window size for evaluation")
    parser.add_argument("--train-engines", default="1,80",
                        help="Train engine range (e.g. '1,80')")
    parser.add_argument("--eval-engines", default="81,100",
                        help="Eval engine range (e.g. '81,100')")
    args = parser.parse_args()

    run_model_set = None
    if args.models:
        run_model_set = {m.strip().lower() for m in args.models.split(",")}

    train_eng = tuple(int(x) for x in args.train_engines.split(","))
    eval_eng = tuple(int(x) for x in args.eval_engines.split(","))

    try:
        run_part3_pipeline(
            dataset=args.dataset,
            run_models=run_model_set,
            skip_regime=args.skip_regime,
            forecast_horizon=args.forecast_horizon,
            train_engines=train_eng,
            eval_engines=eval_eng,
        )
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

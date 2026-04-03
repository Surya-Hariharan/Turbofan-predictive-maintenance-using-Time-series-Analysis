#!/usr/bin/env python
"""
Part 2 Pipeline Runner — Data Pre-processing & Stationarity Diagnostics

Usage:
    python scripts/run_part2_pipeline.py --dataset FD001
    python scripts/run_part2_pipeline.py --dataset FD002
    python scripts/run_part2_pipeline.py --dataset FD001 --skip-plots

Steps executed:
    1. Load raw CMAPSS data
    2. Constant sensor removal (Step 1)
    3. Missing value treatment with imputation flags (Step 2)
    4. Operating regime segmentation — K-Means (Step 3)
    5. Regime-aware normalisation + scaler persistence (Step 4)
    6. RUL label construction, clipped at 125 (Step 5)
    7. Stationarity test battery (ADF + KPSS + PP) — prints summary table
    8. ACF / PACF plots for Health Index + top-4 sensors
    9. Structural break detection (CUSUM + Bai-Perron)
    10. ARCH-LM test on ARIMA(1,1,1) residuals

All output artefacts are saved to:
    data/processed/        — preprocessed CSVs
    data/scalers/          — fitted StandardScaler(s) as .pkl
    experiments/part2_diagnostics/ — diagnostic plots + stationarity CSV

Author: Turbofan RUL Forecasting Project
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ── repository root on sys.path ──────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ── project imports ──────────────────────────────────────────────────────────
from src.data.ingestion import load_cmapss
from src.data.preprocessing import (
    add_rul_column,
    detect_constant_sensors,
    handle_missing_values,
    remove_constant_sensors,
    scale_features,
    scale_features_by_regime,
    segment_operating_regimes,
)
from src.analysis.stationarity import (
    build_stationarity_table,
    run_arch_lm_on_arima_residuals,
)
from src.analysis.acf_pacf import (
    compute_periodogram,
    plot_acf_pacf_batch,
    run_ljungbox,
    select_top_sensors,
)
from src.analysis.structural_breaks import (
    plot_breakpoints,
    plot_cusum,
    run_bai_perron,
    run_cusum_test,
)

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
ALL_SENSORS = [f"sensor_{i}" for i in range(1, 22)]
OP_SETTINGS = ["op_setting_1", "op_setting_2", "op_setting_3"]

# Sensors confirmed constant for FD001 (std < 0.01) — populated dynamically
DROPPED_SENSORS: list[str] = []


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    bar = "─" * 70
    print(f"\n{bar}\n  {title}\n{bar}")


def _locate_raw(dataset: str, data_dir: Path) -> Path:
    candidates = [
        data_dir / f"train_{dataset}.txt",
        data_dir / "CMaps" / f"train_{dataset}.txt",
        REPO_ROOT / f"train_{dataset}.txt",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not locate train_{dataset}.txt. Checked: {candidates}\n"
        "Download CMAPSS from NASA and place in data/raw/ or data/raw/CMaps/"
    )


def _locate_test(dataset: str, data_dir: Path) -> tuple[Path | None, Path | None]:
    """Locate test file and RUL file (optional)."""
    test_path = rul_path = None
    for cand in [data_dir / f"test_{dataset}.txt",
                 data_dir / "CMaps" / f"test_{dataset}.txt"]:
        if cand.exists():
            test_path = cand
            break
    for cand in [data_dir / f"RUL_{dataset}.txt",
                 data_dir / "CMaps" / f"RUL_{dataset}.txt"]:
        if cand.exists():
            rul_path = cand
            break
    return test_path, rul_path


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Constant sensor removal
# ─────────────────────────────────────────────────────────────────────────────

def step1_remove_constant_sensors(
    df: pd.DataFrame, threshold: float = 0.01
) -> tuple[pd.DataFrame, list[str]]:
    _section("STEP 1 — Constant Sensor Removal")

    dropped = detect_constant_sensors(df, sensor_cols=ALL_SENSORS, threshold=threshold)
    DROPPED_SENSORS.clear()
    DROPPED_SENSORS.extend(dropped)

    retained = [s for s in ALL_SENSORS if s not in dropped]

    print(f"  Threshold : std < {threshold}")
    print(f"  Dropped   : {len(dropped)} sensors → {dropped}")
    print(f"  Retained  : {len(retained)} sensors → {retained}")

    df_clean = remove_constant_sensors(df, dropped_sensors=dropped)
    return df_clean, retained


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Missing value treatment
# ─────────────────────────────────────────────────────────────────────────────

def step2_missing_values(
    df: pd.DataFrame, interp_gap: int = 5
) -> pd.DataFrame:
    _section("STEP 2 — Missing Value Treatment")

    nan_counts = df.isnull().sum()
    inf_counts = np.isinf(df.select_dtypes(include=np.number)).sum()

    total_nan = int(nan_counts.sum())
    total_inf = int(inf_counts.sum())

    print(f"  NaN  found: {total_nan}")
    print(f"  Inf  found: {total_inf}")

    # Replace inf with NaN before imputation
    df = df.replace([np.inf, -np.inf], np.nan)

    if total_nan == 0 and total_inf == 0:
        print("  ✓ No missing / inf values — skipping imputation.")
        return df

    df_imputed, meta = handle_missing_values(df, interpolation_gap_limit=interp_gap)

    if meta:
        print("  Imputed columns:")
        for col, count in meta.items():
            print(f"    {col}: {count} values imputed")
    else:
        print("  ✓ All gaps resolved by forward-fill / interpolation.")

    return df_imputed


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Operating regime segmentation
# ─────────────────────────────────────────────────────────────────────────────

def step3_regime_segmentation(
    df: pd.DataFrame, n_regimes: int = 6, random_state: int = 42
) -> tuple[pd.DataFrame, object]:
    _section("STEP 3 — Operating Regime Segmentation")

    op_std = df[OP_SETTINGS].std().sum()
    is_multi_regime = op_std > 0.01

    print(f"  Operating condition variance: {op_std:.4f}")
    if is_multi_regime:
        print(f"  Multi-regime dataset → applying K-Means (k={n_regimes})")
    else:
        print("  Single operating condition → no clustering needed (op_regime=0)")

    df_seg, kmeans = segment_operating_regimes(df, n_regimes=n_regimes,
                                               random_state=random_state)

    if kmeans is not None:
        regime_counts = df_seg["op_regime"].value_counts().sort_index()
        print("  Regime distribution:")
        for regime, count in regime_counts.items():
            print(f"    Regime {regime}: {count:,} rows")

    return df_seg, kmeans


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def step4_normalise(
    df: pd.DataFrame,
    retained_sensors: list[str],
    dataset: str,
    scaler_dir: Path,
    is_multi_regime: bool,
    kmeans_model,
) -> tuple[pd.DataFrame, object]:
    _section("STEP 4 — Normalisation")

    feature_cols = retained_sensors  # op_settings NOT scaled (regime labels)

    if is_multi_regime:
        print("  Fitting per-regime StandardScaler(s) …")
        scaler_dir.mkdir(parents=True, exist_ok=True)
        df_scaled, scaler_dict = scale_features_by_regime(
            df, feature_columns=feature_cols,
            regime_col="op_regime", save_dir=scaler_dir
        )
        print(f"  Saved {len(scaler_dict)} regime scalers to: {scaler_dir}")
        return df_scaled, scaler_dict
    else:
        print("  Fitting global StandardScaler …")
        save_path = scaler_dir / f"scaler_{dataset}.pkl"
        scaler_dir.mkdir(parents=True, exist_ok=True)
        df_scaled, scaler = scale_features(
            df, feature_columns=feature_cols, save_path=save_path
        )
        print(f"  Scaler saved to: {save_path}")
        return df_scaled, scaler


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — RUL label construction
# ─────────────────────────────────────────────────────────────────────────────

def step5_rul_labels(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    _section("STEP 5 — RUL Label Construction")

    df_rul = add_rul_column(df, max_rul=max_rul)

    rul = df_rul["rul"]
    print(f"  RUL clipped at : {max_rul}")
    print(f"  RUL range      : [{rul.min():.0f}, {rul.max():.0f}]")
    print(f"  Mean RUL       : {rul.mean():.1f}")
    print(f"  Rows at max cap: {(rul == max_rul).sum():,}  "
          f"({100*(rul == max_rul).mean():.1f}% of data)")

    return df_rul


# ─────────────────────────────────────────────────────────────────────────────
# Section 2.2 — Stationarity test battery
# ─────────────────────────────────────────────────────────────────────────────

def run_stationarity_battery(
    df: pd.DataFrame,
    retained_sensors: list[str],
    hi_col: str | None,
    experiments_dir: Path,
    dataset: str,
) -> pd.DataFrame:
    _section("SECTION 2.2 — Stationarity Test Battery")

    stat_table = build_stationarity_table(
        df,
        sensor_cols=retained_sensors,
        health_index_col=hi_col,
        print_table=True,
    )

    if not stat_table.empty:
        out_path = experiments_dir / f"stationarity_table_{dataset}.csv"
        stat_table.to_csv(out_path, index=False)
        print(f"\n  → Stationarity table saved to: {out_path}")

    return stat_table


# ─────────────────────────────────────────────────────────────────────────────
# Section 2.3 — ACF / PACF + periodogram
# ─────────────────────────────────────────────────────────────────────────────

def run_acf_pacf_diagnostics(
    df: pd.DataFrame,
    retained_sensors: list[str],
    hi_col: str | None,
    stat_table: pd.DataFrame,
    experiments_dir: Path,
    dataset: str,
    nlags: int = 40,
) -> None:
    _section("SECTION 2.3 — ACF / PACF Diagnostics")

    # Select top-4 informative sensors
    top_sensors = select_top_sensors(df, retained_sensors, rul_col="rul", n=4)
    print(f"  Top-4 sensors by |corr(sensor, RUL)|: {top_sensors}")

    # Build list of series to plot
    series_names = ([hi_col] if hi_col and hi_col in df.columns else []) + top_sensors

    # Build diff_order map from stationarity table
    diff_order: dict[str, int] = {}
    if not stat_table.empty:
        for _, row in stat_table.iterrows():
            diff_order[row["sensor"]] = int(row["suggested_d"])

    # Select representative engine (longest trajectory)
    sample_engine = int(
        df.groupby("engine_id")["cycle"].count().idxmax()
    )
    print(f"  Using engine {sample_engine} for ACF/PACF plots")

    plot_acf_pacf_batch(
        df=df,
        series_names=series_names,
        engine_id=sample_engine,
        diff_order=diff_order,
        nlags=nlags,
        save_dir=experiments_dir,
        show=False,
    )
    print(f"  ACF/PACF plots saved to: {experiments_dir}")

    # Periodogram on Health Index
    if hi_col and hi_col in df.columns:
        engine_df = (
            df[df["engine_id"] == sample_engine]
            .sort_values("cycle")
            .reset_index(drop=True)
        )
        hi_series = engine_df[hi_col].rename(hi_col)
        psd_result = compute_periodogram(
            hi_series,
            save_path=experiments_dir / f"periodogram_{hi_col}_{dataset}.png",
            show=False,
        )
        print(f"  Periodogram — dominant frequency: {psd_result['dominant_freq']:.4f}  "
              f"→ seasonal period ≈ {psd_result['dominant_period']} cycles")

    # Ljung-Box on ARIMA residuals (illustrative — using HI or first sensor)
    probe_col = hi_col if (hi_col and hi_col in df.columns) else retained_sensors[0]
    engine_df = (
        df[df["engine_id"] == sample_engine]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    probe_series = engine_df[probe_col].dropna()
    if len(probe_series) > 30:
        try:
            from statsmodels.tsa.arima.model import ARIMA
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                arima_fit = ARIMA(probe_series, order=(1, 1, 1)).fit()
            residuals = pd.Series(arima_fit.resid, name="resid")
            lb_df = run_ljungbox(residuals, lags=[5, 10, 20])
            print(f"\n  Ljung-Box on ARIMA(1,1,1) residuals [{probe_col}]:")
            print(lb_df.to_string(index=False))
        except Exception as e:
            print(f"  Ljung-Box skipped: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Section 2.4 — Structural break detection
# ─────────────────────────────────────────────────────────────────────────────

def run_structural_breaks(
    df: pd.DataFrame,
    retained_sensors: list[str],
    hi_col: str | None,
    experiments_dir: Path,
    dataset: str,
) -> None:
    _section("SECTION 2.4 — Structural Break Detection")

    probe_col = hi_col if (hi_col and hi_col in df.columns) else retained_sensors[0]

    # Use representative engine
    sample_engine = int(df.groupby("engine_id")["cycle"].count().idxmax())
    engine_df = (
        df[df["engine_id"] == sample_engine]
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    probe_series = engine_df[probe_col].rename(probe_col)

    print(f"  Engine {sample_engine}  |  series: {probe_col}  |  length: {len(probe_series)}")

    # 1. CUSUM (on ARIMA residuals)
    try:
        from statsmodels.tsa.arima.model import ARIMA
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            arima_fit = ARIMA(probe_series.dropna(), order=(1, 1, 1)).fit()
        residuals = pd.Series(arima_fit.resid, name="ARIMA residuals")

        cusum_res = run_cusum_test(residuals)
        print(f"\n  CUSUM test — stat={cusum_res['cusum_stat']:.4f}  "
              f"pval={cusum_res['pval']:.4f}  "
              f"structural_break={cusum_res['structural_break_detected']}")

        if cusum_res["cusum_path"] is not None and len(cusum_res["cusum_path"]) > 0:
            plot_cusum(
                np.array(cusum_res["cusum_path"]),
                title=f"CUSUM — ARIMA(1,1,1) residuals  [{probe_col}]  engine {sample_engine}",
                save_path=experiments_dir / f"cusum_{probe_col}_{dataset}.png",
                show=False,
            )
    except Exception as e:
        print(f"  CUSUM failed: {e}")

    # 2. Bai-Perron multiple breakpoints
    bp_res = run_bai_perron(probe_series, model="rbf", min_size=10)
    print(f"\n  Bai-Perron (PELT) — {bp_res['n_breaks']} breakpoint(s) detected "
          f"at indices: {bp_res['breakpoints']}")

    if bp_res["breakpoints"]:
        plot_breakpoints(
            probe_series,
            breakpoints=bp_res["breakpoints"],
            title=f"Structural Breaks — {probe_col}  engine {sample_engine}",
            save_path=experiments_dir / f"structural_breaks_{probe_col}_{dataset}.png",
            show=False,
        )
        print(f"  Break plot saved to: {experiments_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Section 2.5 — ARCH-LM heteroskedasticity
# ─────────────────────────────────────────────────────────────────────────────

def run_arch_lm(
    df: pd.DataFrame,
    hi_col: str | None,
    retained_sensors: list[str],
    nlags: int = 5,
) -> None:
    _section("SECTION 2.5 — ARCH-LM Test for Heteroskedasticity")

    probe_col = hi_col if (hi_col and hi_col in df.columns) else retained_sensors[0]
    sample_engine = int(df.groupby("engine_id")["cycle"].count().idxmax())

    engine_series = (
        df[df["engine_id"] == sample_engine]
        .sort_values("cycle")[probe_col]
        .reset_index(drop=True)
    )

    print(f"  Series: {probe_col}  |  engine {sample_engine}  |  "
          f"length: {len(engine_series.dropna())}")

    result = run_arch_lm_on_arima_residuals(
        engine_series, arima_order=(1, 1, 1), nlags=nlags
    )

    if "error" in result:
        print(f"  ARCH-LM failed: {result['error']}")
        return

    print(f"\n  ARIMA(1,1,1) fitted — AIC={result.get('arima_aic', 'N/A')}")
    print(f"  ARCH-LM ({nlags} lags) on residuals:")
    print(f"    LM statistic : {result.get('lm_stat', 'N/A'):.4f}")
    print(f"    LM p-value   : {result.get('lm_pval', 'N/A'):.4f}")
    print(f"    F  statistic : {result.get('f_stat', 'N/A'):.4f}")
    print(f"    F  p-value   : {result.get('f_pval', 'N/A'):.4f}")

    if result.get("arch_effects_present"):
        print("\n  ⚠  ARCH effects CONFIRMED (p < 0.05)")
        print("     → Heteroskedastic residuals.  Recommendations:")
        print("       1. Prefer PP over ADF for unit-root testing")
        print("       2. Fit GARCH model for prediction intervals")
        print("       3. Use heteroskedasticity-robust standard errors")
    else:
        print("\n  ✓ No significant ARCH effects (p ≥ 0.05)")
        print("    → Constant variance assumption holds for this series.")


# ─────────────────────────────────────────────────────────────────────────────
# Compute Health Index (placeholder — PCA or weighted)
# ─────────────────────────────────────────────────────────────────────────────

def compute_health_index(df: pd.DataFrame, retained_sensors: list[str]) -> pd.DataFrame:
    """Compute PCA-based Health Index and attach to DataFrame."""
    from sklearn.decomposition import PCA

    sensor_matrix = df[retained_sensors].values

    if not np.all(np.isfinite(sensor_matrix)):
        print("  ⚠ Non-finite sensor values detected — skipping HI computation.")
        return df

    pca = PCA(n_components=1)
    hi_values = pca.fit_transform(sensor_matrix).ravel()
    hi = pd.Series(hi_values, index=df.index, name="health_index")

    # Convention: HI should decrease as RUL→0 (negative corr with RUL)
    corr = np.corrcoef(hi.values, df["rul"].values)[0, 1]
    if corr > 0:
        hi = -hi

    df = df.copy()
    df["health_index"] = hi.values

    print(f"  PCA HI — variance explained: {pca.explained_variance_ratio_[0]:.2%}")
    print(f"  Correlation with RUL       : {-abs(corr):.3f}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_part2_pipeline(
    dataset: str = "FD001",
    data_dir: Path = REPO_ROOT / "data" / "raw",
    processed_dir: Path = REPO_ROOT / "data" / "processed",
    scaler_dir: Path = REPO_ROOT / "data" / "scalers",
    experiments_dir: Path = REPO_ROOT / "experiments" / "part2_diagnostics",
    max_rul: int = 125,
    constant_threshold: float = 0.01,
    n_regimes: int = 6,
    random_state: int = 42,
    interp_gap: int = 5,
    skip_plots: bool = False,
) -> dict:
    """Run the complete Part 2 pipeline.

    Returns
    -------
    dict
        Paths to all saved artefacts + stationarity table DataFrame.
    """
    t0 = time.time()
    experiments_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    scaler_dir.mkdir(parents=True, exist_ok=True)

    sep = "═" * 70
    print(f"\n{sep}")
    print(f"  PART 2 — DATA PRE-PROCESSING & STATIONARITY DIAGNOSTICS")
    print(f"  Dataset: {dataset}")
    print(sep)

    # ── Load raw data ────────────────────────────────────────────────────────
    train_path = _locate_raw(dataset, data_dir)
    print(f"\n  Loading: {train_path}")
    df_raw = load_cmapss(str(train_path))
    print(f"  Loaded  : {len(df_raw):,} rows × {len(df_raw.columns)} columns  "
          f"| {df_raw['engine_id'].nunique()} engines")

    # ── Pre-processing steps ─────────────────────────────────────────────────
    df, retained = step1_remove_constant_sensors(df_raw, threshold=constant_threshold)
    df = step2_missing_values(df, interp_gap=interp_gap)
    df, kmeans = step3_regime_segmentation(df, n_regimes=n_regimes, random_state=random_state)

    is_multi_regime = kmeans is not None
    df, scaler = step4_normalise(df, retained, dataset, scaler_dir, is_multi_regime, kmeans)
    df = step5_rul_labels(df, max_rul=max_rul)

    # ── Health Index ─────────────────────────────────────────────────────────
    _section("Health Index (PCA)")
    df = compute_health_index(df, retained)
    hi_col = "health_index" if "health_index" in df.columns else None

    # ── Save preprocessed data ───────────────────────────────────────────────
    out_csv = processed_dir / f"train_{dataset}_preprocessed.csv"
    df.to_csv(out_csv, index=False)
    print(f"\n  Preprocessed data saved: {out_csv}")

    # ── Stationarity tests ───────────────────────────────────────────────────
    stat_table = run_stationarity_battery(df, retained, hi_col, experiments_dir, dataset)

    if not skip_plots:
        # ── ACF / PACF ───────────────────────────────────────────────────────
        run_acf_pacf_diagnostics(
            df, retained, hi_col, stat_table, experiments_dir, dataset
        )

        # ── Structural breaks ─────────────────────────────────────────────────
        run_structural_breaks(df, retained, hi_col, experiments_dir, dataset)

    # ── ARCH-LM ──────────────────────────────────────────────────────────────
    run_arch_lm(df, hi_col, retained)

    elapsed = time.time() - t0
    print(f"\n{sep}")
    print(f"  ✓ Part 2 pipeline complete in {elapsed:.1f}s")
    print(f"  Output directory: {experiments_dir}")
    print(sep)

    return {
        "preprocessed_csv":   out_csv,
        "scaler_dir":         scaler_dir,
        "experiments_dir":    experiments_dir,
        "retained_sensors":   retained,
        "dropped_sensors":    DROPPED_SENSORS[:],
        "stationarity_table": stat_table,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Part 2 — Data Pre-processing & Stationarity Diagnostics"
    )
    parser.add_argument("--dataset",    default="FD001",
                        help="Dataset tag: FD001, FD002, FD003, FD004")
    parser.add_argument("--data-dir",   default=str(REPO_ROOT / "data" / "raw"),
                        help="Path to raw CMAPSS .txt files")
    parser.add_argument("--max-rul",    type=int, default=125)
    parser.add_argument("--n-regimes",  type=int, default=6)
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip ACF/PACF and break plots (faster)")
    args = parser.parse_args()

    try:
        result = run_part2_pipeline(
            dataset=args.dataset,
            data_dir=Path(args.data_dir),
            max_rul=args.max_rul,
            n_regimes=args.n_regimes,
            skip_plots=args.skip_plots,
        )
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        sys.exit(1)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

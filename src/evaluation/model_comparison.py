"""
Cross-Model Comparison — Part 3 Evaluation Utilities.

Generates summary tables, ranked model lists, and overlaid forecast plots
for all classical TSA models (AR, MA, ARMA, ARIMA, SARIMA, SARIMAX,
VAR, TAR, SETAR, STAR).

Author: Turbofan RUL Forecasting Project
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_comparison_table(results_dict: Dict[str, Dict]) -> pd.DataFrame:
    """Build a summary DataFrame comparing all fitted models.

    Parameters
    ----------
    results_dict : dict
        Mapping ``model_name`` → dict with keys:
        ``aic``, ``bic``, ``rmse``, ``ljung_box_ok`` (bool), ``order`` (str).

    Returns
    -------
    pd.DataFrame
        Columns: model, order, aic, bic, rmse, ljung_box_ok, rank_aic, rank_rmse
    """
    rows = []
    for name, info in results_dict.items():
        rows.append({
            "model": name,
            "order": str(info.get("order", "—")),
            "aic": info.get("aic", np.nan),
            "bic": info.get("bic", np.nan),
            "rmse": info.get("rmse", np.nan),
            "ljung_box_ok": info.get("ljung_box_ok", None),
        })

    df = pd.DataFrame(rows)

    if not df.empty:
        df["rank_aic"] = df["aic"].rank(method="min", na_option="bottom").astype(int)
        df["rank_rmse"] = df["rmse"].rank(method="min", na_option="bottom").astype(int)
        df["composite_rank"] = (df["rank_aic"] + df["rank_rmse"]) / 2
        df = df.sort_values("composite_rank").reset_index(drop=True)

    return df


def rank_models(table: pd.DataFrame) -> pd.DataFrame:
    """Rank models by composite score (AIC rank + RMSE rank).

    Parameters
    ----------
    table : pd.DataFrame
        Output of ``build_comparison_table``.

    Returns
    -------
    pd.DataFrame
        Sorted by composite rank with ``winner`` column.
    """
    df = table.copy()
    if df.empty:
        return df

    df = df.sort_values("composite_rank").reset_index(drop=True)
    df["winner"] = ""
    if len(df) > 0:
        df.loc[0, "winner"] = "★"

    return df


def plot_forecast_comparison(
    forecasts: Dict[str, Dict],
    title: str = "Model Forecast Comparison",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """Overlaid forecast plots for all models vs actual.

    Parameters
    ----------
    forecasts : dict
        ``model_name`` → ``{'forecast': np.ndarray, 'actual': np.ndarray, 'rmse': float}``
    title : str
        Plot title.
    save_path : str or Path, optional
        Save figure.
    show : bool
        Display interactively.

    Returns
    -------
    matplotlib.Figure
    """
    fig, ax = plt.subplots(figsize=(13, 6))

    colors = [
        "#3a86ff", "#ff006e", "#fb5607", "#ffbe0b",
        "#8338ec", "#06d6a0", "#ef476f", "#118ab2",
        "#073b4c", "#e63946",
    ]

    # Plot actual (from first model that has it)
    actual_plotted = False
    for name, data in forecasts.items():
        actual = data.get("actual")
        if actual is not None and not actual_plotted:
            x = np.arange(len(actual))
            ax.plot(x, actual, "ko-", markersize=5, linewidth=1.8,
                    label="Actual", alpha=0.9, zorder=10)
            actual_plotted = True
            break

    # Plot each model's forecast
    for i, (name, data) in enumerate(forecasts.items()):
        fc = data.get("forecast")
        if fc is None:
            continue
        x = np.arange(len(fc))
        color = colors[i % len(colors)]
        rmse = data.get("rmse", 0)
        ax.plot(x, fc, "s--", color=color, markersize=3, linewidth=1.2,
                label=f"{name} (RMSE={rmse:.4f})", alpha=0.8)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Hold-out cycle", fontsize=11)
    ax.set_ylabel("Health Index", fontsize=11)
    ax.legend(fontsize=9, loc="best", ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def print_comparison_table(table: pd.DataFrame) -> None:
    """Pretty-print the comparison table to stdout."""
    if table.empty:
        print("  (no models to compare)")
        return

    display_cols = ["model", "order", "aic", "bic", "rmse",
                    "ljung_box_ok", "composite_rank"]
    available = [c for c in display_cols if c in table.columns]

    fmt = table[available].copy()
    for col in ["aic", "bic", "rmse", "composite_rank"]:
        if col in fmt.columns:
            fmt[col] = fmt[col].apply(
                lambda v: f"{v:.2f}" if pd.notna(v) else "—"
            )

    print(fmt.to_string(index=False))

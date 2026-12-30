"""Figures drawn from saved results. The README and the notebook share them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.analysis.health_index import HealthIndex
from src.data.ingestion import load_train
from src.models.predictor import Predictor
from src.pipeline.benchmark import metrics_path
from src.pipeline.inference import last_cycles, predictions_path
from src.pipeline.training import checkpoint_path

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b4b4b4"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
NAMES = {"bilstm": "BiLSTM", "cnn_lstm": "CNN-LSTM", "ridge": "Ridge regression", "mean": "Constant guess"}


def _axes(columns: int, size: tuple[float, float], **options) -> tuple[Figure, np.ndarray]:
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    axes = figure.subplots(1, columns, squeeze=False, **options)[0]
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(length=0, labelcolor=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
    return figure, axes


def _title(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=11, color=INK)


def _legend_below(figure: Figure, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles[::-1], labels[::-1], loc="outside lower center", ncols=3, frameon=False, labelcolor=INK)


def model_comparison(datasets: list[str], results_dir: str | Path | None = None) -> Figure:
    """Test RMSE of every model, one panel per dataset."""
    figure, axes = _axes(len(datasets), (2.9 * len(datasets) + 1.1, 2.3), sharex=True, sharey=True)
    for ax, dataset in zip(axes, datasets, strict=True):
        models = json.loads(metrics_path(dataset, results_dir).read_text(encoding="utf-8"))["models"]
        for row, name in enumerate(NAMES):
            rmse = models[name]["capped"]["rmse"]
            ax.barh(row, rmse["mean"], height=0.5, color=BLUE if name in ("bilstm", "cnn_lstm") else GRAY)
            ax.errorbar(rmse["mean"], row, xerr=rmse["std"] or 0, color=INK, linewidth=1)
            ax.annotate(
                f"{rmse['mean']:.1f}",
                (rmse["mean"] + (rmse["std"] or 0), row),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=INK,
            )
        _title(ax, dataset)
        ax.set_yticks(range(len(NAMES)), NAMES.values())
        ax.set_xlabel("Test RMSE (cycles)")
        ax.margins(x=0.16)
    axes[0].invert_yaxis()
    return figure


def predicted_vs_true(
    datasets: list[str], model_type: str, max_rul: int, results_dir: str | Path | None = None
) -> Figure:
    """One dot per test engine, at its last recorded cycle."""
    figure, axes = _axes(len(datasets), (2.9 * len(datasets) + 0.6, 4.1), sharex=True, sharey=True)
    for ax, dataset in zip(axes, datasets, strict=True):
        final = last_cycles(pd.read_csv(predictions_path(dataset, model_type, results_dir)))
        ax.plot([0, max_rul], [0, max_rul], color=MUTED, linewidth=1, label="Perfect prediction")
        ax.scatter(
            final["rul_true"].clip(upper=max_rul),
            final["rul_pred"],
            s=22,
            color=BLUE,
            alpha=0.55,
            linewidth=0,
            label="Test engine",
        )
        ax.set_aspect("equal")
        ax.set_xlabel(f"True RUL, capped at {max_rul}")
        _title(ax, f"{dataset} · {len(final)} engines")
    axes[0].set_ylabel("Predicted RUL")
    _legend_below(figure, axes[0])
    return figure


def engine_trajectories(
    dataset: str,
    model_type: str,
    results_dir: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
) -> Figure:
    """Predictions over the life of a good, a typical and a poor test engine.

    The engines are not hand-picked: they are the 25th, 50th and 75th
    percentile of the absolute error at the last cycle.
    """
    info = Predictor.load(checkpoint_path(dataset, model_type, checkpoint_dir)).info
    predictions = pd.read_csv(predictions_path(dataset, model_type, results_dir))
    final = last_cycles(predictions).set_index("engine_id")
    errors = (final["rul_pred"] - final["rul_true"].clip(upper=info["max_rul"])).abs()
    figure, axes = _axes(3, (12, 3.2), sharey=True)
    for ax, quantile in zip(axes, (0.25, 0.5, 0.75), strict=True):
        engine_id = errors.sort_values().index[round(quantile * (len(errors) - 1))]
        engine = predictions[predictions["engine_id"] == engine_id]
        cycle, predicted = engine["cycle"], engine["rul_pred"]
        low, high = (predicted - info["error_band"]).clip(lower=0), predicted + info["error_band"]
        band = f"± range holding {info['interval']:.0%} of validation errors"
        ax.fill_between(cycle, low, high, color=BLUE, alpha=0.13, linewidth=0, label=band)
        true_label = f"True RUL, capped at {info['max_rul']}"
        ax.plot(cycle, engine["rul_true"].clip(upper=info["max_rul"]), color=ORANGE, linewidth=2, label=true_label)
        ax.plot(cycle, predicted, color=BLUE, linewidth=2, label="Predicted RUL")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Cycle")
        _title(ax, f"Engine {engine_id} · final error {errors[engine_id]:.0f} cycles")
    axes[0].set_ylabel("RUL (cycles)")
    axes[0].set_ylim(0, info["max_rul"] + info["error_band"] + 5)
    _legend_below(figure, axes[0])
    return figure


def health_index_curves(dataset: str, n_regimes: int, max_rul: int, data_dir: str | Path | None = None) -> Figure:
    """Health index of every training engine, lined up at failure."""
    df = load_train(dataset, max_rul, data_dir)
    df["health"] = HealthIndex().fit(df, n_regimes).transform(df)
    df["cycles_left"] = df.groupby("engine_id")["cycle"].transform("max") - df["cycle"]
    df = df[df["cycles_left"] <= 200]
    figure, (ax,) = _axes(1, (7.5, 3.4))
    for _, engine in df.groupby("engine_id"):
        ax.plot(engine["cycles_left"], engine["health"], color=GRAY, linewidth=0.5, alpha=0.5)
    ax.plot([], [], color=GRAY, linewidth=1, label="One engine")
    ax.plot(df.groupby("cycles_left")["health"].median(), color=BLUE, linewidth=2, label="Median")
    ax.invert_xaxis()
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Cycles left before failure")
    ax.set_ylabel("Health index")
    _title(ax, f"{dataset} · {df['engine_id'].nunique()} training engines")
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    return figure

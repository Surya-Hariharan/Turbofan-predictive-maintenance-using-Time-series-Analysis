"""Benchmark, diagnostics and command-line scripts."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.analysis.autocorrelation import autocorrelation
from src.analysis.health_index import HealthIndex
from src.analysis.stationarity import check_stationarity, phillips_perron_p
from src.analysis.structural_breaks import find_breaks
from src.config import REPO_ROOT
from src.data.ingestion import load_train
from src.metrics import regression_metrics
from src.models.predictor import Predictor
from src.pipeline import figures
from src.pipeline.benchmark import metrics_path
from src.pipeline.diagnostics import run_diagnostics
from src.pipeline.inference import interval_coverage, predict_test_set, predictions_path, score
from tests.conftest import TEST_LENGTHS, TEST_RUL, TRAIN_LENGTHS


@pytest.fixture(scope="module")
def report(workspace) -> dict:
    return json.loads(metrics_path("FD001", workspace["results_dir"]).read_text())


def test_only_last_cycles_are_scored():
    predictions = pd.DataFrame(
        {"engine_id": [1, 1, 2, 2], "cycle": [1, 2, 1, 2], "rul_true": [51, 50, 151, 150], "rul_pred": [0, 53, 0, 121]}
    )
    result = score(predictions, max_rul=125)
    assert result["capped"]["mae"] == pytest.approx((3 + 4) / 2)
    assert result["uncapped"]["mae"] == pytest.approx((3 + 29) / 2)
    assert interval_coverage(predictions, 125, error_band=3.5) == 0.5


def test_every_cycle_of_every_engine_is_predicted(workspace):
    predictions = pd.read_csv(predictions_path("FD001", "bilstm", workspace["results_dir"]))
    assert predictions.groupby("engine_id").size().tolist() == TEST_LENGTHS
    assert predictions.groupby("engine_id")["rul_true"].last().tolist() == TEST_RUL


def test_report_matches_the_saved_checkpoint(workspace, report):
    """Published numbers must be reproducible from the files on disk."""
    predictor = Predictor.load(workspace["checkpoint_dir"] / "cnn_lstm_FD001.pt")
    final = predict_test_set(predictor, "FD001", workspace["data_dir"]).groupby("engine_id").tail(1)
    expected = regression_metrics(final["rul_true"].clip(upper=125).to_numpy(), final["rul_pred"].to_numpy())
    run = next(run for run in report["models"]["cnn_lstm"]["runs"] if run["seed"] == 42)
    assert run["capped"] == pytest.approx(expected, rel=1e-4)


def test_summary_is_over_all_seeds(report):
    assert set(report["models"]) == {"mean", "ridge", "bilstm", "cnn_lstm"}
    for result in report["models"].values():
        values = [run["capped"]["rmse"] for run in result["runs"]]
        assert len(values) == 2
        assert result["capped"]["rmse"] == pytest.approx({"mean": np.mean(values), "std": np.std(values, ddof=1)})


# --- Time-series analysis -----------------------------------------------------


def test_stationarity_verdicts():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 1, 400)
    assert check_stationarity(noise)["verdict"] == "stationary"
    assert check_stationarity(np.cumsum(noise))["verdict"] == "non-stationary"
    assert check_stationarity(np.ones(50)) is None
    assert check_stationarity(noise[:10]) is None
    assert phillips_perron_p(noise) < 0.05 < phillips_perron_p(np.cumsum(noise))


def test_breaks_are_found_where_the_mean_shifts():
    rng = np.random.default_rng(0)
    series = np.concatenate([rng.normal(0, 0.2, 60), rng.normal(3, 0.2, 40)])
    assert find_breaks(series) == [60]
    assert find_breaks(rng.normal(0, 0.2, 100)) == []
    assert find_breaks(series[:15]) == []


def test_health_index_falls_from_one_to_zero(data_dir):
    df = load_train("FD001", 125, data_dir)
    values = pd.Series(HealthIndex().fit(df, 1).transform(df), index=df.index)
    assert values[df["cycle"] <= 20].mean() == pytest.approx(1, abs=1e-5)
    assert values[df["rul"] == 0].mean() == pytest.approx(0, abs=1e-5)
    assert np.corrcoef(values, df["rul"])[0, 1] > 0.5


def test_diagnostics_cover_every_engine(data_dir, config, tmp_path):
    report = run_diagnostics("FD001", config, data_dir, tmp_path)
    assert report["engines"] == len(report["per_engine"]) == 6
    shares = report["share_of_engines"]
    assert sum(shares[f"level_{verdict}"] for verdict in ("stationary", "non-stationary", "unclear")) == pytest.approx(
        1
    )
    assert json.loads((tmp_path / "diagnostics_FD001.json").read_text()) == report


def test_autocorrelation_recovers_a_known_process():
    """Changes of noise around a level: ACF is -0.5 at lag 1 then 0, and PACF fades as -1/(lag + 1)."""
    acf, pacf = autocorrelation(np.diff(np.random.default_rng(0).normal(size=5000)), max_lag=3)
    np.testing.assert_allclose(acf, [1, -1 / 2, 0, 0], atol=0.05)
    np.testing.assert_allclose(pacf, [1, -1 / 2, -1 / 3, -1 / 4], atol=0.05)


# --- Figures ------------------------------------------------------------------


def test_figures_show_every_test_engine(workspace, data_dir):
    results, checkpoints = workspace["results_dir"], workspace["checkpoint_dir"]
    comparison = figures.model_comparison(["FD001"], results)
    assert [text.get_text() for text in comparison.axes[0].get_yticklabels()] == list(figures.NAMES.values())
    scatter = figures.predicted_vs_true(["FD001"], "bilstm", 125, results).axes[0].collections[0]
    assert scatter.get_offsets()[:, 0].tolist() == [20, 60, 125]
    assert len(figures.engine_trajectories("FD001", "bilstm", results, checkpoints).axes) == 3
    curves = figures.health_index_curves("FD001", 1, 125, data_dir).axes[0]
    assert len(curves.lines) == len(TRAIN_LENGTHS) + 2  # engines, legend entry, median


# --- Scripts ------------------------------------------------------------------


def test_scripts_start_and_reject_bad_input():
    """Run side by side, because each one takes seconds to import PyTorch."""
    scripts = sorted((REPO_ROOT / "scripts").glob("*.py"))
    assert len(scripts) == 5
    running = {
        (script.name, argument): subprocess.Popen(
            [sys.executable, str(script), *argument.split()],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        for argument in ("--help", "--dataset FD999")
        for script in scripts
    }
    for (name, argument), process in running.items():
        output, _ = process.communicate(timeout=120)
        expected = (0, "usage:") if argument == "--help" else (2, "invalid choice")
        assert process.returncode == expected[0], f"{name} {argument}: {output}"
        assert expected[1] in output

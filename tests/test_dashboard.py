"""Tests that the Dash callbacks show real data or say there is none."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("dash")
pytest.importorskip("dash_bootstrap_components")

import dash
from plotly.utils import PlotlyJSONEncoder

from src.dashboard.callbacks import (
    register_comparison_callbacks,
    register_deep_dive_callbacks,
    register_fleet_callbacks,
    register_tsa_callbacks,
)


@pytest.fixture(scope="module")
def callbacks() -> dict:
    app = dash.Dash(__name__)
    for register in (
        register_fleet_callbacks,
        register_deep_dive_callbacks,
        register_comparison_callbacks,
        register_tsa_callbacks,
    ):
        register(app)
    return {
        entry["callback"].__wrapped__.__name__: entry["callback"].__wrapped__
        for entry in app.callback_map.values()
    }


def _trace_count(outputs) -> int:
    json.dumps(outputs, cls=PlotlyJSONEncoder)  # every output must be serialisable
    return sum(len(item.data) for item in outputs if hasattr(item, "data"))


def test_without_data_nothing_is_drawn(workspace, callbacks):
    assert callbacks["update_deep_engines"]("FD001") == ([], None)
    assert callbacks["update_tsa_engines"]("FD001") == ([], None)

    fleet = callbacks["update_fleet_overview"]("FD001", "bilstm")
    assert fleet[:4] == ("–", "–", "–", "–")
    deep = callbacks["update_deep_dive"]("FD001", None)
    assert deep[:4] == ("–", "–", "–", "–")
    comparison = callbacks["update_model_comparison"]("FD001", "bilstm")
    assert comparison[0] == []
    diagnostics = callbacks["update_tsa_diagnostics"]("FD001", None, "sensor_4")
    assert diagnostics[0] == []

    assert all(_trace_count(outputs) == 0 for outputs in (fleet, deep, comparison, diagnostics))


def test_with_data_real_charts_are_drawn(trained_workspace, callbacks):
    fleet = callbacks["update_fleet_overview"]("FD001", "bilstm")
    assert fleet[0] == "3"
    deep = callbacks["update_deep_dive"]("FD001", 1)
    comparison = callbacks["update_model_comparison"]("FD001", "bilstm")
    diagnostics = callbacks["update_tsa_diagnostics"]("FD001", 1, "sensor_4")
    assert len(diagnostics[0]) == 12
    assert all(_trace_count(outputs) > 0 for outputs in (fleet, deep, comparison))
    assert _trace_count(diagnostics) == 0  # these three charts have no data source yet


def test_incomplete_leaderboard_keeps_blanks(workspace, callbacks):
    folder = workspace / "experiments"
    folder.mkdir()
    (folder / "final_comparison_table.csv").write_text(
        "model,dataset,rmse\nbilstm,FD001,20.5\ncnn_lstm,FD001,\n", encoding="utf-8"
    )
    rows = callbacks["update_model_comparison"]("FD001", "bilstm")[0]
    assert [row["RMSE"] for row in rows] == [20.5, None]
    assert all(row["MAE"] is None and row["Ljung-Box OK"] is None for row in rows)

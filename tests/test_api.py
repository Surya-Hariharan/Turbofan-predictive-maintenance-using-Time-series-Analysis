"""Security, missing data and real results through the API."""

from __future__ import annotations

import os
import shutil
from typing import get_args

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.api.service as service
import src.data.ingestion as ingestion
import src.pipeline.benchmark as benchmark
import src.pipeline.inference as inference
import src.pipeline.training as training
from src.api.main import app
from src.api.schema import Dataset, ModelType
from src.api.security import get_cors_origins
from src.data.ingestion import DATASETS, FEATURES, load_test
from src.models.networks import MODELS
from tests.conftest import TEST_LENGTHS

KEY = {"X-API-Key": "test-key"}
READING = {"engine_id": 1, "cycle": 1, **dict.fromkeys(FEATURES, 100.0)}


def _client(monkeypatch, folders, api_key: str = "test-key") -> TestClient:
    monkeypatch.setenv("RUL_API_KEY", api_key)
    for module in (service, ingestion, benchmark, inference, training):
        monkeypatch.setattr(module, "project_path", folders.__getitem__)
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def empty(monkeypatch, tmp_path) -> TestClient:
    """A server without data, models or results."""
    return _client(monkeypatch, {name: tmp_path for name in ("data_dir", "checkpoint_dir", "results_dir")})


@pytest.fixture
def folders(workspace, tmp_path) -> dict:
    """A private copy of the trained workspace, so that tests may change it."""
    copies = {name: tmp_path / name for name in ("checkpoint_dir", "results_dir")}
    for name, target in copies.items():
        shutil.copytree(workspace[name], target)
    return {**copies, "data_dir": workspace["data_dir"]}


@pytest.fixture
def client(monkeypatch, folders) -> TestClient:
    return _client(monkeypatch, folders)


def _get(client: TestClient, path: str, **params):
    return client.get(path, params=params, headers=KEY)


# --- Security -----------------------------------------------------------------


def test_every_route_except_health_needs_a_key(empty):
    checked = 0
    for path, methods in empty.get("/openapi.json").json()["paths"].items():
        for method in methods:
            response = empty.request(method, path.replace("{engine_id}", "1"))
            assert response.status_code == (200 if path == "/health" else 401), path
            checked += 1
    assert checked == 6


@pytest.mark.parametrize("key", ["", "wrong", "tëst".encode()])
def test_wrong_key_is_rejected(empty, key):
    assert empty.get("/models", headers={"X-API-Key": key}).status_code == 401


def test_server_without_a_key_refuses_requests(monkeypatch, workspace):
    client = _client(monkeypatch, workspace, api_key=" ")
    assert client.get("/models", headers={"X-API-Key": " "}).status_code == 503
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize("origin, allowed", [("http://localhost:5173", True), ("https://example.com", False)])
def test_browser_preflight(empty, origin, allowed):
    headers = {
        "Origin": origin,
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "x-api-key",
    }
    response = empty.options("/fleet", headers=headers)
    assert (response.headers.get("access-control-allow-origin") == origin) is allowed


def test_wildcard_origin_is_refused(monkeypatch):
    monkeypatch.setenv("RUL_CORS_ORIGINS", "*")
    with pytest.raises(ValueError):
        get_cors_origins()


@pytest.mark.parametrize("name", ["../secret", "C:/secret", "bilstm.pt", ""])
def test_only_listed_names_are_accepted(client, name):
    assert _get(client, "/fleet", model=name).status_code == 422
    assert _get(client, "/fleet", dataset=name).status_code == 422
    assert client.post("/predict", json={"model": name, "readings": [READING]}, headers=KEY).status_code == 422


def test_listed_names_match_the_code():
    assert get_args(Dataset) == DATASETS
    assert get_args(ModelType) == tuple(MODELS)


def test_errors_do_not_leak_details(client, monkeypatch, folders):
    monkeypatch.setattr(service, "available_models", lambda: 1 / 0)
    response = _get(client, "/models")
    assert response.status_code == 500
    assert "division" not in response.text

    (folders["checkpoint_dir"] / "bilstm_FD001.pt").write_bytes(b"damaged")
    response = _get(client, "/fleet")
    assert response.status_code == 503
    assert str(folders["checkpoint_dir"]) not in response.text


# --- Missing data -------------------------------------------------------------


def test_nothing_is_invented_when_files_are_missing(empty):
    assert _get(empty, "/models").json() == []
    for path in ("/fleet", "/fleet/1", "/fleet/1/export.csv"):
        response = _get(empty, path)
        assert response.status_code == 404
        assert "python scripts/" in response.json()["detail"]
    response = empty.post("/predict", json={"readings": [READING]}, headers=KEY)
    assert response.status_code == 404


def test_unknown_engine(client):
    assert _get(client, "/fleet/99").status_code == 404
    assert _get(client, "/fleet/0").status_code == 422


def test_damaged_checkpoint_does_not_hide_the_others(client, folders):
    (folders["checkpoint_dir"] / "bilstm_FD001.pt").write_bytes(b"damaged")
    assert [model["model"] for model in _get(client, "/models").json()] == ["cnn_lstm"]


# --- Results ------------------------------------------------------------------


def test_fleet_matches_the_saved_predictions(client, folders):
    final = pd.read_csv(folders["results_dir"] / "predictions/bilstm_FD001.csv").groupby("engine_id").tail(1)
    body = _get(client, "/fleet").json()
    assert {engine["engine_id"]: engine["rul"] for engine in body["engines"]} == pytest.approx(
        dict(zip(final["engine_id"], final["rul_pred"], strict=True))
    )
    assert sum(body["counts"].values()) == len(final)
    errors = final["rul_pred"] - final["rul_true"].clip(upper=125)
    assert body["metrics"]["rmse"] == pytest.approx((errors**2).mean() ** 0.5)
    assert body["average_rul"] == pytest.approx(final["rul_pred"].mean())
    assert [row["rmse_mean"] for row in body["leaderboard"]] == sorted(row["rmse_mean"] for row in body["leaderboard"])
    assert body["outdated"] is False


def test_predictions_older_than_the_model_are_flagged(client, folders):
    os.utime(folders["results_dir"] / "predictions/bilstm_FD001.csv", (0, 0))
    assert _get(client, "/fleet").json()["outdated"] is True


def test_engine_detail_uses_the_test_engine(client, data_dir):
    engine = load_test("FD001", data_dir).query("engine_id == 3")
    body = _get(client, "/fleet/3").json()
    assert [point["cycle"] for point in body["points"]] == list(range(1, TEST_LENGTHS[2] + 1))
    assert body["points"][-1]["rul_true"] == 140
    assert body["points"][0]["health_index"] > body["points"][-1]["health_index"]
    values = {sensor["name"]: sensor["value"] for sensor in body["sensors"]}
    assert values["S11"] == pytest.approx(engine["sensor_11"].iloc[-1])
    assert body["stationarity"]["verdict"] in ("stationary", "non-stationary", "unclear")
    assert _get(client, "/fleet/2").json()["stationarity"] is None  # only 12 cycles


def test_export_has_every_cycle(client):
    response = _get(client, "/fleet/3/export.csv")
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.splitlines()
    assert lines[0] == "engine_id,cycle,rul_true,rul,low,high,health_index"
    assert len(lines) == TEST_LENGTHS[2] + 1


def test_live_predictions_equal_offline_ones(client, folders, data_dir):
    readings = load_test("FD001", data_dir).query("engine_id == 1").drop(columns="rul").to_dict("records")
    live = []
    for part in (readings[:20], readings[20:]):  # the server remembers earlier cycles
        response = client.post("/predict", json={"readings": part}, headers=KEY)
        assert response.status_code == 200, response.text
        live += [prediction["rul"] for prediction in response.json()]
    saved = pd.read_csv(folders["results_dir"] / "predictions/bilstm_FD001.csv").query("engine_id == 1")
    assert live == pytest.approx(saved["rul_pred"].tolist(), abs=1e-2)


def test_cycles_must_increase(client):
    def send(*cycles: int) -> int:
        readings = [{**READING, "cycle": cycle} for cycle in cycles]
        return client.post("/predict", json={"readings": readings}, headers=KEY).status_code

    assert send(1, 2) == 200
    assert send(3, 3) == 409
    assert send(3) == 200  # nothing from the rejected request was stored
    assert send(2) == 409
    assert send(1) == 200  # cycle 1 starts again


def test_bad_readings_are_rejected(client):
    for change in ({"sensor_1": "high"}, {"cycle": 0}, {"extra": 1}):
        payload = {"readings": [{**READING, **change}]}
        assert client.post("/predict", json=payload, headers=KEY).status_code == 422
    assert client.post("/predict", json={"readings": []}, headers=KEY).status_code == 422

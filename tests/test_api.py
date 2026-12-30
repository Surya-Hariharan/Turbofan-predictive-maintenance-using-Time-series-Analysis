"""Tests for API security and for honest behaviour when data is missing."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

import src.api.routes as routes
from src.api.main import app
from src.api.security import get_cors_origins
from src.data.ingestion import load_cmapss

KEY = {"X-API-Key": "test-key"}
READING = {
    "engine_id": 1,
    "cycle": 1,
    **{f"op_setting_{i}": 0.0 for i in range(1, 4)},
    **{f"sensor_{i}": 1.0 for i in range(1, 22)},
}
DATA_ENDPOINTS = [
    "/dashboard/overview",
    "/dashboard/single-engine",
    "/dashboard/model-comparison",
    "/dashboard/residuals",
    "/dashboard/health-index",
    "/dashboard/export.csv?kind=single_engine",
    "/dashboard/export.csv?kind=residuals",
    "/dashboard/export.csv?kind=health_index",
    "/dashboard/export.csv?kind=model_comparison",
]


def _client(folder, monkeypatch, api_key: str = "test-key"):
    monkeypatch.setattr(routes, "CHECKPOINT_DIR", folder / "checkpoints")
    monkeypatch.setenv("RUL_API_KEY", api_key)
    monkeypatch.setenv("RUL_SERVING_MODEL", "")
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def client(workspace, monkeypatch):
    with _client(workspace, monkeypatch) as test_client:
        yield test_client


@pytest.fixture
def trained_client(trained_workspace, monkeypatch):
    with _client(trained_workspace, monkeypatch) as test_client:
        yield test_client


# --- Authentication -----------------------------------------------------------


def test_every_route_except_health_needs_a_key(client):
    checked = 0
    for path, methods in client.get("/openapi.json").json()["paths"].items():
        for method in methods:
            response = client.request(method, path.replace("{engine_id}", "1"))
            assert response.status_code == (200 if path == "/health" else 401), path
            checked += 1
    assert checked >= 10


@pytest.mark.parametrize("key", ["", "wrong", "test-key ", "tëst".encode("utf-8")])
def test_wrong_key_is_rejected(client, key):
    assert client.get("/models", headers={"X-API-Key": key}).status_code == 401


def test_server_without_a_key_refuses_requests(workspace, monkeypatch):
    with _client(workspace, monkeypatch, api_key=" ") as client:
        assert client.get("/models", headers=KEY).status_code == 503
        assert client.get("/models", headers={"X-API-Key": ""}).status_code == 503
        assert client.get("/health").status_code == 200


def test_cors_only_allows_configured_origins(client, monkeypatch):
    allowed = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-credentials" not in allowed.headers
    other = client.get("/health", headers={"Origin": "https://example.com"})
    assert "access-control-allow-origin" not in other.headers

    monkeypatch.setenv("RUL_CORS_ORIGINS", "*")
    with pytest.raises(ValueError):
        get_cors_origins()


@pytest.mark.parametrize("origin, allowed", [("http://localhost:5173", True), ("https://example.com", False)])
def test_browser_preflight_works_without_a_key(client, origin, allowed):
    """Browsers send OPTIONS first and cannot attach the key to it."""
    response = client.options(
        "/dashboard/overview",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "x-api-key",
        },
    )
    assert (response.status_code == 200) is allowed
    assert (response.headers.get("access-control-allow-origin") == origin) is allowed
    if allowed:
        assert "x-api-key" in response.headers["access-control-allow-headers"].lower()


# --- Model loading ------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "../secret.pt",
        "..\\secret.pt",
        "sub/../../secret.pt",
        "ABSOLUTE",
        "\\\\host\\share\\x.pt",
        "//host/share/x.pt",
        "missing.pt",
        "notes.txt",
        ".",
    ],
)
def test_unlisted_model_names_never_reach_the_loader(client, workspace, monkeypatch, name):
    (workspace / "secret.pt").write_bytes(b"x")
    (workspace / "checkpoints" / "notes.txt").write_bytes(b"x")
    if name == "ABSOLUTE":
        name = str(workspace / "secret.pt")
    monkeypatch.setattr(routes, "load_checkpoint", lambda *_: pytest.fail("loader was called"))
    monkeypatch.setattr(routes, "read_checkpoint_info", lambda *_: pytest.fail("loader was called"))
    payload = {"model_name": name, "readings": [READING]}
    assert client.post("/predict/batch", json=payload, headers=KEY).status_code == 404
    assert client.get("/dashboard/overview", params={"model": name}, headers=KEY).status_code == 404


def test_unreadable_checkpoint_gives_a_clean_error(client, workspace):
    (workspace / "checkpoints" / "old.pt").write_bytes(b"not a checkpoint")
    response = client.post(
        "/predict/batch", json={"model_name": "old.pt", "readings": [READING]}, headers=KEY
    )
    assert response.status_code == 503
    assert str(workspace) not in response.text


def test_internal_errors_do_not_leak_details(client, monkeypatch):
    def fail():
        raise RuntimeError("secret path C:/private")

    monkeypatch.setattr(routes, "_available_models", fail)
    response = client.get("/models", headers=KEY)
    assert response.status_code == 500
    assert "private" not in response.text


# --- Missing data -------------------------------------------------------------


@pytest.mark.parametrize("path", DATA_ENDPOINTS)
@pytest.mark.parametrize("dataset", ["FD001", "FD999", "../FD001"])
def test_missing_data_is_an_error(client, path, dataset):
    response = client.get(path, params={"dataset": dataset}, headers=KEY)
    assert response.status_code == 404, response.text


def test_predict_without_a_model(client):
    assert client.get("/health").json()["model_loaded"] is False
    assert client.post("/predict", json=READING, headers=KEY).status_code == 503


# --- Real data ----------------------------------------------------------------


def test_api_serves_the_freshly_trained_model(trained_client, trained_workspace, cmapss_dir):
    """The API must match the offline pipeline on the same engine."""
    assert trained_client.get("/health").json()["model_loaded"] is True
    engine = load_cmapss(str(cmapss_dir / "test_FD001.txt")).query("engine_id == 1")
    payload = {"model_name": "bilstm_FD001.pt", "readings": engine.to_dict("records")}
    response = trained_client.post("/predict/batch", json=payload, headers=KEY)
    assert response.status_code == 200, response.text
    online = [item["rul_predicted"] for item in response.json()["predictions"]][29:]

    saved = pd.read_csv(trained_workspace / "experiments/predictions/predictions_bilstm_FD001.csv")
    offline = saved.query("engine_id == 1")["rul_pred"].tolist()
    assert online == pytest.approx(offline, abs=1e-3)


def test_overview_reports_values_from_the_saved_run(trained_client, trained_workspace):
    saved = pd.read_csv(trained_workspace / "experiments/predictions/predictions_bilstm_FD001.csv")
    response = trained_client.get("/dashboard/overview", headers=KEY)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["active_model"] == "bilstm_FD001.pt"
    assert body["available_models"] == ["bilstm_FD001.pt"]
    metrics = {item["label"]: item["value"] for item in body["model_metrics"]}
    assert metrics["RMSE"] == pytest.approx(((saved["rul_pred"] - saved["rul_true"]) ** 2).mean() ** 0.5)
    kpis = {item["label"]: item["value"] for item in body["kpis"]}
    assert kpis["Total Engines"] == 3
    assert kpis["Inference"] is None  # nothing predicted yet, so nothing measured
    assert body["model_stats"]["trained_on"] == "FD001"
    assert body["model_stats"]["split"] == "80/20 by engine"
    assert body["model_comparison"] == []


def test_predictions_are_not_shown_under_another_model(trained_client, trained_workspace):
    folder = trained_workspace / "checkpoints"
    (folder / "finetuned_bilstm_FD001.pt").write_bytes((folder / "bilstm_FD001.pt").read_bytes())
    for model, expected in [("bilstm_FD001.pt", 200), ("bilstm", 200), ("finetuned_bilstm_FD001.pt", 404)]:
        response = trained_client.get("/dashboard/residuals", params={"model": model}, headers=KEY)
        assert response.status_code == expected, model


def test_missing_true_rul_leaves_metrics_blank(trained_client, trained_workspace):
    path = trained_workspace / "experiments/predictions/predictions_bilstm_FD001.csv"
    pd.read_csv(path).drop(columns=["rul_true", "error", "abs_error"]).to_csv(path, index=False)
    body = trained_client.get("/dashboard/overview", headers=KEY).json()
    assert [item["value"] for item in body["model_metrics"]] == [None] * 4
    assert trained_client.get("/dashboard/residuals", headers=KEY).status_code == 404

"""API routes for RUL model serving."""

from __future__ import annotations

import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from src.api.schema import (
	BatchPredictionRequest,
	BatchPredictionResponse,
	HealthCheckResponse,
	RULPrediction,
	SensorReading,
)
from src.api.utils import (
	build_confidence_interval,
	classify_regime,
	load_model_for_serving,
	predict_rul,
	preprocess_sensor_reading,
)


router = APIRouter()
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = REPO_ROOT / "models" / "checkpoints"


def _infer_model_type_from_name(model_name: str) -> str:
	name = model_name.lower()
	if "cnn_lstm" in name:
		return "cnn_lstm"
	if "bilstm" in name:
		return "bilstm"
	return "bilstm"


def _available_models() -> list[Path]:
	CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
	return sorted(CHECKPOINT_DIR.glob("*.pt"))


def _get_or_create_buffer(request: Request, engine_id: int) -> deque:
	buffers: dict[int, deque] = request.app.state.window_buffers
	if engine_id not in buffers:
		buffers[engine_id] = deque(maxlen=30)
	return buffers[engine_id]


def _append_history(request: Request, prediction: RULPrediction) -> None:
	history: dict[int, list[RULPrediction]] = request.app.state.prediction_history
	entries = history.setdefault(prediction.engine_id, [])
	entries.append(prediction)
	if len(entries) > 1000:
		history[prediction.engine_id] = entries[-1000:]


def _ensure_model_loaded(request: Request, model_name: str | None = None) -> tuple[Any, str, Any]:
	loaded_name = request.app.state.model_name
	target_name = model_name or loaded_name
	if not target_name:
		raise HTTPException(status_code=503, detail="No model configured for serving")

	if loaded_name != target_name or request.app.state.model is None:
		model_path = CHECKPOINT_DIR / target_name
		if not model_path.exists():
			raise HTTPException(status_code=404, detail=f"Model not found: {target_name}")
		model_type = _infer_model_type_from_name(target_name)
		model = load_model_for_serving(model_path=model_path, model_type=model_type)
		request.app.state.model = model
		request.app.state.model_name = target_name
		request.app.state.model_type = model_type
		request.app.state.scaler = getattr(model, "_serving_scaler", None)

	if request.app.state.scaler is None:
		raise HTTPException(status_code=500, detail="Loaded model does not have a serving scaler")

	return request.app.state.model, request.app.state.model_type, request.app.state.scaler


def _predict_for_reading(request: Request, reading: SensorReading, model_name: str | None = None) -> RULPrediction:
	model, model_type, scaler = _ensure_model_loaded(request, model_name=model_name)
	reading_array = preprocess_sensor_reading(reading, scaler=scaler)
	window_buffer = _get_or_create_buffer(request, reading.engine_id)
	rul_pred = predict_rul(model=model, reading_array=reading_array, window_buffer=window_buffer)
	regime = classify_regime(rul_pred)
	confidence_interval = build_confidence_interval(rul_pred=rul_pred, model_type=model_type)

	prediction = RULPrediction(
		engine_id=reading.engine_id,
		cycle=reading.cycle,
		rul_predicted=rul_pred,
		confidence_interval_95=confidence_interval,
		regime=regime,
		model_used=request.app.state.model_name,
	)
	_append_history(request, prediction)
	return prediction


@router.get("/health", response_model=HealthCheckResponse)
def health(request: Request) -> HealthCheckResponse:
	"""Return health state for the serving API."""
	start_time = float(request.app.state.start_time)
	return HealthCheckResponse(
		status="ok",
		model_loaded=request.app.state.model is not None,
		dataset=str(request.app.state.dataset),
		uptime_seconds=max(0.0, time.time() - start_time),
	)


@router.post("/predict", response_model=RULPrediction)
def predict(request: Request, reading: SensorReading) -> RULPrediction:
	"""Predict RUL for a single sensor reading."""
	return _predict_for_reading(request, reading)


@router.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: Request, payload: BatchPredictionRequest) -> BatchPredictionResponse:
	"""Predict RUL for a batch of sensor readings."""
	start = time.perf_counter()
	request_id = str(uuid.uuid4())
	predictions = [
		_predict_for_reading(request, reading, model_name=payload.model_name)
		for reading in payload.readings
	]
	processing_time_ms = (time.perf_counter() - start) * 1000.0
	return BatchPredictionResponse(
		predictions=predictions,
		request_id=request_id,
		processing_time_ms=processing_time_ms,
	)


@router.get("/engines/{engine_id}/history", response_model=list[RULPrediction])
def engine_history(
	request: Request,
	engine_id: int,
	limit: int = Query(default=20, ge=1, le=500),
) -> list[RULPrediction]:
	"""Return the latest predictions for an engine."""
	history: dict[int, list[RULPrediction]] = request.app.state.prediction_history
	entries = history.get(engine_id, [])
	return entries[-limit:]


@router.get("/models", response_model=list[str])
def models() -> list[str]:
	"""List available checkpoint models for serving."""
	return [path.name for path in _available_models()]

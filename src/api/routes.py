"""API routes for RUL model serving."""

from __future__ import annotations

import logging
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from io import StringIO
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss, pacf

from src.api.schema import (
	BatchPredictionRequest,
	BatchPredictionResponse,
	DashboardComparisonItem,
	DashboardEngineCard,
	DashboardFleetBuckets,
	DashboardHealthIndexResponse,
	DashboardHealthIndexPoint,
	DashboardKPI,
	DashboardMetricCard,
	DashboardModelComparisonResponse,
	DashboardModelStat,
	DashboardOverviewResponse,
	DashboardResidualsResponse,
	DashboardResidualPoint,
	DashboardRulDistribution,
	DashboardSensorCard,
	DashboardSingleEnginePoint,
	DashboardSingleEngineResponse,
	DashboardSeriesPoint,
	DashboardStationarity,
	HealthCheckResponse,
	RULPrediction,
	SensorReading,
)
from src.api.security import require_api_key
from src.api.utils import (
	build_confidence_interval,
	classify_regime,
	predict_rul,
	preprocess_sensor_reading,
)
from src.dashboard.utils import (
	DATASETS,
	MODEL_TYPES,
	compute_fleet_summary,
	find_prediction_file,
	load_model_comparison_table,
	load_predictions,
	load_sensor_data,
)
from src.evaluation.nasa_score import nasa_score
from src.models.checkpoint import CheckpointFormatError, load_checkpoint, read_checkpoint_info
from src.utils.config_loader import get_checkpoint_dir


logger = logging.getLogger(__name__)

public_router = APIRouter()
router = APIRouter(dependencies=[Depends(require_api_key)])
CHECKPOINT_DIR = get_checkpoint_dir()


def _available_models() -> list[str]:
	"""Names of the checkpoint files that may be served."""
	return sorted(path.name for path in CHECKPOINT_DIR.glob("*.pt") if path.is_file())


def load_serving_model(state: Any, model_name: str) -> None:
	"""Load a listed checkpoint and make it the active model.

	The name must exactly match a file in the checkpoint directory. It is
	checked before any path is built, so paths such as "../x.pt" never reach
	the file system.
	"""
	if model_name not in _available_models():
		raise HTTPException(status_code=404, detail="Unknown model. See /models for available names.")
	try:
		model, scaler, info = load_checkpoint(CHECKPOINT_DIR / model_name)
	except (CheckpointFormatError, OSError) as exc:
		logger.error("Could not load checkpoint %s: %s", model_name, exc)
		raise HTTPException(
			status_code=503,
			detail="This model file cannot be loaded. Retrain it with scripts/train.py.",
		) from exc
	state.model = model
	state.scaler = scaler
	state.model_name = model_name
	state.model_type = info["model_type"]


def _validated_dataset(dataset: str) -> str:
	"""Return a known dataset name or raise 404."""
	normalized = dataset.upper().strip()
	if normalized not in DATASETS:
		raise HTTPException(status_code=404, detail=f"Unknown dataset. Use one of: {', '.join(DATASETS)}")
	return normalized


def _validated_model(request: Request, model: str | None) -> str:
	"""Return a known model type or checkpoint name or raise 404."""
	name = (model or request.app.state.model_name or "bilstm").strip()
	if name.lower() in MODEL_TYPES:
		return name.lower()
	if name in _available_models():
		return name
	raise HTTPException(status_code=404, detail="Unknown model. See /models for available names.")


def _model_stats(model_name: str) -> DashboardModelStat:
	"""Describe a model from its checkpoint. Fields are None if there is none."""
	if model_name in _available_models():
		try:
			info = read_checkpoint_info(CHECKPOINT_DIR / model_name)
		except (CheckpointFormatError, OSError) as exc:
			logger.error("Could not read checkpoint %s: %s", model_name, exc)
		else:
			val_ratio = info.get("val_ratio")
			split = None
			if val_ratio is not None:
				split = f"{round((1 - val_ratio) * 100)}/{round(val_ratio * 100)} by engine"
			return DashboardModelStat(trained_on=info.get("dataset"), split=split, params=info["n_parameters"])
	return DashboardModelStat(trained_on=None, split=None, params=None)


def _status_from_rul(rul_value: float) -> str:
	if rul_value < 40.0:
		return "critical"
	if rul_value <= 80.0:
		return "warning"
	return "healthy"


def _engine_label(engine_id: int) -> str:
	return f"FD-{engine_id:03d}"


def _metric_history(predictions_df: pd.DataFrame, label: str, points: int = 6) -> list[float]:
	"""Metric over all predictions up to increasing cycle cut-offs.

	Cut-offs where the metric cannot be computed are left out, so the result is
	empty when there are no true RUL values.
	"""
	if "rul_true" not in predictions_df.columns:
		return []
	scored = predictions_df.dropna(subset=["rul_true", "rul_pred"])
	if scored.empty:
		return []

	cycle_max = int(scored["cycle"].max())
	series: list[float] = []
	for cutoff in np.linspace(max(1, cycle_max // points), cycle_max, num=points, dtype=int):
		window = scored[scored["cycle"] <= cutoff]
		if window.empty:
			continue
		errors = (window["rul_pred"] - window["rul_true"]).to_numpy(dtype=np.float64)
		if label == "RMSE":
			value = float(np.sqrt(np.mean(np.square(errors))))
		elif label == "MAE":
			value = float(np.mean(np.abs(errors)))
		elif label == "R²":
			truth = window["rul_true"].to_numpy(dtype=np.float64)
			tss = float(np.sum(np.square(truth - np.mean(truth))))
			if tss <= 0:
				continue
			value = 1.0 - float(np.sum(np.square(errors))) / tss
		elif label == "NASA":
			value = float(nasa_score(window["rul_true"].to_numpy(), window["rul_pred"].to_numpy()))
		else:
			raise ValueError(f"Unknown metric: {label}")
		series.append(value)
	return series


def _stationarity_payload(sensor_df: pd.DataFrame) -> DashboardStationarity:
	"""Run stationarity tests on sensor_2, leaving out anything not computable."""
	series = pd.to_numeric(sensor_df["sensor_2"], errors="coerce").dropna().to_numpy(dtype=np.float64)
	if series.size < 24 or np.ptp(series) == 0:
		return DashboardStationarity()

	result = DashboardStationarity()
	try:
		result.adf_pvalue = float(adfuller(series, autolag="AIC")[1])
		result.adf_status = "stationary" if result.adf_pvalue < 0.05 else "non-stationary"
	except Exception:
		logger.warning("ADF test failed", exc_info=True)

	try:
		result.kpss_pvalue = float(kpss(series, regression="c", nlags="auto")[1])
		if result.kpss_pvalue < 0.05:
			result.kpss_status = "non-stationary"
		elif result.kpss_pvalue < 0.1:
			result.kpss_status = "borderline"
		else:
			result.kpss_status = "stationary"
	except Exception:
		logger.warning("KPSS test failed", exc_info=True)

	max_lag = min(20, series.size // 2 - 1)
	centered = series - np.mean(series)
	autocorrelation = [np.dot(centered[:-lag], centered[lag:]) for lag in range(1, max_lag + 1)]
	result.acf_lag = int(np.argmax(np.abs(autocorrelation))) + 1
	try:
		result.pacf_lag = int(np.argmax(np.abs(pacf(series, nlags=max_lag)[1:]))) + 1
	except Exception:
		logger.warning("PACF failed", exc_info=True)
	return result


def _load_prediction_frame(dataset: str, model: str) -> pd.DataFrame:
	"""Load saved predictions, or raise 404 when there are none."""
	predictions_df = load_predictions(dataset=dataset, model=model)
	predictions_df["engine_id"] = pd.to_numeric(predictions_df["engine_id"], errors="coerce")
	predictions_df["cycle"] = pd.to_numeric(predictions_df["cycle"], errors="coerce")
	predictions_df["rul_pred"] = pd.to_numeric(predictions_df["rul_pred"], errors="coerce")
	predictions_df = predictions_df.dropna(subset=["engine_id", "cycle", "rul_pred"])
	predictions_df["engine_id"] = predictions_df["engine_id"].astype(int)
	predictions_df["cycle"] = predictions_df["cycle"].astype(int)
	if "rul_true" in predictions_df.columns:
		predictions_df["rul_true"] = pd.to_numeric(predictions_df["rul_true"], errors="coerce")
	if predictions_df.empty:
		raise HTTPException(
			status_code=404,
			detail=f"No predictions saved for {model} on {dataset}. Run scripts/inference.py first.",
		)
	return predictions_df


def _comparison_rows(dataset: str) -> pd.DataFrame:
	"""Saved comparison results for a dataset that include an RMSE, best first."""
	table = load_model_comparison_table()
	table = table[table["Dataset"].astype(str).str.upper() == dataset].copy()
	table["RMSE"] = pd.to_numeric(table["RMSE"], errors="coerce")
	return table.dropna(subset=["RMSE"]).sort_values("RMSE")


def _comparison_items(rows: pd.DataFrame) -> list[DashboardComparisonItem]:
	return [DashboardComparisonItem(name=str(row["Model"]), rmse=float(row["RMSE"])) for _, row in rows.iterrows()]


def _resolve_engine_id(predictions_df: pd.DataFrame, engine_id: int | None) -> int:
	if engine_id is not None:
		return int(engine_id)
	latest = predictions_df.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1)
	return int(latest.sort_values("rul_pred").iloc[0]["engine_id"])


def _build_health_index_points(sensor_df: pd.DataFrame, limit: int) -> list[DashboardHealthIndexPoint]:
	if sensor_df.empty:
		return []
	h_sensor = pd.to_numeric(sensor_df.get("sensor_2"), errors="coerce")
	h_core = pd.to_numeric(sensor_df.get("sensor_11"), errors="coerce")
	h_flow = pd.to_numeric(sensor_df.get("sensor_15"), errors="coerce")
	health_source = pd.DataFrame(
		{
			"cycle": pd.to_numeric(sensor_df["cycle"], errors="coerce"),
			"pc1": h_sensor,
			"pc2": h_core,
			"pc3": h_flow,
		}
	).dropna().tail(limit)
	if health_source.empty:
		return []

	for col in ["pc1", "pc2", "pc3"]:
		mean = health_source[col].mean()
		std = health_source[col].std()
		std = float(std) if std and std > 1e-6 else 1.0
		health_source[col] = (health_source[col] - mean) / std

	points: list[DashboardHealthIndexPoint] = []
	for _, row in health_source.iterrows():
		points.append(
			DashboardHealthIndexPoint(
				cycle=int(row["cycle"]),
				pc1=float(row["pc1"]),
				pc2=float(row["pc2"]),
				pc3=float(row["pc3"]),
			)
		)
	return points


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
	state = request.app.state
	target_name = model_name or state.model_name
	if not target_name:
		raise HTTPException(status_code=503, detail="No model is loaded. Train one with scripts/train.py.")
	if state.model is None or state.model_name != target_name:
		load_serving_model(state, target_name)
	return state.model, state.model_type, state.scaler


def _predict_for_reading(request: Request, reading: SensorReading, model_name: str | None = None) -> RULPrediction:
	model, model_type, scaler = _ensure_model_loaded(request, model_name=model_name)
	start = time.perf_counter()
	reading_array = preprocess_sensor_reading(reading, scaler=scaler)
	window_buffer = _get_or_create_buffer(request, reading.engine_id)
	rul_pred = predict_rul(model=model, reading_array=reading_array, window_buffer=window_buffer)
	request.app.state.latencies_ms.append((time.perf_counter() - start) * 1000.0)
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


@public_router.get("/health", response_model=HealthCheckResponse)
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
	return _available_models()


@router.get("/dashboard/overview", response_model=DashboardOverviewResponse)
def dashboard_overview(
	request: Request,
	dataset: str = Query(default="FD001"),
	model: str | None = Query(default=None),
	limit_engines: int = Query(default=6, ge=3, le=20),
	series_limit: int = Query(default=120, ge=30, le=400),
) -> DashboardOverviewResponse:
	"""Return fully aggregated dashboard payload for the React frontend."""
	dataset = _validated_dataset(dataset)
	active_model = _validated_model(request, model)

	predictions_df = _load_prediction_frame(dataset=dataset, model=active_model)

	latest = (
		predictions_df.sort_values(["engine_id", "cycle"]).groupby("engine_id", as_index=False).tail(1)
	)
	latest = latest.sort_values("rul_pred")

	engine_cards: list[DashboardEngineCard] = []
	for _, row in latest.head(limit_engines).iterrows():
		engine_id = int(row["engine_id"])
		engine_history = predictions_df[predictions_df["engine_id"] == engine_id].sort_values("cycle")
		trend = None
		if len(engine_history) >= 2:
			trend = float(engine_history["rul_pred"].iloc[-1] - engine_history["rul_pred"].iloc[-2])
		rul_value = float(row["rul_pred"])
		engine_cards.append(
			DashboardEngineCard(
				id=_engine_label(engine_id),
				engine_id=engine_id,
				rul=rul_value,
				status=_status_from_rul(rul_value),
				trend=trend,
			)
		)

	critical_engines = [card for card in engine_cards if card.status == "critical"]

	fleet_summary = compute_fleet_summary(predictions_df)
	bucket_counts = DashboardFleetBuckets(
		healthy=int((latest["rul_pred"] > 80.0).sum()),
		warning=int(((latest["rul_pred"] <= 80.0) & (latest["rul_pred"] >= 40.0)).sum()),
		critical=int((latest["rul_pred"] < 40.0).sum()),
	)

	fleet_total = max(1, bucket_counts.healthy + bucket_counts.warning + bucket_counts.critical)
	fleet_health_score = int(round(((bucket_counts.healthy + 0.5 * bucket_counts.warning) / fleet_total) * 100.0))

	latencies = request.app.state.latencies_ms
	latency_ms = float(np.mean(latencies)) if latencies else None

	kpis = [
		DashboardKPI(label="Total Engines", value=fleet_summary["total_engines"], sub="fleet active", color="var(--cyan)"),
		DashboardKPI(label="Critical", value=fleet_summary["critical_engines"], sub="needs attention", color="var(--danger)"),
		DashboardKPI(label="Avg RUL", value=fleet_summary["average_rul"], sub="cycles", color="var(--emerald)"),
		DashboardKPI(label="Inference", value=latency_ms, sub="avg latency (ms)", color="var(--purple)"),
	]

	rul_distribution_series = latest["rul_pred"].to_numpy(dtype=np.float64)
	rul_distribution = DashboardRulDistribution(
		min=float(np.min(rul_distribution_series)) if rul_distribution_series.size else 0.0,
		q1=float(np.percentile(rul_distribution_series, 25)) if rul_distribution_series.size else 0.0,
		median=float(np.percentile(rul_distribution_series, 50)) if rul_distribution_series.size else 0.0,
		q3=float(np.percentile(rul_distribution_series, 75)) if rul_distribution_series.size else 0.0,
		max=float(np.max(rul_distribution_series)) if rul_distribution_series.size else 0.0,
	)

	selected_engine_ids = [card.engine_id for card in engine_cards[:4]]
	selected = predictions_df[predictions_df["engine_id"].isin(selected_engine_ids)].copy()
	selected = selected.sort_values("cycle")
	if selected.empty:
		selected = predictions_df.sort_values("cycle").copy()

	pivot = selected.pivot_table(index="cycle", columns="engine_id", values="rul_pred", aggfunc="mean")
	pivot = pivot.sort_index().tail(series_limit)
	rul_series: list[DashboardSeriesPoint] = []
	for cycle, row in pivot.iterrows():
		point_payload: dict[str, Any] = {
			"cycle": int(cycle),
			"ciHigh": None,
			"ciLow": None,
		}
		for engine_id in selected_engine_ids:
			if engine_id in row.index and not pd.isna(row[engine_id]):
				label = _engine_label(engine_id)
				point_payload[label] = float(row[engine_id])

		primary_value = point_payload.get(_engine_label(selected_engine_ids[0]))
		if primary_value is not None:
			point_payload["ciHigh"] = min(350.0, primary_value + 12.0)
			point_payload["ciLow"] = max(0.0, primary_value - 12.0)

		rul_series.append(DashboardSeriesPoint(**point_payload))

	latest_engine_id = int(latest.iloc[0]["engine_id"])
	sensor_df = load_sensor_data(dataset=dataset, engine_id=latest_engine_id).sort_values("cycle")
	sensor_candidates = [
		("sensor_2", "Fan Inlet Temperature", "deg"),
		("sensor_3", "LPC Outlet Temperature", "deg"),
		("sensor_4", "HPC Outlet Temperature", "deg"),
		("sensor_7", "Core Pressure", "psi"),
		("sensor_8", "Fan Speed", "rpm"),
		("sensor_11", "Core Speed", "rpm"),
		("sensor_13", "Bypass Pressure", "psi"),
		("sensor_15", "Fuel Flow", "kg/s"),
	]

	sensor_health: list[DashboardSensorCard] = []
	for sensor_name, label, unit in sensor_candidates:
		if sensor_name not in sensor_df.columns:
			continue
		values = pd.to_numeric(sensor_df[sensor_name], errors="coerce").dropna()
		if values.empty:
			continue
		current = float(values.iloc[-1])
		trend_value = float(values.iloc[-1] - values.iloc[max(0, len(values) - 6)]) if len(values) > 5 else 0.0
		rolling_mean = float(values.mean())
		rolling_std = float(values.std()) if float(values.std()) > 1e-6 else 1.0
		zscore = abs((current - rolling_mean) / rolling_std)
		if zscore > 2.0:
			health = "crit"
		elif zscore > 1.0:
			health = "warn"
		else:
			health = "good"
		sensor_health.append(
			DashboardSensorCard(
				name=sensor_name.replace("sensor_", "S"),
				label=label,
				value=current,
				unit=unit,
				trend="up" if trend_value >= 0 else "down",
				health=health,
				gauge=max(0.0, min(100.0, 100.0 - zscore * 25.0)),
			)
		)

	metric_colors = {
		"RMSE": "var(--cyan)",
		"MAE": "var(--purple)",
		"R²": "var(--emerald)",
		"NASA": "var(--warning)",
	}
	model_metrics: list[DashboardMetricCard] = []
	for metric_label in ["RMSE", "MAE", "R²", "NASA"]:
		metric_trend = _metric_history(predictions_df, metric_label, points=6)
		model_metrics.append(
			DashboardMetricCard(
				label=metric_label,
				value=metric_trend[-1] if metric_trend else None,
				trend=[round(v, 4) for v in metric_trend],
				color=metric_colors[metric_label],
			)
		)

	model_comparison = _comparison_items(_comparison_rows(dataset).head(3))

	residuals: list[DashboardResidualPoint] = []
	if "rul_true" in predictions_df.columns:
		primary_engine = selected_engine_ids[0] if selected_engine_ids else int(predictions_df.iloc[0]["engine_id"])
		engine_res = predictions_df[predictions_df["engine_id"] == primary_engine].sort_values("cycle")
		engine_res = engine_res.dropna(subset=["rul_true", "rul_pred"]).tail(series_limit)
		for _, row in engine_res.iterrows():
			residuals.append(
				DashboardResidualPoint(
					cycle=int(row["cycle"]),
					residual=float(row["rul_pred"] - row["rul_true"]),
				)
			)

	health_index = _build_health_index_points(sensor_df=sensor_df, limit=series_limit)

	prediction_file = find_prediction_file(dataset, active_model)
	if prediction_file is None:
		raise HTTPException(status_code=404, detail="The prediction file was removed while loading")
	predictions_age_seconds = max(0.0, time.time() - prediction_file.stat().st_mtime)

	return DashboardOverviewResponse(
		timestamp=datetime.now(timezone.utc).isoformat(),
		dataset=dataset,
		active_model=active_model,
		available_models=_available_models(),
		refresh_seconds=15,
		predictions_age_seconds=predictions_age_seconds,
		kpis=kpis,
		fleet_health_score=fleet_health_score,
		fleet_buckets=bucket_counts,
		engines=engine_cards,
		critical_engines=critical_engines,
		rul_distribution=rul_distribution,
		rul_series=rul_series,
		sensor_health=sensor_health,
		model_metrics=model_metrics,
		model_stats=_model_stats(active_model),
		model_comparison=model_comparison,
		stationarity=_stationarity_payload(sensor_df),
		residuals=residuals,
		health_index=health_index,
	)


@router.get("/dashboard/single-engine", response_model=DashboardSingleEngineResponse)
def dashboard_single_engine(
	request: Request,
	dataset: str = Query(default="FD001"),
	model: str | None = Query(default=None),
	engine_id: int | None = Query(default=None, ge=1),
	limit: int = Query(default=180, ge=30, le=500),
) -> DashboardSingleEngineResponse:
	"""Return single-engine RUL series for tab-level drilldown."""
	dataset = _validated_dataset(dataset)
	active_model = _validated_model(request, model)
	predictions_df = _load_prediction_frame(dataset=dataset, model=active_model)

	selected_engine = _resolve_engine_id(predictions_df=predictions_df, engine_id=engine_id)
	engine_df = predictions_df[predictions_df["engine_id"] == selected_engine].sort_values("cycle").tail(limit)
	if engine_df.empty:
		raise HTTPException(status_code=404, detail=f"Engine not found: {selected_engine}")

	margin = 10.0 if "cnn_lstm" in active_model.lower() else 12.0
	points: list[DashboardSingleEnginePoint] = []
	for _, row in engine_df.iterrows():
		rul_val = float(row["rul_pred"])
		points.append(
			DashboardSingleEnginePoint(
				cycle=int(row["cycle"]),
				rul=rul_val,
				ciHigh=min(350.0, rul_val + margin),
				ciLow=max(0.0, rul_val - margin),
			)
		)

	return DashboardSingleEngineResponse(
		dataset=dataset,
		model=active_model,
		engine_id=selected_engine,
		engine_label=_engine_label(selected_engine),
		points=points,
	)


@router.get("/dashboard/model-comparison", response_model=DashboardModelComparisonResponse)
def dashboard_model_comparison(
	dataset: str = Query(default="FD001"),
	limit: int = Query(default=3, ge=1, le=10),
) -> DashboardModelComparisonResponse:
	"""Return model comparison data for tab-level drilldown."""
	dataset = _validated_dataset(dataset)
	rows = _comparison_rows(dataset)
	if rows.empty:
		raise HTTPException(status_code=404, detail=f"No model comparison results saved for {dataset}")
	return DashboardModelComparisonResponse(dataset=dataset, items=_comparison_items(rows.head(limit)))


@router.get("/dashboard/residuals", response_model=DashboardResidualsResponse)
def dashboard_residuals(
	request: Request,
	dataset: str = Query(default="FD001"),
	model: str | None = Query(default=None),
	engine_id: int | None = Query(default=None, ge=1),
	limit: int = Query(default=180, ge=30, le=500),
) -> DashboardResidualsResponse:
	"""Return residual series for a selected engine."""
	dataset = _validated_dataset(dataset)
	active_model = _validated_model(request, model)
	predictions_df = _load_prediction_frame(dataset=dataset, model=active_model)
	if "rul_true" not in predictions_df.columns:
		raise HTTPException(status_code=422, detail="Residuals unavailable: rul_true column missing")

	selected_engine = _resolve_engine_id(predictions_df=predictions_df, engine_id=engine_id)
	engine_df = predictions_df[predictions_df["engine_id"] == selected_engine].sort_values("cycle")
	engine_df = engine_df.dropna(subset=["rul_true", "rul_pred"]).tail(limit)
	if engine_df.empty:
		raise HTTPException(status_code=404, detail=f"Residuals unavailable for engine: {selected_engine}")

	residuals: list[DashboardResidualPoint] = []
	for _, row in engine_df.iterrows():
		residuals.append(
			DashboardResidualPoint(
				cycle=int(row["cycle"]),
				residual=float(row["rul_pred"] - row["rul_true"]),
			)
		)

	return DashboardResidualsResponse(
		dataset=dataset,
		model=active_model,
		engine_id=selected_engine,
		residuals=residuals,
	)


@router.get("/dashboard/health-index", response_model=DashboardHealthIndexResponse)
def dashboard_health_index(
	request: Request,
	dataset: str = Query(default="FD001"),
	model: str | None = Query(default=None),
	engine_id: int | None = Query(default=None, ge=1),
	limit: int = Query(default=180, ge=30, le=500),
) -> DashboardHealthIndexResponse:
	"""Return health index (PC1/PC2/PC3) for a selected engine."""
	dataset = _validated_dataset(dataset)
	active_model = _validated_model(request, model)
	predictions_df = _load_prediction_frame(dataset=dataset, model=active_model)
	selected_engine = _resolve_engine_id(predictions_df=predictions_df, engine_id=engine_id)
	sensor_df = load_sensor_data(dataset=dataset, engine_id=selected_engine).sort_values("cycle")
	points = _build_health_index_points(sensor_df=sensor_df, limit=limit)
	if not points:
		raise HTTPException(status_code=404, detail=f"No sensor data for engine {selected_engine} on {dataset}")

	return DashboardHealthIndexResponse(
		dataset=dataset,
		engine_id=selected_engine,
		points=points,
	)


@router.get("/dashboard/export.csv")
def dashboard_export_csv(
	request: Request,
	kind: str = Query(default="single_engine"),
	dataset: str = Query(default="FD001"),
	model: str | None = Query(default=None),
	engine_id: int | None = Query(default=None, ge=1),
	limit: int = Query(default=180, ge=30, le=500),
) -> StreamingResponse:
	"""Export tab-level dashboard data as CSV."""
	dataset = _validated_dataset(dataset)
	active_model = _validated_model(request, model)
	kind_normalized = kind.strip().lower()

	if kind_normalized not in {"single_engine", "residuals", "health_index", "model_comparison"}:
		raise HTTPException(status_code=422, detail=f"Unsupported export kind: {kind}")

	if kind_normalized == "model_comparison":
		csv_df = _comparison_rows(dataset).head(limit)
	else:
		predictions_df = _load_prediction_frame(dataset=dataset, model=active_model)
		selected_engine = _resolve_engine_id(predictions_df=predictions_df, engine_id=engine_id)
		if kind_normalized == "single_engine":
			csv_df = predictions_df[predictions_df["engine_id"] == selected_engine].sort_values("cycle").tail(limit)
			csv_df = csv_df[[col for col in ["engine_id", "cycle", "rul_pred", "rul_true"] if col in csv_df.columns]]
		elif kind_normalized == "residuals":
			csv_df = predictions_df[predictions_df["engine_id"] == selected_engine].sort_values("cycle")
			csv_df = csv_df.dropna(subset=["rul_true", "rul_pred"]).tail(limit)
			csv_df = csv_df.assign(residual=csv_df["rul_pred"] - csv_df["rul_true"])
			csv_df = csv_df[["engine_id", "cycle", "rul_pred", "rul_true", "residual"]]
		else:
			sensor_df = load_sensor_data(dataset=dataset, engine_id=selected_engine).sort_values("cycle")
			points = _build_health_index_points(sensor_df=sensor_df, limit=limit)
			csv_df = pd.DataFrame([point.model_dump() for point in points])
			csv_df.insert(0, "engine_id", selected_engine)
	if csv_df.empty:
		raise HTTPException(status_code=404, detail="No data to export for this selection")

	buffer = StringIO()
	csv_df.to_csv(buffer, index=False)
	buffer.seek(0)
	filename = f"dashboard_{kind_normalized}_{dataset}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"

	return StreamingResponse(
		iter([buffer.getvalue()]),
		media_type="text/csv",
		headers={"Content-Disposition": f"attachment; filename={filename}"},
	)

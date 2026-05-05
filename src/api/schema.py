"""Pydantic schemas for the RUL serving API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SensorReading(BaseModel):
	"""Single CMAPSS sensor reading payload."""

	model_config = ConfigDict(extra="forbid")

	engine_id: int = Field(..., ge=1)
	cycle: int = Field(..., ge=1)
	op_setting_1: float
	op_setting_2: float
	op_setting_3: float
	sensor_1: float
	sensor_2: float
	sensor_3: float
	sensor_4: float
	sensor_5: float
	sensor_6: float
	sensor_7: float
	sensor_8: float
	sensor_9: float
	sensor_10: float
	sensor_11: float
	sensor_12: float
	sensor_13: float
	sensor_14: float
	sensor_15: float
	sensor_16: float
	sensor_17: float
	sensor_18: float
	sensor_19: float
	sensor_20: float
	sensor_21: float


class RULPrediction(BaseModel):
	"""Single-engine RUL prediction output."""

	model_config = ConfigDict(extra="forbid")

	engine_id: int
	cycle: int
	rul_predicted: float
	confidence_interval_95: tuple[float, float]
	regime: Literal["healthy", "degrading", "critical"]
	model_used: str


class BatchPredictionRequest(BaseModel):
	"""Batch prediction request payload."""

	model_config = ConfigDict(extra="forbid")

	readings: list[SensorReading] = Field(default_factory=list)
	model_name: str


class BatchPredictionResponse(BaseModel):
	"""Batch prediction response payload."""

	model_config = ConfigDict(extra="forbid")

	predictions: list[RULPrediction]
	request_id: str
	processing_time_ms: float


class HealthCheckResponse(BaseModel):
	"""Health probe response payload."""

	model_config = ConfigDict(extra="forbid")

	status: str
	model_loaded: bool
	dataset: str
	uptime_seconds: float

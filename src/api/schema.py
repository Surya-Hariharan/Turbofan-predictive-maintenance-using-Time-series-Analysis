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


class DashboardKPI(BaseModel):
	"""Single top-strip KPI tile."""

	model_config = ConfigDict(extra="forbid")

	label: str
	value: float | None
	sub: str
	color: str


class DashboardFleetBuckets(BaseModel):
	"""Fleet engine counts by regime bucket."""

	model_config = ConfigDict(extra="forbid")

	healthy: int
	warning: int
	critical: int


class DashboardEngineCard(BaseModel):
	"""Engine-level card data used in fleet tables and alerts."""

	model_config = ConfigDict(extra="forbid")

	id: str
	engine_id: int
	rul: float
	status: Literal["healthy", "warning", "critical"]
	trend: float | None


class DashboardSensorCard(BaseModel):
	"""Sensor health tile payload."""

	model_config = ConfigDict(extra="forbid")

	name: str
	label: str
	value: float
	unit: str
	trend: Literal["up", "down"]
	health: Literal["good", "warn", "crit"]
	gauge: float


class DashboardSeriesPoint(BaseModel):
	"""RUL series point for charting selected engines."""

	model_config = ConfigDict(extra="allow")

	cycle: int
	ciHigh: float | None
	ciLow: float | None


class DashboardMetricCard(BaseModel):
	"""Model metric with trend sparkline."""

	model_config = ConfigDict(extra="forbid")

	label: str
	value: float | None
	trend: list[float]
	color: str


class DashboardStationarity(BaseModel):
	"""Stationarity diagnostics. A field is None when it could not be computed."""

	model_config = ConfigDict(extra="forbid")

	adf_pvalue: float | None = None
	kpss_pvalue: float | None = None
	adf_status: Literal["stationary", "non-stationary"] | None = None
	kpss_status: Literal["stationary", "non-stationary", "borderline"] | None = None
	acf_lag: int | None = None
	pacf_lag: int | None = None


class DashboardModelStat(BaseModel):
	"""Active model details from its checkpoint. None when there is no checkpoint."""

	model_config = ConfigDict(extra="forbid")

	trained_on: str | None
	split: str | None
	params: int | None


class DashboardComparisonItem(BaseModel):
	"""Model comparison row used by comparison tab."""

	model_config = ConfigDict(extra="forbid")

	name: str
	rmse: float


class DashboardResidualPoint(BaseModel):
	"""Residual series value by cycle."""

	model_config = ConfigDict(extra="forbid")

	cycle: int
	residual: float


class DashboardHealthIndexPoint(BaseModel):
	"""Health index tab series values."""

	model_config = ConfigDict(extra="forbid")

	cycle: int
	pc1: float
	pc2: float
	pc3: float


class DashboardRulDistribution(BaseModel):
	"""RUL distribution summary statistics."""

	model_config = ConfigDict(extra="forbid")

	min: float
	q1: float
	median: float
	q3: float
	max: float


class DashboardOverviewResponse(BaseModel):
	"""Full dashboard payload consumed by the React frontend."""

	model_config = ConfigDict(extra="forbid")

	timestamp: str
	dataset: str
	active_model: str
	available_models: list[str]
	refresh_seconds: int
	predictions_age_seconds: float
	kpis: list[DashboardKPI]
	fleet_health_score: int
	fleet_buckets: DashboardFleetBuckets
	engines: list[DashboardEngineCard]
	critical_engines: list[DashboardEngineCard]
	rul_distribution: DashboardRulDistribution
	rul_series: list[DashboardSeriesPoint]
	sensor_health: list[DashboardSensorCard]
	model_metrics: list[DashboardMetricCard]
	model_stats: DashboardModelStat
	model_comparison: list[DashboardComparisonItem]
	stationarity: DashboardStationarity
	residuals: list[DashboardResidualPoint]
	health_index: list[DashboardHealthIndexPoint]


class DashboardSingleEnginePoint(BaseModel):
	"""Single-engine RUL point with confidence interval."""

	model_config = ConfigDict(extra="forbid")

	cycle: int
	rul: float
	ciHigh: float
	ciLow: float


class DashboardSingleEngineResponse(BaseModel):
	"""Single-engine drilldown payload."""

	model_config = ConfigDict(extra="forbid")

	dataset: str
	model: str
	engine_id: int
	engine_label: str
	points: list[DashboardSingleEnginePoint]


class DashboardModelComparisonResponse(BaseModel):
	"""Model-comparison drilldown payload."""

	model_config = ConfigDict(extra="forbid")

	dataset: str
	items: list[DashboardComparisonItem]


class DashboardResidualsResponse(BaseModel):
	"""Residual-series drilldown payload."""

	model_config = ConfigDict(extra="forbid")

	dataset: str
	model: str
	engine_id: int
	residuals: list[DashboardResidualPoint]


class DashboardHealthIndexResponse(BaseModel):
	"""Health-index drilldown payload."""

	model_config = ConfigDict(extra="forbid")

	dataset: str
	engine_id: int
	points: list[DashboardHealthIndexPoint]

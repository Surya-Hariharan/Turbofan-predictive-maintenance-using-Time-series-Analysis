"""Request and response bodies of the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

from src.data.ingestion import FEATURES

Dataset = Literal["FD001", "FD002", "FD003", "FD004"]
ModelType = Literal["bilstm", "cnn_lstm"]
Status = Literal["healthy", "warning", "critical"]

SensorReading = create_model(
    "SensorReading",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    __doc__="One cycle of one engine: three operating settings and 21 sensors.",
    engine_id=(int, Field(ge=1)),
    cycle=(int, Field(ge=1)),
    **{name: (float, ...) for name in FEATURES},
)


class Prediction(BaseModel):
    """Predicted RUL. ``low`` and ``high`` come from the model's validation errors."""

    engine_id: int
    cycle: int
    rul: float
    low: float
    high: float
    status: Status


class PredictionRequest(BaseModel):
    """Readings in cycle order. A reading with cycle 1 starts an engine afresh."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    dataset: Dataset = "FD001"
    model: ModelType = "bilstm"
    readings: list[SensorReading] = Field(min_length=1, max_length=1000)


class Health(BaseModel):
    status: Literal["ok"]
    models_available: int


class ModelInfo(BaseModel):
    """Facts recorded in a checkpoint."""

    dataset: Dataset
    model: ModelType
    parameters: int
    window_size: int
    max_rul: int
    seed: int
    trained_at: str
    interval: float
    error_band: float


class Metrics(BaseModel):
    rmse: float
    mae: float
    r2: float
    nasa: float


class LeaderboardRow(BaseModel):
    """Test RMSE against capped RUL, averaged over the benchmark seeds."""

    name: str
    rmse_mean: float
    rmse_std: float | None


class EngineSummary(BaseModel):
    """State of a test engine at its last recorded cycle."""

    engine_id: int
    cycle: int
    rul: float
    rul_true: float
    status: Status


class Overview(BaseModel):
    """The whole test fleet for one model."""

    model_info: ModelInfo
    predictions_age_seconds: float
    outdated: bool = Field(description="The model was retrained after these predictions were made")
    average_rul: float
    counts: dict[Status, int]
    metrics: Metrics
    leaderboard: list[LeaderboardRow]
    engines: list[EngineSummary]

    model_config = ConfigDict(protected_namespaces=())


class EnginePoint(BaseModel):
    cycle: int
    rul: float
    low: float
    high: float
    rul_true: float
    health_index: float


class SensorSummary(BaseModel):
    """Latest value, and the shift since the engine's first cycles in standard deviations."""

    name: str
    label: str
    unit: str
    value: float
    drift: float


class Stationarity(BaseModel):
    adf_p: float
    kpss_p: float
    verdict: Literal["stationary", "non-stationary", "unclear"]


class EngineDetail(BaseModel):
    engine_id: int
    points: list[EnginePoint]
    sensors: list[SensorSummary]
    stationarity: Stationarity | None

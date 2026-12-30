"""RUL prediction API. Start it with: uvicorn src.api.main:app"""

from __future__ import annotations

import logging
import uuid
from typing import Annotated, Any

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, Path, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api import service
from src.api.schema import (
    Dataset,
    EngineDetail,
    Health,
    ModelInfo,
    ModelType,
    Overview,
    Prediction,
    PredictionRequest,
)
from src.api.security import API_KEY_HEADER, get_cors_origins, require_api_key
from src.config import REPO_ROOT
from src.models.predictor import CheckpointError

load_dotenv(REPO_ROOT / ".env")
logger = logging.getLogger("uvicorn.error")

app = FastAPI(title="Turbofan RUL API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", API_KEY_HEADER],
)
router = APIRouter(dependencies=[Depends(require_api_key)])

DatasetQuery = Annotated[Dataset, Query()]
ModelQuery = Annotated[ModelType, Query()]
EngineId = Annotated[int, Path(ge=1)]


@app.exception_handler(FileNotFoundError)
def missing_file(request: Request, exc: FileNotFoundError) -> JSONResponse:
    """Say what is missing, but not where: an OSError with an errno names a path."""
    logger.warning("%s: %s", request.url.path, exc)
    detail = str(exc) if exc.errno is None else "A required file is missing on the server"
    return JSONResponse({"detail": detail.replace(str(REPO_ROOT), "").strip()}, status_code=404)


@app.exception_handler(CheckpointError)
def unreadable_checkpoint(request: Request, exc: CheckpointError) -> JSONResponse:
    logger.error("%s: %s", request.url.path, exc)
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.exception_handler(Exception)
def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Log the details and give the client only a reference to them."""
    error_id = uuid.uuid4()
    logger.error("Error %s on %s", error_id, request.url.path, exc_info=exc)
    return JSONResponse({"detail": f"Internal error. Quote {error_id} when reporting it."}, status_code=500)


@app.get("/health")
def health() -> Health:
    """Liveness check. The only endpoint without an API key."""
    return Health(status="ok", models_available=len(service.available_models()))


@router.get("/models")
def models() -> list[ModelInfo]:
    """Trained models that can be used."""
    return service.available_models()


@router.post("/predict", responses={409: {"description": "Cycles out of order"}})
def predict(request: PredictionRequest) -> list[Prediction]:
    """Predict RUL after each reading. Earlier readings of an engine are remembered."""
    try:
        return service.predict_live(request.dataset, request.model, request.readings)
    except ValueError as exc:
        if isinstance(exc, CheckpointError):
            raise
        return JSONResponse({"detail": str(exc)}, status_code=409)


@router.get("/fleet")
def fleet(dataset: DatasetQuery = "FD001", model: ModelQuery = "bilstm") -> Overview:
    """Saved predictions for all test engines."""
    return service.overview(dataset, model)


@router.get("/fleet/{engine_id}")
def engine(engine_id: EngineId, dataset: DatasetQuery = "FD001", model: ModelQuery = "bilstm") -> EngineDetail:
    """Predictions and diagnostics for one test engine."""
    return service.engine_detail(dataset, model, engine_id)


@router.get("/fleet/{engine_id}/export.csv", response_class=Response)
def export(engine_id: EngineId, dataset: DatasetQuery = "FD001", model: ModelQuery = "bilstm") -> Any:
    """The same engine's data as CSV."""
    table = service.engine_table(dataset, model, engine_id)
    name = f"{model}_{dataset}_engine_{engine_id}.csv"
    return Response(
        table.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}"'},
    )


app.include_router(router)

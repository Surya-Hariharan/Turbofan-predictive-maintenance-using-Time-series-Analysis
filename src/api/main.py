"""FastAPI application entry point for RUL serving."""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

from dotenv import load_dotenv
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import _available_models, load_serving_model, public_router, router
from src.api.security import API_KEY_ENV, API_KEY_HEADER, get_cors_origins

load_dotenv()

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
	"""Initialize and release serving resources."""
	app.state.start_time = time.time()
	app.state.window_buffers: dict[int, deque] = {}
	app.state.prediction_history: dict[int, list] = {}
	app.state.model = None
	app.state.scaler = None
	app.state.model_type = None
	app.state.model_name = None
	app.state.latencies_ms = deque(maxlen=100)
	app.state.dataset = os.getenv("RUL_SERVING_DATASET", "FD001")

	if not os.getenv(API_KEY_ENV, "").strip():
		logger.warning("%s is not set. Every endpoint except /health will return 503.", API_KEY_ENV)

	model_name = os.getenv("RUL_SERVING_MODEL", "").strip()
	if not model_name:
		model_name = next(iter(_available_models()), "")
	if model_name:
		try:
			load_serving_model(app.state, model_name)
		except HTTPException as exc:
			logger.error("Starting without a model. RUL_SERVING_MODEL=%s: %s", model_name, exc.detail)

	yield

	app.state.model = None
	app.state.scaler = None


app = FastAPI(
	title="Turbofan RUL Serving API",
	version="1.0.0",
	docs_url="/docs",
	redoc_url="/redoc",
	lifespan=lifespan,
)

app.add_middleware(
	CORSMiddleware,
	allow_origins=get_cors_origins(),
	allow_credentials=False,
	allow_methods=["GET", "POST"],
	allow_headers=["Content-Type", API_KEY_HEADER],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
	"""Log basic request latency and response status."""
	start = time.perf_counter()
	response = await call_next(request)
	latency_ms = (time.perf_counter() - start) * 1000.0
	print(f"{request.method} {request.url.path} -> {response.status_code} ({latency_ms:.2f} ms)")
	return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
	"""Return a clean 422 validation payload."""
	return JSONResponse(
		status_code=422,
		content={
			"error": "Validation error",
			"detail": exc.errors(),
			"path": str(request.url.path),
		},
	)


@app.exception_handler(Exception)
async def internal_exception_handler(request: Request, exc: Exception) -> JSONResponse:
	"""Log the error and return a reference to it without internal details."""
	error_id = str(uuid.uuid4())
	logger.error("Unhandled error %s on %s", error_id, request.url.path, exc_info=exc)
	return JSONResponse(
		status_code=500,
		content={
			"error": "Internal server error",
			"detail": f"Quote error ID {error_id} when reporting this.",
			"path": str(request.url.path),
		},
	)


app.include_router(public_router)
app.include_router(router)


if __name__ == "__main__":
	uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)

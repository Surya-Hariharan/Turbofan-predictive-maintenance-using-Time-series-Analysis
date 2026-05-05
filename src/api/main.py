"""FastAPI application entry point for RUL serving."""

from __future__ import annotations

import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import CHECKPOINT_DIR, _infer_model_type_from_name, router
from src.api.utils import load_model_for_serving

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
	"""Initialize and release serving resources."""
	app.state.start_time = time.time()
	app.state.window_buffers: dict[int, deque] = {}
	app.state.prediction_history: dict[int, list] = {}
	app.state.model = None
	app.state.scaler = None
	app.state.model_type = None
	app.state.dataset = os.getenv("RUL_SERVING_DATASET", "FD001")

	default_model_name = os.getenv("RUL_SERVING_MODEL", "")
	if not default_model_name:
		available = sorted(CHECKPOINT_DIR.glob("*.pt"))
		if available:
			default_model_name = available[0].name

	app.state.model_name = default_model_name
	if default_model_name:
		model_path = CHECKPOINT_DIR / default_model_name
		if model_path.exists():
			model_type = _infer_model_type_from_name(default_model_name)
			model = load_model_for_serving(model_path=model_path, model_type=model_type)
			app.state.model = model
			app.state.model_type = model_type
			app.state.scaler = getattr(model, "_serving_scaler", None)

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
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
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
	"""Return a normalized 500 error payload."""
	return JSONResponse(
		status_code=500,
		content={
			"error": "Internal server error",
			"detail": str(exc),
			"path": str(request.url.path),
		},
	)


app.include_router(router)


if __name__ == "__main__":
	uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=False)

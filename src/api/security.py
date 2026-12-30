"""API-key authentication and CORS settings for the serving API."""

from __future__ import annotations

import os
import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader


API_KEY_HEADER = "X-API-Key"
API_KEY_ENV = "RUL_API_KEY"
CORS_ORIGINS_ENV = "RUL_CORS_ORIGINS"
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://localhost:5173"

_api_key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def require_api_key(provided: str | None = Security(_api_key_header)) -> None:
	"""Reject requests without the configured key.

	If the server has no key configured, requests are refused rather than
	served without protection.
	"""
	expected = os.getenv(API_KEY_ENV, "").strip()
	if not expected:
		raise HTTPException(
			status_code=503,
			detail=f"The server has no API key configured. Set {API_KEY_ENV} and restart.",
		)
	if provided is None or not secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
		raise HTTPException(status_code=401, detail="Missing or invalid API key")


def get_cors_origins() -> list[str]:
	"""Return the browser origins that may call the API."""
	configured = os.getenv(CORS_ORIGINS_ENV, "").strip() or DEFAULT_CORS_ORIGINS
	origins = [origin.strip().rstrip("/") for origin in configured.split(",") if origin.strip()]
	if "*" in origins:
		raise ValueError(f"{CORS_ORIGINS_ENV} must list specific origins, not '*'")
	return origins

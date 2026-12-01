"""API-key authentication (AUTH_MODE=api_key) and caller identity for rate limiting."""

from __future__ import annotations

import hashlib
import hmac

from fastapi import HTTPException, Request

from legal_rag.obs.metrics import HTTP_REJECTS
from legal_rag.settings import get_settings


def _presented_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return request.headers.get("x-api-key") or None


def principal(request: Request) -> str:
    """Who is calling: a short hash of the API key, or the client IP when auth is off.

    Raises 401 when auth is on and the key is missing/wrong. Keys are compared in
    constant time and never logged.
    """
    settings = get_settings()
    if settings.auth_mode == "none":
        return f"ip:{request.client.host if request.client else 'unknown'}"
    key = _presented_key(request)
    if key:
        for valid in settings.api_key_list:
            if hmac.compare_digest(key.encode(), valid.encode()):
                return "key:" + hashlib.sha256(valid.encode()).hexdigest()[:12]
    HTTP_REJECTS.labels("auth").inc()
    raise HTTPException(status_code=401, detail="Missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})

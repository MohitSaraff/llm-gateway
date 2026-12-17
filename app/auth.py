"""Simple API-key authentication for gateway clients."""

from __future__ import annotations

import hashlib
import hmac

from fastapi import HTTPException, Request, status

from app.config import Settings, get_settings


def _extract_api_key(request: Request) -> str | None:
    auth_header = request.headers.get("Authorization")
    if auth_header:
        parts = auth_header.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
            if token:
                return token

    header_key = request.headers.get("X-API-Key")
    if header_key and header_key.strip():
        return header_key.strip()

    return None


def api_key_fingerprint(api_key: str) -> str:
    """Return a short non-reversible identifier safe for logs, metrics, and Redis keys."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]


async def require_api_key(request: Request) -> str:
    """Validate the caller's API key and return its fingerprint."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    provided = _extract_api_key(request)
    if not provided:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": {
                    "message": "Missing API key. Supply Authorization: Bearer <key> or X-API-Key.",
                    "type": "authentication_error",
                    "code": "missing_api_key",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    valid_keys = settings.valid_api_keys
    if not any(hmac.compare_digest(provided, candidate) for candidate in valid_keys):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": {
                    "message": "Invalid API key.",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        )

    key_id = api_key_fingerprint(provided)
    request.state.api_key_id = key_id
    return key_id

"""
Token checks for the SoakinGarri meme API, using the SoakinGarri backend.

Each request must carry ``Authorization: Bearer <access_token>``, the token the
backend issues at ``POST /api/v1/auth/login``. This module does not check the
token's signature itself. It forwards the token to the backend's
``GET /api/v1/auth/me`` and accepts the request only when that call returns the
user and the account is active and verified.

Results are cached for a short time (``SOAKINGARRI_AUTH_CACHE_SECONDS``, default
60), so the backend is not called on every request. A revoked token can keep
working for up to that long.

Tool access is not checked yet, because the backend profile does not include
it. Every active, verified user can use the meme routes until it does.

Configuration (environment variables):
    SOAKINGARRI_AUTH_ME_URL          default: https://api.soakingarri.com/api/v1/auth/me
    SOAKINGARRI_AUTH_CACHE_SECONDS   default: 60

Example:
    >>> user = check_token(token)  # doctest: +SKIP
    >>> user["email"]  # doctest: +SKIP
    'someone@example.com'
"""

import hashlib
import os
import time
from typing import Any, Dict, Optional, Tuple

import httpx
from fastapi import Header, HTTPException, Request

AUTH_ME_URL: str = os.getenv(
    "SOAKINGARRI_AUTH_ME_URL", "https://api.soakingarri.com/api/v1/auth/me"
).strip()
CACHE_SECONDS: int = int(os.getenv("SOAKINGARRI_AUTH_CACHE_SECONDS", "60"))
TIMEOUT_SECONDS: float = 5.0

# token hash -> (expiry time, user dict). Only valid users are cached.
_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def clear_cache() -> None:
    """
    Forget every cached user, so the next request asks the backend again.

    Example:
        >>> clear_cache()
        >>> _cache
        {}
    """
    _cache.clear()


def _cache_key(token: str) -> str:
    """
    Return a SHA-256 hash of the token, so raw tokens are never stored as cache keys.

    Args:
        token: The raw bearer token.

    Returns:
        A 64-character hex string.

    Example:
        >>> len(_cache_key("abc"))
        64
        >>> _cache_key("abc") == _cache_key("abc")
        True
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def fetch_me(token: str) -> httpx.Response:
    """
    Call the backend's ``/auth/me`` endpoint with the given token.

    Args:
        token: The raw bearer token.

    Returns:
        The HTTP response from the backend.

    Raises:
        httpx.HTTPError: If the backend cannot be reached or times out.

    Example:
        >>> r = fetch_me(token)  # doctest: +SKIP
        >>> r.status_code  # doctest: +SKIP
        200
    """
    return httpx.get(
        AUTH_ME_URL,
        headers={"Authorization": f"Bearer {token}"},
        timeout=TIMEOUT_SECONDS,
    )


def check_token(token: str) -> Dict[str, Any]:
    """
    Check a token with the backend and return the user it belongs to.

    Args:
        token: The raw bearer token.

    Returns:
        The user dictionary from the backend (``id``, ``email``, ``is_active``, ...).

    Raises:
        HTTPException: 401 if the backend rejects the token.
        HTTPException: 403 if the account is inactive or the email is not verified.
        HTTPException: 503 if the backend cannot be reached or returns an error.

    Example:
        >>> check_token(token)  # doctest: +SKIP
        {'id': '...', 'email': 'someone@example.com', 'is_active': True, 'is_verified': True, ...}
        >>> check_token("bad-token")  # doctest: +SKIP
        Traceback (most recent call last):
        HTTPException: 401
    """
    key = _cache_key(token)
    now = time.time()
    cached = _cache.get(key)
    if cached and cached[0] > now:
        return cached[1]

    try:
        response = fetch_me(token)
    except httpx.HTTPError:
        raise HTTPException(status_code=503, detail="Authentication service unavailable")

    if response.status_code == 401:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    if response.status_code != 200:
        raise HTTPException(status_code=503, detail="Authentication service error")

    user: Dict[str, Any] = response.json()
    if not user.get("is_active"):
        raise HTTPException(status_code=403, detail="Account is inactive")
    if not user.get("is_verified"):
        raise HTTPException(status_code=403, detail="Email address is not verified")

    _cache[key] = (now + CACHE_SECONDS, user)
    return user


def require_user(request: Request, authorization: Optional[str] = Header(None)) -> Dict[str, Any]:
    """
    FastAPI dependency: require a valid SoakinGarri sign-in.

    The token is read from the ``Authorization: Bearer`` header first. If there
    is no header, the ``access_token`` cookie set by the website's login is used,
    so signed-in users on soakingarri.com don't need to send a header.

    Args:
        request: The incoming request, supplied by FastAPI. Its cookies are read here.
        authorization: The ``Authorization`` header, supplied by FastAPI.

    Returns:
        The user dictionary from the backend.

    Raises:
        HTTPException: 401 if neither a header nor the cookie holds a token, or the token is rejected.
        HTTPException: 403 if the account is inactive or unverified.
        HTTPException: 503 if the backend is unavailable.

    Example:
        >>> @app.get("/assets")  # doctest: +SKIP
        ... def list_assets(user=Depends(require_user)):
        ...     return {"user": user["id"]}
        >>> require_user(request_without_token, None)  # doctest: +SKIP
        Traceback (most recent call last):
        HTTPException: 401
    """
    token = None
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip() or None
    if not token:
        token = (request.cookies.get("access_token") or "").strip() or None
    if not token:
        raise HTTPException(status_code=401, detail="Missing sign-in")
    return check_token(token)

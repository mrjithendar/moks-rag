"""Signing in to the playground.

A person pastes a rag-api token whose service may use the playground. rag-api answers with a cookie
that names the service and is signed with a key derived from that token: HttpOnly (scripts cannot
read it), Secure, SameSite=Strict, and sent only under /playground. The token itself is not stored
in the browser, no new secret is needed, and rotating or removing the token ends its sessions.
What the service may do is read from the access policy on every request.

jithendar.com is one origin shared with other tools, so state stays out of localStorage, and a
request that changes something must also carry the X-Playground header.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import time

from fastapi import HTTPException, Request, status

from rag_api.auth import Principal, TokenRegistry, request_id_of

COOKIE = "rag_playground_session"
CSRF_HEADER = "x-playground"
_PURPOSE = b"rag-playground-session-v1"


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _signature(token: str, payload: str) -> str:
    key = hmac.new(token.encode(), _PURPOSE, hashlib.sha256).digest()
    return _b64(hmac.new(key, payload.encode(), hashlib.sha256).digest())


def issue(registry: TokenRegistry, service: str, hours: float | None) -> str:
    token = registry.token_of(service)
    assert token is not None
    expires = int(time.time() + hours * 3600) if hours else None
    payload = _b64(json.dumps({"s": service, "e": expires}).encode())
    return f"{payload}.{_signature(token, payload)}"


def service_of(registry: TokenRegistry, cookie: str) -> str | None:
    """The service a session cookie belongs to, while it is valid."""
    payload, _, signature = cookie.partition(".")
    try:
        data = json.loads(_unb64(payload))
        service, expires = str(data["s"]), data["e"]
    except (binascii.Error, ValueError, KeyError, TypeError):
        return None
    token = registry.token_of(service)
    if token is None or not hmac.compare_digest(_signature(token, payload), signature):
        return None
    if expires is not None and time.time() > expires:
        return None
    return service


def require_playground(request: Request) -> Principal:
    """A signed-in browser, or an API caller with its bearer token, that may use the playground."""
    registry: TokenRegistry = request.app.state.tokens
    request_id = request_id_of(request)
    authorization = request.headers.get("authorization") or ""
    principal: Principal | None = None
    if authorization.startswith("Bearer "):
        principal = registry.resolve(
            authorization.removeprefix("Bearer ").strip(), "unknown", request_id
        )
    else:
        service = service_of(registry, request.cookies.get(COOKIE, ""))
        if service is not None:
            principal = registry.principal_of(service, "unknown", request_id)
            if request.method not in ("GET", "HEAD") and CSRF_HEADER not in request.headers:
                raise HTTPException(status.HTTP_403_FORBIDDEN, "Missing the X-Playground header")
    if principal is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in to use the playground")
    if not principal.can_playground:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            f"Service '{principal.service}' may not use the playground",
        )
    request.state.service_name = principal.service
    request.state.auth = "playground"
    return principal

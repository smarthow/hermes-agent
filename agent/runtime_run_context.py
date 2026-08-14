"""Concurrency-safe correlation for SmartHow runtime model requests."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Iterator


RUNTIME_RUN_HEADER = "X-SmartHow-Runtime-Run-Id"
_runtime_run_id: ContextVar[str | None] = ContextVar(
    "smarthow_runtime_run_id",
    default=None,
)


def get_runtime_run_id() -> str | None:
    return _runtime_run_id.get()


def set_runtime_run_id(run_id: str | None) -> Token:
    normalized = str(run_id or "").strip()
    return _runtime_run_id.set(normalized or None)


def reset_runtime_run_id(token: Token) -> None:
    _runtime_run_id.reset(token)


@contextmanager
def runtime_run_context(run_id: str | None) -> Iterator[None]:
    token = set_runtime_run_id(run_id)
    try:
        yield
    finally:
        reset_runtime_run_id(token)


def with_runtime_run_header(
    kwargs: dict[str, Any],
    *,
    base_url: Any,
) -> dict[str, Any]:
    """Inject the current run only into the SmartHow LLM gateway.

    A copy is returned so shared request overrides remain immutable. The URL
    gate prevents an internal run identifier from leaking to provider APIs if
    a fallback routes away from the SmartHow control plane.
    """
    run_id = get_runtime_run_id()
    normalized_url = str(base_url or "").lower()
    if not run_id or "/api/v2/runtime/llm/" not in normalized_url:
        return kwargs
    result = dict(kwargs)
    existing = result.get("extra_headers")
    headers = dict(existing) if isinstance(existing, dict) else {}
    headers[RUNTIME_RUN_HEADER] = run_id
    result["extra_headers"] = headers
    return result

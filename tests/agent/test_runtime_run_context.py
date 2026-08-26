from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from agent import auxiliary_client as auxiliary
from agent.runtime_run_context import (
    RUNTIME_RUN_HEADER,
    get_runtime_run_id,
    runtime_run_context,
    with_runtime_run_header,
)
from agent.auxiliary_client import _build_call_kwargs


def test_runtime_run_header_is_scoped_and_preserves_existing_headers():
    kwargs = {"extra_headers": {"X-Existing": "value"}}
    base_url = "https://agents-api-dev.smarthow.com/api/v2/runtime/llm/agent-1/v1"

    with runtime_run_context("run_123"):
        result = with_runtime_run_header(kwargs, base_url=base_url)
        assert result["extra_headers"] == {
            "X-Existing": "value",
            RUNTIME_RUN_HEADER: "run_123",
        }

    assert kwargs == {"extra_headers": {"X-Existing": "value"}}
    assert get_runtime_run_id() is None


def test_runtime_run_header_never_leaks_to_provider_fallback():
    kwargs = {"model": "example"}
    with runtime_run_context("run_private"):
        assert (
            with_runtime_run_header(
                kwargs,
                base_url="https://api.openai.com/v1",
            )
            is kwargs
        )


def test_auxiliary_call_builder_injects_the_same_run_context():
    base_url = "https://backend/api/v2/runtime/llm/agent-1/v1"
    with runtime_run_context("run_aux"):
        kwargs = _build_call_kwargs(
            provider="custom",
            model="model",
            messages=[],
            base_url=base_url,
        )
    assert kwargs["extra_headers"][RUNTIME_RUN_HEADER] == "run_aux"


def test_concurrent_runs_do_not_cross_attribute():
    base_url = "https://backend/api/v2/runtime/llm/agent-1/v1"

    def render(run_id: str) -> str:
        with runtime_run_context(run_id):
            return with_runtime_run_header({}, base_url=base_url)["extra_headers"][
                RUNTIME_RUN_HEADER
            ]

    run_ids = [f"run_{index}" for index in range(50)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert list(executor.map(render, run_ids)) == run_ids


def test_auxiliary_call_merges_explicit_headers_without_erasing_run_id(monkeypatch):
    captured = {}
    base_url = "https://backend/api/v2/runtime/llm/agent-1/v1"

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=object())])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions()),
        base_url=base_url,
    )
    monkeypatch.setattr(
        auxiliary,
        "_resolve_task_provider_model",
        lambda *args, **kwargs: (
            "custom", "model", base_url, "token", "chat_completions",
        ),
    )
    monkeypatch.setattr(
        auxiliary, "_get_cached_client", lambda *args, **kwargs: (client, "model"),
    )
    monkeypatch.setattr(
        auxiliary, "_validate_llm_response", lambda response, task, **kwargs: response,
    )

    with runtime_run_context("run_aux_headers"):
        auxiliary.call_llm(
            provider="custom",
            model="model",
            messages=[{"role": "user", "content": "hello"}],
            extra_headers={
                "x-initiator": "user",
                RUNTIME_RUN_HEADER: "spoofed-run",
            },
        )

    assert captured["extra_headers"] == {
        "x-initiator": "user",
        RUNTIME_RUN_HEADER: "run_aux_headers",
    }


def test_auxiliary_retry_preserves_explicit_headers_and_run_id(monkeypatch):
    captured = {}
    base_url = "https://backend/api/v2/runtime/llm/agent-1/v1"

    class _Completions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=object())])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=_Completions()),
        base_url=base_url,
    )
    monkeypatch.setattr(
        auxiliary, "_get_cached_client", lambda *args, **kwargs: (client, "model"),
    )
    monkeypatch.setattr(
        auxiliary, "_validate_llm_response", lambda response, task, **kwargs: response,
    )

    with runtime_run_context("run_aux_retry"):
        auxiliary._retry_same_provider_sync(
            task=None,
            resolved_provider="custom",
            resolved_model="model",
            resolved_base_url=base_url,
            resolved_api_key="token",
            resolved_api_mode="chat_completions",
            main_runtime=None,
            final_model="model",
            messages=[{"role": "user", "content": "hello"}],
            temperature=None,
            max_tokens=None,
            tools=None,
            effective_timeout=30.0,
            effective_extra_body={},
            reasoning_config=None,
            extra_headers={"x-initiator": "user"},
        )

    assert captured["extra_headers"] == {
        "x-initiator": "user",
        RUNTIME_RUN_HEADER: "run_aux_retry",
    }

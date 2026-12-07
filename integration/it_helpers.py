# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the integration tests: stack URLs, polling, raw searches."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, TypeVar

import pytest
import requests
from opentelemetry import trace
from opentelemetry.util._once import Once

from opensearch_genai_observability_sdk_py._otel_logs import logs_api as _logs
from opensearch_genai_observability_sdk_py._otel_logs import logs_api_internal

OPENSEARCH_URL = os.environ.get("SDKPY_IT_OPENSEARCH_URL", "http://localhost:19400")
OTLP_HTTP_URL = os.environ.get("SDKPY_IT_OTLP_HTTP_URL", "http://localhost:19318")
OTLP_GRPC_URL = os.environ.get("SDKPY_IT_OTLP_GRPC_URL", "grpc://localhost:19317")
DATA_PREPPER_GRPC_URL = os.environ.get("SDKPY_IT_DATA_PREPPER_GRPC_URL", "grpc://localhost:19890")
SPAN_INDEX = "otel-v1-apm-span-*"
EVALUATION_INDEX = "otel-v1-genai-evaluation*"
LOGS_INDEX = "logs-otel-v1*"
# Data Prepper buffers and OpenSearch refreshes: telemetry takes a few seconds to land.
WAIT_SECONDS = float(os.environ.get("SDKPY_IT_WAIT_SECONDS", "120"))

T = TypeVar("T")


def reset_otel() -> None:
    """Forget the global TracerProvider and LoggerProvider, so register() can set new ones.

    OpenTelemetry sets each global provider once per process. The tests call
    register() with different settings, so they reset the globals between
    tests (private OTel API, tests only).
    """
    trace._TRACER_PROVIDER_SET_ONCE = Once()  # type: ignore[attr-defined]
    trace._TRACER_PROVIDER = None  # type: ignore[attr-defined]
    logs_api_internal._LOGGER_PROVIDER_SET_ONCE = Once()  # type: ignore[attr-defined]
    logs_api_internal._LOGGER_PROVIDER = None  # type: ignore[attr-defined]
    assert _logs.get_logger_provider() is not None


def flush() -> None:
    """Export everything the global providers hold."""
    tp = trace.get_tracer_provider()
    if hasattr(tp, "force_flush"):
        tp.force_flush()
    lp = _logs.get_logger_provider()
    if hasattr(lp, "force_flush"):
        lp.force_flush()


def wait_for(fetch: Callable[[], T], ready: Callable[[T], bool], what: str) -> T:
    """Poll ``fetch()`` until ``ready(result)``; fail after WAIT_SECONDS."""
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        result = fetch()
        if ready(result):
            return result
        if time.monotonic() > deadline:
            got = f"{len(result)} found" if isinstance(result, list) else repr(result)[:500]
            pytest.fail(f"Timed out after {WAIT_SECONDS:.0f}s waiting for {what} ({got})")
        time.sleep(1)


def search(index: str, query: dict[str, Any], size: int = 100) -> list[dict[str, Any]]:
    """``_source`` of the documents of *index* matching *query* (no index: none)."""
    resp = requests.post(
        f"{OPENSEARCH_URL}/{index}/_search",
        params={"ignore_unavailable": "true", "allow_no_indices": "true"},
        json={"size": size, "query": query},
        timeout=30,
    )
    resp.raise_for_status()
    return [h["_source"] for h in resp.json()["hits"]["hits"]]


def spans_of_service(service: str) -> list[dict[str, Any]]:
    return search(SPAN_INDEX, {"term": {"serviceName": service}}, size=500)


def evaluation_events(query: dict[str, Any]) -> list[dict[str, Any]]:
    return search(EVALUATION_INDEX, query, size=500)


def wait_for_spans(service: str, count: int) -> list[dict[str, Any]]:
    return wait_for(
        lambda: spans_of_service(service),
        lambda docs: len(docs) >= count,
        f"{count} spans of service {service}",
    )


def wait_for_events(query: dict[str, Any], count: int) -> list[dict[str, Any]]:
    return wait_for(
        lambda: evaluation_events(query),
        lambda docs: len(docs) >= count,
        f"{count} evaluation events matching {query}",
    )

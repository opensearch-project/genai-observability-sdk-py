# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fixtures for the integration tests: a real OpenSearch, Data Prepper and OTel Collector.

Start the stack first (see "Integration tests" in CONTRIBUTING.md)::

    docker compose -p sdkpy-it -f integration/stack/docker-compose.yml up -d --wait

The tests send telemetry with ``register()`` and read it back from OpenSearch,
through Data Prepper, the same way an application and an evaluation job do.
Every test uses its own service name and ids, so runs against a long-lived
stack do not see each other's data.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL, OTLP_HTTP_URL, reset_otel

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever, register


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        item.add_marker(pytest.mark.integration)


def _stack_ready() -> str | None:
    """``None`` when OpenSearch and the collector answer, else what is missing."""
    try:
        health = requests.get(f"{OPENSEARCH_URL}/_cluster/health", timeout=5).json()
        if health.get("status") not in ("green", "yellow"):
            return f"OpenSearch at {OPENSEARCH_URL} is {health.get('status')}"
        requests.post(f"{OTLP_HTTP_URL}/v1/traces", json={}, timeout=5).raise_for_status()
    except requests.RequestException as exc:
        return str(exc)
    return None


@pytest.fixture(scope="session", autouse=True)
def stack() -> None:
    problem = _stack_ready()
    if problem:
        pytest.fail(
            "The integration stack is not reachable "
            f"({problem}). Start it with: docker compose -p sdkpy-it "
            "-f integration/stack/docker-compose.yml up -d --wait",
            pytrace=False,
        )


@pytest.fixture()
def uid() -> str:
    return uuid.uuid4().hex[:12]


@pytest.fixture()
def service(uid: str) -> str:
    return f"sdkpy-it-{uid}"


@pytest.fixture()
def sdk(service: str) -> Iterator[Callable[..., Any]]:
    """``sdk(**kwargs)``: ``register()`` for this test (endpoint and service set).

    Returns the provider. Every provider made is flushed and shut down at the
    end of the test, and the globals are reset.
    """
    providers: list[Any] = []
    reset_otel()

    def _register(**kwargs: Any) -> Any:
        kwargs.setdefault("service_name", service)
        if not any(
            k in kwargs for k in ("endpoint", "traces_endpoint", "exporter", "logs_endpoint")
        ):
            kwargs["endpoint"] = OTLP_HTTP_URL
        kwargs.setdefault("auto_instrument", False)
        provider = register(**kwargs)
        providers.append(provider)
        return provider

    yield _register
    for provider in providers:
        provider.force_flush()
        provider.shutdown()
    reset_otel()


@pytest.fixture(params=["ppl", "dsl"])
def retriever(request: pytest.FixtureRequest) -> OpenSearchTraceRetriever:
    """The retriever, once per query language."""
    return OpenSearchTraceRetriever(host=OPENSEARCH_URL, query_language=request.param)

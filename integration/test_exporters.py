# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""register() transports: each configuration delivers a span and an evaluation event.

HTTP and gRPC, through the OTel Collector and straight to Data Prepper,
from arguments and from the OTel environment variables, with and without
compression.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from forward_proxy import ForwardProxy
from it_helpers import (
    DATA_PREPPER_GRPC_URL,
    OTLP_GRPC_URL,
    OTLP_HTTP_URL,
    flush,
    wait_for_events,
    wait_for_spans,
)
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

from opensearch_genai_observability_sdk_py import Op, observe, score
from opensearch_genai_observability_sdk_py._otel_logs import HTTPLogExporter as OTLPLogExporter

_GRPC_HOST = OTLP_GRPC_URL.split("://", 1)[1]
_DP_GRPC_HOST = DATA_PREPPER_GRPC_URL.split("://", 1)[1]

# (register() keyword arguments, OTel environment variables)
CONFIGS: dict[str, tuple[dict[str, Any], dict[str, str]]] = {
    "http-base": ({"endpoint": OTLP_HTTP_URL}, {}),
    "http-gzip-batch": ({"endpoint": OTLP_HTTP_URL, "compression": "gzip", "batch": True}, {}),
    "http-full-urls": (
        {
            "traces_endpoint": f"{OTLP_HTTP_URL}/v1/traces",
            "logs_endpoint": f"{OTLP_HTTP_URL}/v1/logs",
            "headers": {"X-Test-Header": "1"},
        },
        {},
    ),
    "http-env-base": (
        {"endpoint": None},
        {"OTEL_EXPORTER_OTLP_ENDPOINT": OTLP_HTTP_URL, "OTEL_EXPORTER_OTLP_COMPRESSION": "gzip"},
    ),
    "http-env-per-signal": (
        {"endpoint": None},
        {
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"{OTLP_HTTP_URL}/v1/traces",
            "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT": f"{OTLP_HTTP_URL}/v1/logs",
            "OTEL_EXPORTER_OTLP_TRACES_COMPRESSION": "gzip",
            "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf",
        },
    ),
    "grpc-scheme": ({"endpoint": OTLP_GRPC_URL, "headers": {"X-Test-Header": "1"}}, {}),
    "grpc-protocol-gzip": (
        {"endpoint": f"http://{_GRPC_HOST}", "protocol": "grpc", "compression": "gzip"},
        {},
    ),
    "grpc-env": (
        {"endpoint": None},
        {
            "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://{_GRPC_HOST}",
            "OTEL_EXPORTER_OTLP_PROTOCOL": "grpc",
        },
    ),
    "grpc-data-prepper": ({"endpoint": f"grpc://{_DP_GRPC_HOST}"}, {}),
    "custom-exporters": (
        {
            "exporter": OTLPSpanExporter(endpoint=f"{OTLP_HTTP_URL}/v1/traces"),
            "log_exporter": OTLPLogExporter(endpoint=f"{OTLP_HTTP_URL}/v1/logs"),
        },
        {},
    ),
}


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL",
        "OTEL_EXPORTER_OTLP_COMPRESSION",
        "OTEL_EXPORTER_OTLP_TRACES_COMPRESSION",
        "OTEL_EXPORTER_OTLP_LOGS_COMPRESSION",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_SERVICE_NAME",
        "OPENSEARCH_PROJECT",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _send_one(uid: str) -> str:
    """One agent span and one evaluation event parented to it; returns the trace id."""

    @observe(name="probe_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        ctx = trace.get_current_span().get_span_context()
        return format(ctx.trace_id, "032x")

    trace_id = agent()
    score(f"transport-{uid}", 1.0, trace_id=trace_id, label="pass")
    flush()
    return trace_id


def _deliver(config, sdk, service, uid, clean_env):
    kwargs, env = CONFIGS[config]
    for name, value in env.items():
        clean_env.setenv(name, value)
    kwargs = dict(kwargs)
    kwargs.setdefault("batch", False)
    sdk(**kwargs)
    trace_id = _send_one(uid)
    (span,) = wait_for_spans(service, 1)
    assert span["traceId"] == trace_id
    (event,) = wait_for_events(
        {"term": {"attributes.gen_ai.evaluation.name": f"transport-{uid}"}}, 1
    )
    assert event["traceId"] == trace_id


GRPC_CONFIGS = [c for c in CONFIGS if c.startswith("grpc")]


@pytest.mark.parametrize("config", [c for c in CONFIGS if c not in GRPC_CONFIGS])
def test_it_trn_001_transport_delivers_spans_and_events(config, sdk, service, uid, clean_env):
    _deliver(config, sdk, service, uid, clean_env)


@pytest.mark.parametrize("config", GRPC_CONFIGS)
def test_it_otlp_001_grpc_export_lands(config, sdk, service, uid, clean_env):
    """OTLP/gRPC, through the collector and straight to Data Prepper, from code and env vars."""
    _deliver(config, sdk, service, uid, clean_env)


def test_it_trn_002_service_name_from_the_environment(sdk, clean_env):
    service = f"sdkpy-it-env-{uuid.uuid4().hex[:8]}"
    clean_env.setenv("OTEL_SERVICE_NAME", service)
    sdk(endpoint=OTLP_HTTP_URL, service_name=None, batch=False)
    _send_one(uuid.uuid4().hex[:8])
    assert wait_for_spans(service, 1)


def test_it_trn_003_project_name_alias(sdk):
    service = f"sdkpy-it-project-{uuid.uuid4().hex[:8]}"
    sdk(endpoint=OTLP_HTTP_URL, service_name=None, project_name=service, batch=False)
    _send_one(uuid.uuid4().hex[:8])
    assert wait_for_spans(service, 1)


def test_it_trn_004_non_global_provider(sdk, service, uid):
    """set_global=False: the returned provider exports; no logs pipeline is set up."""
    provider = sdk(endpoint=OTLP_HTTP_URL, set_global=False, batch=False)
    tracer = provider.get_tracer("integration")
    with tracer.start_as_current_span("invoke_agent local") as span:
        span.set_attribute("gen_ai.operation.name", "invoke_agent")
        trace_id = format(span.get_span_context().trace_id, "032x")
    provider.force_flush()
    (doc,) = wait_for_spans(service, 1)
    assert doc["traceId"] == trace_id


def test_it_auto_004_auto_instrument_with_no_instrumentors(sdk, service, caplog):
    """auto_instrument=True with no GenAI instrumentor installed still traces."""
    sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False)
    _send_one(uuid.uuid4().hex[:8])
    assert wait_for_spans(service, 1)


@pytest.mark.parametrize("status", [503, 429])
def test_it_exp_002_a_retryable_status_is_retried(sdk, service, uid, status):
    """The OTLP exporter retries 429 / 5xx; the span lands after the endpoint recovers."""
    with ForwardProxy(OTLP_HTTP_URL, faults=[(status, {"Retry-After": "1"})]) as proxy:
        sdk(
            traces_endpoint=f"{proxy.url}/v1/traces",
            logs_endpoint=f"{OTLP_HTTP_URL}/v1/logs",
            batch=False,
        )
        trace_id = _send_one(uid)
        (span,) = wait_for_spans(service, 1)
        assert span["traceId"] == trace_id
        assert [s for _, s in proxy.seen][:2] == [status, 200]


def test_it_exp_003_a_client_error_is_not_retried(sdk, service, uid):
    with ForwardProxy(OTLP_HTTP_URL, faults=[(400, {})]) as proxy:
        sdk(
            traces_endpoint=f"{proxy.url}/v1/traces",
            logs_endpoint=f"{OTLP_HTTP_URL}/v1/logs",
            batch=False,
        )
        _send_one(uid)
        assert proxy.seen == [("/v1/traces", 400)]

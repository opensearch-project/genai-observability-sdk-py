# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Misconfigurations fail fast, before anything is sent or read.

The same configuration surface the other integration tests use against the
stack, with the values a user can get wrong.
"""

from __future__ import annotations

import logging
import sys

import pytest
from it_helpers import OPENSEARCH_URL, OTLP_HTTP_URL, reset_otel
from opensearchpy import OpenSearch

from opensearch_genai_observability_sdk_py import (
    Benchmark,
    EvalScore,
    OpenSearchTraceRetriever,
    register,
    scorer,
)


@pytest.fixture(autouse=True)
def _fresh_globals():
    reset_otel()
    yield
    reset_otel()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"endpoint": f"{OTLP_HTTP_URL}/v1/traces"}, "is the OTLP base URL"),
        ({"traces_endpoint": f"{OTLP_HTTP_URL}/v1/traces"}, "without logs_endpoint="),
        ({"logs_endpoint": f"{OTLP_HTTP_URL}/v1/logs"}, "without traces_endpoint="),
        ({"endpoint": OTLP_HTTP_URL, "sigv4": "yes"}, "must be True or a dict"),
        ({"endpoint": OTLP_HTTP_URL, "sigv4": {"service": "osis", "x": 1}}, "Unknown sigv4"),
        ({"endpoint": OTLP_HTTP_URL, "compression": "brotli"}, "Unsupported OTLP compression"),
        ({"endpoint": OTLP_HTTP_URL, "protocol": "http/json"}, "not supported"),
        ({"endpoint": OTLP_HTTP_URL, "protocol": "thrift"}, "Unknown OTLP protocol"),
        ({"endpoint": "grpc://localhost:4317", "protocol": "http"}, "Conflicting protocol"),
        (
            {"endpoint": "grpc://localhost:4317", "sigv4": {"region": "us-east-1"}},
            "signs HTTP requests only",
        ),
    ],
)
def test_it_cfg_001_register_rejects(kwargs, message):
    with pytest.raises(ValueError, match=message):
        register(auto_instrument=False, **kwargs)


def test_it_cfg_002_env_base_url_with_signal_path_is_rejected(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"{OTLP_HTTP_URL}/v1/logs")
    with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        register(auto_instrument=False)


def test_it_cfg_003_sigv4_needs_credentials_and_a_region(monkeypatch, tmp_path):
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDSDKPYINTEGRATION")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")
    for name in ("AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    with pytest.raises(RuntimeError, match="No AWS region found"):
        register(endpoint=OTLP_HTTP_URL, sigv4=True, auto_instrument=False)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(name)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    with pytest.raises(RuntimeError, match="No AWS credentials found"):
        register(endpoint=OTLP_HTTP_URL, sigv4={"region": "us-east-1"}, auto_instrument=False)


def test_it_cfg_004_custom_exporter_without_a_logs_destination_warns(caplog):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    caplog.set_level(logging.WARNING)
    provider = register(exporter=InMemorySpanExporter(), auto_instrument=False)
    assert "no logs destination is configured" in caplog.text
    provider.shutdown()


def test_it_cfg_005_existing_logger_provider_is_reused(caplog):
    from opensearch_genai_observability_sdk_py._otel_logs import LoggerProvider
    from opensearch_genai_observability_sdk_py._otel_logs import logs_api as _logs

    existing = LoggerProvider()
    _logs.set_logger_provider(existing)
    caplog.set_level(logging.INFO)
    provider = register(endpoint=OTLP_HTTP_URL, auto_instrument=False)
    assert "already configured" in caplog.text
    assert _logs.get_logger_provider() is existing
    provider.shutdown()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"query_language": "sql"}, "query_language must be one of"),
        ({"timeout": 0}, "timeout must be greater than 0"),
        ({"max_retries": -1}, "max_retries must be 0 or more"),
        ({"client_options": {"hosts": ["x"]}}, "client_options cannot set hosts"),
    ],
)
def test_it_cfg_006_retriever_rejects(kwargs, message):
    with pytest.raises(ValueError, match=message):
        OpenSearchTraceRetriever(host=OPENSEARCH_URL, **kwargs)


def test_it_ret_017_retriever_with_a_configured_client():
    client = OpenSearch(hosts=[OPENSEARCH_URL], timeout=30)
    for language in ("ppl", "dsl"):
        retriever = OpenSearchTraceRetriever(client=client, query_language=language)
        assert retriever.list_root_spans(services=["sdkpy-it-nobody"]) == []
    assert retriever.get_traces("sdkpy-it-nobody", max_spans=1).traces == []
    with pytest.raises(ValueError, match="set host, timeout on the client"):
        OpenSearchTraceRetriever(host=OPENSEARCH_URL, client=client, timeout=5)


def test_it_cfg_007_retriever_options_reach_the_client():
    retriever = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL,
        query_language="dsl",
        auth=("admin", "unused-with-security-disabled"),
        verify_certs=False,
        timeout=30,
        max_retries=1,
        retry_on_timeout=True,
        client_options={"http_compress": True},
    )
    assert retriever.list_root_spans(services=["sdkpy-it-nobody"]) == []
    ppl = OpenSearchTraceRetriever(host=OPENSEARCH_URL)
    assert ppl.get_traces("sdkpy-it-nobody", max_spans=1, max_traces=1).traces == []


def test_it_cfg_008_retriever_without_opensearch_py(monkeypatch):
    monkeypatch.setitem(sys.modules, "opensearchpy", None)
    with pytest.raises(ImportError, match="opensearch-py is required"):
        OpenSearchTraceRetriever(host=OPENSEARCH_URL)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"direction": "up"}, ValueError),
        ({"evaluator_type": "robot"}, ValueError),
        ({"threshold": "high"}, TypeError),
    ],
)
def test_it_cfg_009_scorer_declarations_are_checked(kwargs, error):
    with pytest.raises(error):
        scorer(**kwargs)


def test_it_cfg_010_benchmark_misuse():
    with pytest.raises(ValueError, match="run_id must be a non-empty string"):
        Benchmark(name="b", run_id=" ")
    b = Benchmark(name="b")
    with pytest.raises(ValueError, match="span_id needs a trace_id"):
        b.log(input="q", span_id="b" * 16)
    with pytest.raises(ValueError, match="status must be one of"):
        b.log(input="q", status="skipped")
    with pytest.raises(ValueError, match="error_type must be a non-empty string; got '  '"):
        b.log(input="q", error_type="  ", scores={"a": 1.0})
    with pytest.raises(ValueError, match="error_type must be a non-empty string; got 5"):
        b.log(input="q", scores=[EvalScore(name="e", value=None, error_type=5)])
    with pytest.raises(ValueError, match="case_id must be a non-empty string"), b.case(case_id=""):
        pass
    b.close()
    with pytest.raises(RuntimeError, match="already closed"):
        b.log(input="q")
    with pytest.raises(RuntimeError, match="already closed"), b.case(case_id="c"):
        pass

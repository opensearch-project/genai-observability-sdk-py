# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""SigV4 signing, verified end to end with fake credentials.

A local proxy (sigv4_proxy.py) checks every request's SigV4 signature with
botocore and forwards the valid ones: to the OTel Collector for the
exporters, to OpenSearch for the retriever. So the signed requests are the
ones that deliver the data the tests read back.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from botocore.credentials import Credentials
from it_helpers import OPENSEARCH_URL, OTLP_HTTP_URL, flush, wait_for_events, wait_for_spans
from opensearchpy import RequestsAWSV4SignerAuth
from sigv4_proxy import SigV4Proxy

from opensearch_genai_observability_sdk_py import (
    AWSSigV4OTLPExporter,
    AWSSigV4OTLPLogExporter,
    Op,
    OpenSearchTraceRetriever,
    observe,
    score,
)

# Fake, test-only credentials: nothing here can call AWS.
FAKE = Credentials("AKIDSDKPYINTEGRATION", "fake-secret-for-signature-checks", "fake-token")
REGION = "us-west-2"


@pytest.fixture()
def fake_aws(monkeypatch: pytest.MonkeyPatch) -> Credentials:
    """botocore resolves the fake credentials from the environment."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", FAKE.access_key)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", FAKE.secret_key)
    monkeypatch.setenv("AWS_SESSION_TOKEN", FAKE.token)
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    monkeypatch.setenv("AWS_REGION", REGION)
    return FAKE


@pytest.fixture()
def collector_proxy(fake_aws: Credentials) -> Iterator[SigV4Proxy]:
    with SigV4Proxy(OTLP_HTTP_URL, fake_aws) as proxy:
        yield proxy


@pytest.fixture()
def opensearch_proxy(fake_aws: Credentials) -> Iterator[SigV4Proxy]:
    with SigV4Proxy(OPENSEARCH_URL, fake_aws) as proxy:
        yield proxy


def _send(uid: str) -> str:
    @observe(name="signed_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        from opentelemetry import trace

        return format(trace.get_current_span().get_span_context().trace_id, "032x")

    trace_id = agent()
    score(f"signed-{uid}", 1.0, trace_id=trace_id, label="pass")
    flush()
    return trace_id


def _assert_signed(proxy: SigV4Proxy, service: str, paths: set[str]) -> None:
    assert proxy.requests_seen, "the proxy received no request"
    assert {r.path for r in proxy.requests_seen} == paths
    for seen in proxy.requests_seen:
        assert seen.valid, seen.reason
        assert (seen.service, seen.region) == (service, REGION)
        assert {"host", "x-amz-date", "x-amz-security-token"} <= set(seen.signed_headers)


@pytest.mark.parametrize(
    "sigv4",
    [
        {"service": "osis", "region": REGION},
        {"service": "es"},
        True,
    ],
    ids=["osis-explicit-region", "es-env-region", "default"],
)
@pytest.mark.parametrize("compression", ["none", "gzip"])
def test_register_signs_traces_and_logs(sdk, service, uid, collector_proxy, sigv4, compression):
    sdk(endpoint=collector_proxy.url, sigv4=sigv4, compression=compression, batch=False)
    trace_id = _send(uid)
    (span,) = wait_for_spans(service, 1)
    assert span["traceId"] == trace_id
    assert wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"signed-{uid}"}}, 1)
    expected_service = sigv4["service"] if isinstance(sigv4, dict) else "osis"
    _assert_signed(collector_proxy, expected_service, {"/v1/traces", "/v1/logs"})


def test_signed_exporters_passed_to_register(sdk, service, uid, collector_proxy):
    sdk(
        exporter=AWSSigV4OTLPExporter(
            endpoint=f"{collector_proxy.url}/v1/traces", service="osis", region=REGION
        ),
        log_exporter=AWSSigV4OTLPLogExporter(
            endpoint=f"{collector_proxy.url}/v1/logs", service="osis", region=REGION
        ),
        batch=False,
    )
    _send(uid)
    assert wait_for_spans(service, 1)
    _assert_signed(collector_proxy, "osis", {"/v1/traces", "/v1/logs"})


def test_a_wrong_secret_is_rejected(sdk, uid, monkeypatch, collector_proxy):
    """The proxy really verifies: a signature made with another secret fails."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "not-the-secret")
    sdk(endpoint=collector_proxy.url, sigv4={"service": "osis"}, batch=False)
    _send(uid)
    assert collector_proxy.requests_seen
    assert not any(r.valid for r in collector_proxy.requests_seen)
    assert {r.reason for r in collector_proxy.requests_seen} == {"bad signature"}


def test_an_unsigned_request_is_rejected(sdk, uid, collector_proxy):
    sdk(endpoint=collector_proxy.url, batch=False)
    _send(uid)
    assert {r.reason for r in collector_proxy.requests_seen} == {"no SigV4 Authorization header"}


@pytest.mark.parametrize("language", ["dsl", "ppl"])
def test_retriever_signs_its_reads(sdk, service, uid, opensearch_proxy, fake_aws, language):
    sdk(endpoint=OTLP_HTTP_URL, batch=False)
    trace_id = _send(uid)
    wait_for_spans(service, 1)
    retriever = OpenSearchTraceRetriever(
        host=opensearch_proxy.url,
        auth=RequestsAWSV4SignerAuth(fake_aws, REGION, "es"),
        query_language=language,
        timeout=30,
    )
    session = retriever.get_traces(trace_id)
    assert [t.trace_id for t in session.traces] == [trace_id]
    (root,) = retriever.list_root_spans(services=[service])
    assert root.trace_id == trace_id
    assert wait_for_events({"term": {"traceId": trace_id}}, 1)
    assert retriever.find_evaluated_trace_ids([trace_id, uuid.uuid4().hex]) == {trace_id}
    assert all(r.valid for r in opensearch_proxy.requests_seen)
    assert {r.service for r in opensearch_proxy.requests_seen} == {"es"}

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
    AwsSigV4Auth,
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
def test_it_sig_001_register_signs_traces_and_logs(
    sdk, service, uid, collector_proxy, sigv4, compression
):
    sdk(endpoint=collector_proxy.url, sigv4=sigv4, compression=compression, batch=False)
    trace_id = _send(uid)
    (span,) = wait_for_spans(service, 1)
    assert span["traceId"] == trace_id
    assert wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"signed-{uid}"}}, 1)
    expected_service = sigv4["service"] if isinstance(sigv4, dict) else "osis"
    _assert_signed(collector_proxy, expected_service, {"/v1/traces", "/v1/logs"})


def test_it_sig_005_signed_exporters_passed_to_register(sdk, service, uid, collector_proxy):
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


def test_it_sig_006_a_wrong_secret_is_rejected(sdk, uid, monkeypatch, collector_proxy):
    """The proxy really verifies: a signature made with another secret fails."""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "not-the-secret")
    sdk(endpoint=collector_proxy.url, sigv4={"service": "osis"}, batch=False)
    _send(uid)
    assert collector_proxy.requests_seen
    assert not any(r.valid for r in collector_proxy.requests_seen)
    assert {r.reason for r in collector_proxy.requests_seen} == {"bad signature"}


def test_it_sig_007_an_unsigned_request_is_rejected(sdk, uid, collector_proxy):
    sdk(endpoint=collector_proxy.url, batch=False)
    _send(uid)
    assert {r.reason for r in collector_proxy.requests_seen} == {"no SigV4 Authorization header"}


@pytest.mark.parametrize("language", ["dsl", "ppl"])
def test_it_sig_008_retriever_signs_its_reads(
    sdk, service, uid, opensearch_proxy, fake_aws, language
):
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


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_sig_002_retriever_aws_sigv4_shorthand(sdk, service, uid, opensearch_proxy, language):
    """auth="aws_sigv4": region from the env, service from the host, botocore credentials."""
    sdk(endpoint=OTLP_HTTP_URL, batch=False)
    trace_id = _send(uid)
    wait_for_spans(service, 1)
    retriever = OpenSearchTraceRetriever(
        host=opensearch_proxy.url, auth="aws_sigv4", query_language=language
    )
    assert [t.trace_id for t in retriever.get_traces(trace_id).traces] == [trace_id]
    assert opensearch_proxy.requests_seen
    assert all(r.valid for r in opensearch_proxy.requests_seen)
    assert {(r.service, r.region) for r in opensearch_proxy.requests_seen} == {("es", REGION)}


def test_it_sig_003_retriever_aws_sigv4_object_for_aoss(sdk, service, uid, opensearch_proxy):
    sdk(endpoint=OTLP_HTTP_URL, batch=False)
    trace_id = _send(uid)
    wait_for_spans(service, 1)
    retriever = OpenSearchTraceRetriever(
        host=opensearch_proxy.url,
        auth=AwsSigV4Auth(region=REGION, service="aoss", credentials=FAKE),
    )
    (root,) = retriever.list_root_spans(services=[service])
    assert root.trace_id == trace_id
    assert {(r.service, r.region, r.valid) for r in opensearch_proxy.requests_seen} == {
        ("aoss", REGION, True)
    }


def test_it_sig_009_an_unsigned_retriever_is_rejected(opensearch_proxy):
    from opensearchpy.exceptions import AuthorizationException

    retriever = OpenSearchTraceRetriever(host=opensearch_proxy.url, query_language="dsl")
    with pytest.raises(AuthorizationException):
        retriever.list_root_spans(services=["sdkpy-it-nobody"])
    assert {r.reason for r in opensearch_proxy.requests_seen} == {"no SigV4 Authorization header"}


def test_it_sig_004_a_read_signed_with_other_credentials_is_rejected(opensearch_proxy):
    from opensearchpy.exceptions import AuthorizationException

    other = Credentials("AKIDSOMEONEELSE", "another-secret", "another-token")
    retriever = OpenSearchTraceRetriever(
        host=opensearch_proxy.url, auth=AwsSigV4Auth(region=REGION, credentials=other)
    )
    with pytest.raises(AuthorizationException):
        retriever.list_root_spans(services=["sdkpy-it-nobody"])
    assert {r.reason for r in opensearch_proxy.requests_seen} == {"unknown access key"}


def test_it_exp_001_signed_exporter_retries_a_503_then_a_429(sdk, service, uid, fake_aws):
    """Busy endpoint in front of the signing proxy: the export is retried, signed, and lands."""
    from forward_proxy import ForwardProxy

    with SigV4Proxy(OTLP_HTTP_URL, fake_aws) as signing:
        faults = [(503, {}), (429, {"Retry-After": "1"})]
        with ForwardProxy(signing.url, faults=faults) as busy:
            sdk(
                traces_endpoint=f"{busy.url}/v1/traces",
                logs_endpoint=f"{OTLP_HTTP_URL}/v1/logs",
                sigv4={"service": "osis", "region": REGION},
                batch=False,
            )
            trace_id = _send(uid)
            (span,) = wait_for_spans(service, 1)
            assert span["traceId"] == trace_id
            assert [s for _, s in busy.seen][:3] == [503, 429, 200]
        assert signing.requests_seen and all(r.valid for r in signing.requests_seen)


def test_it_sig_012_register_signs_in_the_region_of_the_selected_profile(
    sdk, service, uid, collector_proxy, monkeypatch, tmp_path
):
    """sigv4=True with no region option or variable: the region of the profile that
    AWS_DEFAULT_PROFILE selects in the AWS shared config file (the default profile's,
    first in the file, does not count); a second register checks its sigv4 options."""
    from opensearch_genai_observability_sdk_py import register

    (tmp_path / "config").write_text(
        f"[default]\nregion = eu-west-1\n[profile it]\nregion = {REGION} # the test region\n"
    )
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))  # test-only
    monkeypatch.delenv("AWS_REGION")
    monkeypatch.delenv("AWS_DEFAULT_REGION")
    monkeypatch.setenv("AWS_PROFILE", "default")
    # botocore takes AWS_DEFAULT_PROFILE first; the credentials still come from the env.
    monkeypatch.setenv("AWS_DEFAULT_PROFILE", "it")
    sdk(endpoint=collector_proxy.url, sigv4=True, batch=False)
    trace_id = _send(uid)
    (span,) = wait_for_spans(service, 1)
    assert span["traceId"] == trace_id
    _assert_signed(collector_proxy, "osis", {"/v1/traces", "/v1/logs"})
    with pytest.raises(ValueError, match="sigv4= signs HTTP requests only"):
        register(endpoint="grpc://127.0.0.1:4317", sigv4=True, auto_instrument=False)

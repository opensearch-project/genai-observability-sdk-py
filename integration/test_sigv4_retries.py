# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The SigV4 exporters' retry policy, against real servers.

The signing proxy (sigv4_proxy.py) checks every signature and forwards to the
OTel Collector; a forwarding proxy in front of it answers with statuses,
drops connections or stalls (forward_proxy.py). The policy is the TypeScript
SDK's: 408, 429 and 5xx, network errors and timeouts are retried with backoff
up to three attempts, each signed again; other statuses are final.
"""

from __future__ import annotations

import logging
import socket
from collections.abc import Iterator

import pytest
from botocore.credentials import Credentials
from forward_proxy import DELAY, DROP, ForwardProxy
from it_helpers import OTLP_HTTP_URL, wait_for_spans
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from sigv4_proxy import SigV4Proxy

from opensearch_genai_observability_sdk_py import AWSSigV4OTLPExporter
from opensearch_genai_observability_sdk_py import exporters as exporters_mod

FAKE = Credentials("AKIDSDKPYINTEGRATION", "fake-secret-for-signature-checks", "fake-token")
REGION = "us-west-2"


@pytest.fixture(autouse=True)
def fast_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(exporters_mod.RETRY_BACKOFF, "initial_seconds", 0.05)
    monkeypatch.setattr(exporters_mod.RETRY_BACKOFF, "max_seconds", 0.2)


@pytest.fixture()
def signing(monkeypatch: pytest.MonkeyPatch) -> Iterator[SigV4Proxy]:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", FAKE.access_key)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", FAKE.secret_key)
    monkeypatch.setenv("AWS_SESSION_TOKEN", FAKE.token)
    with SigV4Proxy(OTLP_HTTP_URL, FAKE) as proxy:
        yield proxy


def _export(endpoint: str, service: str, name: str, **options: object) -> bool:
    """Export one span of ``service`` straight through a SigV4 exporter."""
    exporter = AWSSigV4OTLPExporter(endpoint=f"{endpoint}/v1/traces", region=REGION, **options)
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    span = provider.get_tracer("it").start_span(name)
    span.end()
    try:
        return exporter.export([span]).name == "SUCCESS"
    finally:
        exporter.shutdown()


def _statuses(proxy: ForwardProxy) -> list[int]:
    return [status for _, status in proxy.seen]


def test_it_exp_004_gives_up_after_three_attempts_on_a_retryable_status(signing, service, caplog):
    with ForwardProxy(signing.url, faults=[(503, {})] * 4) as busy:
        assert not _export(busy.url, service, "never_lands")
        assert _statuses(busy) == [503, 503, 503]
    assert "Export failed: 503 Service Unavailable" in caplog.text
    assert signing.requests_seen == []


def test_it_exp_004_a_500_and_a_408_are_retried_and_the_span_lands(signing, service):
    with ForwardProxy(signing.url, faults=[(500, {}), (408, {})]) as busy:
        assert _export(busy.url, service, "retried")
        assert _statuses(busy) == [500, 408, 200]
    (span,) = wait_for_spans(service, 1)
    assert span["name"] == "retried"
    assert len(signing.requests_seen) == 1 and signing.requests_seen[0].valid


def test_it_exp_004_a_retry_after_that_is_not_seconds_is_ignored(signing, service):
    faults = [(503, {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"}), (429, {"Retry-After": "0"})]
    with ForwardProxy(signing.url, faults=faults) as busy:
        assert _export(busy.url, service, "after_retry_after")
        assert _statuses(busy) == [503, 429, 200]
    (span,) = wait_for_spans(service, 1)
    assert span["name"] == "after_retry_after"


def test_it_exp_005_a_4xx_is_not_retried_and_a_413_warns_about_the_batch_size(
    signing, service, caplog
):
    caplog.set_level(logging.WARNING, logger=exporters_mod.__name__)
    with ForwardProxy(signing.url, faults=[(400, {})]) as bad:
        assert not _export(bad.url, service, "a")
        assert _statuses(bad) == [400]
    assert "too large" not in caplog.text
    with ForwardProxy(signing.url, faults=[(413, {})]) as large:
        assert not _export(large.url, service, "b")
        assert _statuses(large) == [413]
    assert "rejected as too large (413)" in caplog.text
    assert "max_request_length" in caplog.text


def test_it_exp_006_dropped_connections_are_retried_and_the_span_lands(signing, service):
    with ForwardProxy(signing.url, faults=[(DROP, {}), (DROP, {})]) as flaky:
        assert _export(flaky.url, service, "after_drops")
        assert _statuses(flaky) == [DROP, DROP, 200]
    (span,) = wait_for_spans(service, 1)
    assert span["name"] == "after_drops"


def test_it_exp_006_network_errors_fail_after_three_attempts(signing, service, caplog):
    with ForwardProxy(signing.url, faults=[(DROP, {})] * 3) as down:
        assert not _export(down.url, service, "dropped")
        assert _statuses(down) == [DROP, DROP, DROP]
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{probe.getsockname()[1]}"
    assert not _export(closed, service, "refused")
    assert "Export failed:" in caplog.text


def test_it_exp_006_a_timed_out_attempt_is_retried_then_the_span_lands(signing, service):
    with ForwardProxy(signing.url, faults=[(DELAY, {"seconds": "1.5"})]) as slow:
        assert _export(slow.url, service, "after_timeout", timeout=0.5)
        assert _statuses(slow)[0] == DELAY
    spans = wait_for_spans(service, 1)
    assert {s["name"] for s in spans} == {"after_timeout"}


def test_it_exp_006_attempts_that_all_time_out_fail(signing, service, caplog):
    stall = [(DELAY, {"seconds": "1.5"})] * 3
    with ForwardProxy(signing.url, faults=stall) as stalled:
        assert not _export(stalled.url, f"{service}-stalled", "timed_out", timeout=0.3)
        assert _statuses(stalled) == [DELAY, DELAY, DELAY]
    assert "timed out" in caplog.text.lower()

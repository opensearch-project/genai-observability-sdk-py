# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Retriever authentication against the security-enabled OpenSearch (opensearch-secure).

Over real TLS with a private CA: basic auth, JWT bearer tokens in headers
(static and refreshed per request), a client certificate (mTLS), a wrong CA,
and missing or expired tokens, in both query languages. All credentials and
certificates are TEST ONLY (integration/stack/secure/).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
import requests
from opensearchpy.exceptions import AuthenticationException, SSLError

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever

SECURE_URL = os.environ.get("SDKPY_IT_SECURE_URL", "https://localhost:19443")
CERTS = Path(__file__).parent / "stack" / "secure" / "certs"
CA = str(CERTS / "root-ca.pem")
OTHER_CA = str(CERTS / "other-ca.pem")
CLIENT_CERT = str(CERTS / "client.pem")
CLIENT_KEY = str(CERTS / "client-key.pem")
# TEST ONLY credentials, from integration/stack/secure/security/.
ADMIN = ("admin", "SdkTsItAdmin_TestOnly_2026")
READER = ("it-reader", "SdkTsItReader_TestOnly_2026")
JWT_KEY = b"sdkts-it-TEST-ONLY-hs256-signing-key-not-a-secret-0001"

INDEX = f"otel-v1-apm-span-auth-{uuid.uuid4().hex[:8]}"
TRACE_ID = uuid.uuid4().hex
SPAN_ID = uuid.uuid4().hex[:16]


def jwt(sub: str, ttl_seconds: int) -> str:
    """An HS256 JWT for ``sub``, expiring ``ttl_seconds`` from now (negative: expired)."""

    def b64(value: Any) -> str:
        raw = json.dumps(value, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    body = (
        f"{b64({'alg': 'HS256', 'typ': 'JWT'})}."
        f"{b64({'sub': sub, 'roles': ['sdkts-it-reader'], 'exp': int(time.time()) + ttl_seconds})}"
    )
    signature = hmac.new(JWT_KEY, body.encode(), hashlib.sha256).digest()
    return f"{body}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode()}"


@pytest.fixture(scope="module", autouse=True)
def seeded() -> Any:
    """One agent root span in a fresh index of the secure node, written as admin."""
    session = requests.Session()
    session.auth = ADMIN
    session.verify = CA
    session.put(
        f"{SECURE_URL}/{INDEX}",
        json={
            "mappings": {
                "properties": {
                    "traceId": {"type": "keyword"},
                    "spanId": {"type": "keyword"},
                    "parentSpanId": {"type": "keyword"},
                    "serviceName": {"type": "keyword"},
                    "startTime": {"type": "date_nanos"},
                }
            }
        },
        timeout=30,
    ).raise_for_status()
    session.put(
        f"{SECURE_URL}/{INDEX}/_doc/1",
        params={"refresh": "true"},
        json={
            "traceId": TRACE_ID,
            "spanId": SPAN_ID,
            "parentSpanId": "",
            "name": "invoke_agent secured",
            "serviceName": "it-auth",
            "startTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "attributes": {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "secured"},
        },
        timeout=30,
    ).raise_for_status()
    yield
    session.delete(f"{SECURE_URL}/{INDEX}", timeout=30)


def _retriever(language: str, **options: Any) -> OpenSearchTraceRetriever:
    return OpenSearchTraceRetriever(
        host=SECURE_URL, index=INDEX, query_language=language, max_retries=0, **options
    )


def _reads(retriever: OpenSearchTraceRetriever) -> None:
    (root,) = retriever.list_root_spans(services=["it-auth"], since=None)
    assert root.span_id == SPAN_ID
    (trace_record,) = retriever.get_traces(TRACE_ID).traces
    assert [s.span_id for s in trace_record.spans] == [SPAN_ID]


LANGUAGES = pytest.mark.parametrize("language", ["dsl", "ppl"])


@LANGUAGES
def test_it_auth_001_basic_auth_with_a_private_ca_reads(language):
    _reads(_retriever(language, ca_certs=CA, auth=READER))


@LANGUAGES
def test_it_auth_002_a_jwt_in_static_headers_reads(language):
    token = jwt("it-jwt", 300)
    _reads(_retriever(language, ca_certs=CA, headers={"Authorization": f"Bearer {token}"}))


@LANGUAGES
def test_it_auth_003_a_headers_function_refreshes_the_jwt_for_every_request(language):
    tokens: list[str] = []

    def headers() -> dict[str, str]:
        token = jwt("it-jwt", 300)
        tokens.append(token)
        return {"Authorization": f"Bearer {token}"}

    _reads(_retriever(language, ca_certs=CA, headers=headers))
    assert len(tokens) > 1


@LANGUAGES
def test_it_auth_004_a_client_certificate_reads_with_no_other_credentials(language):
    _reads(_retriever(language, ca_certs=CA, client_cert=CLIENT_CERT, client_key=CLIENT_KEY))


@LANGUAGES
def test_it_auth_005_a_missing_or_expired_jwt_is_rejected_with_401(language):
    for headers in ({}, {"Authorization": f"Bearer {jwt('it-jwt', -60)}"}):
        with pytest.raises(AuthenticationException) as info:
            _retriever(language, ca_certs=CA, headers=headers).get_traces(TRACE_ID)
        assert info.value.status_code == 401


@LANGUAGES
def test_it_auth_006_a_server_certificate_from_another_ca_fails_tls_verification(language):
    for ca_certs in (OTHER_CA, None):
        with pytest.raises(SSLError) as info:
            _retriever(language, ca_certs=ca_certs, auth=READER).get_traces(TRACE_ID)
        assert "certificate" in str(info.value).lower()


def test_it_auth_006_an_unreadable_ca_file_fails_at_construction(tmp_path):
    missing = str(tmp_path / "missing-ca.pem")
    with pytest.raises(ValueError, match=f'Cannot read ca_certs "{missing}": '):
        OpenSearchTraceRetriever(host=SECURE_URL, index=INDEX, ca_certs=missing, auth=READER)


@LANGUAGES
def test_it_auth_005_a_headers_function_returning_bad_values_fails_the_read(language):
    for bad, message in (
        (lambda: "Bearer x", "headers must be a dict"),
        (lambda: {"Authorization": 1}, 'the value of "Authorization" must be a string'),
    ):
        retriever = _retriever(language, ca_certs=CA, headers=bad)
        with pytest.raises(ValueError, match=message):
            retriever.get_traces(TRACE_ID)
    with_auth = _retriever(
        language, ca_certs=CA, auth=READER, headers=lambda: {"Authorization": "Bearer x"}
    )
    with pytest.raises(ValueError, match="headers cannot set Authorization together with auth"):
        with_auth.get_traces(TRACE_ID)

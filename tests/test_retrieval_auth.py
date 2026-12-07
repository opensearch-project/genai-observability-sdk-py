# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Retriever authentication options: headers, a custom CA and client certificates (mTLS)."""

from __future__ import annotations

import io
import unittest.mock
from pathlib import Path
from typing import Any

import pytest
import urllib3
from botocore.credentials import Credentials
from opensearchpy.connection import RequestsHttpConnection, Urllib3HttpConnection

from opensearch_genai_observability_sdk_py import AwsSigV4Auth, OpenSearchTraceRetriever

EMPTY_PPL = {"schema": [], "datarows": []}


@pytest.fixture()
def pem_files(tmp_path: Path) -> dict[str, str]:
    files = {}
    for name in ("ca", "cert", "key"):
        path = tmp_path / f"{name}.pem"
        path.write_text(f"-----BEGIN TEST {name.upper()}-----\n")
        files[name] = str(path)
    return files


def _sent_headers(retriever: OpenSearchTraceRetriever, call) -> list[dict[str, str]]:
    """Run ``call`` with the connection's HTTP layer patched; return each request's headers."""
    connection = retriever._client.transport.get_connection()
    sent: list[dict[str, str]] = []

    def urlopen(method, url, body=None, retries=None, headers=None, **_: Any):
        sent.append(dict(headers or {}))
        response = unittest.mock.MagicMock(status=200, headers=urllib3.HTTPHeaderDict())
        response.data = b'{"hits": {"hits": []}, "schema": [], "datarows": []}'
        return response

    with unittest.mock.patch.object(connection.pool, "urlopen", urlopen):
        call(retriever)
    return sent


class TestHeaders:
    @pytest.mark.parametrize("language", ["dsl", "ppl"])
    def test_ut_ret_064_static_headers_are_sent_on_every_request(self, language):
        retriever = OpenSearchTraceRetriever(
            host="http://localhost:9200",
            query_language=language,
            headers={"Authorization": "Bearer static", "X-Tenant": "t1"},
        )
        sent = _sent_headers(retriever, lambda r: r.get_traces("t1"))
        assert len(sent) >= 2
        assert all(
            h.get("authorization") == "Bearer static" or h.get("Authorization") == "Bearer static"
            for h in sent
        )
        assert all("t1" in (h.get("x-tenant"), h.get("X-Tenant")) for h in sent)

    @pytest.mark.parametrize("language", ["dsl", "ppl"])
    def test_ut_ret_065_a_headers_function_is_called_for_every_request(self, language):
        tokens = iter(f"token-{i}" for i in range(100))
        calls: list[str] = []

        def headers() -> dict[str, str]:
            token = next(tokens)
            calls.append(token)
            return {"Authorization": f"Bearer {token}"}

        retriever = OpenSearchTraceRetriever(
            host="http://localhost:9200", query_language=language, headers=headers
        )
        sent = _sent_headers(retriever, lambda r: r.get_traces("t1"))
        assert len(calls) == len(sent) >= 2
        assert [h["Authorization"] for h in sent] == [f"Bearer {t}" for t in calls]

    @pytest.mark.parametrize(
        "auth",
        [("user", "pass"), AwsSigV4Auth(region="us-east-1", credentials=Credentials("A", "B"))],
    )
    def test_ut_ret_066_authorization_header_cannot_be_combined_with_auth(self, auth):
        message = "headers cannot set Authorization together with auth"
        with pytest.raises(ValueError, match=message):
            OpenSearchTraceRetriever(headers={"authorization": "Bearer x"}, auth=auth)
        retriever = OpenSearchTraceRetriever(
            host="http://localhost:9200",
            query_language="dsl",
            auth=auth,
            headers=lambda: {"Authorization": "Bearer late"},
        )
        connection = retriever._client.transport.get_connection()
        with pytest.raises(ValueError, match=message):
            connection.perform_request("GET", "/")

    def test_ut_ret_067_sigv4_signs_the_final_headers(self, monkeypatch):
        retriever = OpenSearchTraceRetriever(
            host="http://localhost:9200",
            query_language="dsl",
            auth=AwsSigV4Auth(
                region="us-east-1", service="es", credentials=Credentials("AKID", "s")
            ),
            headers=lambda: {"X-Tenant": "t1"},
        )
        connection = retriever._client.transport.get_connection()
        assert isinstance(connection, RequestsHttpConnection)
        seen: dict[str, str] = {}

        def send(session, request, **_):
            seen.update(request.headers)
            response = unittest.mock.MagicMock(status_code=200, headers={}, content=b"{}")
            response.text = "{}"
            return response

        monkeypatch.setattr("requests.Session.send", send)
        connection.perform_request("GET", "/")
        assert seen["X-Tenant"] == "t1"
        signed = seen["Authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
        assert "x-tenant" in signed

    @pytest.mark.parametrize(
        ("headers", "message"),
        [
            ("Bearer x", "headers must be a dict of string values, or a function returning one"),
            (["a"], "headers must be a dict"),
            ({"X-Count": 3}, 'headers: the value of "X-Count" must be a string'),
        ],
    )
    def test_ut_ret_068_headers_must_be_strings_and_client_options_cannot_set_them(
        self, headers, message
    ):
        with pytest.raises(ValueError, match=message):
            OpenSearchTraceRetriever(headers=headers)
        with pytest.raises(ValueError, match="client_options cannot set headers"):
            OpenSearchTraceRetriever(client_options={"headers": {"a": "b"}})
        retriever = OpenSearchTraceRetriever(host="http://localhost:9200", headers=lambda: "nope")
        with pytest.raises(ValueError, match="headers must be a dict"):
            retriever._client.transport.get_connection().perform_request("GET", "/")


class TestTls:
    def test_ut_ret_069_certificate_files_are_read_and_reach_the_client(self, pem_files):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(
                host="https://localhost:9200",
                ca_certs=pem_files["ca"],
                client_cert=pem_files["cert"],
                client_key=pem_files["key"],
            )
        kwargs = mock_cls.call_args.kwargs
        assert (kwargs["ca_certs"], kwargs["client_cert"], kwargs["client_key"]) == (
            pem_files["ca"],
            pem_files["cert"],
            pem_files["key"],
        )
        assert "headers" not in kwargs

    @pytest.mark.parametrize("option", ["ca_certs", "client_cert", "client_key"])
    def test_ut_ret_070_an_unreadable_file_fails_at_construction(self, option, pem_files, tmp_path):
        kwargs = {"client_cert": pem_files["cert"], "client_key": pem_files["key"]}
        missing = str(tmp_path / "missing.pem")
        kwargs[option] = missing
        with pytest.raises(ValueError, match=f'Cannot read {option} "{missing}": '):
            OpenSearchTraceRetriever(host="https://localhost:9200", **kwargs)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"ca_certs": ""}, "ca_certs must be the path of a PEM file"),
            ({"client_cert": 3}, "client_cert must be the path of a PEM file"),
            ({"client_cert": "c.pem"}, "client_cert and client_key must be given together"),
            ({"client_key": "k.pem"}, "client_cert and client_key must be given together"),
            (
                {"ca_certs": "ca.pem", "verify_certs": False},
                "ca_certs cannot be combined with verify_certs=False",
            ),
        ],
    )
    def test_ut_ret_071_tls_options_are_checked(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            OpenSearchTraceRetriever(host="https://localhost:9200", **kwargs)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("headers", {"X-A": "b"}),
        ("ca_certs", "ca.pem"),
        ("client_cert", "c.pem"),
        ("client_key", "k.pem"),
    ],
)
def test_ut_ret_072_auth_options_cannot_be_combined_with_a_client(name, value):
    with pytest.raises(ValueError, match=f"set {name} on the client"):
        OpenSearchTraceRetriever(client=unittest.mock.MagicMock(), **{name: value})


def test_a_headers_function_uses_the_default_connection_without_auth():
    retriever = OpenSearchTraceRetriever(host="http://localhost:9200", headers=lambda: {})
    connection = retriever._client.transport.get_connection()
    assert isinstance(connection, Urllib3HttpConnection)


def test_otlp_certificate_env_vars_reach_the_http_exporters(monkeypatch, pem_files):
    """Documented in configuration.md: the OTel exporters read the certificate env vars."""
    import importlib

    register_mod = importlib.import_module("opensearch_genai_observability_sdk_py.register")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_CERTIFICATE", pem_files["ca"])
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE", pem_files["cert"])
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_CLIENT_KEY", pem_files["key"])
    exporter = register_mod._create_http_exporter("https://collector:4318/v1/traces", None)
    sent: list[tuple[Any, Any]] = []

    def urlopen(self, method, url, *args, **kwargs):
        # The TLS files of the connection pool that sends the request. Read here, below the
        # exporter's HTTP client: OTel 1.45.0 sends with urllib3 when no requests.Session is
        # given, every other version with requests, and both reach this pool.
        sent.append((self.ca_certs, (self.cert_file, self.key_file)))
        return urllib3.HTTPResponse(body=io.BytesIO(b""), status=200, preload_content=False)

    from opentelemetry.sdk.trace import TracerProvider

    span = TracerProvider().get_tracer("t").start_span("s")
    span.end()
    with unittest.mock.patch("urllib3.connectionpool.HTTPConnectionPool.urlopen", urlopen):
        exporter.export([span])
    assert sent == [(pem_files["ca"], (pem_files["cert"], pem_files["key"]))]

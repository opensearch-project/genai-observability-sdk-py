# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Tests for opensearch_genai_observability_sdk_py.exporters.

Covers _SigV4AuthSession (header injection and body-hash correctness)
and AWSSigV4OTLPExporter (initialization guards).
No real AWS credentials or network calls are made."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import botocore.auth
import pytest
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

from opensearch_genai_observability_sdk_py._otel_logs import HTTPLogExporter
from opensearch_genai_observability_sdk_py.exporters import (
    AWSSigV4OTLPExporter,
    AWSSigV4OTLPLogExporter,
    _SigV4AuthSession,
)

# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

ENDPOINT = "https://pipeline.us-east-1.osis.amazonaws.com/v1/traces"
REGION = "us-east-1"
SERVICE = "osis"

# Static credentials — never touch real AWS.
FAKE_CREDS = Credentials(
    access_key="AKIAIOSFODNN7EXAMPLE",
    secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",  # noqa: S106
    token="FakeSessionToken",  # noqa: S106
)

FAKE_CREDS_NO_TOKEN = Credentials(
    access_key="AKIAIOSFODNN7EXAMPLE",
    secret_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",  # noqa: S106
)


def _make_session(credentials=FAKE_CREDS) -> _SigV4AuthSession:
    return _SigV4AuthSession(credentials, service=SERVICE, region=REGION)


# ---------------------------------------------------------------------------
# _SigV4AuthSession — header injection
# ---------------------------------------------------------------------------


class TestSigV4AuthSessionHeaders:
    """Verify that SigV4 auth headers are injected into outgoing requests."""

    @patch("requests.Session.request")
    def test_authorization_header_present(self, mock_request):
        mock_request.return_value = MagicMock(status_code=200)
        _make_session().request("POST", ENDPOINT, data=b"some-proto-bytes")

        headers = mock_request.call_args.kwargs["headers"]
        assert "Authorization" in headers

    @patch("requests.Session.request")
    def test_x_amz_date_header_present(self, mock_request):
        mock_request.return_value = MagicMock(status_code=200)
        _make_session().request("POST", ENDPOINT, data=b"payload")

        headers = mock_request.call_args.kwargs["headers"]
        assert "X-Amz-Date" in headers

    @patch("requests.Session.request")
    def test_ut_exp_001_security_token_injected_for_temp_credentials(self, mock_request):
        """X-Amz-Security-Token must be present when using temporary credentials."""
        mock_request.return_value = MagicMock(status_code=200)
        _make_session(FAKE_CREDS).request("POST", ENDPOINT, data=b"payload")

        headers = mock_request.call_args.kwargs["headers"]
        assert "X-Amz-Security-Token" in headers
        assert headers["X-Amz-Security-Token"] == "FakeSessionToken"

    @patch("requests.Session.request")
    def test_no_security_token_for_long_term_credentials(self, mock_request):
        """X-Amz-Security-Token must not appear for long-term (non-STS) credentials."""
        mock_request.return_value = MagicMock(status_code=200)
        _make_session(FAKE_CREDS_NO_TOKEN).request("POST", ENDPOINT, data=b"payload")

        headers = mock_request.call_args.kwargs["headers"]
        assert "X-Amz-Security-Token" not in headers

    @patch("requests.Session.request")
    def test_existing_headers_are_preserved(self, mock_request):
        """Headers passed by the caller (e.g. Content-Type) survive signing."""
        mock_request.return_value = MagicMock(status_code=200)
        incoming_headers = {"Content-Type": "application/x-protobuf", "X-Custom": "value"}
        _make_session().request("POST", ENDPOINT, data=b"payload", headers=incoming_headers)

        headers = mock_request.call_args.kwargs["headers"]
        assert headers.get("X-Custom") == "value"
        # SigV4 headers are added on top
        assert "Authorization" in headers

    @patch("requests.Session.request")
    def test_none_headers_treated_as_empty(self, mock_request):
        """Passing headers=None should not crash — auth headers are still injected."""
        mock_request.return_value = MagicMock(status_code=200)
        _make_session().request("POST", ENDPOINT, data=b"payload", headers=None)

        headers = mock_request.call_args.kwargs["headers"]
        assert "Authorization" in headers

    @patch("requests.Session.request")
    def test_ut_exp_002_real_data_forwarded_to_parent(self, mock_request):
        """The real payload must be forwarded to requests.Session.request unchanged."""
        mock_request.return_value = MagicMock(status_code=200)
        payload = b"this-is-real-protobuf"
        _make_session().request("POST", ENDPOINT, data=payload)

        assert mock_request.call_args.kwargs["data"] == payload


# ---------------------------------------------------------------------------
# _SigV4AuthSession — body hash correctness (regression for empty-body bug)
# ---------------------------------------------------------------------------


class TestSigV4BodyHash:
    """
    Verify that the signature is computed over the *real* request body,
    not a placeholder empty string.

    AWS SigV4 includes SHA256(body) in the canonical request.  If the
    SDK signed over b"" while sending a non-empty protobuf payload, AWS
    would compute a different body hash and return 403 SignatureDoesNotMatch.

    These tests confirm that different bodies produce different signatures,
    which is only possible if the body is actually hashed.
    """

    def _capture_auth_header(self, mock_request, data: bytes) -> str:
        mock_request.reset_mock()
        mock_request.return_value = MagicMock(status_code=200)
        _make_session().request("POST", ENDPOINT, data=data)
        return mock_request.call_args.kwargs["headers"]["Authorization"]

    @patch("requests.Session.request")
    def test_different_bodies_produce_different_signatures(self, mock_request):
        """Core regression: body hash must reflect the real payload."""
        sig_a = self._capture_auth_header(mock_request, b"body-variant-alpha")
        sig_b = self._capture_auth_header(mock_request, b"body-variant-beta")
        assert sig_a != sig_b, "Different bodies must produce different SigV4 signatures"

    @patch("requests.Session.request")
    def test_empty_body_signature_differs_from_real_body(self, mock_request):
        """
        Regression test for the original bug.

        The old implementation signed over data=b"" unconditionally, so
        the Authorization header always contained the empty-body hash
        regardless of the actual OTLP payload.  This test fails with the
        old approach and passes with the fixed one.
        """
        sig_empty = self._capture_auth_header(mock_request, b"")
        sig_real = self._capture_auth_header(mock_request, b"real-otlp-protobuf-payload")
        assert sig_empty != sig_real, (
            "Signing over an empty body must produce a different signature than signing "
            "over the real protobuf body.  If they are equal the body hash is not being "
            "computed correctly (likely the old empty-body-hash bug)."
        )

    @patch("requests.Session.request")
    def test_none_data_treated_as_empty_body(self, mock_request):
        """data=None must not crash — treated the same as b''."""
        mock_request.return_value = MagicMock(status_code=200)
        _make_session().request("POST", ENDPOINT, data=None)
        headers = mock_request.call_args.kwargs["headers"]
        assert "Authorization" in headers


# ---------------------------------------------------------------------------
# AWSSigV4OTLPExporter — initialization guards
# ---------------------------------------------------------------------------


class TestAWSSigV4OTLPExporterInit:
    """Verify initialization errors and correct session wiring."""

    def _mock_botocore(self, credentials=FAKE_CREDS, region: str | None = "us-east-1"):
        """Return a context manager that patches botocore.session.get_session()."""
        mock_session = MagicMock()
        mock_session.get_credentials.return_value = credentials
        mock_session.get_config_variable.return_value = region

        return patch("botocore.session.get_session", return_value=mock_session)

    def test_raises_if_no_credentials(self):
        with self._mock_botocore(credentials=None):
            with pytest.raises(RuntimeError, match="No AWS credentials found"):
                AWSSigV4OTLPExporter(endpoint=ENDPOINT, region=REGION)

    def test_raises_if_no_region(self, monkeypatch):
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        with self._mock_botocore(region=None):
            with pytest.raises(RuntimeError, match="No AWS region found"):
                AWSSigV4OTLPExporter(endpoint=ENDPOINT)

    @pytest.mark.parametrize(
        ("env", "region"),
        [
            ({"AWS_DEFAULT_REGION": "eu-west-1", "AWS_REGION": "us-east-1"}, "eu-west-1"),
            ({"AWS_REGION": "us-east-1"}, "us-east-1"),
            ({}, "ap-south-1"),  # the botocore config
        ],
    )
    def test_ut_exp_003_region_from_the_option_then_the_environment(self, monkeypatch, env, region):
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        with self._mock_botocore(region="ap-south-1"):
            assert AWSSigV4OTLPLogExporter(endpoint=ENDPOINT).region == region
            assert AWSSigV4OTLPExporter(endpoint=ENDPOINT, region="sa-east-1").region == (
                "sa-east-1"
            )

    def test_ut_exp_004_service_default_and_exposed_fields(self):
        with self._mock_botocore():
            exporter = AWSSigV4OTLPExporter(endpoint=ENDPOINT, region=REGION)
            assert (exporter.service, exporter.region, exporter.endpoint) == (
                "osis",
                REGION,
                ENDPOINT,
            )
            log_exporter = AWSSigV4OTLPLogExporter(ENDPOINT, service="es", region=REGION)
            assert (log_exporter.service, log_exporter.endpoint) == ("es", ENDPOINT)

    def test_explicit_region_overrides_botocore(self):
        """region= kwarg takes precedence over whatever botocore detects."""
        with self._mock_botocore(region="ap-southeast-1"):
            exporter = AWSSigV4OTLPExporter(endpoint=ENDPOINT, region="eu-west-1")
        assert exporter.signing_session._region == "eu-west-1"

    def test_session_is_sigv4_auth_session(self):
        """The exporter's internal session must be our signing session."""
        with self._mock_botocore():
            exporter = AWSSigV4OTLPExporter(endpoint=ENDPOINT)
        assert isinstance(exporter.signing_session, _SigV4AuthSession)

    def test_session_carries_correct_service(self):
        with self._mock_botocore():
            exporter = AWSSigV4OTLPExporter(endpoint=ENDPOINT, service="es")
        assert exporter.signing_session._service == "es"

    def test_default_service_is_osis(self):
        with self._mock_botocore():
            exporter = AWSSigV4OTLPExporter(endpoint=ENDPOINT)
        assert exporter.signing_session._service == "osis"

    def test_exports_through_the_signing_session(self):
        """Every export goes through the SigV4 session, whatever the parent does with it."""
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        with self._mock_botocore():
            exporter = AWSSigV4OTLPExporter(endpoint=ENDPOINT)
        response = MagicMock(status_code=200, ok=True)
        with patch.object(
            _SigV4AuthSession, "request", autospec=True, return_value=response
        ) as request:
            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(exporter))
            provider.get_tracer("test").start_span("span").end()
            provider.shutdown()

        assert request.call_count >= 1
        assert request.call_args.args[0] is exporter.signing_session


# ---------------------------------------------------------------------------
# AWSSigV4OTLPLogExporter: evaluation events over OTLP logs
# ---------------------------------------------------------------------------


class TestAWSSigV4OTLPLogExporter:
    _mock_botocore = TestAWSSigV4OTLPExporterInit._mock_botocore

    def test_service_and_region(self):
        with self._mock_botocore():
            log_exporter = AWSSigV4OTLPLogExporter(
                endpoint="https://logs-pipeline.eu-west-1.osis.amazonaws.com/v1/logs",
                service="es",
                region="eu-west-1",
            )
        assert log_exporter._endpoint.startswith("https://logs-pipeline.")
        assert log_exporter.signing_session._service == "es"
        assert log_exporter.signing_session._region == "eu-west-1"

    def test_raises_if_no_credentials(self):
        with self._mock_botocore(credentials=None):
            with pytest.raises(RuntimeError, match="No AWS credentials found"):
                AWSSigV4OTLPLogExporter(endpoint=ENDPOINT, region=REGION)

    def test_ut_exp_006_exports_logs_through_the_signing_session(self):
        from opensearch_genai_observability_sdk_py._otel_logs import (
            LoggerProvider,
            SimpleLogRecordProcessor,
        )

        with self._mock_botocore():
            exporter = AWSSigV4OTLPLogExporter(
                endpoint="https://pipeline.us-east-1.osis.amazonaws.com/v1/logs"
            )
        response = MagicMock(status_code=200, ok=True)
        with patch.object(
            _SigV4AuthSession, "request", autospec=True, return_value=response
        ) as request:
            provider = LoggerProvider()
            provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
            provider.get_logger("test").emit(
                event_name="gen_ai.evaluation.result",
                attributes={"gen_ai.evaluation.name": "relevance"},
            )
            provider.shutdown()

        assert request.call_count >= 1
        assert request.call_args.args[0] is exporter.signing_session
        call = request.call_args
        url = call.kwargs.get("url") or call.args[2]
        assert url.endswith("/v1/logs")


# ---------------------------------------------------------------------------
# gzip: the signature covers the compressed bytes that are sent
# ---------------------------------------------------------------------------


class TestSigV4Gzip:
    """With gzip the upstream exporter compresses first; the signed hash is of those bytes."""

    _mock_botocore = TestAWSSigV4OTLPExporterInit._mock_botocore

    @pytest.mark.parametrize("kind", ["traces", "logs"])
    def test_ut_exp_009_payload_hash_matches_compressed_body(self, kind):
        import gzip
        import hashlib

        from opentelemetry.exporter.otlp.proto.http import Compression

        hashes: list[str] = []
        original_payload = botocore.auth.SigV4Auth.payload

        def spy_payload(self, request):
            value = original_payload(self, request)
            hashes.append(value)
            return value

        with self._mock_botocore():
            if kind == "traces":
                exporter = AWSSigV4OTLPExporter(endpoint=ENDPOINT, compression=Compression.Gzip)
            else:
                exporter = AWSSigV4OTLPLogExporter(
                    endpoint=ENDPOINT.replace("traces", "logs"), compression=Compression.Gzip
                )
        response = MagicMock(status_code=200, ok=True)
        with (
            patch("requests.Session.request", return_value=response) as sent,
            patch.object(botocore.auth.SigV4Auth, "payload", spy_payload),
        ):
            self._export_one(exporter, kind)

        body = sent.call_args.kwargs["data"]
        headers = sent.call_args.kwargs["headers"]
        assert headers.get("Content-Encoding") == "gzip"
        assert gzip.decompress(body)  # really gzip bytes
        assert hashes == [hashlib.sha256(body).hexdigest()]
        assert hashes[0] != hashlib.sha256(gzip.decompress(body)).hexdigest()
        # botocore puts the hash in the canonical request only, not in a header.
        assert "x-amz-content-sha256" not in {k.lower() for k in headers}
        signed = headers["Authorization"].split("SignedHeaders=")[1].split(",")[0]
        assert signed == "content-encoding;content-type;host;x-amz-date;x-amz-security-token"

    @staticmethod
    def _export_one(exporter, kind):
        if kind == "traces":
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor

            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(exporter))
            provider.get_tracer("test").start_span("span").end()
        else:
            from opensearch_genai_observability_sdk_py._otel_logs import (
                LoggerProvider,
                SimpleLogRecordProcessor,
            )

            provider = LoggerProvider()
            provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
            provider.get_logger("test").emit(event_name="gen_ai.evaluation.result")
        provider.shutdown()


# ---------------------------------------------------------------------------
# Canonical request structure — independent mathematical verification
# ---------------------------------------------------------------------------


class TestSigV4CanonicalRequest:
    """Verify that our code passes the real body to botocore."""

    @patch("requests.Session.request")
    def test_add_auth_receives_real_body_not_placeholder(self, mock_request):
        """_SigV4AuthSession must pass the real payload to SigV4Auth.add_auth(), not b''."""
        mock_request.return_value = MagicMock(status_code=200)
        payload = b"protobuf-spans-for-real"
        captured: list[AWSRequest] = []

        original_add_auth = botocore.auth.SigV4Auth.add_auth

        def intercepting_add_auth(self, request):
            captured.append(request)
            return original_add_auth(self, request)

        with patch.object(botocore.auth.SigV4Auth, "add_auth", intercepting_add_auth):
            _make_session().request("POST", ENDPOINT, data=payload)

        assert len(captured) == 1
        assert captured[0].body == payload


# ---------------------------------------------------------------------------
# Signed headers, timeouts and retries (the same policy as the TypeScript SDK)
# ---------------------------------------------------------------------------


def _export_span(exporter) -> bool:
    """Export one finished span; ``True`` when the export succeeded."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SpanExportResult

    span = TracerProvider().get_tracer("test").start_span("span")
    span.end()
    return exporter.export([span]) == SpanExportResult.SUCCESS


def _response(status: int, headers: dict[str, str] | None = None, reason: str = ""):
    import requests

    response = requests.Response()
    response.status_code = status
    response.reason = reason
    response.headers.update(headers or {})
    response._content = b""
    return response


class TestSignedExportPolicy:
    _mock_botocore = TestAWSSigV4OTLPExporterInit._mock_botocore

    @pytest.fixture()
    def delays(self, monkeypatch):
        """Record each backoff instead of sleeping."""
        recorded: list[float] = []
        monkeypatch.setattr(
            "opensearch_genai_observability_sdk_py.exporters.time.sleep", recorded.append
        )
        return recorded

    def _exporter(self, **kwargs):
        with self._mock_botocore():
            return AWSSigV4OTLPExporter(endpoint=ENDPOINT, region=REGION, **kwargs)

    def _export(self, exporter, outcomes):
        """Export one span; each attempt gets the next outcome: a status, response or error."""
        calls: list[dict] = []
        pending = list(outcomes)

        def send(self, method, url, *args, **kwargs):
            calls.append(kwargs)
            outcome = pending.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome if not isinstance(outcome, int) else _response(outcome)

        with patch("requests.Session.request", send):
            ok = _export_span(exporter)
        return ok, calls

    def test_ut_exp_010_headers_are_sent_and_signed_and_reserved_ones_are_ignored(
        self, monkeypatch, delays
    ):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-tenant=env,x-env-only=1")
        exporter = self._exporter(
            headers={
                "x-tenant": "code",
                "Content-Type": "application/json",
                "Authorization": "nope",
                "Host": "elsewhere.example",
                "X-Amz-Date": "19700101T000000Z",
            }
        )
        _, (sent,) = self._export(exporter, [200])
        headers = sent["headers"]
        lowered = {k.lower(): v for k, v in headers.items()}
        assert lowered["x-tenant"] == "code"
        assert lowered["x-env-only"] == "1"
        assert lowered["content-type"] == "application/x-protobuf"
        assert "host" not in lowered  # requests sets it from the URL, as signed
        assert lowered["authorization"].startswith("AWS4-HMAC-SHA256 ")
        assert lowered["x-amz-date"] != "19700101T000000Z"
        signed = lowered["authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
        assert {"content-type", "host", "x-env-only", "x-tenant", "x-amz-date"} <= set(signed)
        assert [k for k in headers if k.lower() == "content-type"] == ["Content-Type"]

    def test_ut_exp_011_each_attempt_gets_the_timeout_and_a_timed_out_one_is_retried(self, delays):
        import requests

        exporter = self._exporter(timeout=0.25)
        ok, calls = self._export(exporter, [requests.Timeout("read timed out")] * 3)
        assert not ok
        assert len(calls) == 3
        assert all(c["timeout"] == pytest.approx(0.25, abs=0.05) for c in calls)

    def test_ut_exp_011_the_timeout_defaults_to_the_otel_timeout_env_var(self, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "3")
        _, (sent,) = self._export(self._exporter(), [200])
        assert sent["timeout"] == pytest.approx(3, abs=0.5)

    def test_ut_exp_011_a_real_attempt_is_aborted_after_the_timeout(self, delays):
        import socket
        import time as _time

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)  # accepts connections, never answers
        try:
            with self._mock_botocore():
                exporter = AWSSigV4OTLPExporter(
                    endpoint=f"http://127.0.0.1:{listener.getsockname()[1]}/v1/traces",
                    region=REGION,
                    timeout=0.2,
                )
            started = _time.monotonic()
            assert not _export_span(exporter)
            assert _time.monotonic() - started < 3
            assert len(delays) == 2
        finally:
            listener.close()

    @pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 507])
    def test_ut_exp_012_a_retryable_status_is_retried_with_backoff(self, status, delays):
        ok, calls = self._export(self._exporter(), [status, status, 200])
        assert ok
        assert len(calls) == 3
        # Each attempt is signed again.
        assert all(c["headers"]["Authorization"].startswith("AWS4-HMAC-SHA256") for c in calls)
        # Jittered exponential backoff: 1 s, then 2 s, +/-20%.
        assert 0.8 <= delays[0] <= 1.2
        assert 1.6 <= delays[1] <= 2.4

    def test_ut_exp_012_it_gives_up_after_3_attempts(self, delays, caplog):
        ok, calls = self._export(
            self._exporter(), [_response(503, reason="Service Unavailable")] * 3
        )
        assert not ok
        assert len(calls) == 3
        assert "Export failed: 503 Service Unavailable" in caplog.text

    @pytest.mark.parametrize("status", [400, 401, 403, 413, 415])
    def test_ut_exp_012_other_statuses_are_not_retried(self, status, delays, caplog):
        ok, calls = self._export(self._exporter(), [status])
        assert not ok
        assert len(calls) == 1
        assert delays == []
        too_large = "rejected as too large (413)" in caplog.text
        assert too_large == (status == 413)
        if too_large:
            assert "max_request_length" in caplog.text
            assert "OTEL_BSP_MAX_EXPORT_BATCH_SIZE" in caplog.text

    def test_ut_exp_012_a_network_error_is_retried(self, delays):
        import requests

        ok, calls = self._export(self._exporter(), [requests.ConnectionError("refused"), 200])
        assert ok
        assert len(calls) == 2

    def test_ut_exp_012_network_errors_fail_after_3_attempts(self, delays, caplog):
        import requests

        ok, calls = self._export(self._exporter(), [requests.ConnectionError("refused")] * 3)
        assert not ok
        assert len(calls) == 3
        assert "Export failed: refused" in caplog.text

    def test_ut_exp_013_a_valid_retry_after_is_waited_for_capped_at_the_max(self, delays):
        outcomes = [
            _response(429, {"Retry-After": "0.01"}),
            _response(503, {"Retry-After": "3600"}),
            200,
        ]
        ok, _ = self._export(self._exporter(), outcomes)
        assert ok
        assert delays == [0.01, 5.0]

    @pytest.mark.parametrize("value", ["Wed, 21 Oct 2015 07:28:00 GMT", "-1", "nan", "soon"])
    def test_ut_exp_013_an_invalid_retry_after_is_ignored(self, value, delays):
        ok, _ = self._export(self._exporter(), [_response(503, {"Retry-After": value}), 200])
        assert ok
        assert len(delays) == 1
        assert 0.8 <= delays[0] <= 1.2

    @pytest.mark.parametrize("kind", ["traces", "logs"])
    def test_ut_exp_012_a_raised_export_error_is_a_failed_export(self, kind, caplog):
        """OTel before 1.45 lets a session error propagate; the exporter fails the export."""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        from opensearch_genai_observability_sdk_py.exporters import SigV4ExportError

        with self._mock_botocore():
            if kind == "traces":
                exporter, parent = AWSSigV4OTLPExporter(endpoint=ENDPOINT), OTLPSpanExporter
            else:
                exporter, parent = AWSSigV4OTLPLogExporter(endpoint=ENDPOINT), HTTPLogExporter
        error = SigV4ExportError("Export failed: 503 Service Unavailable")
        with patch.object(parent, "export", side_effect=error):
            result = exporter.export([])
        assert result.name == "FAILURE"
        assert "Export failed: 503 Service Unavailable" in caplog.text

    def test_ut_exp_010_headers_kept_on_the_session_are_signed_too(self):
        """OTel before 1.45 sets the exporter headers on the session, not per request."""
        session = _make_session()
        session.headers.update({"x-tenant": "t1", "Content-Type": "application/x-protobuf"})
        with patch("requests.Session.request", return_value=_response(200)) as sent:
            session.request("POST", ENDPOINT, data=b"body")
        headers = sent.call_args.kwargs["headers"]
        assert headers["x-tenant"] == "t1"
        signed = headers["Authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
        assert "x-tenant" in signed
        assert "user-agent" not in signed and "accept-encoding" not in signed


def test_ut_exp_016_a_sigv4_export_sends_one_signed_header_per_name(monkeypatch):
    """A header in the env and in code, spelled differently, is sent and signed once."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-tenant=env")
    with TestAWSSigV4OTLPExporterInit._mock_botocore(None):
        exporter = AWSSigV4OTLPExporter(
            endpoint=ENDPOINT, region=REGION, headers={"X-Tenant": "code"}
        )
    sent: list[dict] = []

    def send(self, method, url, *args, **kwargs):
        sent.append(kwargs["headers"])
        return _response(200)

    with patch("requests.Session.request", send):
        assert _export_span(exporter)
    values = [v for k, v in sent[0].items() if k.lower() == "x-tenant"]
    assert values == ["code"]
    signed = sent[0]["Authorization"].split("SignedHeaders=")[1].split(",")[0].split(";")
    assert signed.count("x-tenant") == 1


def test_ut_exp_017_the_sigv4_exporters_take_the_region_of_the_shared_config_profile(
    monkeypatch, tmp_path
):
    """After the option and the env vars: the AWS shared config, as botocore reads it."""
    config = tmp_path / "config"
    config.write_text("[default]\nregion = eu-north-1\n[profile other]\nregion = sa-east-1\n")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))  # test-only
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDUNITTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unit-test-secret")
    for var in ("AWS_DEFAULT_REGION", "AWS_REGION", "AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    assert AWSSigV4OTLPExporter(endpoint=ENDPOINT).region == "eu-north-1"
    monkeypatch.setenv("AWS_PROFILE", "other")
    assert AWSSigV4OTLPLogExporter(endpoint=ENDPOINT).region == "sa-east-1"
    monkeypatch.setenv("AWS_REGION", "us-west-1")
    assert AWSSigV4OTLPExporter(endpoint=ENDPOINT).region == "us-west-1"
    config.write_text("")
    monkeypatch.delenv("AWS_REGION")
    monkeypatch.delenv("AWS_PROFILE")
    with pytest.raises(RuntimeError, match="No AWS region found"):
        AWSSigV4OTLPExporter(endpoint=ENDPOINT)


def test_ut_exp_017_the_shared_config_profile_order_home_path_and_comments(monkeypatch, tmp_path):
    """AWS_DEFAULT_PROFILE before AWS_PROFILE; a leading ~/ in AWS_CONFIG_FILE is the home
    directory; # and ; start a comment at the start of a value or after whitespace."""
    (tmp_path / "config").write_text(
        "[default]\nregion = eu-north-1 # the default\n"
        "[profile first]\nregion = us-west-2 ;a note\n"
        "[profile second]\nregion = sa-east-1\n"
        "[profile inline]\nregion = ap-south-1#not-a-comment\n"
        "[profile empty]\nregion = ; nothing\n"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("AWS_CONFIG_FILE", "~/config")  # test-only
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDUNITTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unit-test-secret")
    for var in ("AWS_DEFAULT_REGION", "AWS_REGION", "AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    assert AWSSigV4OTLPExporter(endpoint=ENDPOINT).region == "eu-north-1"
    monkeypatch.setenv("AWS_PROFILE", "second")
    monkeypatch.setenv("AWS_DEFAULT_PROFILE", "first")
    assert AWSSigV4OTLPExporter(endpoint=ENDPOINT).region == "us-west-2"
    monkeypatch.setenv("AWS_DEFAULT_PROFILE", "inline")
    assert AWSSigV4OTLPExporter(endpoint=ENDPOINT).region == "ap-south-1#not-a-comment"
    monkeypatch.setenv("AWS_DEFAULT_PROFILE", "empty")
    with pytest.raises(RuntimeError, match="No AWS region found"):
        AWSSigV4OTLPExporter(endpoint=ENDPOINT)

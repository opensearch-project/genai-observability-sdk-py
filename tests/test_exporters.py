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
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor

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
        assert signed == "content-type;host;x-amz-date;x-amz-security-token"

    @staticmethod
    def _export_one(exporter, kind):
        if kind == "traces":
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor

            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(exporter))
            provider.get_tracer("test").start_span("span").end()
        else:
            from opentelemetry.sdk._logs import LoggerProvider
            from opentelemetry.sdk._logs.export import SimpleLogRecordProcessor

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

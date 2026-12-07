# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""OTLP span and log exporters with AWS SigV4 support.

Provides drop-in replacements for OTLPSpanExporter and OTLPLogExporter that
sign requests using AWS Signature Version 4 for AWS-hosted OpenSearch
and Data Prepper endpoints. The log exporter carries the evaluation events
(``gen_ai.evaluation.result``). AWS OSIS needs a separate logs pipeline for
them. ``register(sigv4=...)`` builds both exporters from the resolved
traces and logs URLs.

Design note
-----------
The previous implementation signed a *synthetic* request with an empty body
(``data=b""``) and patched the Authorization header onto the exporter's
internal ``_session``. That approach was incorrect: AWS SigV4 includes
``SHA256(body)`` in the canonical request, so signing over an empty body
while sending a non-empty protobuf payload produces a body-hash mismatch
and a ``403 SignatureDoesNotMatch`` from AWS.

The fix (same approach as aws-otel-python-instrumentation) is to subclass
``requests.Session`` and override ``request()``.  By the time ``request()``
is called, the OTLP exporter has already serialized the spans into protobuf
bytes and passed them as ``data=``.  We sign over that real payload, so the
body hash in the Authorization header always matches what AWS receives.

``OTLPSpanExporter`` (and its parent ``OTLPExporterMixin``) accept a
``session=`` constructor argument and use it for all HTTP calls, so there
is no need to override ``export()`` or touch ``_session`` after init.

Compression: with ``compression=Compression.Gzip`` the upstream exporter
gzips the payload before calling the session, so ``data=`` holds the gzip
bytes and the signature is computed over them, which is what AWS hashes.
The client compression must match the pipeline's ``compression`` setting.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import random
import time
from typing import Any

import requests  # type: ignore[import-untyped]
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import SpanExportResult

from opensearch_genai_observability_sdk_py._internal import config_region, merged_otlp_headers
from opensearch_genai_observability_sdk_py._otel_logs import HTTPLogExporter as OTLPLogExporter
from opensearch_genai_observability_sdk_py._otel_logs import logs_sdk_export as _logs_export

# Renamed LogRecordExportResult in OTel 1.45; LogExportResult before.
_LogResult: Any = getattr(
    _logs_export, "LogRecordExportResult", getattr(_logs_export, "LogExportResult", None)
)

logger = logging.getLogger(__name__)


#: At most this many attempts per export (the first try plus two retries).
MAX_EXPORT_ATTEMPTS = 3


@dataclasses.dataclass
class _Backoff:
    """Backoff between attempts, in seconds. Mutable for tests only."""

    initial_seconds: float = 1.0
    max_seconds: float = 5.0


RETRY_BACKOFF = _Backoff()

# Headers the exporter sets or signing produces: a caller's value is ignored.
_RESERVED_HEADERS = frozenset({"content-type", "host", "content-length", "authorization"})
_PROTOBUF = "application/x-protobuf"
# Headers requests adds to every session: sent, never signed.
_REQUESTS_DEFAULT_HEADERS = frozenset(k.lower() for k in requests.utils.default_headers())


class SigV4ExportError(Exception):
    """A signed export failed for good: retries used up, or a network error.

    Raised from the signing session, so the OTel exporter reports the export
    as failed without retrying it again.
    """


def _is_retryable_status(status: int) -> bool:
    """Transient statuses (the OTLP/HTTP ones, plus 500 and the rest of 5xx)."""
    return status in (408, 429) or 500 <= status <= 599


def _backoff_seconds(attempt: int, retry_after: str | None) -> float:
    """A valid ``Retry-After`` (seconds), else jittered exponential backoff; capped."""
    if retry_after is not None:
        try:
            seconds = float(retry_after)
        except ValueError:
            seconds = math.nan
        if math.isfinite(seconds) and seconds >= 0:
            return min(seconds, RETRY_BACKOFF.max_seconds)
    base = RETRY_BACKOFF.initial_seconds * float(2 ** (attempt - 1))
    # +/-20% jitter so that shards do not retry in lockstep.
    return min(base * random.uniform(0.8, 1.2), RETRY_BACKOFF.max_seconds)  # noqa: S311


class _SigV4AuthSession(requests.Session):
    """A ``requests.Session`` that signs every request with AWS SigV4.

    Signing happens inside ``request()``, at which point the real
    serialized body (protobuf bytes) is available as ``data=``.  This
    ensures the body hash in the Authorization header always matches
    the payload that AWS actually receives.

    Every header sent is signed: the content type and encoding, the host,
    and the caller's headers (``headers=``, merged over the OTel headers env
    vars by the exporter). A caller's ``Content-Type``, ``Host``,
    ``Content-Length``, ``Authorization`` and ``X-Amz-*`` headers are ignored.

    The session also owns the retries, as the TypeScript SDK's exporters: 408,
    429 and 5xx, network errors and timeouts are retried with backoff (a valid
    ``Retry-After`` in seconds is waited for, capped at the maximum backoff),
    up to ``MAX_EXPORT_ATTEMPTS`` attempts, each signed again and given the
    full timeout. Any other status is final; a 413 warns about the batch
    size. When the retries are used up it raises ``SigV4ExportError``, so the
    OTel exporter fails the export without retrying it again.
    """

    def __init__(self, credentials: Any, service: str, region: str) -> None:
        super().__init__()
        self._credentials = credentials
        self._service = service
        self._region = region

    def request(
        self,
        method: str,
        url: str | bytes,
        *args: Any,
        **kwargs: Any,
    ) -> requests.Response:
        data = kwargs.get("data")
        # Older OTel exporters (before 1.45) keep the headers on the session.
        given = {
            **{k: v for k, v in self.headers.items() if k.lower() not in _REQUESTS_DEFAULT_HEADERS},
            **(kwargs.get("headers") or {}),
        }
        headers = {
            key: value
            for key, value in given.items()
            if key.lower() not in _RESERVED_HEADERS and not key.lower().startswith("x-amz-")
        }
        headers["Content-Type"] = _PROTOBUF
        attempt = 0
        while True:
            attempt += 1
            # Sign each attempt: the signature carries the request time.
            kwargs["headers"] = self._signed(method, url, data, headers)
            try:
                response = super().request(method, url, *args, **kwargs)
            except requests.RequestException as error:
                if attempt < MAX_EXPORT_ATTEMPTS:
                    time.sleep(_backoff_seconds(attempt, None))
                    continue
                raise SigV4ExportError(f"Export failed: {error}") from error
            status = response.status_code
            if not _is_retryable_status(status):
                if status == 413:
                    logger.warning(
                        "Export to %s was rejected as too large (413). Raise the pipeline "
                        "source's max_request_length, or lower the batch size "
                        "(OTEL_BSP_MAX_EXPORT_BATCH_SIZE for spans).",
                        url,
                    )
                return response
            if attempt == MAX_EXPORT_ATTEMPTS:
                raise SigV4ExportError(f"Export failed: {status} {response.reason}")
            time.sleep(_backoff_seconds(attempt, response.headers.get("Retry-After")))

    def _signed(
        self, method: str, url: str | bytes, data: Any, headers: dict[str, str]
    ) -> dict[str, str]:
        """``headers`` plus the SigV4 headers, signed over ``headers`` and the body."""
        import botocore.auth
        from botocore.awsrequest import AWSRequest

        frozen = self._credentials.get_frozen_credentials()
        signer = botocore.auth.SigV4Auth(frozen, self._service, self._region)
        # Sign over the real body so the SHA256 payload hash is correct: the
        # gzip bytes when the exporter compresses. botocore signs every header
        # given (and the host from the URL), adds Authorization and X-Amz-Date,
        # plus X-Amz-Security-Token for temporary credentials.
        aws_request = AWSRequest(
            method=method,
            url=url,
            data=data if data is not None else b"",
            headers=dict(headers),
        )
        signer.add_auth(aws_request)
        return {**headers, **dict(aws_request.headers.items())}


class AWSSigV4OTLPExporter(OTLPSpanExporter):
    """OTLP HTTP span exporter that signs requests with AWS SigV4.

    Uses botocore's credential chain (env vars, ~/.aws/credentials,
    IAM roles, IMDS) to resolve credentials automatically.

    A ``_SigV4AuthSession`` is passed to the parent ``OTLPSpanExporter``
    via the ``session=`` constructor argument.  All HTTP calls go through
    that session, so every export is signed over the real protobuf body.

    Args:
        endpoint: The OTLP endpoint URL.
        service: The AWS service name for signing. Use "osis" for
            OpenSearch Ingestion, "es" for OpenSearch Service direct.
        region: AWS region. Auto-detected from botocore if not provided.
        **kwargs: Additional arguments passed to OTLPSpanExporter.

    Example:
        exporter = AWSSigV4OTLPExporter(
            endpoint="https://pipeline.us-east-1.osis.amazonaws.com/v1/traces",
            service="osis",
        )
    """

    def __init__(
        self,
        *args: Any,
        service: str = "osis",
        region: str | None = None,
        **kwargs: Any,
    ) -> None:
        # Pass the signing session to OTLPSpanExporter, which routes all HTTP
        # calls through it. Keep our own reference: where the parent stores the
        # session is an implementation detail (1.45 moved it into a transport).
        self.signing_session = _make_signing_session(service, region)
        self.service = service
        self.region = self.signing_session._region
        kwargs["session"] = self.signing_session
        kwargs["headers"] = merged_otlp_headers("traces", kwargs.get("headers"))
        super().__init__(*args, **kwargs)

        self.endpoint = kwargs.get("endpoint") or (args[0] if args else None)
        logger.info(
            "AWSSigV4OTLPExporter initialized for service=%s region=%s",
            service,
            self.region,
        )

    def export(self, spans: Any) -> SpanExportResult:
        # OTel 1.45+ turns a session error into a failed export; older
        # versions let it propagate, so fail the export here as well.
        try:
            return super().export(spans)
        except SigV4ExportError as error:
            logger.error("%s", error)
            return SpanExportResult.FAILURE


class AWSSigV4OTLPLogExporter(OTLPLogExporter):
    """OTLP HTTP log exporter that signs requests with AWS SigV4.

    Same credential and region resolution as ``AWSSigV4OTLPExporter``.
    ``register(sigv4=...)`` creates one for the resolved logs endpoint; build
    it directly and pass it as ``register(log_exporter=...)`` for full control.

    Args:
        endpoint: The OTLP logs endpoint URL (``.../v1/logs``).
        service: The AWS service name for signing (``"osis"`` or ``"es"``).
        region: AWS region. Auto-detected from botocore if not provided.
        **kwargs: Additional arguments passed to OTLPLogExporter.

    Example:
        log_exporter = AWSSigV4OTLPLogExporter(
            endpoint="https://pipeline.us-east-1.osis.amazonaws.com/v1/logs",
            service="osis",
        )
    """

    def __init__(
        self,
        *args: Any,
        service: str = "osis",
        region: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.signing_session = _make_signing_session(service, region)
        self.service = service
        self.region = self.signing_session._region
        kwargs["session"] = self.signing_session
        kwargs["headers"] = merged_otlp_headers("logs", kwargs.get("headers"))
        super().__init__(*args, **kwargs)

        self.endpoint = kwargs.get("endpoint") or (args[0] if args else None)
        logger.info(
            "AWSSigV4OTLPLogExporter initialized for service=%s region=%s",
            service,
            self.region,
        )

    def export(self, batch: Any) -> Any:
        # OTel 1.45+ turns a session error into a failed export; older
        # versions let it propagate, so fail the export here as well.
        try:
            return super().export(batch)
        except SigV4ExportError as error:
            logger.error("%s", error)
            return _LogResult.FAILURE


def _make_signing_session(service: str, region: str | None) -> _SigV4AuthSession:
    """Resolve AWS credentials/region via botocore and build a signing session."""
    import os

    import botocore.session

    botocore_session = botocore.session.get_session()
    credentials = botocore_session.get_credentials()
    # The option, else AWS_DEFAULT_REGION, else AWS_REGION (as the TypeScript
    # SDK), else the botocore config (~/.aws/config).
    resolved_region = (
        region
        or os.environ.get("AWS_DEFAULT_REGION")
        or os.environ.get("AWS_REGION")
        or config_region(botocore_session)
    )

    if not credentials:
        raise RuntimeError(
            "No AWS credentials found. Configure credentials via environment "
            "variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY), "
            "~/.aws/credentials, or an IAM role."
        )
    if not resolved_region:
        raise RuntimeError(
            "No AWS region found. Set the region via the 'region' parameter, "
            "AWS_DEFAULT_REGION or AWS_REGION environment variable, or ~/.aws/config."
        )

    return _SigV4AuthSession(
        credentials=credentials,
        service=service,
        region=resolved_region,
    )

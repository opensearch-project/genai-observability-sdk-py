# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""A local HTTP proxy that verifies AWS SigV4 signatures, then forwards the request.

Stands in for a SigV4-protected endpoint (OpenSearch Ingestion, an OpenSearch
Service domain) with fake credentials: each request's ``Authorization``
header is checked by recomputing the signature with botocore, over the
received method, path, signed headers and body. A request with a valid
signature is forwarded to the upstream URL (the OTel Collector or
OpenSearch of the integration stack) and its answer returned; any other gets
403. Listens on 127.0.0.1 only.
"""

from __future__ import annotations

import hmac
import re
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import requests
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

_AUTH = re.compile(
    r"^AWS4-HMAC-SHA256 Credential=(?P<key>[^/]+)/(?P<date>\d{8})/(?P<region>[^/]+)/"
    r"(?P<service>[^/]+)/aws4_request, SignedHeaders=(?P<headers>[^,]+), "
    r"Signature=(?P<signature>[0-9a-f]{64})$"
)
# Hop-by-hop and transport headers not passed upstream.
_NOT_FORWARDED = {"host", "content-length", "connection", "authorization", "accept-encoding"}


@dataclass
class Verified:
    """One request the proxy checked."""

    method: str
    path: str
    service: str | None
    region: str | None
    signed_headers: list[str]
    valid: bool
    reason: str = ""
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class SigV4Proxy:
    """Verify SigV4 against *credentials*, forward valid requests to *upstream*."""

    upstream: str
    credentials: Credentials
    requests_seen: list[Verified] = field(default_factory=list)

    def __post_init__(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                headers = {k.lower(): v for k, v in self.headers.items()}
                verified = proxy.verify(self.command, self.path, headers, body)
                verified.headers = headers
                proxy.requests_seen.append(verified)
                if not verified.valid:
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(verified.reason.encode())
                    return
                forward = {k: v for k, v in headers.items() if k not in _NOT_FORWARDED}
                upstream = requests.request(
                    self.command,
                    proxy.upstream.rstrip("/") + self.path,
                    data=body,
                    headers=forward,
                    timeout=60,
                )
                self.send_response(upstream.status_code)
                content_type = upstream.headers.get("Content-Type")
                if content_type:
                    self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(upstream.content)))
                self.end_headers()
                self.wfile.write(upstream.content)

            do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = _handle  # noqa: N815

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}"

    def __enter__(self) -> SigV4Proxy:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

    def verify(self, method: str, path: str, headers: dict[str, str], body: bytes) -> Verified:
        """Recompute the signature of a received request and compare."""
        match = _AUTH.match(headers.get("authorization", ""))
        if match is None:
            return Verified(method, path, None, None, [], False, "no SigV4 Authorization header")
        signed = match["headers"].split(";")
        service, region = match["service"], match["region"]
        if match["key"] != self.credentials.access_key:
            return Verified(method, path, service, region, signed, False, "unknown access key")
        if "host" not in signed or "x-amz-date" not in signed:
            return Verified(method, path, service, region, signed, False, "host/date not signed")
        if self.credentials.token and headers.get("x-amz-security-token") != self.credentials.token:
            return Verified(method, path, service, region, signed, False, "bad session token")
        request = AWSRequest(
            method=method,
            url=f"http://{headers['host']}{path}",
            data=body,
            headers={h: headers.get(h, "") for h in signed if h != "host"},
        )
        request.context["timestamp"] = headers["x-amz-date"]
        signer = SigV4Auth(self.credentials, service, region)
        canonical = signer.canonical_request(request)
        expected = signer.signature(signer.string_to_sign(request, canonical), request)
        valid = hmac.compare_digest(expected, match["signature"])
        return Verified(
            method, path, service, region, signed, valid, "" if valid else "bad signature"
        )

# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""A local forwarding proxy for the integration tests (127.0.0.1 only).

It forwards every request to an upstream URL and can change what the client
sees on the way: send one path to another (a cluster without a plugin), or
answer the first requests with given statuses (a busy or failing endpoint)
before it forwards the rest.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import requests

# The Host header is kept, so a signature over it still holds behind the proxy.
_NOT_FORWARDED = {"content-length", "connection", "accept-encoding"}
DELAY = -1
DROP = -2


@dataclass
class ForwardProxy:
    upstream: str
    rewrite: Callable[[str], str] = staticmethod(lambda path: path)  # type: ignore[assignment]
    # One per request, before forwarding: (status, headers) answers with that
    # status; (DELAY, {"seconds": "2"}) waits, then forwards; (DROP, {}) closes
    # the connection without an answer.
    faults: list[tuple[int, dict[str, str]]] = field(default_factory=list)
    seen: list[tuple[str, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                fault = proxy.faults.pop(0) if proxy.faults else None
                if fault is not None and fault[0] == DELAY:
                    proxy.seen.append((self.path, DELAY))
                    time.sleep(float(fault[1]["seconds"]))
                    fault = None
                if fault is not None and fault[0] == DROP:
                    proxy.seen.append((self.path, DROP))
                    self.close_connection = True
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                if fault is not None:
                    status, headers = fault
                    proxy.seen.append((self.path, status))
                    self.send_response(status)
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                headers = {k: v for k, v in self.headers.items() if k.lower() not in _NOT_FORWARDED}
                upstream = requests.request(
                    self.command,
                    proxy.upstream.rstrip("/") + proxy.rewrite(self.path),
                    data=body,
                    headers=headers,
                    timeout=60,
                )
                proxy.seen.append((self.path, upstream.status_code))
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

    def __enter__(self) -> ForwardProxy:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()

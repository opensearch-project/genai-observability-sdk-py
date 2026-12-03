# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""propagate_attributes() end to end: every span of a session carries its
attributes in OpenSearch, and a downstream service stamps its spans from the
W3C baggage header it receives over HTTP."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL, OTLP_HTTP_URL, flush, wait_for_spans
from opentelemetry import context, propagate, trace

from opensearch_genai_observability_sdk_py import (
    Op,
    OpenSearchTraceRetriever,
    observe,
    propagate_attributes,
    register,
)

SESSION = f"prp-session-{uuid.uuid4().hex[:8]}"
FRONT = f"sdkpy-it-prp-front-{uuid.uuid4().hex[:6]}"
BACK = f"sdkpy-it-prp-back-{uuid.uuid4().hex[:6]}"


def _attrs(doc: dict[str, Any]) -> dict[str, Any]:
    return doc.get("attributes", {})


@pytest.fixture(scope="module")
def session_runs() -> Iterator[None]:
    """Two agent runs of one session in FRONT, each calling BACK over HTTP."""
    from it_helpers import reset_otel

    reset_otel()
    front = register(endpoint=OTLP_HTTP_URL, service_name=FRONT, batch=False, auto_instrument=False)
    back = register(
        endpoint=OTLP_HTTP_URL,
        service_name=BACK,
        batch=False,
        auto_instrument=False,
        set_global=False,
    )
    back_tracer = back.get_tracer("downstream")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

        def do_GET(self) -> None:  # noqa: N802
            token = context.attach(propagate.extract(dict(self.headers)))
            try:
                with back_tracer.start_as_current_span("server handle"):
                    pass
            finally:
                context.detach(token)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/lookup"

    @observe(name="lookup", op=Op.EXECUTE_TOOL)
    def lookup(question: str) -> str:
        headers: dict[str, str] = {}
        propagate.inject(headers)
        requests.get(url, headers=headers, timeout=10).raise_for_status()
        return question

    @observe(name="prop_agent", op=Op.INVOKE_AGENT)
    def agent(question: str) -> str:
        with trace.get_tracer("llm-instrumentation").start_as_current_span("chat mock-llm"):
            pass
        return lookup(question)

    try:
        for question in ("first", "second"):
            with propagate_attributes(
                session_id=SESSION, user_id="it-user", version="v9", metadata={"app.channel": "web"}
            ):
                agent(question)
        flush()
        back.force_flush()
        wait_for_spans(FRONT, 6)
        wait_for_spans(BACK, 2)
        yield
    finally:
        server.shutdown()
        server.server_close()
        back.shutdown()
        front.shutdown()
        reset_otel()


LANGUAGES = pytest.mark.parametrize("language", ["dsl", "ppl"])


@LANGUAGES
def test_it_prp_001_every_span_of_the_session_carries_its_attributes(session_runs, language):
    spans = wait_for_spans(FRONT, 6)
    assert sorted(s["name"] for s in spans) == [
        "chat mock-llm",
        "chat mock-llm",
        "execute_tool lookup",
        "execute_tool lookup",
        "invoke_agent prop_agent",
        "invoke_agent prop_agent",
    ]
    for span in spans:
        a = _attrs(span)
        assert (a["gen_ai.conversation.id"], a["user.id"]) == (SESSION, "it-user")
        assert (a["gen_ai.agent.version"], a["app.channel"]) == ("v9", "web")
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, query_language=language)
    session = r.get_session(SESSION)
    assert session is not None and len(session.traces) == 2
    # Each trace holds the front spans and the downstream server span.
    assert all(len(t.spans) == 4 for t in session.traces)


@LANGUAGES
def test_it_prp_002_a_downstream_service_stamps_its_spans_from_the_baggage_header(
    session_runs, language
):
    servers = wait_for_spans(BACK, 2)
    for server in servers:
        a = _attrs(server)
        assert (a["gen_ai.conversation.id"], a["user.id"], a["gen_ai.agent.version"]) == (
            SESSION,
            "it-user",
            "v9",
        )
        # Metadata keys are stamped where propagate_attributes() set them (this process).
        assert a["app.channel"] == "web"
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, query_language=language)
    from datetime import datetime, timedelta, timezone

    recent = datetime.now(timezone.utc) - timedelta(minutes=10)
    assert len(r.list_traces(from_time=recent, services=BACK, session_id=SESSION)) == 2

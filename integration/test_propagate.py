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
from opensearch_genai_observability_sdk_py.propagate import PROPAGATED_KEYS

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
        # The downstream service opts in to the keys it trusts from its callers.
        baggage_key_predicate=lambda key: key in PROPAGATED_KEYS or key == "app.channel",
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
                session_id=SESSION,
                user_id="it-user",
                version="v9",
                metadata={"app.channel": "web"},
                as_baggage=True,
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
        # The downstream service accepted app.channel too.
        assert a["app.channel"] == "web"
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, query_language=language)
    from datetime import datetime, timedelta, timezone

    recent = datetime.now(timezone.utc) - timedelta(minutes=10)
    assert len(r.list_traces(from_time=recent, services=BACK, session_id=SESSION)) == 2


@LANGUAGES
def test_it_prp_001_decorated_handlers_and_invalid_values_in_a_real_session(
    sdk, service, language, caplog
):
    import asyncio
    import logging

    from opensearch_genai_observability_sdk_py._internal import reset_warnings

    reset_warnings()
    caplog.set_level(logging.WARNING)
    sdk(batch=False)
    session = f"prp-deco-{uuid.uuid4().hex[:8]}"

    @observe(name="deco_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return "ok"

    @propagate_attributes(
        session_id=session,
        user_id="é-not-ascii",
        version="x" * 201,
        metadata={"app.ok": 1, "gen_ai.conversation.id": "sneaky", "": "x", "bad": [1]},
    )
    def sync_handler() -> str:
        return agent()

    @propagate_attributes(session_id=session, metadata="not a dict")  # type: ignore[arg-type]
    async def async_handler() -> str:
        await asyncio.sleep(0)
        return agent()

    assert sync_handler() == "ok"
    assert asyncio.run(async_handler()) == "ok"
    flush()
    spans = wait_for_spans(service, 2)
    for span in spans:
        a = _attrs(span)
        assert a["gen_ai.conversation.id"] == session
        assert "user.id" not in a and "gen_ai.agent.version" not in a
    assert {_attrs(s).get("app.ok") for s in spans} == {"1", None}
    for reason in (
        "the value must be 1 to 200 US-ASCII characters",
        "the SDK sets this key",
        "a metadata key must be a non-empty US-ASCII string",
        "the value must be a string, number or boolean",
        "metadata must be a dict",
    ):
        assert reason in caplog.text, reason
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, query_language=language)
    assert len(r.get_session(session).traces) == 2


def test_it_prp_002_a_forged_baggage_header_does_not_stamp_a_default_service(sdk, service):
    """Any caller can send baggage: a service set up with the defaults ignores it."""
    sdk(batch=False)
    forged = propagate.extract({"baggage": "user.id=admin,gen_ai.conversation.id=stolen"})
    token = context.attach(forged)
    try:
        trace.get_tracer("server").start_span("forged request").end()
    finally:
        context.detach(token)
    flush()
    (span,) = wait_for_spans(service, 1)
    assert "user.id" not in _attrs(span) and "gen_ai.conversation.id" not in _attrs(span)


@LANGUAGES
def test_it_prp_003_a_streamed_session_stamps_the_spans_each_step_starts(sdk, service, language):
    """A streaming agent as a decorated generator (sync and async): the spans its body
    starts carry the session, also on an early stop or a throw; a span the consumer
    starts between chunks does not."""
    import asyncio

    sdk(batch=False)
    session = f"prp-stream-{uuid.uuid4().hex[:8]}"
    tracer = trace.get_tracer("stream")

    @propagate_attributes(session_id=session, user_id="streamer")
    def stream(question: str):
        for i in range(2):
            with tracer.start_as_current_span(f"chunk {i}"):
                pass
            yield f"{question}-{i}"

    @propagate_attributes(session_id=session)
    async def astream(question: str):
        for i in range(2):
            await asyncio.sleep(0)
            with tracer.start_as_current_span(f"achunk {i}"):
                pass
            yield f"{question}-{i}"

    @propagate_attributes(session_id=session)
    def guarded():
        try:
            yield 1
        except ValueError:
            tracer.start_span("gen caught").end()
            yield 2
        finally:
            tracer.start_span("gen cleanup").end()

    for _ in stream("q"):
        tracer.start_span("consumer").end()
    thrown = guarded()
    assert next(thrown) == 1
    assert thrown.throw(ValueError("stop")) == 2
    thrown.close()  # the body's cleanup runs in the scope

    async def consume() -> list[str]:
        out = [c async for c in astream("a")]
        early = astream("b")
        await early.__anext__()
        await early.aclose()  # a client that stops reading
        return out

    assert asyncio.run(consume()) == ["a-0", "a-1"]
    flush()
    spans = {s["name"]: s for s in wait_for_spans(service, 8)}
    for name in ("chunk 0", "chunk 1", "achunk 0", "achunk 1", "gen caught", "gen cleanup"):
        assert _attrs(spans[name])["gen_ai.conversation.id"] == session, name
    assert _attrs(spans["chunk 1"])["user.id"] == "streamer"
    assert "gen_ai.conversation.id" not in _attrs(spans["consumer"])
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, query_language=language)
    assert r.get_session(session) is not None


def test_it_prp_004_invalid_values_are_dropped_with_a_warning_and_the_call_goes_on(
    sdk, service, caplog
):
    import logging

    from opensearch_genai_observability_sdk_py._internal import reset_warnings

    reset_warnings()
    caplog.set_level(logging.WARNING)
    sdk(batch=False)
    tracer = trace.get_tracer("invalid")
    with propagate_attributes(
        session_id="x" * 201,
        user_id=5,
        metadata={"gen_ai.conversation.id": "no", "": "blank", "app.ok": "yes"},
    ):
        tracer.start_span("still runs").end()

    @propagate_attributes(metadata=[])  # type: ignore[arg-type]
    def handler() -> int:
        return 1

    assert handler() == 1
    flush()
    (span,) = wait_for_spans(service, 1)
    a = _attrs(span)
    assert a["user.id"] == "5" and a["app.ok"] == "yes"
    assert "gen_ai.conversation.id" not in a
    for reason in (
        "the SDK sets this key",
        "a metadata key must be a non-empty",
        "metadata must be a dict",
    ):
        assert reason in caplog.text, reason


def test_it_prp_003_a_stream_stepped_in_copied_contexts_and_thrown_into(sdk, service, caplog):
    """A sync stream stepped in a fresh copy of the context each time (as a thread pool
    that copies it per call does), and an async stream thrown into: every step's span
    reaches OpenSearch with the session, under the right parent."""
    import asyncio
    import contextvars
    import logging

    sdk(batch=False)
    session = f"prp-copied-{uuid.uuid4().hex[:8]}"
    tracer = trace.get_tracer("copied")

    @propagate_attributes(session_id=session)
    def stream():
        with tracer.start_as_current_span("copied outer"):
            yield 0
        yield 1
        tracer.start_span("copied after").end()
        yield 2

    @propagate_attributes(session_id=session)
    async def guarded():
        try:
            yield 1
        except KeyError:
            tracer.start_span("async caught").end()
            yield 2

    caplog.set_level(logging.ERROR, logger="opentelemetry.context")
    with tracer.start_as_current_span("copied consumer") as consumer:
        gen = stream()
        assert [contextvars.copy_context().run(next, gen) for _ in range(3)] == [0, 1, 2]

    async def throw_in() -> int:
        agen = guarded()
        await agen.__anext__()
        item = await agen.athrow(KeyError("k"))
        await agen.aclose()
        return item

    assert asyncio.run(throw_in()) == 2
    flush()
    spans = {s["name"]: s for s in wait_for_spans(service, 4)}
    for name in ("copied outer", "copied after", "async caught"):
        assert _attrs(spans[name])["gen_ai.conversation.id"] == session, name
    # The body's span exited in another copy of the context: the step after it goes
    # back to the first step's parent, the consumer.
    consumer_id = format(consumer.get_span_context().span_id, "016x")
    assert spans["copied after"]["parentSpanId"] == consumer_id


def test_it_prp_002_a_downstream_service_takes_only_the_keys_it_trusts(service):
    """The receiving side's predicate drops a key, and a span's own value wins."""
    from it_helpers import reset_otel

    reset_otel()
    provider = register(
        endpoint=OTLP_HTTP_URL,
        service_name=service,
        batch=False,
        auto_instrument=False,
        set_global=False,
        baggage_key_predicate=lambda key: key == "user.id",
    )
    try:
        incoming = propagate.extract(
            {"baggage": "user.id=from-caller,gen_ai.conversation.id=untrusted"}
        )
        token = context.attach(incoming)
        try:
            tracer = provider.get_tracer("downstream")
            tracer.start_span("trusted key").end()
            tracer.start_span("own value", attributes={"user.id": "own"}).end()
        finally:
            context.detach(token)
        provider.force_flush()
        spans = {s["name"]: s for s in wait_for_spans(service, 2)}
        assert _attrs(spans["trusted key"]).get("user.id") == "from-caller"
        assert "gen_ai.conversation.id" not in _attrs(spans["trusted key"])
        assert _attrs(spans["own value"])["user.id"] == "own"
    finally:
        provider.shutdown()
        reset_otel()

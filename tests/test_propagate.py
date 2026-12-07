# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""propagate_attributes(): session, user, version and metadata on every span of a scope."""

from __future__ import annotations

import asyncio
import logging

import pytest
from opentelemetry import baggage, context, propagate, trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from opensearch_genai_observability_sdk_py import propagate_attributes, register
from opensearch_genai_observability_sdk_py.propagate import (
    PROPAGATED_KEYS,
    SESSION_ID_KEY,
    USER_ID_KEY,
)


@pytest.fixture()
def spans():
    exporter = InMemorySpanExporter()
    provider = register(
        exporter=exporter,
        batch=False,
        set_global=False,
        auto_instrument=False,
        baggage_key_predicate=lambda key: key.startswith("app."),
    )

    def start_end(name: str, tracer_name: str = "agent") -> None:
        provider.get_tracer(tracer_name).start_span(name).end()

    def attrs(name: str) -> dict:
        (span,) = [s for s in exporter.get_finished_spans() if s.name == name]
        return dict(span.attributes or {})

    yield provider, start_end, attrs
    provider.shutdown()


def test_ut_prp_001_every_span_inside_gets_the_attributes_also_of_other_tracers(spans):
    provider, start_end, attrs = spans
    metadata = {"app.tier": "gold", "retries": 2, "cached": True}
    with propagate_attributes(session_id="conv-1", user_id="u-1", version="v3", metadata=metadata):
        with provider.get_tracer("agent").start_as_current_span("agent"):
            start_end("llm", "third-party-instrumentation")
    for name in ("agent", "llm"):
        a = attrs(name)
        assert (a["gen_ai.conversation.id"], a["user.id"], a["gen_ai.agent.version"]) == (
            "conv-1",
            "u-1",
            "v3",
        )
        assert (a["app.tier"], a["retries"], a["cached"]) == ("gold", "2", "true")


def test_ut_prp_002_nested_scopes_override_the_keys_they_set(spans):
    _, start_end, attrs = spans
    start_end("before")
    with propagate_attributes(session_id="outer", user_id="u-1"):
        with propagate_attributes(session_id="inner"):
            start_end("inner")
        start_end("outer")
    start_end("after")
    assert (attrs("inner")["gen_ai.conversation.id"], attrs("inner")["user.id"]) == ("inner", "u-1")
    assert attrs("outer")["gen_ai.conversation.id"] == "outer"
    assert "gen_ai.conversation.id" not in attrs("before")
    assert "gen_ai.conversation.id" not in attrs("after")


def test_ut_prp_003_the_scope_follows_await_and_the_decorated_function_returns(spans):
    _, start_end, attrs = spans

    @propagate_attributes(session_id="async-1")
    async def handle() -> str:
        await asyncio.sleep(0.001)
        start_end("after-await")
        return "done"

    @propagate_attributes(user_id="sync-user")
    def plain(x: int) -> int:
        start_end("sync")
        return x * 2

    assert asyncio.run(handle()) == "done"
    assert attrs("after-await")["gen_ai.conversation.id"] == "async-1"
    assert plain(21) == 42
    assert attrs("sync")["user.id"] == "sync-user"
    assert handle.__name__ == "handle" and plain.__name__ == "plain"


def test_ut_prp_004_invalid_values_and_sdk_keys_are_dropped_with_a_warning_once(spans, caplog):
    _, start_end, attrs = spans
    caplog.set_level(logging.WARNING)
    with propagate_attributes(
        session_id="x" * 201,
        user_id="émile",
        version="",
        metadata={
            "gen_ai.conversation.id": "sneaky",
            "ok": "yes",
            "bad": {"nested": True},  # type: ignore[dict-item]
            " ": "blank",
            "clé": "v",
            3: "number key",  # type: ignore[dict-item]
        },
    ):
        start_end("checked")
    with propagate_attributes(session_id="y" * 201, metadata=[]):  # type: ignore[arg-type]
        start_end("again")
    with propagate_attributes(user_id=5.5):  # type: ignore[arg-type]
        start_end("more")
    a = attrs("checked")
    assert "gen_ai.conversation.id" not in a and "user.id" not in a
    assert "gen_ai.agent.version" not in a
    assert a["ok"] == "yes"
    assert attrs("more")["user.id"] == "5.5"
    messages = [r.getMessage() for r in caplog.records]
    # Once per key and reason: too long (twice, warned once), and an SDK key in metadata.
    assert len([m for m in messages if '"gen_ai.conversation.id"' in m]) == 2
    assert any("the SDK sets this key: use session_id, user_id or version" in m for m in messages)
    assert any(
        'dropped "bad": the value must be a string, number or boolean' in m for m in messages
    )
    assert any("a metadata key must be a non-empty US-ASCII string" in m for m in messages)
    assert any("metadata must be a dict" in m for m in messages)
    assert all(m.endswith("(warned once per key and reason)") for m in messages)
    with pytest.raises(TypeError, match="fn must be a function"):
        propagate_attributes()("nope")  # type: ignore[arg-type]


def test_ut_prp_005_baggage_is_stamped_only_for_the_keys_the_predicate_accepts(spans):
    _, start_end, attrs = spans
    ctx = baggage.set_baggage("gen_ai.conversation.id", "direct")
    ctx = baggage.set_baggage("app.flag", "on", context=ctx)
    ctx = baggage.set_baggage("other.key", "no", context=ctx)
    token = context.attach(ctx)
    try:
        start_end("direct")
    finally:
        context.detach(token)
    a = attrs("direct")
    # This provider's predicate accepts app.* only.
    assert a["app.flag"] == "on"
    assert "gen_ai.conversation.id" not in a and "other.key" not in a
    assert PROPAGATED_KEYS == ("gen_ai.conversation.id", "user.id", "gen_ai.agent.version")


def _downstream(**options):
    receiving = InMemorySpanExporter()
    provider = register(
        exporter=receiving, batch=False, set_global=False, auto_instrument=False, **options
    )
    return provider, receiving


def test_ut_prp_006_with_as_baggage_the_attributes_cross_to_a_service_that_accepts_them(spans):
    provider, _, _ = spans
    headers: dict[str, str] = {}
    with propagate_attributes(session_id="conv-x", user_id="u-x", as_baggage=True):
        with provider.get_tracer("client").start_as_current_span("client"):
            propagate.inject(headers)
    assert "gen_ai.conversation.id=conv-x" in headers["baggage"]
    downstream, receiving = _downstream(
        baggage_key_predicate=lambda key: key in (SESSION_ID_KEY, USER_ID_KEY)
    )
    # The receiving service extracts the context from the request headers.
    incoming = propagate.extract(headers)
    token = context.attach(incoming)
    try:
        downstream.get_tracer("server").start_span("server").end()
    finally:
        context.detach(token)
    (server,) = receiving.get_finished_spans()
    assert (server.attributes["gen_ai.conversation.id"], server.attributes["user.id"]) == (
        "conv-x",
        "u-x",
    )
    assert trace.get_current_span(incoming).get_span_context().is_remote
    downstream.shutdown()


def test_ut_prp_007_by_default_attributes_stay_in_process_and_baggage_cannot_set_them(spans):
    provider, _, attrs = spans
    headers: dict[str, str] = {}
    with propagate_attributes(session_id="conv-local", user_id="u-local"):
        with provider.get_tracer("t").start_as_current_span("local"):
            propagate.inject(headers)
    assert (attrs("local")["gen_ai.conversation.id"], attrs("local")["user.id"]) == (
        "conv-local",
        "u-local",
    )
    assert "baggage" not in headers
    # A forged header reaches a service set up with the defaults: nothing is stamped.
    downstream, receiving = _downstream()
    forged = propagate.extract({"baggage": "user.id=admin,gen_ai.conversation.id=stolen"})
    token = context.attach(forged)
    try:
        downstream.get_tracer("server").start_span("server").end()
    finally:
        context.detach(token)
    (server,) = receiving.get_finished_spans()
    assert "user.id" not in server.attributes
    assert "gen_ai.conversation.id" not in server.attributes
    downstream.shutdown()


def test_ut_prp_008_a_key_the_span_has_when_it_starts_keeps_its_value(spans):
    provider, _, attrs = spans
    tracer = provider.get_tracer("t")
    with propagate_attributes(user_id="propagated", metadata={"app.tier": "gold"}):
        tracer.start_span("own", attributes={"user.id": "own-user", "app.tier": "own-tier"}).end()
        tracer.start_span("plain").end()
    token = context.attach(baggage.set_baggage("app.flag", "from-baggage"))
    try:
        tracer.start_span("own-flag", attributes={"app.flag": "own-flag"}).end()
    finally:
        context.detach(token)
    assert (attrs("own")["user.id"], attrs("own")["app.tier"]) == ("own-user", "own-tier")
    assert (attrs("plain")["user.id"], attrs("plain")["app.tier"]) == ("propagated", "gold")
    assert attrs("own-flag")["app.flag"] == "own-flag"


def test_ut_prp_009_a_decorated_generator_stamps_spans_its_body_starts_not_the_consumers(spans):
    provider, start_end, attrs = spans

    @propagate_attributes(session_id="gen-1")
    def stream():
        start_end("first")
        sent = yield 1
        start_end(f"second-{sent}")
        yield 2

    gen = stream()
    assert next(gen) == 1
    start_end("consumer")  # between items: outside the scope
    assert gen.send("x") == 2
    gen.close()
    assert attrs("first")["gen_ai.conversation.id"] == "gen-1"
    assert attrs("second-x")["gen_ai.conversation.id"] == "gen-1"
    assert "gen_ai.conversation.id" not in attrs("consumer")


def test_ut_prp_009_a_decorated_generator_passes_exceptions_and_return_values(spans):
    @propagate_attributes(session_id="gen-2")
    def counter():
        try:
            yield 1
        except ValueError:
            yield "caught"
        return "done"

    gen = counter()
    assert next(gen) == 1
    assert gen.throw(ValueError("x")) == "caught"
    with pytest.raises(StopIteration) as stop:
        next(gen)
    assert stop.value.value == "done"


def test_ut_prp_009_a_decorated_async_generator_stamps_spans_its_body_starts(spans):
    provider, start_end, attrs = spans

    @propagate_attributes(user_id="agen-user")
    async def stream():
        start_end("a-first")
        await asyncio.sleep(0)
        try:
            yield 1
        except KeyError:
            start_end("a-caught")
            yield "caught"
        start_end("a-second")
        yield 2

    async def consume():
        gen = stream()
        assert await gen.__anext__() == 1
        start_end("a-consumer")
        assert await gen.athrow(KeyError("k")) == "caught"
        assert [i async for i in gen] == [2]
        early = stream()
        assert await early.__anext__() == 1
        await early.aclose()

    asyncio.run(consume())
    exporter_spans = provider._active_span_processor._span_processors[0].span_exporter
    by_name: dict[str, list] = {}
    for span in exporter_spans.get_finished_spans():
        by_name.setdefault(span.name, []).append(dict(span.attributes or {}))
    assert len(by_name["a-first"]) == 2  # the early-closed one too
    for name in ("a-first", "a-caught", "a-second"):
        assert all(a.get("user.id") == "agen-user" for a in by_name[name]), name
    assert "user.id" not in attrs("a-consumer")


def test_ut_prp_010_a_scoped_generator_is_a_real_generator_parented_at_its_first_step(spans):
    import inspect as _inspect

    provider, _, attrs = spans
    tracer = provider.get_tracer("t")

    @propagate_attributes(session_id="layered")
    def stream():
        tracer.start_span("step 0").end()
        yield 0
        tracer.start_span("step 1").end()
        yield 1

    @propagate_attributes(session_id="layered")
    async def astream():
        yield 0

    gen = stream()
    assert _inspect.isgenerator(gen)
    assert _inspect.isasyncgen(astream())
    with tracer.start_as_current_span("consumer a") as a:
        next(gen)
    with tracer.start_as_current_span("consumer b") as b:
        next(gen)
    gen.close()
    finished = {
        s.name: s
        for s in provider._active_span_processor._span_processors[
            0
        ].span_exporter.get_finished_spans()
    }
    # The consumer's span active at the first step stays the parent at later steps.
    assert finished["step 0"].parent.span_id == a.get_span_context().span_id
    assert finished["step 1"].parent.span_id == a.get_span_context().span_id
    assert b.get_span_context().span_id not in {
        s.parent.span_id for s in finished.values() if s.parent
    }
    assert attrs("step 1")["gen_ai.conversation.id"] == "layered"


def test_ut_prp_011_the_body_keeps_its_context_across_yields(spans):
    provider, _, _ = spans
    tracer = provider.get_tracer("t")

    seen: list[str | None] = []

    @propagate_attributes(session_id="nested", as_baggage=True)
    def stream():
        tracer.start_span("before").end()
        with tracer.start_as_current_span("outer"):
            yield 0
            tracer.start_span("after 1").end()
            with tracer.start_as_current_span("inner"):
                yield 1
                tracer.start_span("deep").end()
            yield 2
            tracer.start_span("after 2").end()
            seen.append(baggage.get_baggage(SESSION_ID_KEY))
        yield 3
        tracer.start_span("past").end()
        seen.append(baggage.get_baggage(SESSION_ID_KEY))

    @propagate_attributes(session_id="nested")
    async def astream():
        with tracer.start_as_current_span("a outer"):
            yield 0
            tracer.start_span("a after").end()
        yield 1
        tracer.start_span("a past").end()

    with tracer.start_as_current_span("consumer a") as a:
        gen = stream()
        assert next(gen) == 0
    with tracer.start_as_current_span("consumer b") as b:
        assert [next(gen), next(gen), next(gen)] == [1, 2, 3]
        assert list(gen) == []
        # The consumer's own context is untouched by the body's spans.
        assert trace.get_current_span() is b

    async def consume() -> list[int]:
        with tracer.start_as_current_span("consumer c"):
            return [item async for item in astream()]

    assert asyncio.run(consume()) == [0, 1]
    exporter = provider._active_span_processor._span_processors[0].span_exporter
    finished = {s.name: s for s in exporter.get_finished_spans()}

    def parent(name: str) -> int:
        return finished[name].parent.span_id

    assert parent("before") == a.get_span_context().span_id
    assert parent("outer") == a.get_span_context().span_id
    assert parent("after 1") == finished["outer"].context.span_id
    assert parent("inner") == finished["outer"].context.span_id
    assert parent("deep") == finished["inner"].context.span_id
    assert parent("after 2") == finished["outer"].context.span_id
    # Once the body has closed its spans, its steps keep the first step's parent.
    assert parent("past") == a.get_span_context().span_id
    assert seen == ["nested", "nested"]
    assert parent("a after") == finished["a outer"].context.span_id
    assert parent("a past") == finished["consumer c"].context.span_id
    assert finished["deep"].attributes["gen_ai.conversation.id"] == "nested"


def test_ut_prp_006_as_baggage_holds_for_decorated_functions(spans):
    seen: list[str | None] = []

    @propagate_attributes(session_id="conv-d", as_baggage=True)
    def plain() -> None:
        seen.append(baggage.get_baggage(SESSION_ID_KEY))

    @propagate_attributes(session_id="conv-a", as_baggage=True)
    async def coro() -> None:
        seen.append(baggage.get_baggage(SESSION_ID_KEY))

    @propagate_attributes(session_id="conv-n")
    def in_process() -> None:
        seen.append(baggage.get_baggage(SESSION_ID_KEY))

    plain()
    asyncio.run(coro())
    in_process()
    assert seen == ["conv-d", "conv-a", None]


def test_ut_prp_011_a_failed_detach_in_a_copied_context_goes_back_to_the_first_step(spans):
    """Each next() in its own copy of the context (a thread pool that copies it per
    call): the body's span exits in another copy, its detach fails, and the next
    step's spans go back to the first step's parent instead of the ended span."""
    import contextvars

    provider, _, _ = spans
    tracer = provider.get_tracer("t")

    @propagate_attributes(session_id="copied")
    def stream():
        with tracer.start_as_current_span("outer"):
            yield 0
        yield 1
        tracer.start_span("after").end()
        yield 2

    with tracer.start_as_current_span("consumer") as consumer:
        gen = stream()
        items = [contextvars.copy_context().run(next, gen) for _ in range(3)]
    assert items == [0, 1, 2]
    exporter = provider._active_span_processor._span_processors[0].span_exporter
    finished = {s.name: s for s in exporter.get_finished_spans()}
    assert finished["after"].parent.span_id == consumer.get_span_context().span_id
    assert finished["after"].attributes["gen_ai.conversation.id"] == "copied"


def test_other_opentelemetry_context_records_are_not_counted_as_failed_detaches():
    from opensearch_genai_observability_sdk_py.propagate import _DETACH_FAILURES

    before = _DETACH_FAILURES.count
    logging.getLogger("opentelemetry.context").warning("something else")
    assert _DETACH_FAILURES.count == before

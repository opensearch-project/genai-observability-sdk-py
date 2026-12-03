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
    baggage_key_predicate,
    reset_propagation,
)


@pytest.fixture()
def spans():
    reset_propagation()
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


def test_ut_prp_005_baggage_set_directly_is_stamped_the_same(spans):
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
    assert (a["gen_ai.conversation.id"], a["app.flag"]) == ("direct", "on")
    assert "other.key" not in a
    assert PROPAGATED_KEYS == ("gen_ai.conversation.id", "user.id", "gen_ai.agent.version")
    assert baggage_key_predicate()("other.key") is False


def test_ut_prp_006_the_attributes_cross_services_in_the_w3c_baggage_header(spans):
    provider, start_end, attrs = spans
    headers: dict[str, str] = {}
    with propagate_attributes(session_id="conv-x", user_id="u-x"):
        with provider.get_tracer("client").start_as_current_span("client"):
            propagate.inject(headers)
    assert "gen_ai.conversation.id=conv-x" in headers["baggage"]
    # The receiving service extracts the context from the request headers.
    incoming = propagate.extract(headers)
    token = context.attach(incoming)
    try:
        start_end("server")
    finally:
        context.detach(token)
    assert (attrs("server")["gen_ai.conversation.id"], attrs("server")["user.id"]) == (
        "conv-x",
        "u-x",
    )
    assert trace.get_current_span(incoming).get_span_context().is_remote

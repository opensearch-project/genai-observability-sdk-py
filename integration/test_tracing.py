# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""register() -> @observe / enrich -> OTLP -> Data Prepper -> OpenSearch -> retriever.

One module-scoped application run emits a few kinds of traces; the tests read
them back with OpenSearchTraceRetriever, once with DSL and once with PPL.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from it_helpers import OPENSEARCH_URL, OTLP_HTTP_URL, flush, reset_otel, wait_for_spans
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import (
    Op,
    OpenSearchTraceRetriever,
    enrich,
    evaluate,
    mark_agent_root,
    observe,
    register,
)


def _ids() -> tuple[str, str]:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


@pytest.fixture(scope="module")
def app() -> Any:
    """Run a small traced application once; return what it produced."""
    uid = uuid.uuid4().hex[:12]
    service = f"sdkpy-it-trace-{uid}"
    session = f"session-{uid}"
    reset_otel()
    provider = register(
        endpoint=OTLP_HTTP_URL,
        service_name=service,
        service_version="1.0.0",
        agent_name="travel_planner",
        agent_version="1.2",
        compression="gzip",
    )
    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    out: dict[str, Any] = {"service": service, "session": session, "since": started}

    @observe(name="get_weather", op=Op.EXECUTE_TOOL)
    def get_weather(city: str) -> dict[str, Any]:
        return {"city": city, "forecast": "sunny"}

    @observe(name="travel_planner", op=Op.INVOKE_AGENT)
    def travel_planner(question: str) -> str:
        enrich(
            session_id=session,
            agent_id="agent-7",
            agent_description="Plans trips",
            system_instructions="Be brief.",
            tool_definitions=[{"name": "get_weather"}],
            input_messages=[{"role": "user", "parts": [{"type": "text", "content": question}]}],
        )
        with observe("gpt-test", op=Op.CHAT):
            enrich(
                model="gpt-test",
                provider="openai",
                input_tokens=12,
                output_tokens=7,
                total_tokens=19,
                response_id="resp-1",
                finish_reason="stop",
                temperature=0.2,
                max_tokens=64,
                custom_attribute="kept",
            )
        weather = get_weather("Paris")
        answer = f"It is {weather['forecast']} in Paris."
        enrich(
            output_messages=[{"role": "assistant", "parts": [{"type": "text", "content": answer}]}]
        )
        out["last_trace"] = _ids()[0]
        return answer

    out["agent_traces"] = []
    for question in ("Weather in Paris?", "And tomorrow?"):
        travel_planner(question)
        out["agent_traces"].append(out["last_trace"])
        # Conversation traces are ordered by their first span, to the millisecond.
        time.sleep(0.01)

    # An agent behind an HTTP handler: the agent span is marked, the trace
    # root is the HTTP server span.
    tracer = trace.get_tracer("integration.http")
    with tracer.start_as_current_span("POST /chat", kind=trace.SpanKind.SERVER):
        with observe("booking_agent"):
            mark_agent_root()
            enrich(agent_id="booking")
            trace.get_current_span().set_attribute("gen_ai.agent.name", "booking_agent")
            out["http_trace"], out["http_agent_span"] = _ids()

    # A traced LLM judge: a parentless chat span, which Data Prepper marks.
    @observe(name="judge", op=Op.CHAT)
    def judge() -> float:
        out["judge_trace"] = _ids()[0]
        return 1.0

    judge()

    # Async, generator and async generator agents.
    @observe(name="async_agent", op=Op.INVOKE_AGENT)
    async def async_agent() -> str:
        out["async_trace"] = _ids()[0]
        await asyncio.sleep(0)
        return "ok"

    @observe(name="stream_agent", op=Op.INVOKE_AGENT)
    def stream_agent():
        out["stream_trace"] = _ids()[0]
        yield "a"
        yield "b"

    @observe(name="async_stream_agent", op=Op.INVOKE_AGENT)
    async def async_stream_agent():
        out["async_stream_trace"] = _ids()[0]
        yield "a"

    async def consume() -> None:
        await async_agent()
        _ = [c async for c in async_stream_agent()]

    asyncio.run(consume())
    assert list(stream_agent()) == ["a", "b"]

    # Messages as span events (the OTel GenAI event form), and a malformed one.
    @observe(name="event_agent", op=Op.INVOKE_AGENT)
    def event_agent() -> None:
        span = trace.get_current_span()
        span.add_event(
            "gen_ai.client.inference.operation.details",
            {
                "gen_ai.input.messages": '[{"role": "user", "parts": [{"type": "text",'
                ' "content": "from an event"}, {"type": "image"}]}, "not a message"]',
                "gen_ai.output.messages": '{"role": "assistant", "parts": '
                '[{"type": "text", "content": "event answer"}]}',
            },
        )
        span.add_event("gen_ai.other", {"gen_ai.input.messages": "{not json"})
        span.set_attribute("gen_ai.input.messages", "ignored: the event wins")
        out["event_trace"] = _ids()[0]

    event_agent()

    # A failing tool records the error on its span.
    @observe(name="flaky_tool", op=Op.EXECUTE_TOOL)
    def flaky_tool() -> None:
        raise RuntimeError("tool failed")

    with pytest.raises(RuntimeError):
        flaky_tool()

    # An offline evaluation run in the same service: its agent roots carry
    # test.suite.run.id.
    result = evaluate(
        name=f"suite-{uid}",
        task=travel_planner,
        data=[{"input": "Offline question", "case_id": "case-1"}],
        scores=[lambda i, o, e: 1.0],
    )
    out["test_trace"] = result.cases[0].trace_id
    out["test_run_id"] = result.summary.run_id

    flush()
    # 3 travel planner traces of 3 spans, HTTP + agent, judge, 3 async/stream, a tool.
    out["spans"] = wait_for_spans(service, 3 * 3 + 2 + 1 + 3 + 1 + 1)
    yield out
    provider.shutdown()
    reset_otel()


class TestStoredSpans:
    def test_it_trc_002_spans_carry_the_genai_attributes(self, app):
        by_name = {d["name"]: d for d in app["spans"]}
        chat = by_name["chat gpt-test"]["attributes"]
        assert chat["gen_ai.request.model"] == "gpt-test"
        assert chat["gen_ai.usage.input_tokens"] == 12
        assert chat["custom_attribute"] == "kept"
        agent = by_name["invoke_agent travel_planner"]
        assert agent["resource"]["attributes"]["service.version"] == "1.0.0"
        assert agent["attributes"]["gen_ai.agent.id"] == "agent-7"
        tool = by_name["execute_tool flaky_tool"]
        assert tool["status"]["code"] == 2  # error

    def test_it_evl_001_evaluation_roots_are_stamped(self, app):
        stamped = [
            d
            for d in app["spans"]
            if d["attributes"].get("test.suite.run.id") == app["test_run_id"]
        ]
        assert [d["name"] for d in stamped] == ["invoke_agent travel_planner"]
        assert stamped[0]["attributes"]["test.case.id"] == "case-1"

    def test_it_trc_001_agent_trace_with_nested_spans(self, app):
        trace_id = app["agent_traces"][0]
        spans = [d for d in app["spans"] if d["traceId"] == trace_id]
        root = next(d for d in spans if d["name"] == "invoke_agent travel_planner")
        children = [d for d in spans if d is not root]
        assert sorted(d["name"] for d in children) == ["chat gpt-test", "execute_tool get_weather"]
        assert all(d["parentSpanId"] == root["spanId"] for d in children)
        assert root["parentSpanId"] == ""
        assert root["attributes"]["derived.gen_ai.is_root"] is True
        tool = next(d for d in children if d["name"].startswith("execute_tool"))
        assert tool["attributes"]["gen_ai.tool.name"] == "get_weather"


class TestGetTraces:
    def test_it_ret_009_by_session(self, app, retriever):
        session = retriever.get_traces(app["session"])
        assert session.truncated is False
        # The two direct calls and the offline case: all three use the session id.
        assert [t.trace_id for t in session.traces] == [*app["agent_traces"], app["test_trace"]]
        for t in session.traces:
            ops = sorted(s.operation_name for s in t.spans)
            assert ops == ["chat", "execute_tool", "invoke_agent"]
        root = next(s for s in session.traces[0].spans if s.operation_name == "invoke_agent")
        assert root.agent_name == "travel_planner"
        assert root.input_messages[0].role == "user"
        assert "Paris" in root.output_messages[0].content
        chat = next(s for s in session.traces[0].spans if s.operation_name == "chat")
        assert (chat.model, chat.input_tokens, chat.output_tokens) == ("gpt-test", 12, 7)
        tool = next(s for s in session.traces[0].spans if s.operation_name == "execute_tool")
        assert tool.tool_name == "get_weather"

    def test_it_ret_031_by_trace_id(self, app, retriever):
        session = retriever.get_traces(app["http_trace"])
        assert [t.trace_id for t in session.traces] == [app["http_trace"]]
        names = sorted(s.name for s in session.traces[0].spans)
        assert names == ["POST /chat", "booking_agent"]

    def test_it_ret_010_limits_truncate(self, app, retriever):
        assert retriever.get_traces(app["session"], max_spans=2).truncated is True
        one = retriever.get_traces(app["session"], max_traces=1)
        assert one.truncated is True
        assert [t.trace_id for t in one.traces] == [app["agent_traces"][0]]

    def test_it_ret_018_messages_from_span_events(self, app, retriever):
        (trace_record,) = retriever.get_traces(app["event_trace"]).traces
        (span,) = trace_record.spans
        assert [(m.role, m.content) for m in span.input_messages] == [("user", "from an event")]
        assert [(m.role, m.content) for m in span.output_messages] == [
            ("assistant", "event answer")
        ]

    def test_it_ret_032_unknown_identifier(self, retriever):
        assert retriever.get_traces(uuid.uuid4().hex).traces == []


class TestListRootSpans:
    def _roots(self, app, retriever, **kwargs):
        kwargs.setdefault("services", [app["service"]])
        kwargs.setdefault("since", app["since"])
        return retriever.list_root_spans(**kwargs)

    def test_it_ret_002_agent_roots_only(self, app, retriever):
        roots = self._roots(app, retriever)
        traces = {r.trace_id for r in roots}
        expected = {
            *app["agent_traces"],
            app["http_trace"],
            app["async_trace"],
            app["stream_trace"],
            app["async_stream_trace"],
            app["event_trace"],
        }
        assert traces == expected
        # The judge's marked chat span and the offline run are left out.
        assert app["judge_trace"] not in traces
        assert app["test_trace"] not in traces
        # Newest first, with messages, agent and tokens.
        assert [r.start_time for r in roots] == sorted((r.start_time for r in roots), reverse=True)
        planner = next(r for r in roots if r.trace_id == app["agent_traces"][0])
        assert planner.agent_name == "travel_planner"
        assert planner.input_messages[0].content == "Weather in Paris?"
        assert planner.output_messages[0].content == "It is sunny in Paris."
        assert (planner.input_tokens, planner.output_tokens) == (12, 7)

    def test_it_ret_003_marked_agent_span_behind_an_http_root(self, app, retriever):
        roots = self._roots(app, retriever)
        http_root = next(r for r in roots if r.trace_id == app["http_trace"])
        assert http_root.span_id == app["http_agent_span"]
        assert http_root.agent_name == "booking_agent"
        assert http_root.name == "booking_agent"  # not the POST /chat server span

    def test_it_ret_006_test_runs_on_request(self, app, retriever):
        roots = self._roots(app, retriever, exclude_test_runs=False)
        assert app["test_trace"] in {r.trace_id for r in roots}
        assert app["judge_trace"] not in {r.trace_id for r in roots}

    def test_it_ret_005_agent_name(self, app, retriever):
        roots = self._roots(app, retriever, agent_name=["booking_agent", "nobody"])
        assert [r.trace_id for r in roots] == [app["http_trace"]]
        assert self._roots(app, retriever, agent_name="travel_planner", max_results=1)

    def test_it_ret_007_max_results_after_the_filters(self, app, retriever):
        everything = self._roots(app, retriever)
        (newest,) = self._roots(app, retriever, max_results=1)
        assert newest.trace_id == everything[0].trace_id
        two = self._roots(app, retriever, agent_name="travel_planner", max_results=2)
        assert [r.agent_name for r in two] == ["travel_planner", "travel_planner"]

    def test_it_ret_008_since(self, app, retriever):
        later = datetime.now(timezone.utc) + timedelta(minutes=5)
        assert self._roots(app, retriever, since=later) == []
        assert self._roots(app, retriever, since=app["since"])

    def test_it_ret_033_other_services(self, app, retriever):
        assert self._roots(app, retriever, services=[f"{app['service']}-other"]) == []


def test_it_ret_001_dsl_and_ppl_read_the_same_records(app):
    dsl = OpenSearchTraceRetriever(host=OPENSEARCH_URL, query_language="dsl")
    ppl = OpenSearchTraceRetriever(host=OPENSEARCH_URL)  # PPL is the default
    assert ppl.query_language == "ppl"
    kwargs = {"services": [app["service"]], "since": app["since"], "exclude_test_runs": False}
    assert dsl.list_root_spans(**kwargs) == ppl.list_root_spans(**kwargs)
    assert dsl.get_traces(app["session"]) == ppl.get_traces(app["session"])
    assert dsl.get_traces(app["http_trace"]) == ppl.get_traces(app["http_trace"])

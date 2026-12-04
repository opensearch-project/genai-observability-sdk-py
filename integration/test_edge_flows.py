# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Less common but supported flows, end to end: what lands in OpenSearch.

Failing agents of every shape, dynamic span names, values the SDK cannot
serialize, every score level and judge field, the scorer return types
``evaluate()`` accepts or rejects, and the warnings for declarations that
reach no result.
"""

from __future__ import annotations

import asyncio
import enum
import logging
from typing import Any

import pytest
from it_helpers import (
    OPENSEARCH_URL,
    flush,
    reset_otel,
    wait_for_events,
    wait_for_spans,
)
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import (
    Benchmark,
    EvalScore,
    Op,
    OpenSearchTraceRetriever,
    enrich,
    evaluate,
    mark_agent_root,
    observe,
    score,
    scorer,
)

ERROR = 2  # OTel status code of a failed span, as Data Prepper stores it


def _by_name(docs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {d["name"]: d for d in docs}


def _trace_id() -> str:
    return format(trace.get_current_span().get_span_context().trace_id, "032x")


def test_it_edge_001_failing_and_unusual_agents(sdk, service):
    sdk(batch=False)

    @observe
    def bare_decorator(x: int) -> int:
        return x

    @observe(op=Op.EXECUTE_TOOL, name_from="tool_name")
    def run_tool(tool_name: str | None, args: dict) -> None:
        return None

    @observe(name="async_failure", op=Op.INVOKE_AGENT)
    async def async_failure() -> None:
        raise RuntimeError("async agent failed")

    @observe(name="stream_failure", op=Op.INVOKE_AGENT)
    def stream_failure():
        yield 1
        raise RuntimeError("stream failed")

    @observe(name="async_stream_failure", op=Op.INVOKE_AGENT)
    async def async_stream_failure():
        yield 1
        raise RuntimeError("async stream failed")

    @observe(name="big_output", op=Op.INVOKE_AGENT)
    def big_output(prompt: str) -> str:
        return "x" * 20_000

    class Planner:
        @observe(name="planner_method", op=Op.INVOKE_AGENT)
        def plan(self, goal: str) -> str:
            return goal

    circular: dict[str, Any] = {}
    circular["self"] = circular

    @observe(name="unserializable", op=Op.INVOKE_AGENT)
    def unserializable(value: Any) -> Any:
        enrich(tool_definitions=[circular], input_messages=circular, output_messages=circular)
        return circular

    bare_decorator(1)
    run_tool("search_flights", {"to": "Paris"})
    run_tool(None, {})
    with pytest.raises(RuntimeError):
        asyncio.run(async_failure())
    with pytest.raises(RuntimeError):
        list(stream_failure())

    async def consume() -> None:
        async for _ in async_stream_failure():
            pass

    with pytest.raises(RuntimeError):
        asyncio.run(consume())
    big_output("p" * 20_000)
    Planner().plan("Paris")
    unserializable(circular)
    with pytest.raises(ValueError), observe("context_failure", op=Op.INVOKE_AGENT):
        raise ValueError("context manager body failed")
    # Outside any span: enrich() and mark_agent_root() do nothing.
    enrich(model="unused")
    mark_agent_root()
    flush()

    spans = _by_name(wait_for_spans(service, 10))
    assert bare_decorator.__qualname__ in spans
    assert "execute_tool search_flights" in spans
    assert f"execute_tool {run_tool.__qualname__}" in spans
    for name in (
        "invoke_agent async_failure",
        "invoke_agent stream_failure",
        "invoke_agent async_stream_failure",
        "invoke_agent context_failure",
    ):
        assert spans[name]["status"]["code"] == ERROR, name
    big = spans["invoke_agent big_output"]["attributes"]
    assert big["gen_ai.output.messages"].endswith("...(truncated)")
    assert big["gen_ai.input.messages"].endswith("...(truncated)")
    method = spans["invoke_agent planner_method"]["attributes"]
    assert '"self"' not in method["gen_ai.input.messages"]
    odd = spans["invoke_agent unserializable"]["attributes"]
    assert "gen_ai.output.messages" not in odd
    assert "gen_ai.tool.definitions" not in odd


class Grade(str, enum.Enum):
    JUDGE = "enum-judge"


class BadName:
    def __str__(self) -> str:
        raise RuntimeError("no name")


def test_it_edge_002_every_score_shape_lands(sdk, uid, caplog):
    sdk(batch=False, agent_name="scored_agent")
    caplog.set_level(logging.WARNING)
    run = f"scores-{uid}"
    common = {"attributes": {"run": run, "gen_ai.agent.name": "spoofed"}}

    @observe(name="scored_agent", op=Op.INVOKE_AGENT)
    def agent() -> tuple[str, str]:
        # No ids: the active span is the evaluated one (level "span").
        score("active_span", 1.0, label="relevant", threshold=0.5, **common)
        ctx = trace.get_current_span().get_span_context()
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")

    trace_id, span_id = agent()
    score(
        "trace_level",
        0.2,
        trace_id=trace_id,
        label="Relevant",
        response_id="resp-1",
        evaluator="judge",
        evaluator_version="3",
        evaluator_type="robot",
        judge_trace_id="f" * 32,
        judge_prompt_name="faithfulness",
        judge_prompt_version="v2",
        evaluator_description="Checks grounding",
        explanation="e" * 10_000,
        **common,
    )
    score(
        "conflict", 0.9, trace_id=trace_id, span_id=span_id, label="pass", threshold=0.95, **common
    )
    score("session_level", 1.0, conversation_id=f"conv-{uid}", **common)
    score("span_without_trace", 1.0, span_id=span_id, **common)
    score("bad_trace", 1.0, trace_id="not-hex", **common)
    score("bad_span", 1.0, trace_id=trace_id, span_id="zz", **common)
    score("judge_error", None, trace_id=trace_id, error_type="TimeoutError", **common)
    flush()

    docs = wait_for_events({"term": {"attributes.run": run}}, 8)
    by_name = {d["attributes"]["gen_ai.evaluation.name"]: d for d in docs}
    active = by_name["active_span"]
    assert active["spanId"] == span_id
    # A non-verdict label with a threshold: the verdict is the label, the
    # judge's label is kept apart.
    assert active["attributes"]["gen_ai.evaluation.score.label"] == "pass"
    assert active["attributes"]["opensearch.gen_ai.evaluation.judge_label"] == "relevant"
    assert active["attributes"]["gen_ai.agent.name"] == "scored_agent"  # reserved key dropped
    level = by_name["trace_level"]["attributes"]
    assert level["gen_ai.evaluation.score.label"] == "Relevant"
    assert level["gen_ai.response.id"] == "resp-1"
    assert level["opensearch.gen_ai.evaluation.evaluator.version"] == "3"
    assert level["opensearch.gen_ai.evaluation.judge.trace_id"] == "f" * 32
    assert level["gen_ai.prompt.name"] == "faithfulness"
    assert level["opensearch.gen_ai.evaluation.evaluator.description"] == "Checks grounding"
    assert len(level["gen_ai.evaluation.explanation"]) <= 8192
    assert by_name["conflict"]["attributes"]["gen_ai.evaluation.score.label"] == "pass"
    assert not by_name["span_without_trace"].get("traceId")
    assert not by_name["bad_trace"].get("traceId")
    assert by_name["bad_span"]["traceId"] == trace_id
    assert by_name["judge_error"]["attributes"]["error.type"] == "TimeoutError"
    assert by_name["session_level"]["attributes"]["gen_ai.conversation.id"] == f"conv-{uid}"
    assert "span_id given without trace_id" in caplog.text
    assert "invalid trace_id" in caplog.text
    assert "reserved" in caplog.text


def test_it_edge_003_scorer_shapes_in_an_offline_run(sdk, service, uid, caplog):
    sdk(batch=False, agent_name="declared_agent", agent_version="9")
    caplog.set_level(logging.WARNING)

    @observe(name="offline_agent", op=Op.INVOKE_AGENT)
    def offline_agent(question: str) -> str:
        return question

    def agent(question: str) -> str:
        # Two root spans in one case: the first, which names its own agent,
        # is the case root; both are stamped.
        tracer = trace.get_tracer("integration")
        with tracer.start_as_current_span(
            "side_task", attributes={"gen_ai.agent.name": "own_agent"}
        ):
            pass
        return offline_agent(question)

    def plain_number(i, o, e):
        return 3

    async def async_scorer(i, o, e):
        return 1.0

    def awaitable(i, o, e):
        return asyncio.sleep(0)

    def wrong_type(i, o, e):
        return "great"

    def wrong_item(i, o, e):
        return [EvalScore(name="ok", value=1.0), "not a score"]

    def wrong_value(i, o, e):
        return EvalScore(name="v", value="high")  # type: ignore[arg-type]

    @scorer(name="foreign", threshold=0.5, description=123)
    def declared_but_foreign(i, o, e):
        return [EvalScore(name="faith", value=0.9, evaluator="deepeval.faithfulness")]

    @scorer
    def bare_scorer(i, o, e):
        return EvalScore(
            name="bare",
            value=0.1,
            threshold=0.5,
            metadata={"note": "low", "test.case.id": "x"},
            evaluator=Grade.JUDGE,
        )

    def same_name_other_evaluator(i, o, e):
        return [
            EvalScore(name="faith", value=0.4, evaluator="ragas"),
            EvalScore(name="faith", value=0.5, evaluator=7),
            EvalScore(name="unnamed", value=0.5, evaluator=BadName()),
        ]

    result = evaluate(
        name=f"shapes-{uid}",
        task=agent,
        data=[
            {"input": "q1", "expected": {"answer": "q1", "long": "y" * 9000}},
            {"input": "q2", "expected": ["q2"]},
        ],
        scores=[
            plain_number,
            async_scorer,
            awaitable,
            wrong_type,
            wrong_item,
            wrong_value,
            declared_but_foreign,
            bare_scorer,
            same_name_other_evaluator,
        ],
        ci_pipeline={"cicd.pipeline.name": "manual", "unknown.key": "x"},
    )
    flush()
    run_id = result.summary.run_id
    docs = wait_for_events({"term": {"attributes.test.suite.run.id": run_id}}, 2 * 11)
    case = result.cases[0]
    assert case.status == "error"
    # The async scorer is awaited; the awaitable resolves to None, an error.
    assert len(case.scorer_errors or []) == 4
    keys = set(case.scores)
    assert case.scores["async_scorer"] == 1.0
    assert {"faith", "faith (ragas)", "faith (7)"} <= keys
    assert case.verdicts["bare"] == "fail"
    errors = {
        d["attributes"]["gen_ai.evaluation.name"]: d["attributes"]["error.type"]
        for d in docs
        if "error.type" in d["attributes"]
    }
    assert errors["awaitable"] == errors["wrong_type"] == "TypeError"
    assert "async_scorer" not in errors
    first = [d for d in docs if d["attributes"]["test.case.id"] == case.case_id]
    expected = first[0]["attributes"]
    assert expected["opensearch.test.case.expected_truncated"] is True
    assert expected["cicd.pipeline.name"] == "manual"
    spans = _by_name(wait_for_spans(service, 2 * 2))
    assert spans["invoke_agent offline_agent"]["attributes"]["gen_ai.agent.name"] == "offline_agent"
    side = spans["side_task"]["attributes"]
    assert side["gen_ai.agent.name"] == "own_agent"  # its own identity wins
    assert side["test.suite.run.id"] == run_id
    assert "applied to no result" in caplog.text
    assert "is not one of" in caplog.text  # the unknown ci_pipeline key


def test_it_edge_004_benchmark_log_shapes(sdk, uid, caplog):
    sdk(batch=False)
    caplog.set_level(logging.WARNING)
    with Benchmark(name=f"log-shapes-{uid}", metadata={"test.suite.run.id": "reserved"}) as b:
        assert b.name == f"log-shapes-{uid}"
        b.log(
            input="q",
            scores=[EvalScore(name="x", value=1.0, evaluator="other")],
            evaluator="mine",
            evaluator_type="llm_judge",
        )
        b.log(
            input="q2",
            scores=[EvalScore(name="y", value=0.0, passed=False)],
            trace_id="not-hex",
            span_id="also-not-hex",
        )
        b.log(input="q3", scores={"z": 1.0}, evaluator="mine", evaluator_type="code")
    flush()
    docs = wait_for_events({"term": {"attributes.test.suite.run.id": b.run_id}}, 3)
    assert {d["attributes"]["gen_ai.evaluation.name"] for d in docs} == {"x", "y", "z"}
    assert [c.status for c in b._cases] == ["scored", "fail", "scored"]
    assert (
        "applies to no score" in caplog.text
        or "reached no score" in caplog.text
        or ("evaluator_type" in caplog.text)
    )
    assert "invalid trace_id/span_id" in caplog.text


def test_it_edge_005_evaluate_without_a_tracer_provider():
    """No register(): evaluate() still runs and returns local results."""
    reset_otel()
    result = evaluate(name="no-provider", task=lambda q: q, data=[{"input": "q"}], scores=[])
    assert result.cases[0].status == "scored"
    assert result.cases[0].trace_id is None
    assert OpenSearchTraceRetriever(host=OPENSEARCH_URL).list_root_spans(max_results=0) == []

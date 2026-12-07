# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Async evaluation inside an application, trace-level Benchmark results, and
span indices with documents that are not spans, against the stack."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL, flush, wait_for_events, wait_for_spans
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import (
    Benchmark,
    EvalScore,
    Op,
    OpenSearchTraceRetriever,
    aevaluate,
    evaluate,
    observe,
    scorer,
)

NAME = "gen_ai.evaluation.name"
RUN = "attributes.test.suite.run.id"


def _attrs(doc: dict[str, Any]) -> dict[str, Any]:
    return doc.get("attributes", {})


@observe(name="travel_agent", op=Op.INVOKE_AGENT)
async def travel_agent(question: str) -> str:
    await asyncio.sleep(0.01)
    return await plan(question)


@observe(name="planner", op=Op.CHAT)
async def plan(question: str) -> str:
    await asyncio.sleep(0.01)
    return f"plan for {question}"


@observe(name="judge", op=Op.CHAT)
async def judge_call(output: str) -> float:
    await asyncio.sleep(0.01)
    return 0.9 if output.startswith("plan for") else 0.1


@scorer(name="plan_quality", evaluator="plan_judge", evaluator_type="llm_judge", threshold=0.5)
async def plan_quality(i: Any, o: Any, e: Any) -> EvalScore:
    return EvalScore(name="plan_quality", value=await judge_call(str(o)))


def mentions_city(i: Any, o: Any, e: Any) -> bool:
    return str(i) in str(o)


def test_it_evl_001_aevaluate_in_an_async_app_stamps_each_case_root(sdk, service, uid):
    sdk(batch=False)

    async def app() -> Any:
        # Inside the running loop evaluate() refuses an async run and names aevaluate().
        with pytest.raises(RuntimeError, match=r"await aevaluate\(\.\.\.\)"):
            evaluate(f"refused-{uid}", task=travel_agent, data=[{"input": "x"}], scores=[])
        return await aevaluate(
            f"async-{uid}",
            task=travel_agent,
            data=[{"input": "Paris", "case_id": "c1"}, {"input": "Rome", "case_id": "c2"}],
            scores=[plan_quality, mentions_city],
            agent_version="2",
        )

    result = asyncio.run(app())
    flush()
    assert [c.status for c in result.cases] == ["pass", "pass"]
    assert [list(c.scores) for c in result.cases] == [["plan_quality", "mentions_city"]] * 2

    spans = wait_for_spans(service, 6)  # per case: the agent, its planner and the judge
    roots = sorted(
        (s for s in spans if s["name"] == "invoke_agent travel_agent"),
        key=lambda s: _attrs(s)["test.case.id"],
    )
    assert [_attrs(r)["test.case.id"] for r in roots] == ["c1", "c2"]
    assert len({r["traceId"] for r in roots}) == 2
    planners = [s for s in spans if s["name"] == "chat planner"]
    assert {p["traceId"] for p in planners} == {r["traceId"] for r in roots}
    assert all("test.case.id" not in _attrs(p) for p in planners)
    # The async judge is its own trace, never stamped.
    judges = [s for s in spans if s["name"] == "chat judge"]
    assert len(judges) == 2
    assert not {j["traceId"] for j in judges} & {r["traceId"] for r in roots}
    assert all("test.case.id" not in _attrs(j) for j in judges)

    events = wait_for_events({"term": {RUN: result.summary.run_id}}, 4)
    by_root = {r["spanId"]: r for r in roots}
    assert {e["spanId"] for e in events} == set(by_root)
    quality = [e for e in events if _attrs(e)[NAME] == "plan_quality"]
    assert {_attrs(e)["opensearch.gen_ai.evaluation.evaluator.type"] for e in quality} == {
        "llm_judge"
    }
    assert not [d for d in _search_run(f"refused-{uid}")]


def _search_run(suite: str) -> list[dict[str, Any]]:
    response = requests.post(
        f"{OPENSEARCH_URL}/otel-v1-genai-evaluation*/_search",
        json={"query": {"term": {"attributes.test.suite.name": suite}}},
        timeout=30,
    )
    return response.json().get("hits", {}).get("hits", []) if response.ok else []


def test_it_evl_019_awaitables_a_sync_run_cannot_await_are_error_results(sdk, uid):
    sdk(batch=False)

    async def answer(q: Any) -> Any:
        return q

    async def nested(i: Any, o: Any, e: Any) -> Any:
        return answer(1.0)  # resolves to another awaitable

    async def app() -> Any:
        # Plain callables run synchronously inside the loop; what they return
        # as an awaitable cannot be awaited there.
        in_loop = evaluate(
            f"in-loop-{uid}",
            task=lambda q: answer(q),
            data=[{"input": "q"}],
            scores=[scorer(name="quality")(lambda i, o, e: 1.0)],
        )
        scored = evaluate(
            f"in-loop-scorer-{uid}",
            task=lambda q: q,
            data=[{"input": "q"}],
            scores=[scorer(name="late")(lambda i, o, e: answer(1.0))],
        )
        return in_loop, scored

    in_loop, scored = asyncio.run(app())
    nested_run = evaluate(f"nested-{uid}", task=lambda q: q, data=[{"input": "q"}], scores=[nested])
    flush()
    assert in_loop.cases[0].error_type == "TypeError"
    assert "use await aevaluate(...)" in in_loop.cases[0].error
    assert "use await aevaluate(...)" in scored.cases[0].scorer_errors[0]
    assert "an awaitable (coroutine)" in nested_run.cases[0].scorer_errors[0]
    for run, name in ((in_loop, "quality"), (scored, "late"), (nested_run, "nested")):
        (event,) = wait_for_events({"term": {RUN: run.summary.run_id}}, 1)
        assert (_attrs(event)[NAME], _attrs(event)["error.type"]) == (name, "TypeError")
        assert "gen_ai.evaluation.score.value" not in _attrs(event)


@pytest.fixture()
def fresh_warnings() -> Iterator[None]:
    """The once-per-process warnings start and end unused, as other tests expect."""
    from opensearch_genai_observability_sdk_py._internal import reset_warnings

    reset_warnings()
    yield
    reset_warnings()


def test_it_evl_009_benchmark_log_outside_a_case_by_trace_id_alone_or_bad_ids(
    sdk, service, uid, caplog, fresh_warnings
):
    sdk(batch=False)
    caplog.set_level(logging.WARNING)

    @observe(name="prod_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return format(trace.get_current_span().get_span_context().trace_id, "032x")

    trace_id = agent()
    (root,) = wait_for_spans(service, 1)
    with Benchmark(name=f"import-{uid}") as bench:
        bench.log(input="q", scores={"on_span": 0.9}, trace_id=trace_id, span_id=root["spanId"])
        bench.log(input="q", scores={"whole_trace": 0.7}, trace_id=trace_id)
        bench.log(input="q", scores={"bad_trace": 0.1}, trace_id="not-hex")
        bench.log(input="q", scores={"bad_pair": 0.2}, trace_id="0" * 32, span_id="0" * 16)
    flush()
    run_id = bench.run_id
    events = {_attrs(e)[NAME]: e for e in wait_for_events({"term": {RUN: run_id}}, 4)}
    assert (events["on_span"]["traceId"], events["on_span"]["spanId"]) == (
        trace_id,
        root["spanId"],
    )
    whole = events["whole_trace"]
    assert whole["traceId"] == trace_id
    assert not whole.get("spanId")
    for name in ("bad_trace", "bad_pair"):
        assert not events[name].get("traceId")
    assert caplog.text.count("Benchmark.log(): invalid trace_id") == 1


@pytest.fixture()
def span_index() -> Iterator[str]:
    index = f"otel-v1-apm-span-sdkpy-odd-{uuid.uuid4().hex[:10]}"
    keyword = {"type": "keyword"}
    requests.put(
        f"{OPENSEARCH_URL}/{index}",
        json={
            "mappings": {
                "properties": {
                    "traceId": keyword,
                    "spanId": keyword,
                    "parentSpanId": keyword,
                    "serviceName": keyword,
                    "startTime": {"type": "date_nanos"},
                }
            }
        },
        timeout=30,
    ).raise_for_status()
    yield index
    requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


def _bulk(index: str, docs: list[dict[str, Any]]) -> None:
    lines = []
    for doc in docs:
        lines += [json.dumps({"index": {"_index": index}}), json.dumps(doc)]
    response = requests.post(
        f"{OPENSEARCH_URL}/_bulk",
        params={"refresh": "true"},
        data="\n".join(lines) + "\n",
        headers={"Content-Type": "application/x-ndjson"},
        timeout=60,
    )
    response.raise_for_status()
    assert not response.json()["errors"]


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_ret_036_documents_without_a_trace_id_and_truncated_messages(span_index, language):
    trace_id = uuid.uuid4().hex
    _bulk(
        span_index,
        [
            {
                "traceId": trace_id,
                "spanId": "a" * 16,
                "parentSpanId": "",
                "serviceName": "odd-service",
                "startTime": "2026-01-01T00:00:01Z",
                "name": "invoke_agent odd",
                "attributes": {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": "odd",
                    "gen_ai.conversation.id": f"conv-{trace_id}",
                    # Cut by a size limit on the way: not valid JSON any more.
                    "gen_ai.input.messages": '[{"role": "user", "parts": [{"type": "te',
                },
            },
            # A document in the span index without a trace id is not a span.
            {
                "spanId": "b" * 16,
                "parentSpanId": "",
                "serviceName": "odd-service",
                "startTime": "2026-01-01T00:00:02Z",
                "name": "invoke_agent orphan",
                "attributes": {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.conversation.id": f"conv-{trace_id}",
                },
            },
        ],
    )
    retriever = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=span_index, query_language=language
    )
    (root,) = retriever.list_root_spans(services=["odd-service"], since=datetime(2025, 1, 1))
    assert (root.trace_id, root.input_messages) == (trace_id, [])
    session = retriever.get_traces(f"conv-{trace_id}")
    assert [t.trace_id for t in session.traces] == [trace_id]
    assert [s.span_id for s in session.traces[0].spans] == ["a" * 16]


def test_it_edge_001_a_traced_agent_called_with_the_wrong_arguments_records_the_error(sdk, service):
    sdk(batch=False)

    @observe(name="strict_agent", op=Op.INVOKE_AGENT, name_from="city")
    def agent(city: str) -> str:
        return city

    with pytest.raises(TypeError):
        agent("Paris", "extra")  # type: ignore[call-arg]
    flush()
    (span,) = wait_for_spans(service, 1)
    assert span["name"] == "invoke_agent strict_agent"
    assert span["status"]["code"] == 2  # ERROR
    assert "takes 1 positional argument" in span["status"]["message"]
    # The arguments do not bind: they are recorded as given.
    assert json.loads(_attrs(span)["gen_ai.input.messages"]) == {
        "args": ["Paris", "extra"],
        "kwargs": {},
    }


def test_it_evl_010_a_judge_label_against_its_threshold_on_many_traces_warns_once(
    sdk, uid, caplog, fresh_warnings
):
    from opensearch_genai_observability_sdk_py import score

    sdk(batch=False)
    caplog.set_level(logging.WARNING)
    name = f"lenient-{uid}"
    traces = [uuid.uuid4().hex for _ in range(3)]
    for trace_id in traces:
        # The judge says pass; the threshold says fail. The label wins.
        score(name, 0.4, trace_id=trace_id, label="PASS", threshold=0.5)
    flush()
    events = wait_for_events({"term": {f"attributes.{NAME}": name}}, 3)
    assert {e["traceId"] for e in events} == set(traces)
    assert {_attrs(e)["gen_ai.evaluation.score.label"] for e in events} == {"pass"}
    assert caplog.text.count(f"evaluation {name!r}: recording verdict 'pass'") == 1


def test_it_evl_001_a_plain_task_returning_an_async_agents_coroutine_is_awaited(sdk, service, uid):
    sdk(batch=False)
    result = evaluate(
        f"lambda-{uid}",
        task=lambda q: travel_agent(q),  # a plain function, returning a coroutine
        data=[{"input": "Oslo", "case_id": "c1"}],
        scores=[mentions_city],
    )
    flush()
    assert result.cases[0].output == "plan for Oslo"
    spans = wait_for_spans(service, 2)
    (root,) = [s for s in spans if s["name"] == "invoke_agent travel_agent"]
    assert _attrs(root)["test.case.id"] == "c1"
    (event,) = wait_for_events({"term": {RUN: result.summary.run_id}}, 1)
    assert (event["traceId"], event["spanId"]) == (root["traceId"], root["spanId"])

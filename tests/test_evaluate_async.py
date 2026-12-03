# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""evaluate() and aevaluate() with async tasks and scorers."""

from __future__ import annotations

import asyncio
import inspect

import pytest
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import (
    BenchmarkResult,
    EvalScore,
    Op,
    aevaluate,
    evaluate,
    observe,
    scorer,
)
from opensearch_genai_observability_sdk_py.benchmark import _is_async_callable, _run_without_loop

EVALUATION = "gen_ai.evaluation.result"


@pytest.fixture()
def results(log_exporter):
    def _get():
        return [
            r.log_record
            for r in log_exporter.get_finished_logs()
            if r.log_record.event_name == EVALUATION
        ]

    return _get


@observe(name="travel_agent", op=Op.INVOKE_AGENT)
async def agent(question):
    await asyncio.sleep(0)
    return await model(question)


@observe(name="model", op=Op.CHAT)
async def model(question):
    await asyncio.sleep(0)
    return f"answer: {question}"


def has_answer(i, o, e):
    return str(o).startswith("answer:")


class TestAsyncTask:
    def test_ut_evl_018_an_async_task_is_awaited_and_each_case_is_its_own_trace(
        self, exporter, results
    ):
        async def task(q):
            # The agent starts only after an await: the case still owns its spans.
            await asyncio.sleep(0)
            return await agent(q)

        result = evaluate(
            "async-suite",
            run_id="run_async_1",
            task=task,
            data=[{"input": "Paris", "case_id": "c1"}, {"input": "Rome", "case_id": "c2"}],
            scores=[has_answer],
        )
        assert isinstance(result, BenchmarkResult)
        assert [c.output for c in result.cases] == ["answer: Paris", "answer: Rome"]
        assert [c.status for c in result.cases] == ["pass", "pass"]

        spans = exporter.get_finished_spans()
        roots = [s for s in spans if s.name == "invoke_agent travel_agent"]
        chats = [s for s in spans if s.name == "chat model"]
        assert len({s.context.trace_id for s in roots}) == 2
        assert [s.attributes["test.case.id"] for s in roots] == ["c1", "c2"]
        assert all(s.attributes["test.suite.run.id"] == "run_async_1" for s in roots)
        for chat in chats:
            assert "test.case.id" not in chat.attributes
            assert chat.parent.span_id in {r.context.span_id for r in roots}
        # Results are parented to each case's root span.
        root_ids = [format(r.context.span_id, "016x") for r in roots]
        assert [c.span_id for c in result.cases] == root_ids
        assert [format(r.span_id, "016x") for r in results()] == root_ids

    def test_ut_evl_018_aevaluate_returns_an_awaitable_of_the_result(self, results):
        pending = aevaluate("async", task=agent, data=[{"input": "q"}], scores=[has_answer])
        assert inspect.isawaitable(pending)
        result = asyncio.run(pending)
        assert result.cases[0].output == "answer: q"
        assert len(results()) == 1

    def test_ut_evl_018_aevaluate_runs_on_the_running_loop(self):
        loops = []

        async def task(q):
            loops.append(asyncio.get_running_loop())
            return q

        def plain(i, o, e):
            loops.append(asyncio.get_running_loop())
            return 1.0

        async def main():
            await aevaluate("loop", task=task, data=[{"input": 1}, {"input": 2}], scores=[plain])
            return asyncio.get_running_loop()

        loop = asyncio.run(main())
        assert loops == [loop] * 4

    def test_ut_evl_018_evaluate_uses_one_event_loop_for_the_whole_run(self):
        loops = []

        async def task(q):
            loops.append(asyncio.get_running_loop())
            return q

        async def judge(i, o, e):
            loops.append(asyncio.get_running_loop())
            return 1.0

        evaluate("one-loop", task=task, data=[{"input": 1}, {"input": 2}], scores=[judge])
        assert len(loops) == 4
        assert len(set(map(id, loops))) == 1

    @pytest.mark.parametrize("entry", ["evaluate", "aevaluate"])
    def test_ut_evl_018_an_awaitable_a_plain_task_returns_is_awaited(self, entry, recwarn):
        async def answer(q):
            await asyncio.sleep(0)
            return f"a:{q}"

        options = dict(task=lambda q: answer(q), data=[{"input": "x"}], scores=[])
        if entry == "evaluate":
            result = evaluate("promise-task", **options)
        else:
            result = asyncio.run(aevaluate("promise-task", **options))
        assert result.cases[0].output == "a:x"
        assert result.cases[0].status == "scored"
        assert not [w for w in recwarn if "never awaited" in str(w.message)]

    def test_ut_evl_023_an_async_task_that_raises_gives_error_results_without_scoring(
        self, results
    ):
        calls = []

        async def task(q):
            await asyncio.sleep(0)
            raise LookupError("agent crashed")

        @scorer(name="quality")
        def quality(i, o, e):
            calls.append(1)
            return 1.0

        result = evaluate(
            "async-raise", task=task, data=[{"input": "q"}, {"input": "r"}], scores=[quality]
        )
        assert calls == []
        assert [c.status for c in result.cases] == ["error", "error"]
        assert result.cases[0].error == "agent crashed"
        records = results()
        assert [r.attributes["gen_ai.evaluation.name"] for r in records] == ["quality"] * 2
        assert {r.attributes["error.type"] for r in records} == {"LookupError"}

    def test_ut_evl_018_the_context_follows_awaits_in_the_task(self, exporter):
        tracer = trace.get_tracer("test")

        async def task(q):
            with tracer.start_as_current_span("invoke_agent outer"):
                await asyncio.sleep(0)
                with tracer.start_as_current_span("chat inner"):
                    await asyncio.sleep(0)
            return q

        evaluate("ctx", task=task, data=[{"input": "q", "case_id": "c"}], scores=[])
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert spans["chat inner"].parent.span_id == spans["invoke_agent outer"].context.span_id
        assert spans["invoke_agent outer"].attributes["test.case.id"] == "c"
        assert "test.case.id" not in spans["chat inner"].attributes


class TestSynchronousRun:
    def test_ut_evl_019_a_sync_run_returns_its_result_with_no_event_loop(self):
        seen = []

        def task(q):
            # No event loop runs, so a sync task can still start its own.
            seen.append(asyncio.run(asyncio.sleep(0, result=q)))
            return q

        result = evaluate("sync", task=task, data=[{"input": "q"}], scores=[has_answer])
        assert isinstance(result, BenchmarkResult)
        assert seen == ["q"]

    def test_ut_evl_019_with_no_case_the_result_is_returned_directly(self):
        async def task(q):
            return q

        async def main():
            # Inside a running loop: an async task with no case to run needs no loop.
            return evaluate("empty", task=task, data=[], scores=[])

        result = asyncio.run(main())
        assert isinstance(result, BenchmarkResult)
        assert result.summary.total_cases == 0

    def test_ut_evl_019_sync_callables_run_directly_inside_a_running_loop(self):
        async def main():
            return evaluate("in-loop", task=lambda q: q, data=[{"input": "q"}], scores=[has_answer])

        result = asyncio.run(main())
        assert isinstance(result, BenchmarkResult)
        assert result.cases[0].output == "q"

    def test_ut_evl_019_an_awaitable_returned_inside_a_running_loop_is_an_error(self, recwarn):
        async def answer(q):
            return q

        async def main():
            return evaluate(
                "in-loop",
                task=lambda q: answer(q),
                data=[{"input": "q"}],
                scores=[lambda i, o, e: answer(1.0)],
            )

        result = asyncio.run(main())
        case = result.cases[0]
        assert case.status == "error"
        assert case.error_type == "TypeError"
        assert "use await aevaluate(...)" in case.error
        assert not [w for w in recwarn if "never awaited" in str(w.message)]

    def test_ut_evl_019_a_scorer_awaitable_inside_a_running_loop_is_an_error_result(self, results):
        async def answer(v):
            return v

        async def main():
            return evaluate(
                "in-loop",
                task=lambda q: q,
                data=[{"input": "q"}],
                scores=[lambda i, o, e: answer(1)],
            )

        case = asyncio.run(main()).cases[0]
        assert case.status == "error"
        assert "use await aevaluate(...)" in case.scorer_errors[0]
        assert results()[0].attributes["error.type"] == "TypeError"

    def test_ut_evl_019_a_non_coroutine_awaitable_inside_a_running_loop_is_an_error(self):
        class Pending:
            def __await__(self):
                yield None

        async def main():
            return evaluate("in-loop", task=lambda q: Pending(), data=[{"input": "q"}], scores=[])

        case = asyncio.run(main()).cases[0]
        assert case.error_type == "TypeError"
        assert "use await aevaluate(...)" in case.error


class TestOptions:
    @pytest.mark.parametrize("entry", [evaluate, aevaluate])
    def test_ut_evl_020_invalid_options_raise_at_the_call_also_for_an_async_task(
        self, entry, recwarn
    ):
        async def task(q):
            return q

        with pytest.raises(ValueError, match="run_id"):
            entry("bad", run_id="", task=task, data=[{"input": 1}], scores=[])
        assert not [w for w in recwarn if "never awaited" in str(w.message)]

    def test_ut_evl_020_an_async_run_inside_a_running_loop_raises_and_points_to_aevaluate(self):
        calls = []

        async def task(q):
            calls.append(q)
            return q

        async def main():
            with pytest.raises(RuntimeError, match=r"use await aevaluate\(\.\.\.\)"):
                evaluate("in-loop", task=task, data=[{"input": "q"}], scores=[])

        asyncio.run(main())
        assert calls == []

    def test_ut_evl_020_an_async_scorer_alone_makes_the_run_async(self):
        async def judge(i, o, e):
            return 1.0

        async def main():
            with pytest.raises(RuntimeError, match="aevaluate"):
                evaluate("in-loop", task=lambda q: q, data=[{"input": "q"}], scores=[judge])

        asyncio.run(main())


class TestAsyncScorers:
    def test_ut_evl_034_sync_and_async_scorers_mix_and_keep_the_scorer_order(self, results):
        async def slow(i, o, e):
            await asyncio.sleep(0.01)
            return EvalScore(name="slow", value=0.2)

        def fast(i, o, e):
            return 0.9

        @scorer(name="verdict")
        async def verdict(i, o, e):
            await asyncio.sleep(0)
            return True

        result = evaluate(
            "mix", task=lambda q: q, data=[{"input": "q"}], scores=[slow, fast, verdict]
        )
        assert list(result.cases[0].scores) == ["slow", "fast", "verdict"]
        assert [r.attributes["gen_ai.evaluation.name"] for r in results()] == [
            "slow",
            "fast",
            "verdict",
        ]
        assert result.cases[0].status == "pass"

    def test_ut_evl_022_an_async_scorer_that_raises_gives_an_error_result(self, results):
        @scorer(name="faithfulness", evaluator_type="llm_judge")
        async def judge(i, o, e):
            await asyncio.sleep(0)
            raise TypeError("judge returned malformed JSON")

        case = evaluate("judge-raises", task=lambda q: q, data=[{"input": "q"}], scores=[judge])
        case = case.cases[0]
        assert case.status == "error"
        assert case.error_type == "TypeError"
        assert "malformed" in case.scorer_errors[0]
        (record,) = results()
        assert record.attributes["gen_ai.evaluation.name"] == "faithfulness"
        assert record.attributes["error.type"] == "TypeError"
        assert "malformed" not in str(dict(record.attributes))

    @pytest.mark.parametrize("value", [None, {"score": 1}, "0.9"])
    def test_ut_evl_008_an_async_scorer_resolving_to_an_unusable_value_is_an_error(self, value):
        async def judge(i, o, e):
            return value

        case = evaluate("bad", task=lambda q: q, data=[{"input": "q"}], scores=[judge]).cases[0]
        assert case.error_type == "TypeError"
        assert "Scorer judge returned" in case.scorer_errors[0]

    def test_ut_evl_008_an_awaitable_resolving_to_an_awaitable_is_an_error(self, recwarn):
        async def inner():
            return 1.0

        async def judge(i, o, e):
            return inner()

        case = evaluate("nested", task=lambda q: q, data=[{"input": "q"}], scores=[judge]).cases[0]
        assert "an awaitable (coroutine)" in case.scorer_errors[0]
        assert not [w for w in recwarn if "never awaited" in str(w.message)]

    def test_ut_evl_033_an_async_judge_is_its_own_trace_also_inside_a_span(self, exporter):
        tracer = trace.get_tracer("test")

        @observe(name="judge", op=Op.CHAT)
        async def judge_call():
            await asyncio.sleep(0)
            return 1.0

        @scorer(name="q", evaluator_type="llm_judge")
        async def judge(i, o, e):
            await asyncio.sleep(0)
            return await judge_call()

        @observe(name="agent", op=Op.INVOKE_AGENT)
        def task(q):
            return q

        with tracer.start_as_current_span("ci-run"):
            evaluate("nested", task=task, data=[{"input": "q", "case_id": "c1"}], scores=[judge])
        spans = {s.name: s for s in exporter.get_finished_spans()}
        judge_span, agent_span = spans["chat judge"], spans["invoke_agent agent"]
        assert judge_span.parent is None
        assert "test.case.id" not in judge_span.attributes
        assert agent_span.attributes["test.case.id"] == "c1"
        assert judge_span.context.trace_id not in {
            agent_span.context.trace_id,
            spans["ci-run"].context.trace_id,
        }


class TestInternals:
    def test_an_object_with_an_async_call_is_async(self):
        class Judge:
            async def __call__(self, i, o, e):
                return 1.0

        class Plain:
            def __call__(self, i, o, e):
                return 1.0

        assert _is_async_callable(Judge())
        assert not _is_async_callable(Plain())
        assert not _is_async_callable(lambda: None)

    def test_a_synchronous_run_that_suspends_fails(self):
        async def suspends():
            await asyncio.sleep(0)

        with pytest.raises(RuntimeError, match="suspended"):
            _run_without_loop(suspends())


def test_ut_evl_044_invalid_options_raise_at_the_call_for_a_sync_and_an_async_task(caplog):
    calls: list = []

    def task(q):
        calls.append(q)
        return q

    async def async_task(q):
        calls.append(q)
        return q

    for t in (task, async_task):
        base = {"task": t, "data": [{"input": "q"}], "scores": []}
        for entry in (evaluate, aevaluate):
            with pytest.raises(ValueError, match="run_name must be a string"):
                entry("bad", **{**base, "run_name": 1})
            with pytest.raises(ValueError, match="run_description must be a string"):
                entry("bad", **{**base, "run_description": {}})
            with pytest.raises(ValueError, match="run_id must be a non-empty string"):
                entry("bad", **{**base, "run_id": "  "})
            with pytest.raises(TypeError):
                entry("bad", **{**base, "data": 5})
            with pytest.raises(TypeError):
                entry("bad", **{**base, "scores": 5})
    assert calls == []

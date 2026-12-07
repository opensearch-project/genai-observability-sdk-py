# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark.case(): stamp the agent run of a case and parent its results (#70)."""

from __future__ import annotations

import asyncio

import pytest
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import Benchmark, EvalScore, Op, observe
from opensearch_genai_observability_sdk_py.benchmark import BenchmarkCase

EVALUATION = "gen_ai.evaluation.result"
CI = {
    "cicd.pipeline.name": "agent-evals",
    "cicd.pipeline.run.id": "42",
    "cicd.pipeline.run.url.full": "https://ci.example/runs/42",
}


@pytest.fixture()
def results(log_exporter):
    def _get():
        return [
            r.log_record
            for r in log_exporter.get_finished_logs()
            if r.log_record.event_name == EVALUATION
        ]

    return _get


@observe(name="travel_planner", op=Op.INVOKE_AGENT)
def agent(question: str) -> str:
    with observe("plan", op=Op.CHAT):
        pass
    return f"answer: {question}"


def _spans(exporter, name):
    return [s for s in exporter.get_finished_spans() if s.name == name]


def _hex(span):
    ctx = span.get_span_context()
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


class TestCaseStamping:
    def test_ut_ben_004_root_span_is_stamped_and_results_are_parented(self, exporter, results):
        with Benchmark(name="suite", run_id="run-1", ci_pipeline=CI) as b:
            with b.case(case_id="c1", case_name="Paris") as case:
                out = agent("q1")
            case.log(input="q1", output=out, scores={"accuracy": 1.0})

        (root,) = _spans(exporter, "invoke_agent travel_planner")
        attrs = dict(root.attributes)
        assert attrs["test.suite.name"] == "suite"
        assert attrs["test.suite.run.id"] == "run-1"
        assert attrs["test.case.id"] == "c1"
        assert attrs["test.case.name"] == "Paris"
        assert {k: attrs[k] for k in CI} == CI
        # Only the root is stamped.
        (child,) = _spans(exporter, "chat plan")
        assert "test.case.id" not in dict(child.attributes)

        (event,) = results()
        trace_id, span_id = _hex(root)
        assert (format(event.trace_id, "032x"), format(event.span_id, "016x")) == (
            trace_id,
            span_id,
        )
        assert event.attributes["test.case.id"] == "c1"
        assert event.attributes["test.case.name"] == "Paris"
        assert event.attributes["gen_ai.agent.name"] == "travel_planner"
        assert (case.trace_id, case.span_id) == (trace_id, span_id)
        assert b._cases[0].trace_id == trace_id

    def test_ut_ben_006_log_inside_the_block_defaults_to_the_case(self, exporter, results):
        with Benchmark(name="suite") as b, b.case(case_id="c2", case_name="named"):
            out = agent("q")
            b.log(input="q", output=out, scores={"a": 0.5})
        (event,) = results()
        (root,) = _spans(exporter, "invoke_agent travel_planner")
        assert event.attributes["test.case.id"] == "c2"
        assert event.attributes["test.case.name"] == "named"
        assert format(event.span_id, "016x") == _hex(root)[1]

    def test_ut_ben_007_log_after_the_block_by_case_id(self, exporter, results):
        b = Benchmark(name="suite")
        with b.case(case_id="c3"):
            agent("q")
        b.log(case_id="c3", input="q", scores={"a": 1.0})
        b.close()
        (event,) = results()
        (root,) = _spans(exporter, "invoke_agent travel_planner")
        assert format(event.span_id, "016x") == _hex(root)[1]
        assert "test.case.name" not in event.attributes
        assert "test.case.name" not in dict(root.attributes)

    def test_ut_ben_031_explicit_trace_context_wins(self, exporter, results):
        with Benchmark(name="suite") as b:
            with b.case(case_id="c4") as case:
                agent("q")
            case.log(
                scores={"a": 1.0},
                trace_id="0af7651916cd43dd8448eb211c80319c",
                span_id="b7ad6b7169203331",
            )
        (event,) = results()
        assert format(event.span_id, "016x") == "b7ad6b7169203331"

    def test_ut_ben_005_case_without_spans_logs_without_trace_context(self, results):
        with Benchmark(name="suite", agent_name="declared") as b:
            with b.case(case_id="c5") as case:
                pass
            assert (case.trace_id, case.span_id) == (None, None)
            case.log(scores={"a": 1.0})
        (event,) = results()
        assert not event.span_id
        assert event.attributes["gen_ai.agent.name"] == "declared"

    def test_declared_agent_wins_on_events_but_not_on_the_span(self, exporter, results):
        with Benchmark(name="suite", agent_name="declared", agent_version="9") as b:
            with b.case(case_id="c6") as case:
                agent("q")
            case.log(scores={"a": 1.0})
        (root,) = _spans(exporter, "invoke_agent travel_planner")
        assert root.attributes["gen_ai.agent.name"] == "travel_planner"
        assert root.attributes["gen_ai.agent.version"] == "9"
        (event,) = results()
        assert event.attributes["gen_ai.agent.name"] == "declared"

    def test_unnamed_root_gets_the_declared_agent(self, exporter):
        with Benchmark(name="suite", agent_name="declared") as b, b.case(case_id="c"):
            with observe("plain"):
                pass
        (root,) = _spans(exporter, "plain")
        assert root.attributes["gen_ai.agent.name"] == "declared"

    def test_case_starts_a_new_trace_inside_an_active_span(self, exporter):
        tracer = trace.get_tracer("test")
        with Benchmark(name="suite") as b, tracer.start_as_current_span("outer") as outer:
            with b.case(case_id="c7") as case:
                agent("q")
            assert trace.get_current_span() is outer
        (root,) = _spans(exporter, "invoke_agent travel_planner")
        assert root.parent is None
        assert case.trace_id != format(outer.get_span_context().trace_id, "032x")

    def test_spans_outside_a_case_are_not_stamped(self, exporter):
        with Benchmark(name="suite") as b:
            with b.case(case_id="c8"):
                agent("in")
            agent("out")
        stamped = [
            "test.case.id" in dict(s.attributes)
            for s in _spans(exporter, "invoke_agent travel_planner")
        ]
        assert stamped == [True, False]

    def test_ut_ben_008_latest_run_of_a_case_id_is_used(self, exporter, results):
        with Benchmark(name="suite") as b:
            with b.case(case_id="dup"):
                agent("first")
            with b.case(case_id="dup") as second:
                agent("second")
            b.log(case_id="dup", scores={"a": 1.0})
        (event,) = results()
        assert format(event.span_id, "016x") == second.span_id

    def test_ut_ben_024_async_agent(self, exporter, results):
        @observe(name="async_agent", op=Op.INVOKE_AGENT)
        async def async_agent(q):
            await asyncio.sleep(0)
            return q

        async def main(b):
            with b.case(case_id="a1") as case:
                await async_agent("q")
            case.log(scores={"a": 1.0})

        with Benchmark(name="suite") as b:
            asyncio.run(main(b))
        (root,) = _spans(exporter, "invoke_agent async_agent")
        assert root.attributes["test.case.id"] == "a1"
        (event,) = results()
        assert format(event.span_id, "016x") == _hex(root)[1]

    def test_ut_ben_011_another_benchmarks_case_is_not_used(self, exporter, results):
        outer = Benchmark(name="outer")
        inner = Benchmark(name="inner")
        with outer.case(case_id="o1"):
            agent("q")
            inner.log(input="x", scores={"a": 1.0})
        outer.close()
        inner.close()
        (event,) = results()
        assert event.attributes["test.case.id"] != "o1"
        assert not event.span_id

    def test_case_status_and_summary(self, results):
        with Benchmark(name="suite") as b:
            with b.case(case_id="p") as case:
                agent("q")
            case.log(scores=[EvalScore(name="ok", value=1.0, threshold=0.5)])
        assert b.close().pass_count == 1

    def test_ut_ben_005_case_is_a_benchmark_case(self):
        with Benchmark(name="suite") as b, b.case(case_id="x", case_name="n") as case:
            assert isinstance(case, BenchmarkCase)
            assert (case.case_id, case.case_name) == ("x", "n")


class TestCaseErrors:
    @pytest.mark.parametrize("case_id", ["", "  ", None, 3])
    def test_ut_ben_010_invalid_case_id(self, case_id):
        b = Benchmark(name="suite")
        with pytest.raises(ValueError, match="case_id must be a non-empty string"):
            with b.case(case_id=case_id):
                pass

    def test_ut_ben_010_closed_benchmark(self):
        b = Benchmark(name="suite")
        b.close()
        with pytest.raises(RuntimeError, match="already closed"):
            with b.case(case_id="c"):
                pass

    def test_ut_ben_009_agent_error_propagates_and_the_case_can_log_it(self, exporter, results):
        @observe(name="broken", op=Op.INVOKE_AGENT)
        def broken(q):
            raise TimeoutError("slow")

        with Benchmark(name="suite") as b:
            with pytest.raises(TimeoutError), b.case(case_id="e") as case:
                broken("q")
            case.log(error="slow", error_type="TimeoutError", scores={"a": 0.0})
        (root,) = _spans(exporter, "invoke_agent broken")
        assert root.attributes["test.case.id"] == "e"
        assert b._cases[0].status == "error"
        (event,) = results()
        assert event.attributes["error.type"] == "TimeoutError"
        assert format(event.span_id, "016x") == _hex(root)[1]


class TestOverlappingCases:
    def test_ut_ben_011_concurrent_async_cases_are_kept_apart(self, exporter, results):
        @observe(name="slow_agent", op=Op.INVOKE_AGENT)
        async def slow_agent(q):
            await asyncio.sleep(0.01)
            return q

        async def one(bench, case_id):
            with bench.case(case_id=case_id) as case:
                await slow_agent(case_id)
            case.log(scores={"a": 1.0})
            return case

        async def main(bench):
            return await asyncio.gather(one(bench, "c1"), one(bench, "c2"))

        with Benchmark(name="suite") as bench:
            first, second = asyncio.run(main(bench))
        roots = {
            s.attributes["test.case.id"]: s for s in _spans(exporter, "invoke_agent slow_agent")
        }
        assert set(roots) == {"c1", "c2"}
        assert first.span_id == _hex(roots["c1"])[1]
        assert second.span_id == _hex(roots["c2"])[1]
        by_case = {e.attributes["test.case.id"]: format(e.span_id, "016x") for e in results()}
        assert by_case == {"c1": first.span_id, "c2": second.span_id}

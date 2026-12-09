# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Tests for opensearch_genai_observability_sdk_py.benchmark."""

import numbers
from decimal import Decimal

import pytest
from opentelemetry import trace

from opensearch_genai_observability_sdk_py._internal import SDK_VERSION
from opensearch_genai_observability_sdk_py.benchmark import (
    Benchmark,
    BenchmarkResult,
    BenchmarkSummary,
    EvalScore,
    _make_case_id,
    evaluate,
    scorer,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TRACE_ID = "6ebb9835f43af1552f2cebb9f5165e39"
SPAN_ID = "89829115c2128845"


# ---------------------------------------------------------------------------
# _make_case_id
# ---------------------------------------------------------------------------


class TestMakeCaseId:
    def test_deterministic(self):
        assert _make_case_id("hello") == _make_case_id("hello")

    def test_different_inputs_different_ids(self):
        assert _make_case_id("hello") != _make_case_id("world")

    def test_ut_ben_039_length_is_16(self):
        assert len(_make_case_id("test")) == 16

    def test_dict_input(self):
        id1 = _make_case_id({"a": 1, "b": 2})
        id2 = _make_case_id({"b": 2, "a": 1})
        assert id1 == id2  # sort_keys=True

    def test_none_input(self):
        result = _make_case_id(None)
        assert len(result) == 16


# ---------------------------------------------------------------------------
# EvalScore dataclass
# ---------------------------------------------------------------------------


class TestEvalScore:
    def test_ut_ben_055_minimal(self):
        s = EvalScore(name="accuracy", value=0.95)
        assert s.name == "accuracy"
        assert s.value == 0.95
        assert s.label is None
        assert s.explanation is None
        assert s.metadata is None

    def test_full(self):
        s = EvalScore(
            name="relevance",
            value=0.8,
            label="good",
            explanation="Relevant answer",
            metadata={"model": "gpt-4"},
        )
        assert s.label == "good"
        assert s.explanation == "Relevant answer"
        assert s.metadata == {"model": "gpt-4"}


# ---------------------------------------------------------------------------
# Benchmark: score events only (no spans, no case or run events)
# ---------------------------------------------------------------------------

EVALUATION = "gen_ai.evaluation.result"
SDK_SCOPE = "opensearch-genai-observability-sdk-py"
# Attributes that must never be emitted.
REMOVED_KEYS = ("test.case.result.status", "test.suite.run.status")


@pytest.fixture()
def events(log_exporter):
    """Return a callable listing emitted records with a given event name."""

    def _get(name):
        return [r for r in log_exporter.get_finished_logs() if r.log_record.event_name == name]

    return _get


def _assert_only_evaluation_events(log_exporter):
    """Every record is a gen_ai.evaluation.result without removed attributes."""
    for r in log_exporter.get_finished_logs():
        assert r.log_record.event_name == EVALUATION
        a = r.log_record.attributes
        assert not [k for k in a if k in REMOVED_KEYS]
        assert not [
            k for k in a if k.startswith(("opensearch.test_case.", "opensearch.test_suite_run."))
        ]


class TestBenchmarkRun:
    def test_ut_ben_040_no_run_event(self, log_exporter):
        with Benchmark(name="my-bench") as b:
            pass
        assert b.run_id.startswith("run_")
        assert log_exporter.get_finished_logs() == ()

    def test_run_metadata_on_score_events(self, events):
        with Benchmark(name="meta-bench", metadata={"model": "gpt-4"}) as b:
            b.log(input="q1", scores={"a": 1.0, "b": 0.5})
        recs = events(EVALUATION)
        assert len(recs) == 2
        assert all(r.log_record.attributes["model"] == "gpt-4" for r in recs)

    def test_ut_ben_018_reserved_metadata_filtered(self, events):
        with Benchmark(name="reserved-bench", metadata={"test.suite.name": "oops", "m": "x"}) as b:
            b.log(input="q1", scores={"a": 1.0})
        a = events(EVALUATION)[0].log_record.attributes
        assert a["test.suite.name"] == "reserved-bench"
        assert a["m"] == "x"

    def test_evaluation_field_metadata_filtered(self, events, caplog):
        """Metadata cannot set a verdict or error the SDK left unset."""
        with Benchmark(
            name="eval-fields",
            metadata={"gen_ai.evaluation.score.label": "pass", "error.type": "X", "m": "x"},
        ) as b:
            b.log(
                input="q1",
                scores=[
                    EvalScore(
                        name="a",
                        value=0.2,
                        metadata={"opensearch.gen_ai.evaluation.score.threshold": 0.1},
                    )
                ],
            )
        a = events(EVALUATION)[0].log_record.attributes
        assert "gen_ai.evaluation.score.label" not in a
        assert "error.type" not in a
        assert "opensearch.gen_ai.evaluation.score.threshold" not in a
        assert a["m"] == "x"
        assert "'error.type'" in caplog.text and "reserved by the SDK" in caplog.text

    def test_custom_test_prefix_allowed(self, events):
        """User metadata with test.* prefix is allowed if not an SDK key."""
        with Benchmark(name="custom-test", metadata={"test.custom_field": "hello"}) as b:
            b.log(input="q1", scores={"a": 1.0})
        assert events(EVALUATION)[0].log_record.attributes["test.custom_field"] == "hello"

    def test_properties(self):
        b = Benchmark(name="prop-test")
        assert b.name == "prop-test"
        b.close()

    def test_record_io_removed(self):
        with pytest.raises(TypeError):
            Benchmark(name="io", record_io=True)


class TestRunId:
    def test_benchmark_run_id_used_as_given(self, events):
        with Benchmark(name="shard", run_id="  ci-123  ") as b:
            b.log(input="q1", scores={"a": 1.0})
        assert b.run_id == "  ci-123  "
        assert events(EVALUATION)[0].log_record.attributes["test.suite.run.id"] == "  ci-123  "

    def test_evaluate_run_id_used_as_given(self, exporter, events):
        result = evaluate(
            name="shard",
            task=_traced_agent(),
            data=[{"input": "q1"}],
            scores=[lambda i, o, e: 1.0],
            run_id="ci-456",
        )
        assert result.summary.run_id == "ci-456"
        assert events(EVALUATION)[0].log_record.attributes["test.suite.run.id"] == "ci-456"
        assert _spans_named(exporter, "agent")[0].attributes["test.suite.run.id"] == "ci-456"

    @pytest.mark.parametrize("bad", ["", "   ", "\t\n"])
    def test_ut_ben_012_empty_run_id_raises(self, bad):
        with pytest.raises(ValueError, match="run_id"):
            Benchmark(name="b", run_id=bad)
        with pytest.raises(ValueError, match="run_id"):
            evaluate(name="e", task=lambda x: x, data=[{"input": "q"}], scores=[], run_id=bad)

    def test_ut_ben_034_generated_when_none(self):
        first = Benchmark(name="gen", run_id=None)
        second = Benchmark(name="gen")
        assert first.run_id.startswith("run_")
        assert first.run_id != second.run_id
        first.close()
        second.close()


class TestBenchmarkLog:
    def test_score_event_attributes(self, events):
        with Benchmark(name="attr-test") as b:
            b.log(input="What is Python?", scores={"accuracy": 0.9}, case_name="python_q")
        a = events(EVALUATION)[0].log_record.attributes
        assert a["test.suite.name"] == "attr-test"
        assert a["test.suite.run.id"] == b.run_id
        assert a["test.case.id"] == _make_case_id("What is Python?")
        assert a["test.case.name"] == "python_q"

    def test_explicit_case_id(self, events):
        with Benchmark(name="id-test") as b:
            b.log(case_id="custom_123", scores={"a": 1.0})
        assert events(EVALUATION)[0].log_record.attributes["test.case.id"] == "custom_123"

    def test_error_is_local_error_status_only(self, log_exporter):
        b = Benchmark(name="err-test")
        b.log(input="q1", error="something broke")
        b.close()
        assert b._cases[0].status == "error"
        # No scores: nothing emitted, and the message is never an attribute.
        assert log_exporter.get_finished_logs() == ()

    def test_multiple_cases(self, events, log_exporter):
        with Benchmark(name="multi") as b:
            b.log(input="q1", scores={"a": 1.0})
            b.log(input="q2", scores={"a": 0.5})
            b.log(input="q3", scores={"a": 0.0})
        assert len(events(EVALUATION)) == 3
        _assert_only_evaluation_events(log_exporter)

    def test_case_metadata_over_run_metadata(self, events):
        with Benchmark(name="res-meta", metadata={"model": "gpt-4", "split": "test"}) as b:
            b.log(
                input="q1",
                scores={"a": 1.0},
                metadata={"test.case.id": "oops", "split": "dev"},
            )
        a = events(EVALUATION)[0].log_record.attributes
        assert a["test.case.id"] == _make_case_id("q1")
        assert a["model"] == "gpt-4"
        assert a["split"] == "dev"

    def test_ut_ben_041_metadata_precedence(self, events):
        with Benchmark(
            name="prec", agent_name="real_agent", metadata={"k": "run", "gen_ai.agent.name": "x"}
        ) as b:
            b.log(
                input="q1",
                metadata={"k": "case", "j": "case"},
                scores=[
                    EvalScore(
                        name="acc",
                        value=1.0,
                        metadata={
                            "j": "score",
                            "gen_ai.agent.name": "y",
                            "gen_ai.evaluation.name": "z",
                        },
                    )
                ],
            )
        a = events(EVALUATION)[0].log_record.attributes
        assert a["k"] == "case"
        assert a["j"] == "score"
        # Agent attribute beats score metadata; score fields beat everything.
        assert a["gen_ai.agent.name"] == "real_agent"
        assert a["gen_ai.evaluation.name"] == "acc"

    def test_duration_ms_param_removed(self):
        with Benchmark(name="no-dur") as b:
            with pytest.raises(TypeError):
                b.log(input="q1", duration_ms=1.0)

    def test_ut_ben_014_log_after_close_raises(self):
        b = Benchmark(name="closed")
        b.close()
        with pytest.raises(RuntimeError, match="already closed"):
            b.log(input="q1")

    def test_ut_ben_015_close_is_idempotent(self, capsys):
        b = Benchmark(name="double")
        first = b.close()
        second = b.close()
        assert second is first
        assert capsys.readouterr().out.count("BENCHMARK: double") == 1

    def test_ut_ben_038_close_inside_with_prints_summary_once(self, capsys):
        with Benchmark(name="inside-with") as b:
            b.log(input="q1", scores={"accuracy": 1.0})
            summary = b.close()
        assert summary.total_cases == 1
        assert capsys.readouterr().out.count("BENCHMARK: inside-with") == 1

    def test_ut_ben_013_span_id_needs_a_trace_id(self):
        with Benchmark(name="link-no-trace") as b:
            with pytest.raises(ValueError, match="span_id needs a trace_id"):
                b.log(input="q1", span_id=SPAN_ID)

    def test_ut_ben_025_trace_id_alone_gives_a_trace_level_result(self, events):
        with Benchmark(name="trace-only") as b:
            b.log(input="q1", scores={"a": 1.0}, trace_id=TRACE_ID)
            b.log(input="q2", scores={"a": 1.0}, trace_id="not-hex!")
        first, second = (r.log_record for r in events(EVALUATION))
        assert format(first.trace_id, "032x") == TRACE_ID
        assert not first.span_id
        assert first.attributes["opensearch.gen_ai.evaluation.level"] == "trace"
        assert (b._cases[0].trace_id, b._cases[0].span_id) == (TRACE_ID, None)
        assert not second.trace_id

    def test_ut_ben_027_invalid_ids_emit_without_trace_context(self, events):
        with Benchmark(name="bad-link") as b:
            b.log(input="q1", scores={"a": 1.0}, trace_id="not-hex!", span_id=SPAN_ID)
        lr = events(EVALUATION)[0].log_record
        assert lr.trace_id == 0 and lr.span_id == 0

    def test_ut_ben_016_error_type_makes_error_results(self, events):
        b = Benchmark(name="err-type")
        b.log(
            input="q1",
            scores=[
                EvalScore(name="acc", value=0.0, threshold=0.5, explanation="timed out"),
                EvalScore(name="tone", value=1.0, label="pass"),
            ],
            error_type="TimeoutError",
            trace_id=TRACE_ID,
            span_id=SPAN_ID,
        )
        summary = b.close()
        grades = _grades(events)
        assert set(grades) == {"acc", "tone"}
        for rec in grades.values():
            a = rec.log_record.attributes
            assert a["error.type"] == "TimeoutError"
            assert "gen_ai.evaluation.score.value" not in a
            assert LABEL not in a
            assert format(rec.log_record.span_id, "016x") == SPAN_ID
        assert grades["acc"].log_record.attributes["gen_ai.evaluation.explanation"] == "timed out"
        case = b._cases[0]
        assert case.status == "error"
        assert case.scores == {}
        assert case.verdicts is None
        assert summary.error_count == 1
        assert summary.scores == {}


class TestBenchmarkScoreEvents:
    def test_ut_ben_035_one_log_event_per_score(self, exporter, eval_events):
        with Benchmark(name="evt-test") as b:
            b.log(input="q1", scores={"accuracy": 0.9, "relevance": 0.8})
        names = sorted(r.log_record.attributes["gen_ai.evaluation.name"] for r in eval_events())
        assert names == ["accuracy", "relevance"]
        assert exporter.get_finished_spans() == ()

    def test_grouping_attributes_copied(self, eval_events):
        with Benchmark(name="evt-group") as b:
            b.log(input="q1", case_id="c1", case_name="greeting", scores={"accuracy": 1.0})
        a = eval_events()[0].log_record.attributes
        assert a["test.suite.name"] == "evt-group"
        assert a["test.suite.run.id"] == b.run_id
        assert a["test.case.id"] == "c1"
        assert a["test.case.name"] == "greeting"
        assert not [k for k in a if k.startswith("opensearch.test_case.")]

    def test_ut_ben_017_event_parented_to_linked_agent_span(self, eval_events):
        with Benchmark(name="evt-link") as b:
            b.log(input="q1", scores={"accuracy": 1.0}, trace_id=TRACE_ID, span_id=SPAN_ID)
        lr = eval_events()[0].log_record
        assert format(lr.trace_id, "032x") == TRACE_ID
        assert format(lr.span_id, "016x") == SPAN_ID
        assert lr.attributes["opensearch.gen_ai.evaluation.level"] == "span"

    def test_ut_ben_042_no_scores_no_events(self, log_exporter):
        with Benchmark(name="no-score") as b:
            b.log(input="q1")
        assert log_exporter.get_finished_logs() == ()

    def test_io_never_recorded(self, events):
        with Benchmark(name="no-io") as b:
            b.log(input="secret", output="answer", expected="truth", scores={"a": 1.0})
        a = events(EVALUATION)[0].log_record.attributes
        assert "secret" not in str(dict(a))
        assert not [k for k in a if k.startswith(("opensearch.test_case.", "test.case.input"))]


class TestBenchmarkSummary:
    def test_ut_ben_002_close_returns_summary(self):
        b = Benchmark(name="sum-test")
        b.log(input="q1", scores={"accuracy": 1.0, "relevance": 0.8})
        b.log(input="q2", scores={"accuracy": 0.5, "relevance": 0.9})
        summary = b.close()

        assert isinstance(summary, BenchmarkSummary)
        assert summary.benchmark_name == "sum-test"
        assert summary.total_cases == 2
        # Plain numbers have no verdict: the cases are scored, not passed.
        assert (summary.pass_count, summary.scored_count) == (0, 2)
        assert summary.pass_rate is None
        assert summary.error_count == 0
        assert summary.scores["accuracy"].avg == 0.75
        assert summary.scores["accuracy"].min == 0.5
        assert summary.scores["accuracy"].max == 1.0
        assert summary.scores["accuracy"].count == 2
        assert summary.scores["relevance"].avg == pytest.approx(0.85)

    def test_summary_counts(self):
        b = Benchmark(name="err-sum")
        b.log(input="q1", scores={"a": 1.0})
        b.log(input="q2", status="fail")
        b.log(input="q3", error="failed")
        b.log(input="q4", error_type="TimeoutError")
        summary = b.close()
        assert summary.total_cases == 4
        assert (summary.pass_count, summary.fail_count, summary.error_count) == (0, 1, 2)
        assert summary.scored_count == 1

    def test_summary_str_format(self):
        b = Benchmark(name="fmt-test")
        b.log(input="q1", scores={"accuracy": 0.9})
        text = str(b.close())
        assert "BENCHMARK: fmt-test" in text
        assert "Pass: 0 | Fail: 0 | Errors: 0 | Scored: 1" in text
        assert "accuracy" in text
        assert "avg=0.90" in text

    def test_prints_summary_to_stdout(self, capsys):
        """close() prints the benchmark summary for developer visibility."""
        with Benchmark(name="print-test") as b:
            b.log(input="q1", scores={"a": 1.0})
        assert "BENCHMARK: print-test" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Instrumentation scope of SDK events
# ---------------------------------------------------------------------------


class TestEventScope:
    """The scope is the instrumentation library (the SDK); no invented scope attributes."""

    def test_named_scorer_is_an_attribute_and_scope_is_sdk(self, events, log_exporter):
        def judge(i, o, e):
            return 1.0

        evaluate(name="scope", task=lambda x: x, data=[{"input": "q1"}], scores=[judge])
        _assert_only_evaluation_events(log_exporter)
        grade = events(EVALUATION)[0]
        assert grade.log_record.attributes["opensearch.gen_ai.evaluation.evaluator.name"] == "judge"
        assert grade.instrumentation_scope.name == SDK_SCOPE
        assert grade.instrumentation_scope.version == SDK_VERSION
        assert not grade.instrumentation_scope.attributes

    def test_anonymous_scorer_uses_sdk_scope(self, events):
        evaluate(name="anon", task=lambda x: x, data=[{"input": "q1"}], scores=[lambda i, o, e: 1])
        rec = events(EVALUATION)[0]
        assert rec.instrumentation_scope.name == SDK_SCOPE
        assert rec.instrumentation_scope.version == SDK_VERSION

    def test_ut_ben_036_benchmark_events_use_sdk_scope(self, events):
        with Benchmark(name="b-scope") as b:
            b.log(input="q1", scores={"a": 1.0})
        rec = events(EVALUATION)[0]
        assert rec.instrumentation_scope.name == SDK_SCOPE
        assert rec.instrumentation_scope.version == SDK_VERSION


# ---------------------------------------------------------------------------
# evaluate(): full runner
# ---------------------------------------------------------------------------


class TestEvaluate:
    def test_ut_evl_001_basic_evaluate(self):
        def my_task(input_val):
            return f"answer to {input_val}"

        def accuracy(input_val, output, expected) -> EvalScore:
            return EvalScore(name="accuracy", value=1.0 if expected in output else 0.0)

        result = evaluate(
            name="eval-test",
            task=my_task,
            data=[{"input": "q1", "expected": "q1"}, {"input": "q2", "expected": "q2"}],
            scores=[accuracy],
        )

        assert isinstance(result, BenchmarkResult)
        assert result.summary.total_cases == 2
        assert result.summary.scores["accuracy"].avg == 1.0
        assert len(result.cases) == 2

    def test_ut_evl_002_evaluate_task_error(self):
        def failing_task(x):
            raise ValueError("boom")

        result = evaluate(name="err-eval", task=failing_task, data=[{"input": "q1"}], scores=[])
        assert result.summary.error_count == 1
        assert result.cases[0].status == "error"
        assert result.cases[0].error == "boom"

    def test_ut_evl_021_evaluate_scorer_returns_float(self):
        def my_scorer(input_val, output, expected):
            return 0.75

        result = evaluate(
            name="float-eval", task=lambda x: x, data=[{"input": "q1"}], scores=[my_scorer]
        )
        assert result.cases[0].scores["my_scorer"] == 0.75

    def test_evaluate_scorer_returns_list(self):
        def multi_scorer(input_val, output, expected):
            return [EvalScore(name="a", value=0.9), EvalScore(name="b", value=0.8)]

        result = evaluate(
            name="list-eval", task=lambda x: x, data=[{"input": "q1"}], scores=[multi_scorer]
        )
        assert result.cases[0].scores == {"a": 0.9, "b": 0.8}

    def test_evaluate_case_id_from_data(self, events):
        evaluate(
            name="cid-eval",
            task=lambda x: x,
            data=[{"input": "q1", "case_id": "my_custom_id"}],
            scores=[lambda i, o, e: 1.0],
        )
        assert events(EVALUATION)[0].log_record.attributes["test.case.id"] == "my_custom_id"

    def test_evaluate_prints_summary_to_stdout(self, capsys):
        evaluate(name="print-eval", task=lambda x: x, data=[{"input": "q1"}], scores=[])
        assert "BENCHMARK: print-eval" in capsys.readouterr().out

    def test_ut_evl_031_evaluate_scorer_error_surfaces(self):
        def bad_scorer(input_val, output, expected):
            raise RuntimeError("scorer broke")

        result = evaluate(
            name="scorer-err", task=lambda x: x, data=[{"input": "q1"}], scores=[bad_scorer]
        )
        assert result.cases[0].status == "error"
        assert result.cases[0].scorer_errors is not None
        assert any("scorer broke" in e for e in result.cases[0].scorer_errors)

    def test_ut_evl_016_evaluate_emits_events_with_label_and_explanation(self, eval_events):
        def judge(input_val, output, expected):
            return EvalScore(name="relevance", value=0.7, label="relevant", explanation="ok")

        evaluate(
            name="evt-eval",
            task=lambda x: x,
            data=[{"input": "q1", "case_id": "c1", "case_name": "first"}],
            scores=[judge],
        )
        rec = eval_events()[0]
        a = rec.log_record.attributes
        assert a["gen_ai.evaluation.name"] == "relevance"
        assert a["gen_ai.evaluation.score.label"] == "relevant"
        assert a["gen_ai.evaluation.explanation"] == "ok"
        assert a["test.suite.name"] == "evt-eval"
        assert a["test.case.id"] == "c1"
        assert a["test.case.name"] == "first"
        assert a["opensearch.gen_ai.evaluation.evaluator.name"] == "judge"
        assert rec.instrumentation_scope.name == SDK_SCOPE

    def test_ut_evl_022_evaluate_scorer_error_emits_error_event(self, eval_events):
        def bad_scorer(input_val, output, expected):
            raise RuntimeError("scorer broke")

        evaluate(name="err-evt", task=lambda x: x, data=[{"input": "q1"}], scores=[bad_scorer])
        a = eval_events()[0].log_record.attributes
        assert a["gen_ai.evaluation.name"] == "bad_scorer"
        assert a["error.type"] == "RuntimeError"
        assert "gen_ai.evaluation.score.value" not in a

    def test_evaluate_accepts_generator(self):
        def gen():
            yield {"input": "q1"}
            yield {"input": "q2"}

        result = evaluate(name="gen-eval", task=lambda x: x, data=gen(), scores=[])
        assert result.summary.total_cases == 2

    def test_ut_evl_017_evaluate_metadata_on_score_events(self, events):
        evaluate(
            name="res-meta-eval",
            task=lambda x: x,
            data=[{"input": "q1"}, {"input": "q2"}],
            scores=[lambda i, o, e: EvalScore(name="a", value=1.0, metadata={"m": "score"})],
            metadata={"test.suite.name": "oops", "model": "gpt-4", "m": "run"},
        )
        recs = events(EVALUATION)
        assert len(recs) == 2
        for r in recs:
            a = r.log_record.attributes
            assert a["test.suite.name"] == "res-meta-eval"
            assert a["model"] == "gpt-4"
            assert a["m"] == "score"

    def test_record_io_removed(self):
        with pytest.raises(TypeError):
            evaluate(name="io", task=lambda x: x, data=[], scores=[], record_io=True)


# ---------------------------------------------------------------------------
# Offline runs: agent trace + score events
# ---------------------------------------------------------------------------

GROUPING = ("test.suite.name", "test.suite.run.id", "test.case.id", "test.case.name")


def _harness_spans(exporter):
    return [
        s
        for s in exporter.get_finished_spans()
        if s.name.startswith("test_suite_run ")
        or s.name.startswith("test_case ")
        or s.name.startswith("evaluation ")
    ]


def _traced_agent():
    from opensearch_genai_observability_sdk_py import observe

    @observe(name="agent")
    def agent(x):
        return _tool(x)

    @observe(name="tool")
    def _tool(x):
        if x == "boom":
            raise ValueError("task broke")
        return f"answer: {x}"

    return agent


def _spans_named(exporter, name):
    return [s for s in exporter.get_finished_spans() if s.name == name]


class TestEvaluateEvents:
    def test_ut_evl_015_no_harness_spans(self, exporter):
        evaluate(
            name="no-harness",
            task=_traced_agent(),
            data=[{"input": "q1"}, {"input": "q2"}],
            scores=[lambda i, o, e: 1.0],
        )
        assert _harness_spans(exporter) == []
        agents = _spans_named(exporter, "agent")
        assert len(agents) == 2
        assert all(a.parent is None for a in agents)
        # Each case's agent run is its own trace
        assert agents[0].context.trace_id != agents[1].context.trace_id

    def test_ut_evl_003_root_span_stamped_children_not(self, exporter):
        result = evaluate(
            name="stamp",
            task=_traced_agent(),
            data=[{"input": "q1", "case_id": "c1", "case_name": "first"}],
            scores=[],
        )
        root = _spans_named(exporter, "agent")[0]
        child = _spans_named(exporter, "tool")[0]
        assert root.attributes["test.suite.name"] == "stamp"
        assert root.attributes["test.suite.run.id"] == result.summary.run_id
        assert root.attributes["test.case.id"] == "c1"
        assert root.attributes["test.case.name"] == "first"
        assert child.parent.span_id == root.context.span_id
        assert not [k for k in child.attributes if k.startswith("test.")]

    def test_case_name_omitted_when_absent(self, exporter, events):
        evaluate(
            name="no-name",
            task=_traced_agent(),
            data=[{"input": "q1"}],
            scores=[lambda i, o, e: 1.0],
        )
        root = _spans_named(exporter, "agent")[0]
        assert "test.case.name" not in root.attributes
        assert "test.case.name" not in events(EVALUATION)[0].log_record.attributes

    def test_ut_evl_004_events_parented_to_agent_root(self, exporter, events):
        def judge(i, o, e):
            return EvalScore(name="relevance", value=0.7, label="relevant", explanation="ok")

        result = evaluate(
            name="parent",
            task=_traced_agent(),
            data=[{"input": "q1", "case_id": "c1", "case_name": "first"}],
            scores=[judge],
        )
        root = _spans_named(exporter, "agent")[0]
        score_rec = events(EVALUATION)[0]
        assert score_rec.log_record.trace_id == root.context.trace_id
        assert score_rec.log_record.span_id == root.context.span_id
        a = score_rec.log_record.attributes
        for key in GROUPING:
            assert a[key] == root.attributes[key]
        assert a["opensearch.gen_ai.evaluation.level"] == "span"
        assert a["gen_ai.evaluation.score.label"] == "relevant"
        assert score_rec.instrumentation_scope.name == SDK_SCOPE
        case = result.cases[0]
        assert case.trace_id == format(root.context.trace_id, "032x")
        assert case.span_id == format(root.context.span_id, "016x")

    def test_score_event_shape(self, events, log_exporter):
        evaluate(
            name="shape",
            task=_traced_agent(),
            data=[{"input": "q1", "case_id": "c1"}],
            scores=[lambda i, o, e: 1.0],
            metadata={"model": "gpt-4", "test.suite.name": "oops"},
        )
        _assert_only_evaluation_events(log_exporter)
        rec = events(EVALUATION)[0]
        lr = rec.log_record
        a = lr.attributes
        assert a["test.suite.name"] == "shape"
        assert a["test.case.id"] == "c1"
        assert "error.type" not in a
        assert a["model"] == "gpt-4"
        assert not [k for k in a if "input" in k or "output" in k]
        assert lr.timestamp is not None
        assert lr.severity_number.value == 9
        assert rec.instrumentation_scope.name == "opensearch-genai-observability-sdk-py"

    def test_ut_evl_023_crashed_case_emits_error_result_per_scorer(self, exporter, events):
        @scorer(name="answer_quality", threshold=4, evaluator="judge", evaluator_type="llm_judge")
        def quality(i, o, e):
            return 5.0

        def exact(i, o, e):
            return 1.0

        result = evaluate(
            name="crash",
            task=_traced_agent(),
            data=[{"input": "boom", "case_id": "bad"}, {"input": "q2", "case_id": "good"}],
            scores=[quality, exact, lambda i, o, e: 1.0],
            metadata={"model": "gpt-4"},
        )
        assert [c.case_id for c in result.cases] == ["bad", "good"]
        bad_case = result.cases[0]
        assert bad_case.error == "task broke"
        assert bad_case.status == "error"
        assert bad_case.error_type == "ValueError"
        assert bad_case.scores == {}
        assert result.cases[1].status == "pass"

        bad_root = next(
            s for s in _spans_named(exporter, "agent") if s.attributes["test.case.id"] == "bad"
        )
        bad = [
            r.log_record
            for r in events(EVALUATION)
            if r.log_record.attributes["test.case.id"] == "bad"
        ]
        assert sorted(lr.attributes["gen_ai.evaluation.name"] for lr in bad) == [
            "answer_quality",
            "exact",
            "score",
        ]
        for lr in bad:
            a = lr.attributes
            assert a["error.type"] == "ValueError"
            assert "gen_ai.evaluation.score.value" not in a
            assert LABEL not in a
            assert "gen_ai.evaluation.explanation" not in a
            assert a["model"] == "gpt-4"
            assert a["test.suite.name"] == "crash"
            # Still parented to the crashed agent run's root span
            assert lr.trace_id == bad_root.context.trace_id
            assert lr.span_id == bad_root.context.span_id
        by_name = {lr.attributes["gen_ai.evaluation.name"]: lr.attributes for lr in bad}
        assert by_name["answer_quality"]["opensearch.gen_ai.evaluation.evaluator.name"] == "judge"
        assert (
            by_name["answer_quality"]["opensearch.gen_ai.evaluation.evaluator.type"] == "llm_judge"
        )
        assert by_name["answer_quality"][THRESHOLD] == 4.0
        assert by_name["exact"]["opensearch.gen_ai.evaluation.evaluator.name"] == "exact"
        assert "opensearch.gen_ai.evaluation.evaluator.name" not in by_name["score"]
        good = [r for r in events(EVALUATION) if r.log_record.attributes["test.case.id"] == "good"]
        assert len(good) == 3
        assert all("error.type" not in r.log_record.attributes for r in good)

    def test_crashed_untraced_case_has_no_trace_context(self, events):
        def boom(x):
            raise KeyError("x")

        evaluate(name="crash2", task=boom, data=[{"input": "q"}], scores=[lambda i, o, e: 1.0])
        lr = events(EVALUATION)[0].log_record
        assert lr.trace_id == 0 and lr.span_id == 0
        assert lr.attributes["error.type"] == "KeyError"

    def test_scorer_error_marks_case_error(self, events):
        def bad_scorer(i, o, e):
            raise RuntimeError("scorer broke")

        result = evaluate(
            name="scorer-err-evt",
            task=_traced_agent(),
            data=[{"input": "q1"}],
            scores=[lambda i, o, e: 1.0, bad_scorer],
        )
        assert result.cases[0].status == "error"
        assert result.cases[0].error_type == "RuntimeError"
        assert result.cases[0].scorer_errors
        failed = [
            r.log_record.attributes
            for r in events(EVALUATION)
            if r.log_record.attributes["gen_ai.evaluation.name"] == "bad_scorer"
        ]
        assert failed[0]["error.type"] == "RuntimeError"
        # The exception message is not exported: it can carry URLs, keys or bodies.
        assert "gen_ai.evaluation.explanation" not in failed[0]
        assert not any("scorer broke" in str(v) for v in failed[0].values())
        assert any("scorer broke" in e for e in result.cases[0].scorer_errors)
        assert result.summary.error_count == 1

    def test_ut_evl_024_untraced_task_events_without_trace_context(self, exporter, events):
        result = evaluate(
            name="untraced",
            task=lambda x: x,
            data=[{"input": "q1", "case_id": "c1"}],
            scores=[lambda i, o, e: 1.0],
        )
        assert exporter.get_finished_spans() == ()
        score_lr = events(EVALUATION)[0].log_record
        assert score_lr.trace_id == 0 and score_lr.span_id == 0
        assert score_lr.attributes["test.case.id"] == "c1"
        assert score_lr.attributes["test.suite.name"] == "untraced"
        assert "opensearch.gen_ai.evaluation.level" not in score_lr.attributes
        assert result.cases[0].trace_id is None

    def test_untraced_task_ignores_ambient_span(self, events):
        tracer = trace.get_tracer("test")
        with tracer.start_as_current_span("outer"):
            evaluate(
                name="ambient", task=lambda x: x, data=[{"input": "q1"}], scores=[lambda i, o, e: 1]
            )
        lr = events(EVALUATION)[0].log_record
        assert lr.trace_id == 0 and lr.span_id == 0

    def test_ut_evl_005_agent_run_is_own_trace_inside_active_span(self, exporter):
        tracer = trace.get_tracer("test")
        with tracer.start_as_current_span("outer") as outer:
            evaluate(name="nested", task=_traced_agent(), data=[{"input": "q1"}], scores=[])
        agent = _spans_named(exporter, "agent")[0]
        assert agent.parent is None
        assert agent.context.trace_id != outer.get_span_context().trace_id
        assert agent.attributes["test.suite.name"] == "nested"

    def test_summary_counts(self, log_exporter):
        def scorer_fn(i, o, e):
            if i == "q3":
                raise RuntimeError("nope")
            return 1.0

        result = evaluate(
            name="counts",
            task=_traced_agent(),
            data=[{"input": "q1"}, {"input": "boom"}, {"input": "q3"}, {"input": "q4"}],
            scores=[scorer_fn],
        )
        s = result.summary
        assert (s.total_cases, s.pass_count, s.fail_count, s.error_count) == (4, 0, 0, 2)
        assert s.scored_count == 2
        assert [c.status for c in result.cases] == ["scored", "error", "error", "scored"]
        # One evaluation result per case (the scorer), nothing else.
        assert len(log_exporter.get_finished_logs()) == 4
        _assert_only_evaluation_events(log_exporter)

    def test_ut_evl_025_spans_outside_evaluate_not_stamped(self, exporter):
        evaluate(name="before", task=_traced_agent(), data=[{"input": "q1"}], scores=[])
        exporter.clear()
        _traced_agent()("q2")
        agent = _spans_named(exporter, "agent")[0]
        assert not [k for k in agent.attributes if k.startswith("test.")]

    def test_online_score_unaffected(self, exporter, log_exporter, events):
        from opensearch_genai_observability_sdk_py import score

        evaluate(name="warmup", task=_traced_agent(), data=[{"input": "q1"}], scores=[])
        exporter.clear()
        log_exporter.clear()
        tracer = trace.get_tracer("test")
        with tracer.start_as_current_span("chat") as span:
            score("relevance", 0.9)
        lr = events(EVALUATION)[-1].log_record
        assert lr.span_id == span.get_span_context().span_id
        assert not [k for k in lr.attributes if k.startswith("test.")]
        assert not [k for k in exporter.get_finished_spans()[0].attributes if k.startswith("test.")]
        assert len(log_exporter.get_finished_logs()) == 1


class TestBenchmarkEvents:
    def test_ut_ben_033_no_spans(self, exporter):
        with Benchmark(name="b-no-spans") as b:
            b.log(input="q1", scores={"a": 1.0})
        assert exporter.get_finished_spans() == ()

    def test_ut_ben_032_score_events_without_link(self, events, log_exporter):
        with Benchmark(name="b-evt", metadata={"model": "gpt-4"}) as b:
            b.log(
                input="q1",
                output="a1",
                expected="e1",
                case_id="c1",
                case_name="one",
                scores={"accuracy": 0.9},
                metadata={"split": "dev"},
            )
        _assert_only_evaluation_events(log_exporter)
        lr = events(EVALUATION)[0].log_record
        assert lr.trace_id == 0 and lr.span_id == 0
        a = lr.attributes
        assert a["test.suite.run.id"] == b.run_id
        assert a["test.case.id"] == "c1"
        assert a["test.case.name"] == "one"
        assert a["model"] == "gpt-4"
        assert a["split"] == "dev"

    def test_events_parented_to_linked_span(self, events):
        with Benchmark(name="b-link") as b:
            b.log(input="q1", scores={"a": 1.0}, trace_id=TRACE_ID, span_id=SPAN_ID)
        lr = events(EVALUATION)[0].log_record
        assert format(lr.trace_id, "032x") == TRACE_ID
        assert format(lr.span_id, "016x") == SPAN_ID

    def test_local_statuses(self, log_exporter):
        b = Benchmark(name="b-status")
        b.log(input="q1", scores={"a": 1.0})
        b.log(input="q2", status="fail")
        b.log(input="q3", error="boom", error_type="TimeoutError")
        summary = b.close()
        assert [c.status for c in b._cases] == ["scored", "fail", "error"]
        assert b._cases[2].error_type == "TimeoutError"
        assert (summary.pass_count, summary.fail_count, summary.error_count) == (0, 1, 1)
        assert summary.scored_count == 1
        _assert_only_evaluation_events(log_exporter)

    def test_ut_ben_003_invalid_status_raises(self):
        with Benchmark(name="b-bad-status") as b:
            with pytest.raises(ValueError, match="status must be one of"):
                b.log(input="q1", status="skipped")


# ---------------------------------------------------------------------------
# Declared scorer rules and verdicts
# ---------------------------------------------------------------------------

LABEL = "gen_ai.evaluation.score.label"
THRESHOLD = "opensearch.gen_ai.evaluation.score.threshold"


def _grades(events):
    return {r.log_record.attributes["gen_ai.evaluation.name"]: r for r in events(EVALUATION)}


class TestScorerDecorator:
    def test_bare_decorator_keeps_function(self):
        @scorer
        def exact(i, o, e):
            return 1.0

        assert exact.__name__ == "exact"
        assert exact("q", "a", None) == 1.0
        assert exact.scorer_spec.name is None

    def test_ut_evl_026_threshold_defaults_direction_maximize(self):
        @scorer(threshold=4)
        def q(i, o, e):
            return 4.0

        assert q.scorer_spec.direction == "maximize"

    def test_invalid_direction_raises(self):
        with pytest.raises(ValueError):
            scorer(direction="up")

    def test_invalid_evaluator_type_raises(self):
        with pytest.raises(ValueError):
            scorer(evaluator_type="robot")

    def test_non_numeric_threshold_raises(self):
        with pytest.raises(TypeError):
            scorer(threshold="4")

    def test_ut_evl_006_float_result_uses_declared_name_and_rule(self, events):
        @scorer(
            name="answer_quality",
            threshold=4,
            score_min=1,
            score_max=5,
            evaluator="quality_judge",
            evaluator_type="llm_judge",
        )
        def quality(i, o, e):
            return 3.0

        result = evaluate(name="decl", task=lambda x: x, data=[{"input": "q"}], scores=[quality])
        rec = _grades(events)["answer_quality"]
        a = rec.log_record.attributes
        assert a["gen_ai.evaluation.score.value"] == 3.0
        assert a[THRESHOLD] == 4.0
        assert a["opensearch.gen_ai.evaluation.score.direction"] == "maximize"
        assert a["opensearch.gen_ai.evaluation.score.min"] == 1.0
        assert a["opensearch.gen_ai.evaluation.score.max"] == 5.0
        assert a["opensearch.gen_ai.evaluation.evaluator.name"] == "quality_judge"
        assert a["opensearch.gen_ai.evaluation.evaluator.type"] == "llm_judge"
        assert a[LABEL] == "fail"
        assert rec.instrumentation_scope.name == SDK_SCOPE
        assert result.cases[0].scores == {"answer_quality": 3.0}
        assert result.cases[0].verdicts == {"answer_quality": "fail"}

    def test_ut_evl_038_eval_score_fields_override_declaration(self, events):
        @scorer(name="latency_budget", direction="minimize", threshold=12)
        def latency(i, o, e):
            return EvalScore(name="latency_budget", value=13.0, threshold=15)

        evaluate(name="override", task=lambda x: x, data=[{"input": "q"}], scores=[latency])
        a = _grades(events)["latency_budget"].log_record.attributes
        assert a[THRESHOLD] == 15.0
        assert a["opensearch.gen_ai.evaluation.score.direction"] == "minimize"
        assert a[LABEL] == "pass"

    def test_ut_evl_027_passed_and_label_propagate(self, events):
        def checks(i, o, e):
            return [
                EvalScore(name="a", value=0.5, passed=True),
                EvalScore(name="b", value=0.5, label="fail"),
                EvalScore(name="c", value=None, label="pass"),
                EvalScore(name="d", value=0.5, label="pass", passed=False),
            ]

        result = evaluate(name="explicit", task=lambda x: x, data=[{"input": "q"}], scores=[checks])
        grades = _grades(events)
        assert grades["a"].log_record.attributes[LABEL] == "pass"
        assert grades["b"].log_record.attributes[LABEL] == "fail"
        assert grades["c"].log_record.attributes[LABEL] == "pass"
        assert "gen_ai.evaluation.score.value" not in grades["c"].log_record.attributes
        assert grades["d"].log_record.attributes[LABEL] == "pass"  # label wins
        assert result.cases[0].scores == {"a": 0.5, "b": 0.5, "d": 0.5}

    def test_ut_evl_007_bool_result_is_a_verdict(self, events):
        @scorer(name="tool_selection")
        def tools_ok(i, o, e):
            return False

        evaluate(name="bool", task=lambda x: x, data=[{"input": "q"}], scores=[tools_ok])
        a = _grades(events)["tool_selection"].log_record.attributes
        assert a["gen_ai.evaluation.score.value"] == 0.0
        assert a[LABEL] == "fail"


class TestCaseStatusFromVerdicts:
    def test_ut_ben_002_no_rules_case_is_scored(self, events):
        """No verdict: neither passed nor failed, as in OpenSearch Dashboards (#52)."""
        result = evaluate(
            name="no-rules", task=lambda x: x, data=[{"input": "q"}], scores=[lambda i, o, e: 0.0]
        )
        assert result.cases[0].status == "scored"
        assert result.summary.pass_count == 0
        assert result.summary.scored_count == 1
        assert result.cases[0].verdicts is None
        assert LABEL not in events(EVALUATION)[0].log_record.attributes

    def test_fail_verdict_fails_case(self, events):
        @scorer(name="answer_quality", threshold=4)
        def quality(i, o, e):
            return 5.0 if i == "good" else 2.0

        result = evaluate(
            name="verdicts",
            task=lambda x: x,
            data=[{"input": "good", "case_id": "g"}, {"input": "bad", "case_id": "b"}],
            scores=[quality],
        )
        assert [c.status for c in result.cases] == ["pass", "fail"]
        assert (result.summary.pass_count, result.summary.fail_count) == (1, 1)
        assert result.summary.error_count == 0

    def test_error_beats_fail_verdict(self, events):
        def bad(i, o, e):
            raise RuntimeError("judge down")

        result = evaluate(
            name="err-first",
            task=lambda x: x,
            data=[{"input": "q"}],
            scores=[lambda i, o, e: EvalScore(name="x", value=0.0, passed=False), bad],
        )
        assert result.cases[0].status == "error"


class TestScorerErrorGradeName:
    def test_ut_evl_028_error_grade_uses_declared_name(self, events):
        @scorer(name="answer_quality", threshold=4, score_min=1, score_max=5)
        def quality(i, o, e):
            raise RuntimeError("judge down")

        evaluate(name="err-name", task=lambda x: x, data=[{"input": "q"}], scores=[quality])
        grades = _grades(events)
        assert list(grades) == ["answer_quality"]
        a = grades["answer_quality"].log_record.attributes
        assert a["error.type"] == "RuntimeError"
        assert a[THRESHOLD] == 4.0
        assert LABEL not in a
        assert "gen_ai.evaluation.score.value" not in a
        # The evaluator identity stays the function unless declared.
        assert a["opensearch.gen_ai.evaluation.evaluator.name"] == "quality"

    def test_error_grade_falls_back_to_function_name(self, events):
        def quality(i, o, e):
            raise RuntimeError("judge down")

        evaluate(name="err-fn", task=lambda x: x, data=[{"input": "q"}], scores=[quality])
        assert list(_grades(events)) == ["quality"]


JUDGE_LABEL = "opensearch.gen_ai.evaluation.judge_label"


class TestLabelVerdictRule:
    """The stored label always agrees with TestCaseResult.status."""

    def _log(self, *scores):
        with Benchmark(name="label-rule") as b:
            b.log(input="q", case_id="c", scores=list(scores))
        return b._cases[0]

    def test_judge_label_with_failing_passed(self, events):
        case = self._log(EvalScore(name="rel", value=0.4, label="relevant", passed=False))
        a = _grades(events)["rel"].log_record.attributes
        assert (a[LABEL], a[JUDGE_LABEL]) == ("fail", "relevant")
        assert case.status == "fail" and case.verdicts == {"rel": "fail"}

    def test_judge_label_with_failing_threshold(self, events):
        case = self._log(EvalScore(name="q", value=2.0, label="partially_correct", threshold=4))
        a = _grades(events)["q"].log_record.attributes
        assert (a[LABEL], a[JUDGE_LABEL]) == ("fail", "partially_correct")
        assert case.status == "fail"

    def test_ut_evl_029_uppercase_verdict_label_stored_lowercase(self, events):
        case = self._log(EvalScore(name="ok", value=1.0, label="PASS"))
        a = _grades(events)["ok"].log_record.attributes
        assert a[LABEL] == "pass"
        assert JUDGE_LABEL not in a
        assert case.status == "pass"

    def test_conflicting_verdicts_warn_and_label_wins(self, events, caplog):
        case = self._log(EvalScore(name="x", value=0.0, label="pass", passed=False, threshold=1))
        a = _grades(events)["x"].log_record.attributes
        assert a[LABEL] == "pass"
        assert case.status == "pass"
        assert "conflicts with passed (fail), threshold (fail)" in caplog.text

    def test_evaluate_status_matches_stored_label(self, events):
        @scorer(name="rel", threshold=0.5)
        def rel(i, o, e):
            return EvalScore(name="rel", value=0.2, label="relevant")

        result = evaluate(name="lr", task=lambda x: x, data=[{"input": "q"}], scores=[rel])
        a = _grades(events)["rel"].log_record.attributes
        assert a[LABEL] == "fail" == result.cases[0].verdicts["rel"]
        assert result.cases[0].status == "fail"


class TestBenchmarkVerdicts:
    def test_ut_ben_044_eval_score_list_with_verdicts(self, events):
        with Benchmark(name="bench-verdicts") as b:
            b.log(
                input="q",
                case_id="c1",
                scores=[
                    EvalScore(
                        name="answer_quality", value=3.0, threshold=4, score_min=1, score_max=5
                    ),
                    EvalScore(name="tool_selection", value=1.0, label="pass"),
                ],
            )
        grades = _grades(events)
        quality = grades["answer_quality"].log_record.attributes
        assert quality[LABEL] == "fail"
        assert quality["opensearch.gen_ai.evaluation.score.max"] == 5.0
        assert grades["tool_selection"].log_record.attributes[LABEL] == "pass"
        assert b._cases[0].status == "fail"

    def test_ut_ben_045_dict_scores_unchanged(self, events):
        with Benchmark(name="bench-dict") as b:
            b.log(input="q", scores={"accuracy": 0.0})
        assert b._cases[0].status == "scored"
        assert LABEL not in events(EVALUATION)[0].log_record.attributes

    def test_explicit_status_wins(self, events):
        with Benchmark(name="bench-status") as b:
            b.log(input="q", scores=[EvalScore(name="x", value=0.0, passed=False)], status="pass")
        assert b._cases[0].status == "pass"


# ---------------------------------------------------------------------------
# Expected output on evaluation events
# ---------------------------------------------------------------------------

EXPECTED = "opensearch.test.case.expected"
EXPECTED_TRUNCATED = "opensearch.test.case.expected_truncated"


class TestExpectedOutput:
    def test_ut_ben_046_string_on_every_result_of_the_case(self, events):
        with Benchmark(name="exp-str") as b:
            b.log(input="q", expected="Paris", scores={"a": 1.0, "b": 0.5})
        records = events(EVALUATION)
        assert len(records) == 2
        for r in records:
            assert r.log_record.attributes[EXPECTED] == "Paris"
            assert EXPECTED_TRUNCATED not in r.log_record.attributes

    def test_dict_is_json_encoded(self, events):
        def exact(input_val, output, expected):
            return 1.0

        evaluate(
            name="exp-dict",
            task=lambda x: x,
            data=[{"input": "q", "expected": {"city": "Paris", "n": 1}}],
            scores=[exact],
        )
        a = events(EVALUATION)[0].log_record.attributes
        assert a[EXPECTED] == '{"city":"Paris","n":1}'
        assert EXPECTED_TRUNCATED not in a

    def test_ut_ben_019_truncated_at_8192(self, events):
        with Benchmark(name="exp-long") as b:
            b.log(input="q", expected="x" * 40000, scores={"a": 1.0})
        a = events(EVALUATION)[0].log_record.attributes
        assert a[EXPECTED] == "x" * 8192
        assert a[EXPECTED_TRUNCATED] is True

    def test_exactly_8192_not_truncated(self, events):
        with Benchmark(name="exp-edge") as b:
            b.log(input="q", expected="y" * 8192, scores={"a": 1.0})
        a = events(EVALUATION)[0].log_record.attributes
        assert a[EXPECTED] == "y" * 8192
        assert EXPECTED_TRUNCATED not in a

    def test_old_4096_cap_no_longer_truncates(self, events):
        with Benchmark(name="exp-mid") as b:
            b.log(input="q", expected="z" * 5000, scores={"a": 1.0})
        a = events(EVALUATION)[0].log_record.attributes
        assert a[EXPECTED] == "z" * 5000
        assert EXPECTED_TRUNCATED not in a

    def test_absent_when_no_expected(self, events):
        def exact(input_val, output, expected):
            return 1.0

        with Benchmark(name="exp-none") as b:
            b.log(input="q", scores={"a": 1.0})
        evaluate(name="exp-none-eval", task=lambda x: x, data=[{"input": "q"}], scores=[exact])
        records = events(EVALUATION)
        assert len(records) == 2
        for r in records:
            assert EXPECTED not in r.log_record.attributes
            assert EXPECTED_TRUNCATED not in r.log_record.attributes

    def test_metadata_cannot_set_expected(self, events):
        with Benchmark(name="exp-meta", metadata={EXPECTED: "run"}) as b:
            b.log(
                input="q",
                metadata={EXPECTED_TRUNCATED: True},
                scores=[EvalScore(name="a", value=1.0, metadata={EXPECTED: "score"})],
            )
        a = events(EVALUATION)[0].log_record.attributes
        assert EXPECTED not in a
        assert EXPECTED_TRUNCATED not in a

    def test_ut_ben_047_on_error_results_and_not_on_root_span(self, exporter, events):
        tracer = trace.get_tracer("test")

        def crashing(x):
            with tracer.start_as_current_span("invoke_agent"):
                raise RuntimeError("boom")

        def exact(input_val, output, expected):
            return 1.0

        evaluate(
            name="exp-crash",
            task=crashing,
            data=[{"input": "q", "expected": "A"}],
            scores=[exact],
        )
        a = events(EVALUATION)[0].log_record.attributes
        assert a["error.type"] == "RuntimeError"
        assert a[EXPECTED] == "A"
        root = [s for s in exporter.get_finished_spans() if s.name == "invoke_agent"][0]
        assert EXPECTED not in (root.attributes or {})


class TestRecordExpected:
    """``record_expected`` (default ``True``) controls the expected-output attributes."""

    @staticmethod
    def _seen(calls):
        def scorer_fn(input_val, output, expected):
            calls.append(expected)
            return 1.0

        return scorer_fn

    def test_default_on(self, events):
        with Benchmark(name="rec-default") as b:
            b.log(input="q", expected="x" * 40000, scores={"a": 1.0})
        evaluate(
            name="rec-default-eval",
            task=lambda x: x,
            data=[{"input": "q", "expected": "Paris"}],
            scores=[self._seen([])],
        )
        records = events(EVALUATION)
        assert records[0].log_record.attributes[EXPECTED_TRUNCATED] is True
        assert records[1].log_record.attributes[EXPECTED] == "Paris"

    def test_ut_ben_020_benchmark_off_writes_neither(self, events):
        with Benchmark(name="rec-off", record_expected=False) as b:
            b.log(input="q", expected="x" * 40000, scores={"a": 1.0, "b": 0.5})
            b.log(input="q2", expected="short", scores={"a": 1.0}, error_type="ValueError")
        records = events(EVALUATION)
        assert len(records) == 3
        for r in records:
            assert EXPECTED not in r.log_record.attributes
            assert EXPECTED_TRUNCATED not in r.log_record.attributes
        assert b._cases[0].expected == "x" * 40000

    def test_evaluate_off_writes_neither(self, events):
        calls: list = []

        def crashing(x):
            if x == "boom":
                raise RuntimeError("boom")
            return x

        result = evaluate(
            name="rec-off-eval",
            task=crashing,
            data=[
                {"input": "q", "expected": "y" * 5000},
                {"input": "boom", "expected": {"k": "v"}},
            ],
            scores=[self._seen(calls)],
            record_expected=False,
        )
        records = events(EVALUATION)
        assert len(records) == 2  # one score, one error result
        for r in records:
            assert EXPECTED not in r.log_record.attributes
            assert EXPECTED_TRUNCATED not in r.log_record.attributes
        # Scorers and the local result still get the expected value.
        assert calls == ["y" * 5000]
        assert [c.expected for c in result.cases] == ["y" * 5000, {"k": "v"}]


class TestJudgeTraceIdFromEvalScore:
    JUDGE = "opensearch.gen_ai.evaluation.judge.trace_id"

    def test_benchmark_log(self, events):
        with Benchmark(name="judge-log") as b:
            b.log(input="q", scores=[EvalScore(name="a", value=1.0, judge_trace_id="ab" * 16)])
        assert events(EVALUATION)[0].log_record.attributes[self.JUDGE] == "ab" * 16

    def test_ut_evl_032_evaluate_scorer(self, events):
        def judge(input_val, output, expected):
            return EvalScore(name="q", value=0.9, judge_trace_id="cd" * 16)

        evaluate(name="judge-eval", task=lambda x: x, data=[{"input": "q"}], scores=[judge])
        assert events(EVALUATION)[0].log_record.attributes[self.JUDGE] == "cd" * 16

    def test_absent_by_default(self, events):
        with Benchmark(name="judge-none") as b:
            b.log(input="q", scores={"a": 1.0})
        assert self.JUDGE not in events(EVALUATION)[0].log_record.attributes


class _RealLike:
    """Stand-in for numpy.float32: registered as numbers.Real, convertible to float."""

    def __init__(self, v):
        self.v = v

    def __float__(self):
        return float(self.v)


class _BoolLike:
    """Stand-in for numpy.bool_: truthy, not a bool and not a numbers.Real."""

    def __bool__(self):
        return True


numbers.Real.register(_RealLike)


class TestScorerReturnTypes:
    def _run(self, *scorers):
        return evaluate(name="ret", task=lambda x: x, data=[{"input": "q"}], scores=list(scorers))

    @pytest.mark.parametrize("value", [_RealLike(0.25), 3, 0.5])
    def test_real_numbers_are_scores(self, value, events):
        def s(i, o, e):
            return value

        result = self._run(s)
        a = _grades(events)["s"].log_record.attributes
        assert a["gen_ai.evaluation.score.value"] == float(value)
        assert type(result.cases[0].scores["s"]) is float
        assert result.cases[0].status == "scored"

    def test_eval_score_value_converted_to_float(self, events):
        result = self._run(lambda i, o, e: EvalScore(name="x", value=_RealLike(2)))
        assert type(result.cases[0].scores["x"]) is float
        assert _grades(events)["x"].log_record.attributes["gen_ai.evaluation.score.value"] == 2.0

    @pytest.mark.parametrize(
        "value",
        [
            _BoolLike(),
            Decimal("0.5"),
            None,
            {"score": 1.0},
            "0.9",
            [EvalScore(name="ok", value=1.0), 0.5],
            EvalScore(name="s", value="high"),
        ],
        ids=["bool-like", "decimal", "none", "dict", "str", "mixed-list", "str-value"],
    )
    def test_ut_evl_008_unsupported_returns_error_result(self, value, events, caplog):
        @scorer(name="s", threshold=0.5)
        def s(i, o, e):
            return value

        result = self._run(s)
        case = result.cases[0]
        grades = _grades(events)
        assert list(grades) == ["s"]
        a = grades["s"].log_record.attributes
        assert a["error.type"] == "TypeError"
        assert "gen_ai.evaluation.score.value" not in a
        assert LABEL not in a
        assert case.status == "error"
        assert case.error_type == "TypeError"
        assert case.scores == {}
        assert "Scorer s returned" in case.scorer_errors[0]
        assert "Scorer s returned" in caplog.text

    def test_ut_evl_034_an_async_scorer_is_awaited(self, events, recwarn):
        calls = []

        async def judge(i, o, e):
            calls.append(1)
            return 1.0

        result = self._run(judge)
        assert calls == [1]
        assert _grades(events)["judge"].log_record.attributes[
            "gen_ai.evaluation.score.value"
        ] == pytest.approx(1.0)
        assert result.cases[0].scores == {"judge": 1.0}
        assert not [w for w in recwarn if "never awaited" in str(w.message)]

    def test_ut_evl_034_an_async_scorer_behind_the_decorator_is_awaited(self, events):
        @scorer(name="quality")
        async def judge(i, o, e):
            return 1.0

        result = self._run(judge)
        assert "error.type" not in _grades(events)["quality"].log_record.attributes
        assert result.cases[0].scores == {"quality": 1.0}

    def test_ut_evl_034_a_coroutine_a_plain_scorer_returns_is_awaited(self, events, recwarn):
        async def judge():
            return 1.0

        def sync_wrapper(i, o, e):
            return judge()

        result = self._run(sync_wrapper)
        assert result.cases[0].scores == {"sync_wrapper": 1.0}
        assert result.cases[0].scorer_errors is None
        assert not [w for w in recwarn if "never awaited" in str(w.message)]

    def test_numpy_types(self, events):
        np = pytest.importorskip("numpy")

        def f32(i, o, e):
            return np.float32(0.5)

        def nb(i, o, e):
            return np.bool_(True)

        result = self._run(f32, nb)
        grades = _grades(events)
        assert grades["f32"].log_record.attributes["gen_ai.evaluation.score.value"] == 0.5
        assert grades["nb"].log_record.attributes["error.type"] == "TypeError"
        assert result.cases[0].status == "error"


# ---------------------------------------------------------------------------
# Run name / description and scorer judge context
# ---------------------------------------------------------------------------

RUN_NAME_KEY = "opensearch.test.suite.run.name"
RUN_DESC_KEY = "opensearch.test.suite.run.description"


class TestRunLabels:
    def test_evaluate_run_name_and_description(self, events):
        evaluate(
            "suite",
            task=lambda x: x,
            data=[{"input": "a"}, {"input": "b"}],
            scores=[lambda i, o, e: 1.0],
            run_name="v5 shorter prompt",
            run_description="Shorter system prompt",
        )
        recs = events(EVALUATION)
        assert len(recs) == 2
        for r in recs:
            a = r.log_record.attributes
            assert a[RUN_NAME_KEY] == "v5 shorter prompt"
            assert a[RUN_DESC_KEY] == "Shorter system prompt"
            assert a["test.suite.run.id"]

    def test_ut_evl_040_run_labels_on_events_not_on_agent_root_spans(self, events, exporter):
        evaluate(
            "suite",
            task=_traced_agent(),
            data=[{"input": "a"}],
            scores=[lambda i, o, e: 1.0],
            run_name="v5",
            run_description="d" * 1024,
        )
        (root,) = _spans_named(exporter, "agent")
        assert root.attributes["test.suite.name"] == "suite"  # still stamped with test.*
        assert RUN_NAME_KEY not in root.attributes
        assert RUN_DESC_KEY not in root.attributes
        a = events(EVALUATION)[0].log_record.attributes
        assert a[RUN_NAME_KEY] == "v5"
        assert len(a[RUN_DESC_KEY]) == 1024

    def test_evaluate_without_run_labels(self, events):
        evaluate("suite", task=lambda x: x, data=[{"input": "a"}], scores=[lambda i, o, e: 1.0])
        a = events(EVALUATION)[0].log_record.attributes
        assert RUN_NAME_KEY not in a
        assert RUN_DESC_KEY not in a

    def test_ut_ben_021_description_truncated_to_1024(self, events):
        evaluate(
            "suite",
            task=lambda x: x,
            data=[{"input": "a"}],
            scores=[lambda i, o, e: 1.0],
            run_description="d" * 2000,
        )
        a = events(EVALUATION)[0].log_record.attributes
        assert len(a[RUN_DESC_KEY]) == 1024

    def test_ut_ben_048_benchmark_run_name_and_description(self, events):
        with Benchmark(name="b", run_name="nightly", run_description="desc") as b:
            b.log(input="q", scores={"acc": 1.0})
        a = events(EVALUATION)[0].log_record.attributes
        assert a[RUN_NAME_KEY] == "nightly"
        assert a[RUN_DESC_KEY] == "desc"

    def test_ut_ben_049_metadata_cannot_set_run_labels(self, events):
        with Benchmark(name="b", run_name="real", metadata={RUN_NAME_KEY: "spoofed"}) as b:
            b.log(input="q", scores={"acc": 1.0}, metadata={RUN_DESC_KEY: "spoofed"})
        a = events(EVALUATION)[0].log_record.attributes
        assert a[RUN_NAME_KEY] == "real"
        assert RUN_DESC_KEY not in a


class TestRunLabelChecks:
    def test_ut_ben_022_blank_run_labels_are_left_out(self, events):
        with Benchmark(name="b", run_name="  ", run_description="\n") as b:
            b.log(input="q", scores={"x": 1.0})
        attrs = events("gen_ai.evaluation.result")[0].log_record.attributes
        assert RUN_NAME_KEY not in attrs
        assert "opensearch.test.suite.run.description" not in attrs

    @pytest.mark.parametrize("kwargs", [{"run_name": 5}, {"run_description": ["x"]}])
    def test_ut_ben_023_run_labels_must_be_strings(self, kwargs):
        name = next(iter(kwargs))
        with pytest.raises(ValueError, match=f"{name} must be a string"):
            Benchmark(name="b", **kwargs)
        with pytest.raises(ValueError, match=f"{name} must be a string"):
            evaluate(name="e", task=lambda q: q, data=[{"input": "q"}], scores=[], **kwargs)


class TestScorerJudgeContext:
    def _judge(self, **extra):
        @scorer(
            name="answer_quality",
            evaluator_type="llm_judge",
            description="Correct and grounded",
            judge_model="claude-haiku-4-5",
            judge_prompt_name="answer-quality",
            judge_prompt_version="v2",
            **extra,
        )
        def quality(i, o, e):
            return 4.0

        return quality

    def test_judge_context_on_events(self, events):
        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[self._judge()])
        a = events(EVALUATION)[0].log_record.attributes
        assert a["opensearch.gen_ai.evaluation.evaluator.description"] == "Correct and grounded"
        assert a["gen_ai.request.model"] == "claude-haiku-4-5"
        assert a["gen_ai.prompt.name"] == "answer-quality"
        assert a["gen_ai.prompt.version"] == "v2"
        assert "gen_ai.system_instructions" not in a

    def test_no_system_instructions_argument(self):
        # The full judge prompt goes on the judge's LLM span, not the events.
        with pytest.raises(TypeError):
            self._judge(judge_system_instructions="s")

    def test_ut_evl_037_judge_context_on_error_results(self, events):
        @scorer(name="q", judge_model="m1", description="d")
        def broken(i, o, e):
            raise RuntimeError("boom")

        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[broken])
        a = events(EVALUATION)[0].log_record.attributes
        assert a["error.type"] == "RuntimeError"
        assert a["gen_ai.request.model"] == "m1"
        assert a["opensearch.gen_ai.evaluation.evaluator.description"] == "d"

    def test_ut_evl_039_judge_context_only_on_the_scorers_own_evaluator(self, events):
        @scorer(name="mixed", evaluator="checks_x", description="checks X", judge_model="m1")
        def mixed(i, o, e):
            return [
                EvalScore(name="own", value=1.0),
                EvalScore(name="same", value=1.0, evaluator="checks_x"),
                EvalScore(name="faith", value=0.5, evaluator="deepeval.faithfulness"),
                EvalScore(
                    name="rel",
                    value=0.5,
                    evaluator="ragas.relevancy",
                    metadata={"gen_ai.request.model": "ragas-judge"},
                ),
            ]

        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[mixed])
        by_name = {
            r.log_record.attributes["gen_ai.evaluation.name"]: r.log_record.attributes
            for r in events(EVALUATION)
        }
        desc = "opensearch.gen_ai.evaluation.evaluator.description"
        for name in ("own", "same"):
            assert by_name[name]["gen_ai.request.model"] == "m1"
            assert by_name[name][desc] == "checks X"
        assert desc not in by_name["faith"]
        assert "gen_ai.request.model" not in by_name["faith"]
        assert by_name["rel"]["gen_ai.request.model"] == "ragas-judge"
        assert desc not in by_name["rel"]

    def test_rule_and_type_only_on_the_scorers_own_evaluator(self, events):
        @scorer(
            name="mixed",
            evaluator="checks_x",
            evaluator_type="llm_judge",
            threshold=0.7,
            score_min=0.0,
            score_max=1.0,
        )
        def mixed(i, o, e):
            return [
                EvalScore(name="own", value=0.8),
                EvalScore(name="faith", value=0.5, evaluator="deepeval.faithfulness"),
            ]

        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[mixed])
        by_name = {
            r.log_record.attributes["gen_ai.evaluation.name"]: r.log_record.attributes
            for r in events(EVALUATION)
        }
        thr = "opensearch.gen_ai.evaluation.score.threshold"
        etype = "opensearch.gen_ai.evaluation.evaluator.type"
        assert by_name["own"][thr] == 0.7
        assert by_name["own"][etype] == "llm_judge"
        assert by_name["own"]["gen_ai.evaluation.score.label"] == "pass"
        assert thr not in by_name["faith"]
        assert etype not in by_name["faith"]
        assert "opensearch.gen_ai.evaluation.score.max" not in by_name["faith"]
        assert "gen_ai.evaluation.score.label" not in by_name["faith"]

    def test_rule_applies_when_the_scorer_declares_no_evaluator(self, events):
        @scorer(name="rel", threshold=0.7)
        def rel(i, o, e):
            return EvalScore(name="rel", value=0.1)

        result = evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[rel])
        attrs = [r.log_record.attributes for r in events(EVALUATION)][0]
        assert attrs["opensearch.gen_ai.evaluation.score.threshold"] == 0.7
        assert attrs["gen_ai.evaluation.score.label"] == "fail"
        assert result.cases[0].status == "fail"

    def test_evaluator_description_is_capped(self, events):
        @scorer(name="d", description="x" * 5000)
        def d(i, o, e):
            return 1.0

        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[d])
        attrs = [r.log_record.attributes for r in events(EVALUATION)][0]
        assert len(attrs["opensearch.gen_ai.evaluation.evaluator.description"]) == 1024

    def _by_name(self, events):
        return {
            r.log_record.attributes["gen_ai.evaluation.name"]: r.log_record.attributes
            for r in events(EVALUATION)
        }

    def test_other_evaluators_keep_their_rule_without_declared_evaluator(self, events):
        @scorer(threshold=4, score_min=1, score_max=5, evaluator_type="llm_judge")
        def quality(i, o, e):
            return [
                EvalScore(name="quality", value=4.5),
                EvalScore(name="faith", value=0.9, evaluator="deepeval.faithfulness"),
            ]

        result = evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[quality])
        faith = self._by_name(events)["faith"]
        for key in ("threshold", "min", "max", "direction"):
            assert f"opensearch.gen_ai.evaluation.score.{key}" not in faith
        assert "opensearch.gen_ai.evaluation.evaluator.type" not in faith
        assert self._by_name(events)["quality"]["gen_ai.evaluation.score.label"] == "pass"
        assert result.cases[0].status == "pass"

    def test_other_evaluator_does_not_inherit_direction(self, events):
        @scorer(direction="minimize", threshold=12)
        def latency(i, o, e):
            return [
                EvalScore(name="latency", value=3.0),
                EvalScore(
                    name="faith", value=0.9, threshold=0.7, evaluator="deepeval.faithfulness"
                ),
            ]

        result = evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[latency])
        assert self._by_name(events)["faith"]["gen_ai.evaluation.score.label"] == "pass"
        assert result.cases[0].status == "pass"

    def test_spelling_out_the_default_evaluator_changes_nothing(self, events):
        def outputs(i, o, e):
            return [
                EvalScore(name="quality", value=4.5),
                EvalScore(name="faith", value=0.9, evaluator="deepeval.faithfulness"),
            ]

        implicit = scorer(threshold=4, score_max=5)(outputs)
        explicit = scorer(threshold=4, score_max=5, evaluator="outputs")(outputs)
        empty = scorer(threshold=4, score_max=5, evaluator="")(outputs)
        results = [
            evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[fn]).cases[0].status
            for fn in (implicit, explicit, empty)
        ]
        assert results == ["pass", "pass", "pass"]

    def test_score_named_like_the_scorer_with_another_evaluator_is_foreign(self, events):
        @scorer(name="rel", evaluator="rel", threshold=0.7)
        def rel(i, o, e):
            return EvalScore(name="rel", value=0.1, evaluator="my-judge")

        result = evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[rel])
        attrs = self._by_name(events)["rel"]
        assert "opensearch.gen_ai.evaluation.score.threshold" not in attrs
        assert "gen_ai.evaluation.score.label" not in attrs
        assert attrs["opensearch.gen_ai.evaluation.evaluator.name"] == "my-judge"
        assert result.cases[0].status == "scored"

    def test_non_string_description_is_text(self, events):
        @scorer(name="d", description=123)
        def d(i, o, e):
            return 1.0

        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[d])
        attrs = self._by_name(events)["d"]
        assert attrs["opensearch.gen_ai.evaluation.evaluator.description"] == "123"

    def test_judge_context_default_evaluator_is_function_name(self, events):
        @scorer(judge_model="m1")
        def judge_fn(i, o, e):
            return [
                EvalScore(name="a", value=1.0, evaluator="judge_fn"),
                EvalScore(name="b", value=1.0, evaluator="other"),
            ]

        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[judge_fn])
        models = {
            r.log_record.attributes["gen_ai.evaluation.name"]: r.log_record.attributes.get(
                "gen_ai.request.model"
            )
            for r in events(EVALUATION)
        }
        assert models == {"a": "m1", "b": None}

    def test_spec_holds_fields(self):
        q = self._judge()
        assert q.scorer_spec.description == "Correct and grounded"
        assert q.scorer_spec.judge_model == "claude-haiku-4-5"


class TestJudgeContextMetadata:
    """Judge context keys are not reserved on metadata; explicit judge arguments win."""

    JUDGE = {
        "gen_ai.request.model": "gpt-4o",
        "gen_ai.prompt.name": "faithfulness",
        "gen_ai.prompt.version": "v1",
    }

    def test_ut_ben_052_benchmark_metadata_sets_judge_context(self, events, caplog):
        with Benchmark(name="b", metadata=self.JUDGE) as b:
            b.log(input="q", scores={"faithfulness": 0.8})
        a = events(EVALUATION)[0].log_record.attributes
        for key, value in self.JUDGE.items():
            assert a[key] == value
        assert "reserved by the SDK" not in caplog.text

    def test_evalscore_metadata_sets_judge_context(self, events, caplog):
        with Benchmark(name="b") as b:
            b.log(input="q", scores=[EvalScore(name="f", value=0.8, metadata=self.JUDGE)])
        a = events(EVALUATION)[0].log_record.attributes
        assert a["gen_ai.request.model"] == "gpt-4o"
        assert "reserved by the SDK" not in caplog.text

    def test_evaluate_metadata_sets_judge_context(self, events):
        evaluate(
            "s",
            task=lambda x: x,
            data=[{"input": "a"}],
            scores=[lambda i, o, e: 1.0],
            metadata=self.JUDGE,
        )
        a = events(EVALUATION)[0].log_record.attributes
        assert a["gen_ai.prompt.name"] == "faithfulness"

    def test_scorer_judge_arguments_win_over_metadata(self, events):
        @scorer(name="q", judge_model="spec-model", judge_prompt_version="v9")
        def quality(i, o, e):
            return EvalScore(name="q", value=1.0, metadata={"gen_ai.request.model": "score-meta"})

        evaluate(
            "s", task=lambda x: x, data=[{"input": "a"}], scores=[quality], metadata=self.JUDGE
        )
        a = events(EVALUATION)[0].log_record.attributes
        assert a["gen_ai.request.model"] == "spec-model"
        assert a["gen_ai.prompt.version"] == "v9"
        assert a["gen_ai.prompt.name"] == "faithfulness"  # not declared: metadata stands

    def test_system_instructions_still_reserved(self, events, caplog):
        with Benchmark(name="b", metadata={"gen_ai.system_instructions": "prompt"}) as b:
            b.log(input="q", scores={"a": 1.0})
        assert "gen_ai.system_instructions" not in events(EVALUATION)[0].log_record.attributes
        assert "'gen_ai.system_instructions'" in caplog.text

    def test_ignored_key_warning_once_per_key_per_process(self, events, caplog):
        with Benchmark(name="b", metadata={"error.type": "X"}) as b:
            for i in range(3):
                b.log(
                    input=f"q{i}",
                    scores=[
                        EvalScore(name="a", value=1.0, metadata={"error.type": "Y"}),
                        EvalScore(name="b", value=1.0, metadata={"gen_ai.evaluation.name": "z"}),
                    ],
                )
        # Once per key and source: run metadata, then score metadata, over 3 cases.
        assert caplog.text.count("'error.type'") == 2
        assert caplog.text.count("'gen_ai.evaluation.name'") == 1
        assert len(events(EVALUATION)) == 6


class TestEvalScoreEvaluator:
    NAME = "opensearch.gen_ai.evaluation.evaluator.name"
    TYPE = "opensearch.gen_ai.evaluation.evaluator.type"

    def test_benchmark_evalscore_names_its_evaluator(self, events):
        with Benchmark(name="b") as b:
            b.log(
                input="q",
                scores=[
                    EvalScore(
                        name="answer_relevancy",
                        value=0.9,
                        evaluator="deepeval.answer_relevancy",
                        evaluator_type="llm_judge",
                    ),
                    EvalScore(name="exact", value=1.0),
                ],
            )
        named, plain = events(EVALUATION)
        assert named.log_record.attributes[self.NAME] == "deepeval.answer_relevancy"
        assert named.log_record.attributes[self.TYPE] == "llm_judge"
        # Unset: recorded as before (no evaluator attributes from Benchmark).
        assert self.NAME not in plain.log_record.attributes
        assert self.TYPE not in plain.log_record.attributes

    def test_benchmark_log_defaults_and_evalscore_wins(self, events):
        with Benchmark(name="b") as b:
            b.log(
                input="q",
                scores=[
                    EvalScore(name="a", value=1.0),
                    EvalScore(name="b", value=1.0, evaluator="own", evaluator_type="code"),
                ],
                evaluator="ragas",
                evaluator_type="llm_judge",
            )
            b.log(input="q2", scores={"c": 0.5}, evaluator="ragas")
        a, own, c = (r.log_record.attributes for r in events(EVALUATION))
        assert (a[self.NAME], a[self.TYPE]) == ("ragas", "llm_judge")
        assert (own[self.NAME], own[self.TYPE]) == ("own", "code")
        assert c[self.NAME] == "ragas"
        assert self.TYPE not in c

    def test_ut_ben_050_benchmark_error_results_keep_evaluator(self, events):
        with Benchmark(name="b") as b:
            b.log(
                input="q",
                scores=[EvalScore(name="a", value=None, evaluator="judge_x")],
                error_type="TimeoutError",
            )
        (r,) = events(EVALUATION)
        assert r.log_record.attributes["error.type"] == "TimeoutError"
        assert r.log_record.attributes[self.NAME] == "judge_x"

    def test_evaluate_evalscore_wins_over_scorer_declaration(self, events):
        @scorer(name="q", evaluator="declared", evaluator_type="code")
        def q(i, o, e):
            return [
                EvalScore(name="q", value=1.0),
                EvalScore(name="q2", value=1.0, evaluator="own", evaluator_type="llm_judge"),
            ]

        evaluate("s", task=lambda x: x, data=[{"input": "a"}], scores=[q])
        declared, own = (r.log_record.attributes for r in events(EVALUATION))
        assert (declared[self.NAME], declared[self.TYPE]) == ("declared", "code")
        assert (own[self.NAME], own[self.TYPE]) == ("own", "llm_judge")


class TestScorerOwnership:
    """A score is the scorer's own iff its evaluator is unset or the scorer's.

    No name rule: an explicit, different evaluator on a score always wins.
    """

    NAME = "opensearch.gen_ai.evaluation.evaluator.name"
    TYPE = "opensearch.gen_ai.evaluation.evaluator.type"
    DESC = "opensearch.gen_ai.evaluation.evaluator.description"
    DECLARED = (
        "opensearch.gen_ai.evaluation.score.threshold",
        "opensearch.gen_ai.evaluation.score.min",
        "opensearch.gen_ai.evaluation.score.max",
        "opensearch.gen_ai.evaluation.score.direction",
        "opensearch.gen_ai.evaluation.evaluator.type",
        "opensearch.gen_ai.evaluation.evaluator.description",
        "gen_ai.request.model",
        "gen_ai.prompt.name",
        "gen_ai.prompt.version",
    )

    def _by_name(self, events):
        return {
            r.log_record.attributes["gen_ai.evaluation.name"]: r.log_record.attributes
            for r in events(EVALUATION)
        }

    def _run(self, fn, cases=1):
        data = [{"input": f"q{i}"} for i in range(cases)]
        return evaluate("s", task=lambda x: x, data=data, scores=[fn])

    def test_name_collision_with_a_declared_evaluator(self, events):
        # A wrapper named like DeepEval's metric does not claim its result.
        @scorer(evaluator="wrapper", threshold=4, score_max=5)
        def faithfulness(i, o, e):
            return [
                EvalScore(name="quality", value=4.5, evaluator="wrapper"),
                EvalScore(name="faithfulness", value=0.9, evaluator="deepeval.faithfulness"),
            ]

        result = self._run(faithfulness)
        by_name = self._by_name(events)
        assert by_name["quality"]["gen_ai.evaluation.score.label"] == "pass"
        faith = by_name["faithfulness"]
        assert "opensearch.gen_ai.evaluation.score.threshold" not in faith
        assert "opensearch.gen_ai.evaluation.score.max" not in faith
        assert "gen_ai.evaluation.score.label" not in faith
        assert result.cases[0].status == "pass"

    def test_name_collision_without_a_declared_evaluator(self, events):
        @scorer(threshold=0.7)
        def faithfulness(i, o, e):
            return [
                EvalScore(name="quality", value=0.9),
                EvalScore(name="faithfulness", value=0.2, evaluator="deepeval.faithfulness"),
            ]

        result = self._run(faithfulness)
        faith = self._by_name(events)["faithfulness"]
        assert "opensearch.gen_ai.evaluation.score.threshold" not in faith
        assert faith[self.NAME] == "deepeval.faithfulness"
        assert result.cases[0].status == "pass"

    def test_unnamed_scorer_does_not_claim_by_name(self, events):
        # A lambda has no evaluator name: only results without one are its own.
        unnamed = scorer(name="score", threshold=0.7)(
            lambda i, o, e: EvalScore(name="score", value=0.2, evaluator="ragas")
        )

        result = self._run(unnamed)
        attrs = self._by_name(events)["score"]
        assert "opensearch.gen_ai.evaluation.score.threshold" not in attrs
        assert result.cases[0].status == "scored"

    def test_score_named_like_the_scorer_gets_no_declared_identity(self, events):
        @scorer(
            name="q",
            evaluator="declared",
            evaluator_type="code",
            judge_model="gpt-x",
            description="desc",
        )
        def q(i, o, e):
            return EvalScore(name="q", value=1.0, evaluator="actual")

        self._run(q)
        attrs = self._by_name(events)["q"]
        assert attrs[self.NAME] == "actual"
        assert self.TYPE not in attrs
        assert self.DESC not in attrs
        assert "gen_ai.request.model" not in attrs

    def test_foreign_result_gets_nothing_from_the_declaration(self, events):
        @scorer(
            name="judge",
            evaluator="judge",
            threshold=0.5,
            direction="minimize",
            score_min=0,
            score_max=1,
            evaluator_type="llm_judge",
            description="checks X",
            judge_model="m1",
            judge_prompt_name="p",
            judge_prompt_version="v1",
        )
        def judge(i, o, e):
            return [
                EvalScore(name="judge", value=0.1),
                EvalScore(name="faith", value=0.9, evaluator="deepeval.faithfulness"),
                EvalScore(name="judge", value=0.9, evaluator="ragas.relevancy"),
            ]

        self._run(judge)
        records = [r.log_record.attributes for r in events(EVALUATION)]
        own, faith, collided = records
        for key in self.DECLARED:
            assert key in own, key
            assert key not in faith, key
            assert key not in collided, key
        assert collided[self.NAME] == "ragas.relevancy"

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_evaluator_on_a_score_is_unset(self, events, blank):
        @scorer(name="rel", threshold=0.7, evaluator_type="llm_judge")
        def rel(i, o, e):
            return EvalScore(name="relevance", value=0.1, evaluator=blank)

        result = self._run(rel)
        attrs = self._by_name(events)["relevance"]
        assert attrs["opensearch.gen_ai.evaluation.score.threshold"] == 0.7
        assert attrs["gen_ai.evaluation.score.label"] == "fail"
        assert attrs[self.NAME] == "rel"
        assert attrs[self.TYPE] == "llm_judge"
        assert result.cases[0].status == "fail"

    def test_function_name_is_the_default_evaluator(self, events):
        @scorer(name="quality", threshold=0.7)
        def judge(i, o, e):
            return EvalScore(name="q2", value=0.1, evaluator="judge")

        result = self._run(judge)
        assert self._by_name(events)["q2"]["gen_ai.evaluation.score.label"] == "fail"
        assert result.cases[0].status == "fail"

    def test_ut_evl_010_warns_once_when_a_rule_reaches_no_result(self, events, caplog):
        @scorer(threshold=0.7)
        def deepeval_wrap(i, o, e):
            return [EvalScore(name="faithfulness", value=0.2, evaluator="deepeval.faithfulness")]

        result = self._run(deepeval_wrap, cases=2)
        self._run(deepeval_wrap)
        assert [c.status for c in result.cases] == ["scored", "scored"]
        assert caplog.text.count("applied to no result") == 1
        assert "'deepeval_wrap'" in caplog.text
        assert "every result it returned names another evaluator" in caplog.text

    def test_no_warning_without_a_declaration_or_with_an_own_result(self, events, caplog):
        @scorer(name="faithfulness", evaluator="wrapper")
        def no_rule(i, o, e):
            return [EvalScore(name="faithfulness", value=0.2, evaluator="deepeval.faithfulness")]

        @scorer(threshold=0.7)
        def mixed(i, o, e):
            return [
                EvalScore(name="own", value=0.9),
                EvalScore(name="faithfulness", value=0.2, evaluator="deepeval.faithfulness"),
            ]

        @scorer(threshold=0.7)
        def nothing(i, o, e):
            return []

        for fn in (no_rule, mixed, nothing):
            self._run(fn)
        assert "apply to no result" not in caplog.text

    def test_ut_ben_051_benchmark_log_defaults_skip_a_score_with_another_evaluator(self, events):
        with Benchmark(name="b") as b:
            b.log(
                input="q",
                scores=[
                    EvalScore(name="a", value=1.0),
                    EvalScore(name="b", value=1.0, evaluator="own"),
                    EvalScore(name="c", value=1.0, evaluator="ragas"),
                    EvalScore(name="d", value=1.0, evaluator=""),
                ],
                evaluator="ragas",
                evaluator_type="llm_judge",
            )
            b.log(
                input="q2",
                scores=[EvalScore(name="e", value=1.0, evaluator="own")],
                evaluator_type="llm_judge",
            )
        by_name = self._by_name(events)
        assert (by_name["a"][self.NAME], by_name["a"][self.TYPE]) == ("ragas", "llm_judge")
        assert by_name["b"][self.NAME] == "own"
        assert self.TYPE not in by_name["b"]
        assert (by_name["c"][self.NAME], by_name["c"][self.TYPE]) == ("ragas", "llm_judge")
        assert (by_name["d"][self.NAME], by_name["d"][self.TYPE]) == ("ragas", "llm_judge")
        assert by_name["e"][self.NAME] == "own"
        assert self.TYPE not in by_name["e"]


class TestLocalResultsByEvaluator:
    """Local scores and verdicts never let one evaluator's result hide another's.

    The first evaluator to report an evaluation name in a run keeps the plain
    name as its key; another evaluator with the same name is keyed
    ``"<name> (<evaluator>)"``. A case fails when any result fails.
    """

    def test_ut_evl_009_foreign_pass_does_not_hide_an_own_fail(self, events):
        # Review repro: the own 0.2 fail used to be overwritten by DeepEval's pass.
        @scorer(name="faithfulness", threshold=0.7)
        def faith(i, o, e):
            return [
                EvalScore(name="faithfulness", value=0.2),
                EvalScore(
                    name="faithfulness",
                    value=0.95,
                    evaluator="deepeval.faithfulness",
                    passed=True,
                ),
            ]

        result = evaluate("s", task=lambda x: x, data=[{"input": "q"}], scores=[faith])
        case = result.cases[0]
        assert case.status == "fail"
        assert case.verdicts == {
            "faithfulness": "fail",
            "faithfulness (deepeval.faithfulness)": "pass",
        }
        assert case.scores == {
            "faithfulness": 0.2,
            "faithfulness (deepeval.faithfulness)": 0.95,
        }
        summary = result.summary.scores
        assert summary["faithfulness"].avg == pytest.approx(0.2)
        assert summary["faithfulness (deepeval.faithfulness)"].avg == pytest.approx(0.95)
        assert result.summary.fail_count == 1

    def test_first_evaluator_of_a_name_keeps_the_plain_key_for_the_run(self, events):
        @scorer(name="faithfulness", threshold=0.7)
        def faith(i, o, e):
            return [
                EvalScore(name="faithfulness", value=0.95, evaluator="deepeval", passed=True),
                EvalScore(name="faithfulness", value=0.2),
            ]

        result = evaluate(
            "s", task=lambda x: x, data=[{"input": "q1"}, {"input": "q2"}], scores=[faith]
        )
        for case in result.cases:
            assert case.status == "fail"
            assert case.scores == {"faithfulness": 0.95, "faithfulness (faith)": 0.2}
        assert result.summary.scores["faithfulness (faith)"].count == 2

    def test_two_scorers_with_the_same_evaluation_name(self, events):
        @scorer(name="quality", threshold=0.5)
        def strict(i, o, e):
            return 0.1

        @scorer(name="quality", threshold=0.05)
        def lenient(i, o, e):
            return 0.1

        result = evaluate("s", task=lambda x: x, data=[{"input": "q"}], scores=[strict, lenient])
        case = result.cases[0]
        assert case.status == "fail"
        assert case.verdicts == {"quality": "fail", "quality (lenient)": "pass"}

    def test_same_evaluator_same_name_keeps_a_fail(self, events):
        @scorer(name="judge")
        def judge(i, o, e):
            return [
                EvalScore(name="judge", value=0.1, passed=False),
                EvalScore(name="judge", value=0.9, passed=True),
            ]

        result = evaluate("s", task=lambda x: x, data=[{"input": "q"}], scores=[judge])
        assert result.cases[0].status == "fail"
        assert result.cases[0].verdicts == {"judge": "fail"}

    def test_benchmark_log_keys_by_evaluator(self, events):
        with Benchmark(name="b") as b:
            b.log(
                input="q",
                scores=[
                    EvalScore(name="f", value=0.2, passed=False, evaluator="own"),
                    EvalScore(name="f", value=0.9, passed=True, evaluator="ragas"),
                    EvalScore(name="f", value=0.5, passed=True),
                ],
            )
            b.log(input="q2", scores=[EvalScore(name="f", value=0.4, evaluator="ragas")])
        first, second = b._cases
        assert first.status == "fail"
        assert first.verdicts == {"f": "fail", "f (ragas)": "pass", "f (no evaluator)": "pass"}
        assert first.scores == {"f": 0.2, "f (ragas)": 0.9, "f (no evaluator)": 0.5}
        assert second.scores == {"f (ragas)": 0.4}

    def test_benchmark_log_default_evaluator_is_the_key_owner(self, events):
        with Benchmark(name="b") as b:
            b.log(
                input="q",
                evaluator="deepeval",
                scores=[
                    EvalScore(name="f", value=0.2, passed=False),
                    EvalScore(name="f", value=0.9, passed=True, evaluator="deepeval"),
                ],
            )
        assert b._cases[0].status == "fail"
        assert b._cases[0].verdicts == {"f": "fail"}


class TestEvaluatorNormalization:
    """Evaluator names are normalized once, when set: never a crash."""

    NAME = "opensearch.gen_ai.evaluation.evaluator.name"
    THRESHOLD = "opensearch.gen_ai.evaluation.score.threshold"

    def _attrs(self, events):
        return [r.log_record.attributes for r in events(EVALUATION)]

    def test_non_string_evaluator_does_not_abort_the_run(self, events):
        import enum

        class Plain(enum.Enum):
            JUDGE = "judge"

        class Named(str, enum.Enum):
            DEEPEVAL = "deepeval.faithfulness"

        values = iter([123, Plain.JUDGE, Named.DEEPEVAL])

        @scorer(name="q", threshold=0.5)
        def q(i, o, e):
            return EvalScore(name="q", value=0.9, evaluator=next(values))

        result = evaluate(
            "s", task=lambda x: x, data=[{"input": f"q{i}"} for i in range(3)], scores=[q]
        )
        assert [c.status for c in result.cases] == ["scored", "scored", "scored"]
        names = [a[self.NAME] for a in self._attrs(events)]
        assert names == ["123", "Plain.JUDGE", "deepeval.faithfulness"]

    def test_non_string_evaluator_in_benchmark_log(self, events):
        with Benchmark(name="b") as b:
            b.log(input="q", scores=[EvalScore(name="a", value=1.0, evaluator=7)], evaluator=8)
            b.log(input="q2", scores=[EvalScore(name="a", value=1.0)], evaluator=8)
        assert len(b._cases) == 2
        assert [a[self.NAME] for a in self._attrs(events)] == ["7", "8"]

    def test_ut_evl_041_eval_score_evaluator_is_stripped_and_blank_is_none(self):
        assert EvalScore(name="a", value=1.0, evaluator=" judge ").evaluator == "judge"
        assert EvalScore(name="a", value=1.0, evaluator="   ").evaluator is None
        assert EvalScore(name="a", value=1.0, evaluator=3).evaluator == "3"

    def test_trailing_space_on_a_score_still_belongs_to_the_scorer(self, events):
        @scorer(evaluator="judge", threshold=0.5)
        def j(i, o, e):
            return EvalScore(name="j", value=0.1, evaluator="judge ")

        result = evaluate("s", task=lambda x: x, data=[{"input": "q"}], scores=[j])
        (attrs,) = self._attrs(events)
        assert attrs[self.NAME] == "judge"
        assert attrs[self.THRESHOLD] == 0.5
        assert result.cases[0].status == "fail"

    def test_scorer_and_log_evaluators_are_stripped(self, events):
        @scorer(evaluator="  ", threshold=0.5)
        def blank(i, o, e):
            return 0.9

        @scorer(evaluator=" ragas ")
        def padded(i, o, e):
            return 0.9

        assert blank.scorer_spec.evaluator is None
        assert padded.scorer_spec.evaluator == "ragas"
        evaluate("s", task=lambda x: x, data=[{"input": "q"}], scores=[blank, padded])
        with Benchmark(name="b") as b:
            b.log(input="q", scores={"x": 1.0}, evaluator=" deepeval ")
            b.log(input="q", scores={"y": 1.0}, evaluator="  ")
        attrs = self._attrs(events)
        assert [a.get(self.NAME) for a in attrs] == ["blank", "ragas", "deepeval", None]


class TestUnusedDeclarationWarning:
    """One warning per scorer when its declaration reaches no result."""

    def _run(self, *fns, cases=1):
        data = [{"input": f"q{i}"} for i in range(cases)]
        return evaluate("s", task=lambda x: x, data=data, scores=list(fns))

    @staticmethod
    def _foreign(name):
        return EvalScore(name=name, value=0.2, evaluator=f"deepeval.{name}")

    def test_factory_scorers_each_warn(self, events, caplog):
        def make(metric):
            @scorer(name=metric, threshold=0.7)
            def wrapped(i, o, e):
                return [TestUnusedDeclarationWarning._foreign(metric)]

            return wrapped

        self._run(make("faith"), make("relevancy"), cases=2)
        assert caplog.text.count("applied to no result") == 2
        assert "evaluation 'faith'" in caplog.text
        assert "evaluation 'relevancy'" in caplog.text

    def test_wrapped_callable_instances_each_warn(self, events, caplog):
        class Metric:
            def __init__(self, name):
                self.name = name

            def __call__(self, i, o, e):
                return [TestUnusedDeclarationWarning._foreign(self.name)]

        self._run(scorer(threshold=0.5)(Metric("faith")), scorer(threshold=0.5)(Metric("rel")))
        assert caplog.text.count("applied to no result") == 2

    def test_non_rule_declarations_warn_too(self, events, caplog):
        @scorer(evaluator_type="llm_judge", judge_model="gpt-4o", description="checks X")
        def deepeval_wrap(i, o, e):
            return [TestUnusedDeclarationWarning._foreign("faithfulness")]

        self._run(deepeval_wrap)
        assert caplog.text.count("applied to no result") == 1
        for field in ("evaluator_type", "description", "judge_model"):
            assert field in caplog.text

    def test_warning_names_the_resolved_and_the_result_evaluators(self, events, caplog):
        @scorer(threshold=0.7)
        def faithfulness_v2(i, o, e):
            return [EvalScore(name="faithfulness", value=0.2, evaluator="faithfulness")]

        @scorer(evaluator="judge", threshold=0.7)
        def other(i, o, e):
            return [EvalScore(name="q", value=0.2, evaluator="ragas.q")]

        self._run(faithfulness_v2, other)
        assert "evaluator 'faithfulness_v2' (the function name))" in caplog.text
        assert "['faithfulness']" in caplog.text
        assert "evaluator 'judge' (declared))" in caplog.text
        assert "['ragas.q']" in caplog.text

    def test_benchmark_log_type_default_reaching_no_score_warns_once(self, events, caplog):
        with Benchmark(name="b") as b:
            for q in ("q1", "q2"):
                b.log(
                    input=q,
                    scores=[EvalScore(name="f", value=0.9, evaluator="deepeval.faithfulness")],
                    evaluator="deepeval",
                    evaluator_type="llm_judge",
                )
            # Applied to a score: no warning.
            b.log(
                input="q3",
                scores=[EvalScore(name="g", value=0.9)],
                evaluator="ragas",
                evaluator_type="llm_judge",
            )
        assert caplog.text.count("evaluator_type='llm_judge') applied to no score") == 1
        assert "['deepeval.faithfulness']" in caplog.text

    def test_own_result_in_one_case_of_the_run_does_not_warn(self, events, caplog):
        seen = []

        @scorer(threshold=0.7)
        def judge(i, o, e):
            seen.append(i)
            if len(seen) == 2:
                return [EvalScore(name="judge", value=0.9)]
            return [TestUnusedDeclarationWarning._foreign("faith")]

        self._run(judge, cases=3)
        assert "to no result" not in caplog.text

    def test_no_own_result_in_the_run_warns_once_at_the_end(self, events, caplog, monkeypatch):
        from opensearch_genai_observability_sdk_py import benchmark as bm

        @scorer(threshold=0.7)
        def judge(i, o, e):
            return [TestUnusedDeclarationWarning._foreign("faith")]

        warned_after = []
        real = bm._warn_declaration_reaches_no_result

        def spy(use):
            warned_after.append(len(events(EVALUATION)))
            real(use)

        monkeypatch.setattr(bm, "_warn_declaration_reaches_no_result", spy)
        self._run(judge, cases=3)
        # Decided once, after every case of the run was scored.
        assert warned_after == [3]
        assert caplog.text.count("applied to no result") == 1
        assert "['deepeval.faith']" in caplog.text

    def test_threshold_only_declaration_does_not_list_direction(self, events, caplog):
        @scorer(threshold=0.7)
        def judge(i, o, e):
            return [TestUnusedDeclarationWarning._foreign("faith")]

        assert judge.scorer_spec.direction == "maximize"  # still the resolved default
        self._run(judge)
        assert "declares threshold, which" in caplog.text
        assert "direction" not in caplog.text

    def test_explicit_direction_is_listed(self, events, caplog):
        @scorer(threshold=0.7, direction="maximize")
        def judge(i, o, e):
            return [TestUnusedDeclarationWarning._foreign("faith")]

        self._run(judge)
        assert "declares threshold, direction, which" in caplog.text

    def test_benchmark_log_type_default_reaching_a_score_in_one_call_does_not_warn(
        self, events, caplog
    ):
        b = Benchmark(name="b")
        for q in ("q1", "q2", "q3"):
            b.log(
                input=q,
                scores=[EvalScore(name="f", value=0.9, evaluator=None if q == "q2" else "ragas.f")],
                evaluator="deepeval",
                evaluator_type="llm_judge",
            )
        assert "to no score" not in caplog.text
        b.close()
        assert "to no score" not in caplog.text

    def test_benchmark_log_type_default_warns_at_close(self, events, caplog):
        b = Benchmark(name="b")
        b.log(
            input="q",
            scores=[EvalScore(name="f", value=0.9, evaluator="ragas.f")],
            evaluator="deepeval",
            evaluator_type="llm_judge",
        )
        assert "to no score" not in caplog.text
        b.close()
        assert caplog.text.count("applied to no score") == 1

    def test_ownership_is_computed_once_per_score(self, events, monkeypatch):
        from opensearch_genai_observability_sdk_py import benchmark as bm

        calls = []
        real = bm._owns

        def counting(s, evaluator):
            calls.append(s.name)
            return real(s, evaluator)

        monkeypatch.setattr(bm, "_owns", counting)

        @scorer(threshold=0.7, evaluator_type="llm_judge")
        def wrap(i, o, e):
            return [self._foreign("faithfulness"), self._foreign("relevancy")]

        self._run(wrap, cases=2)
        assert len(calls) == 4


class TestMetadataJudgeKeysAreRunLevel:
    """Run metadata (judge keys included) is not part of a scorer's declaration."""

    def test_metadata_judge_keys_go_on_every_result(self, events):
        @scorer(judge_model="own-model")
        def judge(i, o, e):
            return [
                EvalScore(name="own", value=1.0),
                EvalScore(name="faith", value=1.0, evaluator="deepeval"),
            ]

        evaluate(
            "s",
            task=lambda x: x,
            data=[{"input": "q"}],
            scores=[judge],
            metadata={"gen_ai.request.model": "run-model"},
        )
        models = {
            r.log_record.attributes["gen_ai.evaluation.name"]: r.log_record.attributes.get(
                "gen_ai.request.model"
            )
            for r in events(EVALUATION)
        }
        assert models == {"own": "own-model", "faith": "run-model"}


# ---------------------------------------------------------------------------
# Defensive paths
# ---------------------------------------------------------------------------


class TestBenchmarkEdges:
    def test_evaluator_with_broken_str_is_unset(self, caplog):
        from opensearch_genai_observability_sdk_py.benchmark import _evaluator_name

        class Broken:
            def __str__(self):
                raise RuntimeError("no text")

        assert _evaluator_name(Broken()) is None
        assert "could not be converted to text" in caplog.text

    def test_declared_fields_without_spec(self):
        from opensearch_genai_observability_sdk_py.benchmark import _declared_fields

        assert _declared_fields(None) == []

    def test_log_type_warning_is_once_per_pair(self, caplog):
        from opensearch_genai_observability_sdk_py.benchmark import (
            _warn_log_type_reaches_no_score,
        )

        _warn_log_type_reaches_no_score("judge", "llm", set())
        _warn_log_type_reaches_no_score("judge", "llm", set())
        assert caplog.text.count("applied to no score of the run") == 1

    def test_second_root_span_is_stamped_but_first_stays_root(self, exporter):
        tracer = trace.get_tracer("t")

        def task(x):
            with tracer.start_as_current_span("first"):
                pass
            with tracer.start_as_current_span("second"):
                pass
            return x

        evaluate(name="two-roots", task=task, data=[{"input": "q"}], scores=[])
        spans = {s.name: s for s in exporter.get_finished_spans()}
        assert spans["first"].attributes["test.suite.name"] == "two-roots"
        assert spans["second"].attributes["test.suite.name"] == "two-roots"

    def test_stamper_lifecycle_methods_are_no_ops(self):
        from opensearch_genai_observability_sdk_py.benchmark import _CaseRootStamper

        stamper = _CaseRootStamper()
        assert stamper.on_end(None) is None
        assert stamper.shutdown() is None
        assert stamper.force_flush() is True

    def test_ut_evl_043_a_provider_without_add_span_processor_warns_once_per_process(
        self, monkeypatch, caplog
    ):
        import asyncio

        from opensearch_genai_observability_sdk_py import Benchmark, aevaluate
        from opensearch_genai_observability_sdk_py import benchmark as bm

        monkeypatch.setattr(bm.trace, "get_tracer_provider", lambda: object())
        evaluate("no-stamping", task=lambda q: q, data=[{"input": 1}], scores=[])
        asyncio.run(aevaluate("no-stamping", task=lambda q: q, data=[], scores=[]))
        with Benchmark(name="no-stamping") as bench, bench.case(case_id="c"):
            pass
        records = [r for r in caplog.records if r.getMessage() == bm.NO_SPAN_PROCESSOR_MESSAGE]
        assert len(records) == 1 and records[0].levelname == "WARNING"
        assert bm.NO_SPAN_PROCESSOR_MESSAGE == (
            "evaluate(): the global TracerProvider has no add_span_processor; "
            "agent spans will not be stamped with test.* attributes"
        )

    def test_non_coroutine_awaitable_scorer_result_is_unsupported(self):
        from opensearch_genai_observability_sdk_py.benchmark import _scorer_results

        class Awaitable:
            def __await__(self):
                yield None

        scores, reason = _scorer_results(Awaitable(), "s")
        assert scores is None
        assert reason.startswith("an awaitable (Awaitable)")


class TestScoredStatus:
    """#52: error > fail > pass > scored, as OpenSearch Dashboards caseStatusOf."""

    @pytest.mark.parametrize(
        ("errored", "verdicts", "expected"),
        [
            (True, {"a": "fail"}, "error"),
            (False, {"a": "fail", "b": "pass"}, "fail"),
            (False, {"a": "pass"}, "pass"),
            (False, {}, "scored"),
        ],
    )
    def test_ut_ben_001_case_status_order(self, errored, verdicts, expected):
        from opensearch_genai_observability_sdk_py.benchmark import _case_status

        assert _case_status(errored=errored, verdicts=verdicts) == expected

    def test_pass_with_unjudged_scores_passes(self, events):
        with Benchmark(name="mixed") as b:
            b.log(
                input="q",
                scores=[
                    EvalScore(name="ok", value=1.0, label="pass"),
                    EvalScore(name="n", value=3),
                ],
            )
        assert b._cases[0].status == "pass"

    def test_ut_ben_001_summary_counts_and_pass_rate(self, events):
        with Benchmark(name="rate") as b:
            b.log(input="p1", scores=[EvalScore(name="x", value=1.0, threshold=0.5)])
            b.log(input="p2", scores=[EvalScore(name="x", value=0.9, threshold=0.5)])
            b.log(input="p3", scores=[EvalScore(name="x", value=0.8, threshold=0.5)])
            b.log(input="f1", scores=[EvalScore(name="x", value=0.1, threshold=0.5)])
            b.log(input="s1", scores={"x": 0.42})
            b.log(input="e1", error_type="TimeoutError", scores={"x": 0.0})
        summary = b.close()
        assert (
            summary.pass_count,
            summary.fail_count,
            summary.error_count,
            summary.scored_count,
        ) == (3, 1, 1, 1)
        assert summary.pass_rate == 0.75
        # Averages are unchanged: every case with a value counts, scored ones too.
        assert summary.scores["x"].count == 5
        assert summary.scores["x"].avg == pytest.approx((1.0 + 0.9 + 0.8 + 0.1 + 0.42) / 5)

    def test_ut_ben_003_explicit_scored_status(self, events):
        with Benchmark(name="explicit") as b:
            b.log(input="q", scores=[EvalScore(name="x", value=1.0, passed=True)], status="scored")
        assert b._cases[0].status == "scored"
        assert b.close().scored_count == 1

    def test_issue_repro(self, events):
        def relevance(input, output, expected):
            return 0.42

        result = evaluate(
            name="no-verdict", task=lambda q: "answer", data=[{"input": "q"}], scores=[relevance]
        )
        assert (result.summary.pass_count, result.cases[0].status) == (0, "scored")

    def test_summary_positional_construction_still_works(self):
        s = BenchmarkSummary("n", "r", 1, 1, 0, 0, 1.0, {})
        assert s.scored_count == 0
        assert s.pass_rate == 1.0


class TestBenchmarkLogIdLength:
    """Trace ids are 1 to 32 hex digits, span ids 1 to 16; a real 0x prefix is allowed."""

    def test_ut_ben_027_ids_longer_than_otel_ids_give_no_trace_context_and_warn_once(
        self, events, caplog
    ):
        from opensearch_genai_observability_sdk_py._internal import parse_hex

        caplog.set_level("WARNING")
        with Benchmark(name="ids") as bench:
            bench.log(input="q", scores={"too_long": 1.0}, trace_id="a" * 33)
            bench.log(input="q", scores={"x_prefix": 1.0}, trace_id="x" + "a" * 31)
            bench.log(input="q", scores={"long_span": 1.0}, trace_id="a" * 32, span_id="b" * 17)
            bench.log(input="q", scores={"prefixed": 1.0}, trace_id="0x" + "c" * 32)
        records = {r.log_record.attributes["gen_ai.evaluation.name"]: r for r in events(EVALUATION)}
        for name in ("too_long", "x_prefix", "long_span"):
            assert not records[name].log_record.trace_id, name
        assert format(records["prefixed"].log_record.trace_id, "032x") == "c" * 32
        assert caplog.text.count("Benchmark.log(): invalid trace_id") == 1
        assert parse_hex("0x00ff") == 255 and parse_hex("00ff") == 255
        assert parse_hex("x00ff") is None and parse_hex("0") is None and parse_hex(5) is None
        assert parse_hex("f" * 17, 16) is None and parse_hex("f" * 16, 16) == 2**64 - 1


class TestBenchmarkCases:
    def test_ut_ben_061_cases_returns_the_logged_results_as_a_copy(self):
        b = Benchmark(name="cases-accessor")
        assert b.cases == []
        b.log(
            case_id="c1",
            input="q1",
            output="a1",
            scores=[EvalScore(name="ok", value=1.0, label="pass")],
        )
        b.log(case_id="c2", input="q2", scores={"plain": 0.3})
        b.log(case_id="c3", input="q3", error="boom", error_type="TimeoutError")
        before = b.cases
        assert [c.case_id for c in before] == ["c1", "c2", "c3"]
        assert [c.status for c in before] == ["pass", "scored", "error"]
        assert before[0].verdicts == {"ok": "pass"}
        assert before[0].output == "a1"
        assert before[2].error_type == "TimeoutError"
        # A copy: changing it does not change the run.
        before.clear()
        assert len(b.cases) == 3
        # close() still returns the summary only; the cases stay readable after it.
        summary = b.close()
        assert isinstance(summary, BenchmarkSummary)
        assert summary.total_cases == 3
        assert [c.case_id for c in b.cases] == ["c1", "c2", "c3"]
        assert BenchmarkResult(summary=summary, cases=b.cases).cases[1].scores == {"plain": 0.3}

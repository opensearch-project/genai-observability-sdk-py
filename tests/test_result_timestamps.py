# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Result timestamps (score(timestamp=), Benchmark.log(timestamp=)) and per-score errors
(EvalScore.error_type)."""

from __future__ import annotations

import asyncio
import time
from datetime import date, datetime, timedelta, timezone

import pytest

from opensearch_genai_observability_sdk_py import (
    Benchmark,
    EvalScore,
    Op,
    aevaluate,
    evaluate,
    observe,
    score,
)

EVALUATION = "gen_ai.evaluation.result"
PAST = datetime(2026, 11, 1, 12, 30, 15, 123456, tzinfo=timezone.utc)
PAST_NS = 1_793_536_215_123_456_000


@pytest.fixture()
def results(log_exporter):
    def _get():
        return [
            r.log_record
            for r in log_exporter.get_finished_logs()
            if r.log_record.event_name == EVALUATION
        ]

    return _get


@observe(name="agent", op=Op.INVOKE_AGENT)
def agent(question: str) -> str:
    return f"answer: {question}"


def _by_name(records):
    return {r.attributes["gen_ai.evaluation.name"]: r for r in records}


def test_ut_sco_035_score_takes_an_optional_result_timestamp(results):
    assert int(PAST.timestamp()) * 1_000_000_000 + 123_456_000 == PAST_NS
    before = time.time_ns()
    score("imported", 1.0, timestamp=PAST)
    # A naive datetime is UTC; another timezone is converted.
    score("naive", 1.0, timestamp=PAST.replace(tzinfo=None))
    score("offset", 1.0, timestamp=PAST.astimezone(timezone(timedelta(hours=-7))))
    score("now", 1.0)
    after = time.time_ns()
    events = _by_name(results())
    for name in ("imported", "naive", "offset"):
        assert events[name].timestamp == PAST_NS, name
        assert before <= events[name].observed_timestamp <= after + 10**9
    assert before <= events["now"].timestamp <= after

    for bad in (PAST_NS, "2026-11-01T12:30:15Z", date(2026, 11, 1)):
        with pytest.raises(TypeError, match="timestamp must be a datetime"):
            score("bad", 1.0, timestamp=bad)
    assert "bad" not in _by_name(results())


def test_ut_ben_057_benchmark_log_takes_an_optional_result_timestamp(results):
    before = time.time_ns()
    with Benchmark(name="imported-suite") as b:
        b.log(input="q1", scores={"a": 1.0, "b": 0.5}, timestamp=PAST)
        with b.case(case_id="c2") as case:
            agent("q2")
        case.log(input="q2", scores={"c": 1.0}, timestamp=PAST.replace(tzinfo=None))
        b.log(input="q3", scores={"d": 1.0})
        with pytest.raises(TypeError, match="timestamp must be a datetime"):
            b.log(input="q4", scores={"e": 1.0}, timestamp=PAST.isoformat())
    after = time.time_ns()
    events = _by_name(results())
    assert {events[n].timestamp for n in ("a", "b", "c")} == {PAST_NS}
    assert before <= events["d"].timestamp <= after
    assert "e" not in events  # nothing sent for the rejected call


def test_ut_ben_058_a_per_score_error_is_an_error_result_next_to_values(results):
    with Benchmark(name="per-score-errors") as b:
        b.log(
            case_id="c1",
            input="q",
            scores=[
                EvalScore(name="accuracy", value=0.9, threshold=0.5),
                EvalScore(
                    name="faithfulness",
                    value=0.3,
                    label="fail",
                    explanation="judge timed out",
                    evaluator="deepeval.faithfulness",
                    evaluator_type="llm_judge",
                    error_type="TimeoutError",
                ),
            ],
        )
        with pytest.raises(ValueError, match=r"error_type must be a non-empty string"):
            b.log(input="q", scores=[EvalScore(name="x", value=None, error_type="  ")])
    events = _by_name(results())
    ok, err = events["accuracy"], events["faithfulness"]
    assert ok.attributes["gen_ai.evaluation.score.value"] == 0.9
    assert "error.type" not in ok.attributes
    assert err.attributes["error.type"] == "TimeoutError"
    for key in ("gen_ai.evaluation.score.value", "gen_ai.evaluation.score.label"):
        assert key not in err.attributes, key
    assert err.attributes["gen_ai.evaluation.explanation"] == "judge timed out"
    assert err.attributes["opensearch.gen_ai.evaluation.evaluator.name"] == "deepeval.faithfulness"
    assert err.attributes["opensearch.gen_ai.evaluation.evaluator.type"] == "llm_judge"
    (case,) = b._cases
    assert case.status == "error"
    assert case.scores == {"accuracy": 0.9}
    assert case.verdicts == {"accuracy": "pass"}

    # The same score returned by an evaluate() scorer.
    def judged(input, output, expected):
        return [
            EvalScore(name="relevance", value=1.0, label="pass"),
            EvalScore(name="groundedness", value=None, error_type="RateLimitError"),
        ]

    result = evaluate(name="suite", task=agent, data=[{"input": "q"}], scores=[judged])
    (case,) = result.cases
    assert case.status == "error"
    assert case.scores == {"relevance": 1.0}
    assert result.summary.error_count == 1
    events = _by_name(results())
    assert events["groundedness"].attributes["error.type"] == "RateLimitError"
    assert "gen_ai.evaluation.score.value" not in events["groundedness"].attributes
    assert events["relevance"].attributes["gen_ai.evaluation.score.value"] == 1.0


def test_ut_ben_059_an_error_result_keeps_the_score_explanation(results):
    with Benchmark(name="error-explanations") as b:
        b.log(
            case_id="c1",
            scores=[EvalScore(name="own", value=None, explanation="judge 504", error_type="E1")],
        )
        # A case-level error type and the score's own: the score's explanation is kept too.
        b.log(
            case_id="c2",
            error_type="CaseError",
            scores=[
                EvalScore(name="both", value=None, explanation="retry budget", error_type="E2"),
                EvalScore(name="case_only", value=0.5, explanation="partial"),
            ],
        )

    def judged(input, output, expected):
        return EvalScore(name="eval_own", value=None, explanation="rate limited", error_type="E3")

    evaluate(name="suite", task=agent, data=[{"input": "q"}], scores=[judged])
    events = _by_name(results())
    expected = {
        "own": ("E1", "judge 504"),
        "both": ("CaseError", "retry budget"),  # the log call's error type wins
        "case_only": ("CaseError", "partial"),
        "eval_own": ("E3", "rate limited"),
    }
    for name, (error_type, explanation) in expected.items():
        attrs = events[name].attributes
        assert attrs["error.type"] == error_type, name
        assert attrs["gen_ai.evaluation.explanation"] == explanation, name
        assert "gen_ai.evaluation.score.value" not in attrs, name


@pytest.mark.parametrize("bad", ["", "  ", "\t\n", 5])
def test_ut_ben_060_a_blank_error_type_is_rejected(results, bad):
    b = Benchmark(name="blank-error-types")
    with pytest.raises(ValueError, match=r"error_type must be a non-empty string"):
        b.log(case_id="c1", scores=[EvalScore(name="s", value=None, error_type=bad)])
    with pytest.raises(ValueError, match=r"error_type must be a non-empty string"):
        b.log(case_id="c2", scores={"s": 1.0}, error_type=bad)
    assert b.close().total_cases == 0
    assert results() == []  # nothing sent for a rejected call

    # The same score returned by an evaluate() scorer: checked like a logged score, so the
    # scorer gets an invalid-result error result (TypeError), not an error named "  ".
    def judged(input, output, expected):
        return [
            EvalScore(name="kept", value=1.0),
            EvalScore(name="blank", value=None, error_type=bad),
        ]

    result = evaluate(name="suite", task=agent, data=[{"input": "q"}], scores=[judged])
    (case,) = result.cases
    assert case.status == "error"
    assert case.error_type == "TypeError"
    assert case.scores == {}
    (message,) = case.scorer_errors
    assert "error_type must be a non-empty string" in message
    events = _by_name(results())
    assert set(events) == {"judged"}
    assert events["judged"].attributes["error.type"] == "TypeError"


def test_ut_ben_060_aevaluate_checks_a_returned_score_like_a_logged_one(results):
    async def judged(input, output, expected):
        return EvalScore(name="bad", value=1.0, direction="up")

    async def unnamed(input, output, expected):
        return EvalScore(name="  ", value=1.0)

    run = aevaluate(name="suite", task=agent, data=[{"input": "q"}], scores=[judged, unnamed])
    result = asyncio.run(run)
    (case,) = result.cases
    assert case.error_type == "TypeError"
    first, second = case.scorer_errors
    assert "direction must be one of" in first
    assert "name must be a non-empty string" in second

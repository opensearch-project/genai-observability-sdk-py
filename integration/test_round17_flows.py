# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Round 17: result timestamps and per-score errors, against the stack."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from it_helpers import flush, wait_for_events
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import Benchmark, EvalScore, Op, evaluate, observe, score

RUN = "attributes.test.suite.run.id"


def _attrs(doc: dict[str, Any]) -> dict[str, Any]:
    return doc.get("attributes", {})


def test_it_evl_026_a_result_with_a_past_timestamp_is_indexed_at_that_time(sdk, uid, retriever):
    sdk(batch=False)
    past = datetime.now(timezone.utc) - timedelta(days=3)

    @observe(name="imported_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return format(trace.get_current_span().get_span_context().trace_id, "032x")

    trace_id = agent()
    score(f"imported-{uid}", 1.0, trace_id=trace_id, evaluator=f"importer-{uid}", timestamp=past)
    flush()
    (doc,) = wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"imported-{uid}"}}, 1)
    assert doc["traceId"] == trace_id
    around = retriever.find_evaluated_trace_ids(
        [trace_id],
        evaluator=f"importer-{uid}",
        from_time=past - timedelta(minutes=5),
        to_time=past + timedelta(minutes=5),
    )
    assert around == {trace_id}
    recent = retriever.find_evaluated_trace_ids(
        [trace_id],
        evaluator=f"importer-{uid}",
        from_time=datetime.now(timezone.utc) - timedelta(minutes=30),
    )
    assert recent == set()


def test_it_evl_027_a_per_score_error_is_indexed_next_to_values(sdk, uid):
    sdk(batch=False)
    with Benchmark(name=f"per-score-{uid}") as b:
        b.log(
            case_id="c1",
            input="q",
            scores=[
                EvalScore(name="accuracy", value=0.8),
                EvalScore(
                    name="faithfulness",
                    value=None,
                    explanation="judge timed out",
                    error_type="TimeoutError",
                ),
            ],
        )
    run_id = b.close().run_id
    assert [c.status for c in b.cases] == ["error"]

    def judged(input, output, expected):
        return [
            EvalScore(name="quality", value=1.0),
            EvalScore(
                name="groundedness",
                value=None,
                explanation="rate limited",
                error_type="RateLimitError",
            ),
        ]

    result = evaluate(
        name=f"per-score-eval-{uid}", task=lambda q: q, data=[{"input": "q"}], scores=[judged]
    )
    assert result.cases[0].status == "error"
    flush()
    docs = {
        _attrs(d)["gen_ai.evaluation.name"]: _attrs(d)
        for d in wait_for_events({"terms": {RUN: [run_id, result.summary.run_id]}}, 4)
    }
    assert docs["accuracy"]["gen_ai.evaluation.score.value"] == 0.8
    assert "error.type" not in docs["accuracy"]
    assert docs["quality"]["gen_ai.evaluation.score.value"] == 1.0
    for name, error_type, explanation in (
        ("faithfulness", "TimeoutError", "judge timed out"),
        ("groundedness", "RateLimitError", "rate limited"),
    ):
        assert docs[name]["error.type"] == error_type, name
        assert docs[name]["gen_ai.evaluation.explanation"] == explanation, name
        assert "gen_ai.evaluation.score.value" not in docs[name], name

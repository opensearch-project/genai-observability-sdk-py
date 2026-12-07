# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""evaluate(), Benchmark and score() -> OTLP logs -> Data Prepper -> the evaluation index.

The results land in ``otel-v1-genai-evaluation*`` (never in the logs index),
are joined to the agent spans by trace and span id, and are found again by
``find_evaluated_trace_ids()`` with DSL and PPL.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from it_helpers import (
    LOGS_INDEX,
    OPENSEARCH_URL,
    OTLP_HTTP_URL,
    flush,
    reset_otel,
    search,
    spans_of_service,
    wait_for,
    wait_for_events,
)

from opensearch_genai_observability_sdk_py import (
    Benchmark,
    EvalScore,
    Op,
    OpenSearchTraceRetriever,
    enrich,
    evaluate,
    observe,
    register,
    score,
    scorer,
)

RUN = "test.suite.run.id"
NAME = "gen_ai.evaluation.name"
VALUE = "gen_ai.evaluation.score.value"
LABEL = "gen_ai.evaluation.score.label"
EVALUATOR = "opensearch.gen_ai.evaluation.evaluator.name"


def _attrs(doc: dict[str, Any]) -> dict[str, Any]:
    return doc.get("attributes", {})


@pytest.fixture(scope="module")
def runs() -> Any:
    """One offline run with evaluate(), one with Benchmark, and online scores."""
    uid = uuid.uuid4().hex[:12]
    service = f"sdkpy-it-eval-{uid}"
    reset_otel()
    provider = register(
        endpoint=OTLP_HTTP_URL,
        service_name=service,
        agent_name="travel_planner",
        agent_version="2.0",
        batch=False,
        auto_instrument=False,
    )
    since = datetime.now(timezone.utc) - timedelta(seconds=5)
    out: dict[str, Any] = {"service": service, "since": since, "uid": uid}

    @observe(name="travel_planner", op=Op.INVOKE_AGENT)
    def agent(question: str) -> str:
        enrich(session_id=f"conv-{uid}")
        if question == "boom":
            raise RuntimeError("agent failed")
        return f"answer to {question}"

    @scorer(name="contains_answer", threshold=0.5, evaluator_type="code")
    def contains_answer(input, output, expected):
        return 1.0 if expected in output else 0.0

    def exact(input, output, expected) -> bool:
        return output == f"answer to {input}"

    def judged(input, output, expected) -> list[EvalScore]:
        return [
            EvalScore(name="tone", value=4.0, score_min=1, score_max=5, explanation="polite"),
            EvalScore(name="policy", value=None, label="fail", evaluator="policy-bot"),
        ]

    def broken(input, output, expected) -> float:
        raise ValueError("judge timed out")

    @scorer(
        name="helpfulness",
        evaluator_type="llm_judge",
        judge_model="judge-model-x",
        judge_prompt_name="helpfulness",
        judge_prompt_version="v3",
        description="How helpful the answer is",
    )
    def helpfulness(input, output, expected) -> float:
        return 0.7  # no rule: no verdict

    result = evaluate(
        name=f"offline-{uid}",
        task=agent,
        data=[
            {"input": "q1", "expected": "q1", "case_id": "c1", "case_name": "first"},
            {"input": "q2", "expected": "zzz", "case_id": "c2"},
            {"input": "boom", "expected": "x", "case_id": "c3"},
        ],
        scores=[contains_answer, exact, judged, broken, helpfulness],
        metadata={"dataset": "smoke"},
        run_name="integration run",
        run_description="evaluate() against a real stack",
        ci_pipeline={"cicd.pipeline.name": "it", "cicd.pipeline.run.id": uid},
    )
    out["evaluate"] = result

    with Benchmark(
        name=f"bench-{uid}", metadata={"dataset": "bench"}, record_expected=False
    ) as bench:
        with bench.case(case_id="b1", case_name="Paris") as case:
            answer = agent("Paris?")
        case.log(
            input="Paris?",
            output=answer,
            expected="secret",
            scores=[EvalScore(name="accuracy", value=1.0, threshold=0.5)],
        )
        with bench.case(case_id="b2"):
            agent("Rome?")
            bench.log(scores={"relevance": 0.42}, evaluator="external-judge")
        bench.log(case_id="b3", scores={"accuracy": 0.0}, error_type="TimeoutError")
        bench.log(case_id="b4", scores=[EvalScore(name="accuracy", value=0.1, threshold=0.5)])
        out["bench_case_trace"] = case.trace_id
        out["bench_case_span"] = case.span_id
    out["bench"] = bench.close()
    out["bench_cases"] = bench._cases

    # Online: real traffic, then judged by an evaluation job.
    @observe(name="travel_planner", op=Op.INVOKE_AGENT)
    def live(question: str) -> str:
        return question

    live("production question")
    flush()
    retriever = OpenSearchTraceRetriever(host=OPENSEARCH_URL)
    roots = wait_for(
        lambda: retriever.list_root_spans(services=[service], since=since),
        lambda r: len(r) == 1,
        "the online agent root",
    )
    (root,) = roots
    out["online_root"] = root
    score(
        "online_quality",
        0.9,
        trace_id=root.trace_id,
        span_id=root.span_id,
        label="pass",
        explanation="grounded",
        evaluator="online-judge",
        evaluator_type="llm_judge",
        judge_model="judge-model",
        attributes={"job": "nightly"},
    )
    score(
        "conversation_goal",
        1.0,
        conversation_id=f"conv-{uid}",
        evaluator="human-review",
        evaluator_type="human",
    )
    score("trace_level", 0.3, trace_id=root.trace_id, direction="minimize", threshold=0.5)
    flush()
    out["evaluate_events"] = wait_for_events(
        {"term": {f"attributes.{RUN}": result.summary.run_id}}, 3 * 5 + 2
    )
    out["bench_events"] = wait_for_events({"term": {f"attributes.{RUN}": bench.run_id}}, 4)
    out["online_events"] = wait_for_events({"term": {"traceId": root.trace_id}}, 2)
    out["spans"] = spans_of_service(service)
    yield out
    provider.shutdown()
    reset_otel()


class TestEvaluateResults:
    def test_it_evl_007_local_summary(self, runs):
        result = runs["evaluate"]
        assert [c.status for c in result.cases] == ["error", "error", "error"]
        summary = result.summary
        assert (summary.total_cases, summary.error_count) == (3, 3)
        assert result.cases[1].verdicts["contains_answer"] == "fail"
        assert result.cases[0].scorer_errors

    def test_it_evl_008_events_land_in_the_evaluation_index_only(self, runs):
        docs = runs["evaluate_events"]
        # 3 cases x 5 scorers: one error result per scorer for the failed task,
        # judged() gives two results and broken() an error result.
        names = sorted(_attrs(d)[NAME] for d in docs)
        assert names.count("contains_answer") == 3
        assert names.count("tone") == 2
        run_id = runs["evaluate"].summary.run_id
        assert search(LOGS_INDEX, {"term": {f"attributes.{RUN}": run_id}}) == []
        for d in docs:
            attrs = _attrs(d)
            assert d["eventName"] == "gen_ai.evaluation.result"
            assert attrs["test.suite.name"] == f"offline-{runs['uid']}"
            assert attrs["cicd.pipeline.run.id"] == runs["uid"]
            assert attrs["opensearch.test.suite.run.name"] == "integration run"
            assert attrs["dataset"] == "smoke"
            assert attrs["gen_ai.agent.name"] == "travel_planner"

    def test_it_evl_002_verdicts_values_and_errors(self, runs):
        by_case: dict[str, dict[str, dict[str, Any]]] = {}
        for d in runs["evaluate_events"]:
            attrs = _attrs(d)
            by_case.setdefault(attrs["test.case.id"], {})[attrs[NAME]] = attrs
        first = by_case["c1"]
        assert first["contains_answer"][LABEL] == "pass"
        assert first["contains_answer"]["opensearch.gen_ai.evaluation.evaluator.type"] == "code"
        assert first["exact"][LABEL] == "pass"
        assert first["tone"][VALUE] == 4.0
        assert first["policy"][LABEL] == "fail"
        assert first["policy"][EVALUATOR] == "policy-bot"
        assert first["broken"]["error.type"] == "ValueError"
        assert VALUE not in first["broken"]
        assert first["contains_answer"]["test.case.name"] == "first"
        assert by_case["c2"]["contains_answer"][LABEL] == "fail"
        assert by_case["c3"]["exact"]["error.type"] == "RuntimeError"

    def test_it_evl_001_events_join_the_agent_root_span(self, runs):
        spans = {d["spanId"]: d for d in runs["spans"]}
        case = runs["evaluate"].cases[0]
        root = spans[case.span_id]
        assert root["traceId"] == case.trace_id
        assert _attrs(root)["test.case.id"] == "c1"
        assert _attrs(root)["cicd.pipeline.name"] == "it"
        joined = [d for d in runs["evaluate_events"] if d.get("spanId") == case.span_id]
        assert {d["traceId"] for d in joined} == {case.trace_id}

    def test_it_evl_003_no_verdict_score_without_label_and_with_judge_context(self, runs):
        first = [
            _attrs(d)
            for d in runs["evaluate_events"]
            if _attrs(d)["test.case.id"] == "c1" and _attrs(d)[NAME] == "helpfulness"
        ]
        (attrs,) = first
        assert attrs[VALUE] == 0.7
        assert LABEL not in attrs
        assert attrs["gen_ai.request.model"] == "judge-model-x"
        assert attrs["gen_ai.prompt.name"] == "helpfulness"
        assert attrs["gen_ai.prompt.version"] == "v3"
        assert attrs["opensearch.gen_ai.evaluation.evaluator.type"] == "llm_judge"
        assert attrs["opensearch.gen_ai.evaluation.evaluator.description"] == (
            "How helpful the answer is"
        )


class TestBenchmarkResults:
    def test_it_evl_004_case_spans_are_stamped_and_results_parented(self, runs):
        spans = {d["spanId"]: d for d in runs["spans"]}
        root = spans[runs["bench_case_span"]]
        assert _attrs(root)["test.case.id"] == "b1"
        assert _attrs(root)["test.case.name"] == "Paris"
        assert _attrs(root)[RUN] == runs["bench"].run_id
        (event,) = [d for d in runs["bench_events"] if _attrs(d)["test.case.id"] == "b1"]
        assert event["spanId"] == root["spanId"]
        assert _attrs(event)[LABEL] == "pass"
        assert "opensearch.test.case.expected" not in _attrs(event)

    def test_it_evl_005_handle_log_parents_to_the_root_the_handle_names(self, runs):
        (event,) = [d for d in runs["bench_events"] if _attrs(d)["test.case.id"] == "b1"]
        assert (event["traceId"], event["spanId"]) == (
            runs["bench_case_trace"],
            runs["bench_case_span"],
        )

    def test_it_evl_009_log_inside_a_case_and_errors(self, runs):
        by_case = {_attrs(d)["test.case.id"]: d for d in runs["bench_events"]}
        relevance = _attrs(by_case["b2"])
        assert relevance[EVALUATOR] == "external-judge"
        assert by_case["b2"]["spanId"]
        timeout = by_case["b3"]
        assert _attrs(timeout)["error.type"] == "TimeoutError"
        assert not timeout.get("spanId")

    def test_it_evl_007_local_statuses(self, runs):
        assert [c.status for c in runs["bench_cases"]] == ["pass", "scored", "error", "fail"]
        summary = runs["bench"]
        assert (summary.pass_count, summary.scored_count, summary.error_count) == (1, 1, 1)
        assert summary.fail_count == 1
        assert summary.pass_rate == 0.5


class TestOnlineEvaluation:
    def test_it_evl_010_score_events(self, runs):
        root = runs["online_root"]
        by_name = {_attrs(d)[NAME]: d for d in runs["online_events"]}
        quality = by_name["online_quality"]
        assert quality["spanId"] == root.span_id
        assert _attrs(quality)[LABEL] == "pass"
        assert _attrs(quality)["job"] == "nightly"
        assert _attrs(quality)["gen_ai.request.model"] == "judge-model"
        assert _attrs(by_name["trace_level"])[LABEL] == "pass"
        conversation = wait_for_events(
            {"term": {"attributes.gen_ai.conversation.id": f"conv-{runs['uid']}"}}, 1
        )
        assert _attrs(conversation[0])[NAME] == "conversation_goal"

    def test_it_evl_006_trace_level_online_result_without_test_attributes(self, runs):
        root = runs["online_root"]
        (event,) = [d for d in runs["online_events"] if _attrs(d)[NAME] == "trace_level"]
        assert event["traceId"] == root.trace_id
        assert not event.get("spanId")
        assert not any(k.startswith("test.") for k in _attrs(event))

    def test_it_ret_011_find_evaluated_trace_ids(self, runs, retriever):
        root = runs["online_root"]
        other = uuid.uuid4().hex
        assert retriever.find_evaluated_trace_ids([root.trace_id, other]) == {root.trace_id}
        assert retriever.find_evaluated_trace_ids(
            [root.trace_id], evaluator="online-judge", evaluation_name="online_quality"
        ) == {root.trace_id}
        assert retriever.find_evaluated_trace_ids([root.trace_id], evaluator="someone") == set()
        assert retriever.find_evaluated_trace_ids([]) == set()

    def test_it_ret_026_offline_runs_are_not_listed_as_traffic(self, runs, retriever):
        roots = retriever.list_root_spans(services=[runs["service"]], since=runs["since"])
        assert [r.trace_id for r in roots] == [runs["online_root"].trace_id]
        everything = retriever.list_root_spans(
            services=[runs["service"]], since=runs["since"], exclude_test_runs=False
        )
        assert len(everything) == 1 + 3 + 2  # online, evaluate() cases, Benchmark cases

    def test_it_ret_012_missing_evaluation_index_is_nothing_evaluated(self, request):
        for language in ("dsl", "ppl"):
            r = OpenSearchTraceRetriever(
                host=OPENSEARCH_URL,
                evaluation_index=f"sdkpy-it-missing-{uuid.uuid4().hex}",
                query_language=language,
            )
            assert r.find_evaluated_trace_ids(["0" * 32]) == set()

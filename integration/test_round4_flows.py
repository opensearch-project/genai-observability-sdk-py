# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Integration scenarios added in round 4 (integration/SCENARIOS.md), against the stack."""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import uuid
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import pytest
import requests
from botocore.credentials import Credentials
from forward_proxy import ForwardProxy
from it_helpers import (
    OPENSEARCH_URL,
    OTLP_GRPC_URL,
    OTLP_HTTP_URL,
    flush,
    wait_for_events,
    wait_for_spans,
)
from opentelemetry import propagate, trace
from sigv4_proxy import SigV4Proxy

from opensearch_genai_observability_sdk_py import (
    AwsSigV4Auth,
    AWSSigV4OTLPExporter,
    AWSSigV4OTLPLogExporter,
    Benchmark,
    EvalScore,
    Op,
    OpenSearchTraceRetriever,
    evaluate,
    observe,
    score,
    scorer,
)
from opensearch_genai_observability_sdk_py._internal import reset_warnings

register_mod = importlib.import_module("opensearch_genai_observability_sdk_py.register")
NAME = "gen_ai.evaluation.name"
RUN = "attributes.test.suite.run.id"
FAKE = Credentials("AKIDSDKPYINTEGRATION", "fake-secret-for-signature-checks", "fake-token")
REGION = "us-west-2"


def _trace_id() -> str:
    return format(trace.get_current_span().get_span_context().trace_id, "032x")


def _attrs(doc: dict[str, Any]) -> dict[str, Any]:
    return doc.get("attributes", {})


@pytest.fixture()
def fake_aws(monkeypatch: pytest.MonkeyPatch) -> Credentials:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", FAKE.access_key)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", FAKE.secret_key)
    monkeypatch.setenv("AWS_SESSION_TOKEN", FAKE.token)
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    return FAKE


def _bulk(index: str, docs: list[dict[str, Any]]) -> None:
    lines = []
    for doc in docs:
        lines += [json.dumps({"index": {"_index": index}}), json.dumps(doc)]
    resp = requests.post(
        f"{OPENSEARCH_URL}/_bulk",
        params={"refresh": "true"},
        data="\n".join(lines) + "\n",
        headers={"Content-Type": "application/x-ndjson"},
        timeout=60,
    )
    resp.raise_for_status()
    assert not resp.json()["errors"]


@pytest.fixture()
def custom_index() -> Iterator[str]:
    index = f"sdkpy-it-r4-{uuid.uuid4().hex[:10]}"
    yield index
    requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_it_cfg_011_benchmark_log_rejects_invalid_scores_before_sending(sdk, uid):
    sdk(batch=False)
    with Benchmark(name=f"bad-{uid}") as bench:
        bad_scores: list[Any] = [
            {"x": "high"},
            {"": 1.0},
            "x",
            ["not a score"],
            [EvalScore(name="", value=1.0)],
            [EvalScore(name="x", value="1")],  # type: ignore[arg-type]
            [EvalScore(name="x", value=1.0, passed="yes")],  # type: ignore[arg-type]
            [EvalScore(name="x", value=1.0, direction="up")],
            [EvalScore(name="x", value=1.0, evaluator_type="robot")],
        ]
        for bad in bad_scores:
            with pytest.raises(ValueError):
                bench.log(input="q", scores=bad)
        with pytest.raises(ValueError, match="evaluator_type"):
            bench.log(input="q", scores={"x": 1.0}, evaluator_type="robot")
        bench.log(input="q", scores={"valid": 1.0})
    flush()
    docs = wait_for_events({"term": {RUN: bench.run_id}}, 1)
    assert [_attrs(d)[NAME] for d in docs] == ["valid"]


def test_it_cfg_012_a_span_id_without_a_trace_id_is_stored_without_context(sdk, uid, caplog):
    sdk(batch=False)
    caplog.set_level(logging.WARNING)
    reset_warnings()
    score(f"lonely-{uid}", 1.0, span_id="b" * 16)
    flush()
    (event,) = wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"lonely-{uid}"}}, 1)
    assert not event.get("traceId") and not event.get("spanId")
    assert "span_id given without trace_id" in caplog.text


def test_it_cfg_013_a_run_name_that_is_not_a_string_is_rejected(sdk, uid):
    sdk(batch=False)
    ran = []
    with pytest.raises(ValueError, match="run_name must be a string"):
        evaluate(
            name=f"n-{uid}",
            task=lambda q: ran.append(q),
            data=[{"input": "q"}],
            scores=[],
            run_name=5,
        )
    assert ran == []


def test_it_cfg_014_sigv4_exporter_region_from_option_then_environment(monkeypatch, fake_aws):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    assert (
        AWSSigV4OTLPExporter(endpoint=f"{OTLP_HTTP_URL}/v1/traces", region="ap-south-1").region
        == "ap-south-1"
    )
    assert AWSSigV4OTLPExporter(endpoint=f"{OTLP_HTTP_URL}/v1/traces").region == "eu-west-1"
    monkeypatch.delenv("AWS_DEFAULT_REGION")
    assert AWSSigV4OTLPLogExporter(endpoint=f"{OTLP_HTTP_URL}/v1/logs").region == "us-east-1"
    monkeypatch.delenv("AWS_REGION")
    with unittest_mock_no_config_region(), pytest.raises(RuntimeError, match="No AWS region found"):
        AWSSigV4OTLPExporter(endpoint=f"{OTLP_HTTP_URL}/v1/traces")


def unittest_mock_no_config_region():
    """botocore without a configured region (the test machine may have one in ~/.aws/config)."""
    import unittest.mock

    import botocore.session

    real = botocore.session.get_session

    def session():
        s = real()
        s.set_config_variable("region", None)
        return s

    return unittest.mock.patch("botocore.session.get_session", session)


def test_it_ci_002_an_unknown_ci_override_key_is_ignored_with_a_warning(sdk, uid, caplog):
    sdk(batch=False)
    caplog.set_level(logging.WARNING)
    with Benchmark(
        name=f"ci-{uid}", ci_pipeline={"cicd.pipeline.name": "manual", "cicd.unknown": "x"}
    ) as bench:
        bench.log(input="q", scores={"x": 1.0})
    flush()
    (event,) = wait_for_events({"term": {RUN: bench.run_id}}, 1)
    assert _attrs(event)["cicd.pipeline.name"] == "manual"
    assert "cicd.unknown" not in _attrs(event)
    assert "'cicd.unknown' is not one of" in caplog.text


def test_it_edge_006_a_hex_id_is_read_with_or_without_0x(sdk, uid):
    sdk(batch=False)
    trace_id = uuid.uuid4().hex
    score(f"hex-{uid}", 1.0, trace_id=f"0x{trace_id.upper()}", span_id="0x" + "a" * 16)
    score(f"hex-{uid}", 0.5, trace_id=trace_id, span_id="a" * 16)
    flush()
    docs = wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"hex-{uid}"}}, 2)
    assert {(d["traceId"], d["spanId"]) for d in docs} == {(trace_id, "a" * 16)}


# ---------------------------------------------------------------------------
# Offline evaluation
# ---------------------------------------------------------------------------


def test_it_evl_012_a_case_stamps_a_sync_agent_and_a_failing_one(sdk, service, uid):
    sdk(batch=False)

    @observe(name="sync_agent", op=Op.INVOKE_AGENT)
    def agent(q: str) -> str:
        if q == "boom":
            raise RuntimeError("agent failed")
        return q

    with Benchmark(name=f"cases-{uid}") as bench:
        with bench.case(case_id="ok") as ok:
            agent("q")
        ok.log(scores={"x": 1.0})
        with pytest.raises(RuntimeError), bench.case(case_id="bad") as bad:
            agent("boom")
        bad.log(error="agent failed", error_type="RuntimeError", scores={"x": 0.0})
    flush()
    spans = {d["spanId"]: d for d in wait_for_spans(service, 2)}
    assert {_attrs(spans[c.span_id])["test.case.id"] for c in (ok, bad)} == {"ok", "bad"}
    events = {
        _attrs(d)["test.case.id"]: d for d in wait_for_events({"term": {RUN: bench.run_id}}, 2)
    }
    assert events["bad"]["spanId"] == bad.span_id
    assert _attrs(events["bad"])["error.type"] == "RuntimeError"


def test_it_evl_013_a_fail_is_not_replaced_by_a_later_pass(sdk, uid):
    sdk(batch=False)

    def judge(i, o, e):
        return [
            EvalScore(name="safety", value=0.1, label="fail"),
            EvalScore(name="safety", value=0.9, label="pass"),
        ]

    result = evaluate(name=f"fail-{uid}", task=lambda q: q, data=[{"input": "q"}], scores=[judge])
    case = result.cases[0]
    assert (case.status, case.scores, case.verdicts) == (
        "fail",
        {"safety": 0.1},
        {"safety": "fail"},
    )
    flush()
    docs = wait_for_events({"term": {RUN: result.summary.run_id}}, 2)
    assert sorted(_attrs(d)["gen_ai.evaluation.score.label"] for d in docs) == ["fail", "pass"]


def test_it_evl_014_an_anonymous_scorer_names_its_results_score(sdk, uid):
    sdk(batch=False)
    result = evaluate(
        name=f"anon-{uid}", task=lambda q: q, data=[{"input": "q"}], scores=[lambda i, o, e: 0.5]
    )
    flush()
    (event,) = wait_for_events({"term": {RUN: result.summary.run_id}}, 1)
    assert _attrs(event)[NAME] == "score"
    assert result.cases[0].scores == {"score": 0.5}


def test_it_evl_015_an_unused_declaration_warning_names_its_evaluator_once(sdk, uid, caplog):
    sdk(batch=False)
    caplog.set_level(logging.WARNING)

    @scorer(name="faith", evaluator="wrapper", threshold=0.5)
    def wrapper(i, o, e):
        return [EvalScore(name="faith", value=0.4, evaluator="deepeval.faithfulness")]

    for _ in range(2):
        evaluate(name=f"decl-{uid}", task=lambda q: q, data=[{"input": "q"}], scores=[wrapper])
    warnings = [r.getMessage() for r in caplog.records if "applied to no result" in r.getMessage()]
    assert len(warnings) == 1
    assert "'wrapper'" in warnings[0]


def test_it_evl_017_label_boolean_and_minimize_rule_are_verdicts(sdk, uid):
    sdk(batch=False)

    @scorer(name="latency", direction="minimize", threshold=2.0)
    def latency(i, o, e):
        return 3.0

    result = evaluate(
        name=f"verdicts-{uid}",
        task=lambda q: q,
        data=[{"input": "q"}],
        scores=[
            lambda i, o, e: EvalScore(name="label", value=None, label="FAIL"),
            lambda i, o, e: True,
            latency,
        ],
    )
    flush()
    docs = wait_for_events({"term": {RUN: result.summary.run_id}}, 3)
    labels = {_attrs(d)[NAME]: _attrs(d)["gen_ai.evaluation.score.label"] for d in docs}
    assert labels == {"label": "fail", "score": "pass", "latency": "fail"}


def test_it_evl_018_metadata_keeps_scalar_values_and_reserved_keys_warn_once(sdk, uid, caplog):
    sdk(batch=False)
    caplog.set_level(logging.WARNING)
    reset_warnings()
    metadata = {"team": "search", "attempt": 2, "nested": {"a": 1}, "test.suite.name": "spoofed"}
    score(f"meta-online-{uid}", 1.0, trace_id=uuid.uuid4().hex, attributes={"ok": 1, "bad": [1]})
    for _ in range(2):
        with Benchmark(name=f"meta-{uid}", metadata=metadata) as bench:
            bench.log(input="q", scores={"x": 1.0})
    flush()
    (event,) = wait_for_events({"term": {RUN: bench.run_id}}, 1)
    attrs = _attrs(event)
    assert (attrs["team"], attrs["attempt"]) == ("search", 2)
    assert "nested" not in attrs
    assert attrs["test.suite.name"] == f"meta-{uid}"
    assert caplog.text.count("'test.suite.name'") == 1
    assert caplog.text.count("'nested'") == 1
    (online,) = wait_for_events(
        {"term": {"attributes.gen_ai.evaluation.name": f"meta-online-{uid}"}}, 1
    )
    assert _attrs(online)["ok"] == 1 and "bad" not in _attrs(online)


def test_it_evl_019_a_failing_task_gets_an_error_result_per_scorer(sdk, uid):
    sdk(batch=False)

    def task(q):
        raise TimeoutError("agent timed out")

    result = evaluate(
        name=f"crash-{uid}",
        task=task,
        data=[{"input": "q"}],
        scores=[lambda i, o, e: 1.0, scorer(name="judge")(lambda i, o, e: 1.0)],
    )
    flush()
    docs = wait_for_events({"term": {RUN: result.summary.run_id}}, 2)
    assert sorted(_attrs(d)[NAME] for d in docs) == ["judge", "score"]
    for d in docs:
        assert _attrs(d)["error.type"] == "TimeoutError"
        assert "gen_ai.evaluation.score.value" not in _attrs(d)


def test_it_evl_020_expected_outputs_of_any_type_are_recorded(sdk, uid):
    sdk(batch=False)
    data = [
        {"input": "a", "case_id": "text", "expected": "Paris"},
        {"input": "b", "case_id": "json", "expected": {"city": "Paris", "n": [1, 2]}},
        {"input": "c", "case_id": "long", "expected": "x" * 9000},
    ]
    result = evaluate(name=f"exp-{uid}", task=lambda q: q, data=data, scores=[lambda i, o, e: 1.0])
    flush()
    docs = {
        _attrs(d)["test.case.id"]: _attrs(d)
        for d in wait_for_events({"term": {RUN: result.summary.run_id}}, 3)
    }
    assert docs["text"]["opensearch.test.case.expected"] == "Paris"
    assert json.loads(docs["json"]["opensearch.test.case.expected"]) == {
        "city": "Paris",
        "n": [1, 2],
    }
    assert len(docs["long"]["opensearch.test.case.expected"]) == 8192
    assert docs["long"]["opensearch.test.case.expected_truncated"] is True


def test_it_evl_021_an_offline_result_carries_the_evaluated_agent(sdk, uid):
    sdk(batch=False)
    tracer = trace.get_tracer("integration")

    def task(q):
        with tracer.start_as_current_span(
            "invoke_agent named",
            attributes={"gen_ai.agent.name": "named_agent", "gen_ai.agent.version": "4.2"},
        ):
            return q

    result = evaluate(
        name=f"agent-{uid}", task=task, data=[{"input": "q"}], scores=[lambda i, o, e: 1.0]
    )
    flush()
    (event,) = wait_for_events({"term": {RUN: result.summary.run_id}}, 1)
    assert (_attrs(event)["gen_ai.agent.name"], _attrs(event)["gen_ai.agent.version"]) == (
        "named_agent",
        "4.2",
    )


def test_it_evl_022_an_inline_score_under_a_remote_parent_or_unnamed_span(sdk, uid):
    sdk(batch=False, agent_name="default_agent", agent_version="1")
    tracer = trace.get_tracer("integration")
    remote = propagate.extract({"traceparent": f"00-{'3' * 32}-{'4' * 16}-01"})
    with tracer.start_as_current_span("handler", context=remote) as handler:
        score(f"inline-{uid}", 1.0)
        handler_ids = (
            format(handler.get_span_context().trace_id, "032x"),
            format(handler.get_span_context().span_id, "016x"),
        )
    with observe("plain_step"):
        score(f"inline-{uid}", 0.5)
    flush()
    docs = wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"inline-{uid}"}}, 2)
    by_value = {_attrs(d)["gen_ai.evaluation.score.value"]: d for d in docs}
    assert (by_value[1.0]["traceId"], by_value[1.0]["spanId"]) == handler_ids
    assert by_value[1.0]["traceId"] == "3" * 32
    for d in docs:
        assert _attrs(d)["gen_ai.agent.name"] == "default_agent"
        assert _attrs(d)["gen_ai.agent.version"] == "1"


def test_it_run_005_overlapping_runs_stamp_their_own_cases(sdk, service, uid):
    sdk(batch=False)

    @observe(name="overlap_agent", op=Op.INVOKE_AGENT)
    async def agent(q):
        await asyncio.sleep(0.05)
        return q

    async def run(bench, case_id):
        with bench.case(case_id=case_id) as case:
            await agent(case_id)
        case.log(scores={"x": 1.0})

    async def main(first, second):
        await asyncio.gather(run(first, "a1"), run(second, "b1"), run(first, "a2"))

    with Benchmark(name=f"ra-{uid}") as first, Benchmark(name=f"rb-{uid}") as second:
        asyncio.run(main(first, second))
    flush()
    spans = wait_for_spans(service, 3)
    stamped = {(_attrs(d)["test.suite.run.id"], _attrs(d)["test.case.id"]) for d in spans}
    assert stamped == {(first.run_id, "a1"), (second.run_id, "b1"), (first.run_id, "a2")}


def test_it_run_008_the_agents_own_name_wins_and_the_declared_version_fills_in(sdk, service, uid):
    sdk(batch=False)

    @observe(name="real_agent", op=Op.INVOKE_AGENT)
    def agent(q):
        return q

    with Benchmark(name=f"id-{uid}", agent_name="declared_agent", agent_version="7") as bench:
        with bench.case(case_id="c"):
            agent("q")
    flush()
    (span,) = wait_for_spans(service, 1)
    assert (_attrs(span)["gen_ai.agent.name"], _attrs(span)["gen_ai.agent.version"]) == (
        "real_agent",
        "7",
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def test_it_exp_009_the_sigv4_log_exporter_retries_a_503_and_the_result_lands(sdk, uid, fake_aws):
    with (
        SigV4Proxy(OTLP_HTTP_URL, fake_aws) as signing,
        ForwardProxy(signing.url, faults=[(503, {})]) as busy,
    ):
        sdk(
            traces_endpoint=f"{OTLP_HTTP_URL}/v1/traces",
            logs_endpoint=f"{busy.url}/v1/logs",
            sigv4={"service": "osis", "region": REGION},
            batch=False,
        )
        score(f"whole-{uid}", 3, trace_id=uuid.uuid4().hex)
        flush()
        (event,) = wait_for_events(
            {"term": {"attributes.gen_ai.evaluation.name": f"whole-{uid}"}}, 1
        )
        assert [s for _, s in busy.seen][:2] == [503, 200]
    assert _attrs(event)["gen_ai.evaluation.score.value"] == 3
    assert isinstance(_attrs(event)["gen_ai.evaluation.score.value"], int | float)


def test_it_sig_010_signed_gzipped_spans_with_headers_from_env_and_code(
    sdk, service, uid, fake_aws, monkeypatch
):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-from-env=env,x-both=env")
    with SigV4Proxy(OTLP_HTTP_URL, fake_aws) as signing:
        sdk(
            endpoint=signing.url,
            sigv4={"service": "osis", "region": REGION},
            compression="gzip",
            headers={"x-from-code": "code", "x-both": "code"},
            batch=False,
        )

        @observe(name="signed_gzip", op=Op.INVOKE_AGENT)
        def agent() -> str:
            return _trace_id()

        trace_id = agent()
        flush()
        (span,) = wait_for_spans(service, 1)
    assert span["traceId"] == trace_id
    traces = [r for r in signing.requests_seen if r.path == "/v1/traces"]
    assert traces and all(r.valid for r in traces)
    headers = traces[0].headers
    assert headers["content-encoding"] == "gzip"
    assert (headers["x-from-env"], headers["x-from-code"], headers["x-both"]) == (
        "env",
        "code",
        "code",
    )
    # Every header sent is signed, the custom ones and the encoding included.
    assert {"content-encoding", "content-type", "x-both", "x-from-code", "x-from-env"} <= set(
        traces[0].signed_headers
    )


@pytest.mark.parametrize(
    ("host", "service"),
    [
        ("https://abc.us-west-2.aoss.amazonaws.com", "aoss"),
        ("https://search-x.es.amazonaws.com", "es"),
    ],
)
def test_it_sig_011_the_sigv4_service_is_inferred_from_the_host(fake_aws, host, service):
    retriever = OpenSearchTraceRetriever(host=host, auth="aws_sigv4")
    signer = retriever._client.transport.kwargs["http_auth"]  # the RequestsAWSV4SignerAuth
    assert signer.service == service
    with pytest.raises(ValueError, match="auth.service"):
        OpenSearchTraceRetriever(host=host, auth=AwsSigV4Auth(service="s3"))


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_ret_034_service_filters_on_an_index_without_service_names(custom_index, language):
    keyword = {"type": "keyword"}
    requests.put(
        f"{OPENSEARCH_URL}/{custom_index}",
        json={
            "mappings": {
                "properties": {
                    "traceId": keyword,
                    "spanId": keyword,
                    "parentSpanId": keyword,
                    "startTime": {"type": "date_nanos"},
                    "attributes": {
                        "properties": {
                            "gen_ai": {
                                "properties": {"operation": {"properties": {"name": keyword}}}
                            }
                        }
                    },
                }
            }
        },
        timeout=30,
    ).raise_for_status()
    _bulk(
        custom_index,
        [
            {
                "traceId": "e" * 32,
                "spanId": "f" * 16,
                "parentSpanId": "",
                "startTime": "2026-01-01T00:00:00Z",
                "attributes": {"gen_ai.operation.name": "invoke_agent"},
            }
        ],
    )
    retriever = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=custom_index, query_language=language
    )
    since = datetime(2025, 1, 1)
    assert retriever.list_root_spans(since=since, services=["svc"]) == []
    assert len(retriever.list_root_spans(since=since, services=["", " "])) == 1


def test_it_ret_035_empty_requests_are_answered_without_a_query():
    with ForwardProxy(OPENSEARCH_URL) as proxy:
        for language in ("ppl", "dsl"):
            retriever = OpenSearchTraceRetriever(host=proxy.url, query_language=language)
            assert retriever.list_root_spans(max_results=0) == []
            assert retriever.find_evaluated_trace_ids([]) == set()
        assert proxy.seen == []


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_ret_036_message_shapes_instrumentations_write(custom_index, language):
    keyword = {"type": "keyword"}
    requests.put(
        f"{OPENSEARCH_URL}/{custom_index}",
        json={
            "mappings": {
                "properties": {
                    "traceId": keyword,
                    "spanId": keyword,
                    "parentSpanId": keyword,
                    "startTime": {"type": "date_nanos"},
                }
            }
        },
        timeout=30,
    ).raise_for_status()
    _bulk(
        custom_index,
        [
            {
                "traceId": "1" * 32,
                "spanId": "2" * 16,
                "parentSpanId": "",
                "startTime": "2026-01-01T00:00:00Z",
                "attributes": {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.input.messages": json.dumps(
                        {"role": "user", "parts": [{"type": "text", "content": "one object"}]}
                    ),
                    "gen_ai.output.messages": json.dumps(
                        [
                            {"role": "assistant", "content": "plain content"},
                            {"role": "assistant", "parts": [{"type": "image"}]},
                            None,
                        ]
                    ),
                },
            }
        ],
    )
    retriever = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=custom_index, query_language=language
    )
    (span,) = retriever.get_traces("1" * 32).traces[0].spans
    assert [(m.role, m.content) for m in span.input_messages] == [("user", "one object")]
    assert [(m.role, m.content) for m in span.output_messages] == [("assistant", "plain content")]


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


def test_it_trc_003_a_plain_function_records_name_input_and_output(sdk, service):
    sdk(batch=False)

    @observe
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, b=3) == 5
    flush()
    (span,) = wait_for_spans(service, 1)
    assert span["name"].endswith("add")
    assert json.loads(_attrs(span)["gen_ai.input.messages"]) == {"a": 2, "b": 3}
    assert _attrs(span)["gen_ai.output.messages"] == "5"
    assert "gen_ai.operation.name" not in _attrs(span)


def test_it_trc_004_generators_record_what_they_yielded_also_when_closed_early(sdk, service):
    sdk(batch=False)

    @observe(name="gen", op=Op.INVOKE_AGENT)
    def gen():
        yield from ("a", "b", "c")

    @observe(name="agen", op=Op.INVOKE_AGENT)
    async def agen():
        for item in ("x", "y"):
            yield item

    assert list(gen()) == ["a", "b", "c"]
    early = gen()
    next(early)
    early.close()

    async def consume():
        assert [i async for i in agen()] == ["x", "y"]
        # A streaming consumer that stops after the first chunk.
        stream = agen()
        assert await stream.__anext__() == "x"
        await stream.aclose()

    asyncio.run(consume())
    flush()
    outputs = sorted(_attrs(d)["gen_ai.output.messages"] for d in wait_for_spans(service, 4))
    assert outputs == ['["a", "b", "c"]', '["a"]', '["x", "y"]', '["x"]']


def test_it_trc_005_a_block_span_records_name_operation_and_kind(sdk, service):
    sdk(batch=False)
    with observe("lookup", op=Op.EXECUTE_TOOL, kind=trace.SpanKind.CLIENT) as span:
        span.set_attribute("inside", True)
    flush()
    (doc,) = wait_for_spans(service, 1)
    assert doc["name"] == "execute_tool lookup"
    assert doc["kind"] == "SPAN_KIND_CLIENT"
    assert _attrs(doc)["gen_ai.operation.name"] == "execute_tool"
    assert _attrs(doc)["inside"] is True


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


@pytest.fixture()
def otel_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL",
        "OTEL_EXPORTER_OTLP_COMPRESSION",
        "OTEL_EXPORTER_OTLP_LOGS_COMPRESSION",
        "OTEL_SERVICE_NAME",
        "OTEL_SERVICE_VERSION",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_it_trn_006_per_signal_env_traces_over_grpc_logs_over_http(
    sdk, service, uid, otel_env, caplog
):
    grpc_host = OTLP_GRPC_URL.split("://", 1)[1]
    otel_env.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", f"http://{grpc_host}")
    otel_env.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc")
    otel_env.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", f"{OTLP_HTTP_URL}/v1/logs")
    otel_env.setenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "thrift")  # invalid: ignored
    otel_env.setenv("OTEL_EXPORTER_OTLP_LOGS_COMPRESSION", "deflate")  # invalid: ignored
    caplog.set_level(logging.WARNING)
    sdk(endpoint=None, batch=False)

    @observe(name="env_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return _trace_id()

    trace_id = agent()
    score(f"env-{uid}", 1.0, trace_id=trace_id)
    flush()
    (span,) = wait_for_spans(service, 1)
    assert span["traceId"] == trace_id
    assert wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"env-{uid}"}}, 1)
    assert "Ignoring OTEL_EXPORTER_OTLP_LOGS_PROTOCOL='thrift'" in caplog.text
    assert "Ignoring OTEL_EXPORTER_OTLP_LOGS_COMPRESSION='deflate'" in caplog.text


def test_it_trn_007_a_grpc_endpoint_in_code_wins_over_an_http_env_protocol(sdk, service, otel_env):
    otel_env.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
    sdk(endpoint=OTLP_GRPC_URL, batch=False)

    @observe(name="grpc_code", op=Op.INVOKE_AGENT)
    def agent() -> None:
        return None

    agent()
    flush()
    assert wait_for_spans(service, 1)


def test_it_trn_008_results_carry_the_service_name_and_version(sdk, service, uid, otel_env):
    sdk(batch=False, service_version="3.1.4")
    score(f"res-{uid}", 1.0, trace_id=uuid.uuid4().hex)
    flush()
    (event,) = wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"res-{uid}"}}, 1)
    resource = event["resource"]["attributes"]
    assert (resource["service.name"], resource["service.version"]) == (service, "3.1.4")


def test_it_trn_009_with_nothing_configured_export_goes_to_the_otel_defaults(otel_env):
    """Resolved only, nothing exported: the defaults may be another stack's collector."""
    http = register_mod._resolve_signal("traces", None, None, None)
    logs = register_mod._resolve_signal("logs", None, None, None)
    grpc = register_mod._resolve_signal("traces", None, None, "grpc")
    assert (http.url, logs.url, grpc.url) == (
        "http://localhost:4318/v1/traces",
        "http://localhost:4318/v1/logs",
        "http://localhost:4317",
    )
    assert not http.configured

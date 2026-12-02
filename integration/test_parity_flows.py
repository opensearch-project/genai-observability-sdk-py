# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Flows both SDKs test against the stack (see SCENARIOS.md): runs, providers, indices."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime

import pytest
import requests
from it_helpers import (
    LOGS_INDEX,
    OPENSEARCH_URL,
    OTLP_HTTP_URL,
    evaluation_events,
    flush,
    reset_otel,
    wait_for_events,
    wait_for_spans,
)
from opentelemetry import propagate, trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from opensearch_genai_observability_sdk_py import (
    Benchmark,
    Op,
    OpenSearchTraceRetriever,
    evaluate,
    observe,
    score,
)

RUN = "attributes.test.suite.run.id"


def test_it_run_001_same_run_id_reports_into_one_run(sdk, uid):
    sdk(batch=False)
    run_id = f"shared-run-{uid}"
    for shard in ("a", "b"):
        evaluate(
            name=f"sharded-{uid}",
            task=lambda q: q,
            data=[{"input": f"{shard}-q", "case_id": f"{shard}-case"}],
            scores=[lambda i, o, e: 1.0],
            run_id=run_id,
        )
    flush()
    docs = wait_for_events({"term": {RUN: run_id}}, 2)
    assert {d["attributes"]["test.case.id"] for d in docs} == {"a-case", "b-case"}


def test_it_run_002_server_span_with_a_remote_parent_is_the_case_root(sdk, service, uid):
    """An HTTP handler in a case: its server span (remote parent) is stamped and parents results."""
    sdk(batch=False)
    tracer = trace.get_tracer("integration.http")
    remote = {"traceparent": f"00-{'1' * 32}-{'2' * 16}-01"}

    def handler(question: str) -> str:
        with tracer.start_as_current_span(
            "POST /ask", context=propagate.extract(remote), kind=trace.SpanKind.SERVER
        ):
            return question

    result = evaluate(
        name=f"remote-{uid}", task=handler, data=[{"input": "q"}], scores=[lambda i, o, e: 1.0]
    )
    flush()
    (span,) = wait_for_spans(service, 1)
    assert span["parentSpanId"] == "2" * 16
    assert span["attributes"]["test.suite.run.id"] == result.summary.run_id
    (event,) = wait_for_events({"term": {RUN: result.summary.run_id}}, 1)
    assert event["spanId"] == span["spanId"]


def test_it_run_003_run_labels_capped_and_blank_left_out(sdk, uid):
    sdk(batch=False)
    with Benchmark(name=f"labels-{uid}", run_name="   ", run_description="d" * 2000) as bench:
        bench.log(input="q", scores={"x": 1.0})
    flush()
    (event,) = wait_for_events({"term": {RUN: bench.run_id}}, 1)
    assert "opensearch.test.suite.run.name" not in event["attributes"]
    assert len(event["attributes"]["opensearch.test.suite.run.description"]) == 1024


def test_it_trn_005_enable_logs_false_exports_spans_only(sdk, service, uid):
    sdk(batch=False, enable_logs=False)

    @observe(name="spans_only", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return format(trace.get_current_span().get_span_context().trace_id, "032x")

    trace_id = agent()
    score(f"not-exported-{uid}", 1.0, trace_id=trace_id)
    flush()
    assert wait_for_spans(service, 1)
    time.sleep(3)  # the span is in; a result sent at the same time would be too
    assert (
        evaluation_events({"term": {"attributes.gen_ai.evaluation.name": f"not-exported-{uid}"}})
        == []
    )


def test_it_run_004_a_provider_the_app_built_is_stamped(uid):
    """No register(): evaluate() adds its stamping to the application's own provider."""
    reset_otel()
    service = f"sdkpy-it-own-{uid}"
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    provider.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{OTLP_HTTP_URL}/v1/traces"))
    )
    trace.set_tracer_provider(provider)
    try:

        @observe(name="own_agent", op=Op.INVOKE_AGENT)
        def agent(q: str) -> str:
            return q

        result = evaluate(name=f"own-{uid}", task=agent, data=[{"input": "q"}], scores=[])
        provider.force_flush()
        (span,) = wait_for_spans(service, 1)
        assert span["attributes"]["test.suite.run.id"] == result.summary.run_id
    finally:
        provider.shutdown()
        reset_otel()


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_ret_027_the_logs_index_has_no_roots_traces_or_results(language):
    retriever = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=LOGS_INDEX, evaluation_index=LOGS_INDEX, query_language=language
    )
    assert retriever.list_root_spans(since=datetime(2025, 1, 1)) == []
    assert retriever.get_traces(uuid.uuid4().hex).traces == []
    assert retriever.find_evaluated_trace_ids([uuid.uuid4().hex]) == set()


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_ret_019_parentless_root_wins_over_an_earlier_marked_span(language):
    index = f"sdkpy-it-roots-{uuid.uuid4().hex[:10]}"
    keyword = {"type": "keyword"}
    requests.put(
        f"{OPENSEARCH_URL}/{index}",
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
                            },
                        }
                    },
                }
            }
        },
        timeout=30,
    ).raise_for_status()
    trace_id = "f" * 32
    docs = [
        {  # marked, earlier, with a parent
            "traceId": trace_id,
            "spanId": "1" * 16,
            "parentSpanId": "9" * 16,
            "startTime": "2026-01-01T00:00:00Z",
            "attributes": {"derived.gen_ai.is_root": True, "gen_ai.operation.name": "invoke_agent"},
        },
        {  # parentless agent root, later
            "traceId": trace_id,
            "spanId": "2" * 16,
            "parentSpanId": "",
            "startTime": "2026-01-01T00:00:01Z",
            "attributes": {"gen_ai.operation.name": "invoke_agent"},
        },
    ]
    lines = []
    for doc in docs:
        lines += [json.dumps({"index": {"_index": index}}), json.dumps(doc)]
    requests.post(
        f"{OPENSEARCH_URL}/_bulk?refresh=true",
        data="\n".join(lines) + "\n",
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    ).raise_for_status()
    try:
        retriever = OpenSearchTraceRetriever(
            host=OPENSEARCH_URL, index=index, query_language=language
        )
        (root,) = retriever.list_root_spans(since=datetime(2025, 1, 1))
        assert root.span_id == "2" * 16
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


def test_it_evl_011_a_minimize_rule_fails_a_value_above_the_threshold(sdk, uid):
    sdk(batch=False)
    score(f"latency-{uid}", 3.0, trace_id=uuid.uuid4().hex, direction="minimize", threshold=2.0)
    flush()
    (event,) = wait_for_events({"term": {"attributes.gen_ai.evaluation.name": f"latency-{uid}"}}, 1)
    assert event["attributes"]["gen_ai.evaluation.score.label"] == "fail"

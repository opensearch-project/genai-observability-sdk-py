# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""CI pipeline detection and retriever behavior on indices that lack fields.

* An offline run inside GitHub Actions, GitLab CI or Jenkins stamps the
  OTel ``cicd.pipeline.*`` attributes on its agent spans and results.
* A span index whose documents have no agent root marker and no test run
  ids (another pipeline, or an index from before those existed), and an
  evaluation index without evaluator names: PPL leaves the unmapped fields
  out of the query instead of failing, and DSL and PPL agree.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL, flush, search, wait_for_events, wait_for_spans

from opensearch_genai_observability_sdk_py import (
    Benchmark,
    Op,
    OpenSearchTraceRetriever,
    evaluate,
    observe,
)

CI_ENVIRONMENTS = {
    "github": (
        {
            "GITHUB_ACTIONS": "true",
            "GITHUB_WORKFLOW": "agent-evals",
            "GITHUB_RUN_ID": "1001",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_REPOSITORY": "acme/agents",
        },
        ("agent-evals", "1001", "https://github.com/acme/agents/actions/runs/1001"),
    ),
    "gitlab": (
        {
            "GITLAB_CI": "true",
            "CI_PROJECT_PATH": "acme/agents",
            "CI_PIPELINE_ID": "2002",
            "CI_PIPELINE_URL": "https://gitlab.example/acme/agents/-/pipelines/2002",
        },
        ("acme/agents", "2002", "https://gitlab.example/acme/agents/-/pipelines/2002"),
    ),
    "jenkins": (
        {
            "JENKINS_URL": "https://jenkins.example/",
            "BUILD_ID": "3003",
            "JOB_NAME": "agent-evals",
            "BUILD_URL": "https://jenkins.example/job/agent-evals/3003/",
        },
        ("agent-evals", "3003", "https://jenkins.example/job/agent-evals/3003/"),
    ),
}
_CI_VARS = {name for env, _ in CI_ENVIRONMENTS.values() for name in env}


@pytest.mark.parametrize("ci", list(CI_ENVIRONMENTS))
def test_it_ci_001_offline_run_in_ci_is_stamped(ci, sdk, service, uid, monkeypatch):
    for name in _CI_VARS:
        monkeypatch.delenv(name, raising=False)
    env, (name, run_id, url) = CI_ENVIRONMENTS[ci]
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    sdk(batch=False)

    @observe(name="ci_agent", op=Op.INVOKE_AGENT)
    def agent(q: str) -> str:
        return q

    result = evaluate(
        name=f"ci-{uid}", task=agent, data=[{"input": "q"}], scores=[lambda i, o, e: True]
    )
    with Benchmark(name=f"ci-bench-{uid}") as bench:
        bench.log(input="q", scores={"x": 1.0})
    flush()
    expected = {
        "cicd.pipeline.name": name,
        "cicd.pipeline.run.id": run_id,
        "cicd.pipeline.run.url.full": url,
    }
    (span,) = wait_for_spans(service, 1)
    assert {k: span["attributes"][k] for k in expected} == expected
    for run in (result.summary.run_id, bench.run_id):
        (event,) = wait_for_events({"term": {"attributes.test.suite.run.id": run}}, 1)
        assert {k: event["attributes"][k] for k in expected} == expected


# ---------------------------------------------------------------------------
# Indices without the newer fields
# ---------------------------------------------------------------------------


def _bulk(index: str, docs: list[dict[str, Any]]) -> None:
    lines = []
    for doc in docs:
        lines.append(json.dumps({"index": {"_index": index}}))
        lines.append(json.dumps(doc))
    resp = requests.post(
        f"{OPENSEARCH_URL}/_bulk",
        params={"refresh": "true"},
        data="\n".join(lines) + "\n",
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    )
    resp.raise_for_status()
    assert not resp.json()["errors"], resp.text


def _plain_span_mapping() -> dict[str, Any]:
    keyword = {"type": "keyword"}
    return {
        "mappings": {
            "properties": {
                "traceId": keyword,
                "spanId": keyword,
                "parentSpanId": keyword,
                "serviceName": keyword,
                "name": keyword,
                "startTime": {"type": "date_nanos"},
                "endTime": {"type": "date_nanos"},
                "attributes": {
                    "properties": {
                        "gen_ai": {
                            "properties": {
                                "operation": {"properties": {"name": keyword}},
                                "conversation": {"properties": {"id": keyword}},
                            }
                        }
                    }
                },
            }
        }
    }


@pytest.fixture(scope="module")
def plain_indices() -> Iterator[dict[str, Any]]:
    """A span index with no marker, agent name or test run field; an evaluation index too."""
    uid = uuid.uuid4().hex[:12]
    spans_index = f"sdkpy-it-plain-spans-{uid}"
    evals_index = f"sdkpy-it-plain-evals-{uid}"
    now = datetime.now(timezone.utc)

    def at(seconds: int) -> str:
        return (now - timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%S.%f000Z")

    requests.put(f"{OPENSEARCH_URL}/{spans_index}", json=_plain_span_mapping(), timeout=30)
    traces = {"agent": uuid.uuid4().hex, "chat": uuid.uuid4().hex}
    _bulk(
        spans_index,
        [
            {
                "traceId": traces["agent"],
                "spanId": "a" * 16,
                "parentSpanId": "",
                "serviceName": "plain-svc",
                "name": "invoke_agent legacy",
                "startTime": at(30),
                "endTime": at(29),
                "attributes": {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.conversation.id": f"legacy-{uid}",
                },
            },
            {
                "traceId": traces["agent"],
                "spanId": "b" * 16,
                "parentSpanId": "a" * 16,
                "serviceName": "plain-svc",
                "name": "chat model",
                "startTime": at(29),
                "endTime": at(28),
                "attributes": {"gen_ai.operation.name": "chat"},
            },
            {
                "traceId": traces["chat"],
                "spanId": "c" * 16,
                "parentSpanId": "",
                "serviceName": "plain-svc",
                "name": "chat judge",
                "startTime": at(20),
                "endTime": at(19),
                "attributes": {"gen_ai.operation.name": "chat"},
            },
        ],
    )
    requests.put(
        f"{OPENSEARCH_URL}/{evals_index}",
        json={
            "mappings": {
                "properties": {"traceId": {"type": "keyword"}, "eventName": {"type": "keyword"}}
            }
        },
        timeout=30,
    )
    _bulk(evals_index, [{"traceId": traces["agent"], "eventName": "gen_ai.evaluation.result"}])
    yield {
        "spans": spans_index,
        "evals": evals_index,
        "traces": traces,
        "since": now - timedelta(minutes=5),
        "uid": uid,
    }
    for index in (spans_index, evals_index):
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@pytest.fixture(params=["dsl", "ppl"])
def plain(plain_indices, request) -> OpenSearchTraceRetriever:
    return OpenSearchTraceRetriever(
        host=OPENSEARCH_URL,
        index=plain_indices["spans"],
        evaluation_index=plain_indices["evals"],
        query_language=request.param,
    )


class TestIndicesWithoutNewerFields:
    def test_it_ret_020_roots_without_marker_or_test_run_fields(self, plain_indices, plain):
        roots = plain.list_root_spans(since=plain_indices["since"])
        assert [r.trace_id for r in roots] == [plain_indices["traces"]["agent"]]
        assert roots[0].name == "invoke_agent legacy"
        assert plain.list_root_spans(since=plain_indices["since"], exclude_test_runs=False)

    def test_it_ret_021_agent_name_filter_on_an_index_without_agent_names(
        self, plain_indices, plain
    ):
        assert plain.list_root_spans(since=plain_indices["since"], agent_name="legacy") == []

    def test_it_ret_022_service_filter(self, plain_indices, plain):
        since = plain_indices["since"]
        assert len(plain.list_root_spans(since=since, services=["plain-svc"])) == 1
        assert plain.list_root_spans(since=since, services=["other"]) == []

    def test_it_ret_023_conversation_lookup(self, plain_indices, plain):
        session = plain.get_traces(f"legacy-{plain_indices['uid']}")
        assert [t.trace_id for t in session.traces] == [plain_indices["traces"]["agent"]]
        assert len(session.traces[0].spans) == 2

    def test_it_ret_024_evaluation_index_without_evaluator_names(self, plain_indices, plain):
        agent_trace = plain_indices["traces"]["agent"]
        assert plain.find_evaluated_trace_ids([agent_trace]) == {agent_trace}
        assert plain.find_evaluated_trace_ids([agent_trace], evaluator="judge") == set()
        assert plain.find_evaluated_trace_ids([agent_trace], evaluation_name="x") == set()


def test_it_ret_025_an_index_with_no_genai_fields_at_all():
    """PPL on an index that has no GenAI field: nothing matches, nothing fails."""
    index = f"sdkpy-it-bare-{uuid.uuid4().hex[:12]}"
    mapping = {"traceId": {"type": "keyword"}, "parentSpanId": {"type": "keyword"}}
    requests.put(
        f"{OPENSEARCH_URL}/{index}", json={"mappings": {"properties": mapping}}, timeout=30
    )
    _bulk(index, [{"traceId": uuid.uuid4().hex, "parentSpanId": "", "startTime": "2026-01-01"}])
    try:
        for language in ("dsl", "ppl"):
            r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
            assert r.list_root_spans(since=datetime(2025, 1, 1)) == []
            assert r.get_traces("missing").traces == []
            # The same index configured as the evaluation index: nothing was evaluated.
            judged = OpenSearchTraceRetriever(
                host=OPENSEARCH_URL, evaluation_index=index, query_language=language
            )
            assert judged.find_evaluated_trace_ids([uuid.uuid4().hex]) == set()
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)
    assert search(index, {"match_all": {}}) == []

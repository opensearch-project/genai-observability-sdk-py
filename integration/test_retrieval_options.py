# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Retriever options and index shapes against the real OpenSearch.

A cluster without the SQL/PPL plugin (through a proxy that sends the PPL path
where OpenSearch has no handler), request timeouts, span indices written with
snake_case ids, and conversations found by the attribute older SDK versions
wrote.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import requests
from forward_proxy import ForwardProxy
from it_helpers import OPENSEARCH_URL, flush, wait_for_spans
from opensearchpy.exceptions import ConnectionTimeout
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import Op, OpenSearchTraceRetriever, observe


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


def test_it_ret_015_no_ppl_endpoint_points_to_dsl_which_still_works(sdk, service):
    sdk(batch=False)

    @observe(name="proxied_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return format(trace.get_current_span().get_span_context().trace_id, "032x")

    trace_id = agent()
    flush()
    wait_for_spans(service, 1)
    rewrite = lambda path: path.replace("/_plugins/_ppl", "/_plugins/_ppl_not_installed")  # noqa: E731
    with ForwardProxy(OPENSEARCH_URL, rewrite=rewrite) as proxy:
        ppl = OpenSearchTraceRetriever(host=proxy.url, max_retries=0)
        with pytest.raises(RuntimeError) as info:
            ppl.list_root_spans(services=[service])
        assert str(info.value) == (
            "OpenSearch has no PPL endpoint (/_plugins/_ppl). Install the SQL plugin, "
            'or pass query_language="dsl"'
        )
        assert info.value.__cause__.status_code == 400  # OpenSearch's own answer
        dsl = OpenSearchTraceRetriever(host=proxy.url, query_language="dsl")
        assert [r.trace_id for r in dsl.list_root_spans(services=[service])] == [trace_id]
        assert dsl.get_traces(trace_id).traces[0].trace_id == trace_id


def test_it_ret_028_a_tiny_timeout_times_out():
    retriever = OpenSearchTraceRetriever(host=OPENSEARCH_URL, timeout=0.0001, max_retries=0)
    with pytest.raises(ConnectionTimeout):
        retriever.list_root_spans(services=["sdkpy-it-nobody"])


@pytest.fixture(scope="module")
def snake_case_index() -> Iterator[str]:
    """Span documents a custom pipeline wrote: snake_case ids and end time, no name."""
    index = f"sdkpy-it-snake-{uuid.uuid4().hex[:10]}"
    keyword = {"type": "keyword"}
    requests.put(
        f"{OPENSEARCH_URL}/{index}",
        json={
            "mappings": {
                "properties": {
                    "traceId": keyword,
                    "spanId": keyword,
                    "span_id": keyword,
                    "parentSpanId": keyword,
                    "parent_span_id": keyword,
                    "startTime": {"type": "date_nanos"},
                }
            }
        },
        timeout=30,
    ).raise_for_status()
    _bulk(
        index,
        [
            {
                "traceId": "a" * 32,
                "span_id": "b" * 16,
                "parent_span_id": "c" * 16,
                "startTime": "2026-01-01T00:00:00.5Z",
                "end_time": "2026-01-01T00:00:01Z",
                "attributes": {"derived.gen_ai.is_root": True},
            }
        ],
    )
    yield index
    requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_ret_029_documents_with_snake_case_ids_are_not_read_as_spans(snake_case_index, language):
    retriever = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=snake_case_index, query_language=language
    )
    from datetime import datetime

    (root,) = retriever.list_root_spans(since=datetime(2025, 1, 1))
    # The trace is found by its camelCase traceId; its snake_case ids are not read.
    assert (root.trace_id, root.span_id, root.parent_span_id) == ("a" * 32, "", "")
    assert root.end_time == ""


@pytest.mark.parametrize("language", ["ppl", "dsl"])
def test_it_ret_030_conversation_by_the_older_attribute(language):
    index = f"sdkpy-it-legacy-{uuid.uuid4().hex[:10]}"
    keyword = {"type": "keyword"}
    requests.put(
        f"{OPENSEARCH_URL}/{index}",
        json={
            "mappings": {
                "properties": {
                    "traceId": keyword,
                    "spanId": keyword,
                    "startTime": {"type": "date_nanos"},
                    "attributes": {
                        "properties": {"conversation_id": keyword, "gen_ai": {"type": "object"}}
                    },
                }
            }
        },
        timeout=30,
    ).raise_for_status()
    try:
        _bulk(
            index,
            [
                {
                    "traceId": f"{t:032x}",
                    "spanId": f"{t:016x}",
                    "startTime": f"2026-01-01T00:00:0{t}Z",
                    "attributes": {"conversation_id": "older-sdk-conversation"},
                }
                for t in (1, 2)
            ],
        )
        retriever = OpenSearchTraceRetriever(
            host=OPENSEARCH_URL, index=index, query_language=language
        )
        session = retriever.get_traces("older-sdk-conversation")
        assert [t.trace_id for t in session.traces] == [f"{1:032x}", f"{2:032x}"]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


def test_it_ret_016_retry_on_timeout(sdk, service):
    """False: a timeout fails at once; a dropped connection is retried. True: timeouts retry."""
    from forward_proxy import DELAY, DROP

    sdk(batch=False)

    @observe(name="retry_agent", op=Op.INVOKE_AGENT)
    def agent() -> None:
        return None

    agent()
    flush()
    wait_for_spans(service, 1)
    slow = (DELAY, {"seconds": "2"})
    with ForwardProxy(OPENSEARCH_URL, faults=[slow]) as proxy:
        retriever = OpenSearchTraceRetriever(
            host=proxy.url, query_language="dsl", timeout=0.5, retry_on_timeout=False
        )
        with pytest.raises(ConnectionTimeout):
            retriever.list_root_spans(services=[service])
        assert [s for _, s in proxy.seen] == [DELAY]
    with ForwardProxy(OPENSEARCH_URL, faults=[(DROP, {})]) as proxy:
        retriever = OpenSearchTraceRetriever(
            host=proxy.url, query_language="dsl", timeout=5, retry_on_timeout=False
        )
        assert len(retriever.list_root_spans(services=[service])) == 1
        assert [s for _, s in proxy.seen][:2] == [DROP, 200]
    with ForwardProxy(OPENSEARCH_URL, faults=[slow]) as proxy:
        retriever = OpenSearchTraceRetriever(host=proxy.url, query_language="dsl", timeout=0.5)
        assert len(retriever.list_root_spans(services=[service])) == 1
        assert [s for _, s in proxy.seen][:2] == [DELAY, 200] or DELAY in [s for _, s in proxy.seen]

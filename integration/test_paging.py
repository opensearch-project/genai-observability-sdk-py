# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Paged reads past the cluster's PPL row cap, in both query languages.

PPL cuts every answer at the cluster setting ``plugins.query.size_limit``
without an error. The tests lower it to 7 (and restore it), read with a small
``page_size``, and check that PPL and DSL return the same records, also for
more spans than the cap in one millisecond, and that the limits cap the
result.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL, flush, wait_for_spans
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import Op, OpenSearchTraceRetriever, enrich, observe

CAP = 7


def _set_size_limit(value: int | None) -> None:
    resp = requests.put(
        f"{OPENSEARCH_URL}/_cluster/settings",
        json={"persistent": {"plugins.query.size_limit": value}},
        timeout=30,
    )
    resp.raise_for_status()


@pytest.fixture()
def small_cap() -> Iterator[int]:
    """``plugins.query.size_limit`` lowered to CAP for the test, then reset."""
    _set_size_limit(CAP)
    try:
        yield CAP
    finally:
        _set_size_limit(None)


PAGE_SIZES = [1000, 5]  # the default, and one smaller than the cap


def _retrievers(
    page_size: int = 1000, **kwargs: Any
) -> tuple[OpenSearchTraceRetriever, OpenSearchTraceRetriever]:
    dsl = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, query_language="dsl", page_size=page_size, **kwargs
    )
    ppl = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, query_language="ppl", page_size=page_size, **kwargs
    )
    return dsl, ppl


def _instant(stamp: str, nanos: str) -> str:
    """``stamp`` + 9 fraction digits, written the way Data Prepper (Java ``Instant``) writes them.

    Instant drops trailing groups of three zeros (``.123``, ``.123456``, ``.123456789``).
    """
    fraction = stamp.rsplit(".", 1)[1] + nanos
    while fraction.endswith("000") and len(fraction) > 3:
        fraction = fraction[:-3]
    return f"{stamp.rsplit('.', 1)[0]}.{fraction}Z"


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


@pytest.fixture(scope="module")
def one_millisecond_index() -> Iterator[dict[str, Any]]:
    """A 40-span trace, 15 of them in one millisecond, and 4 more one-span traces."""
    index = f"sdkpy-it-paging-{uuid.uuid4().hex[:10]}"
    keyword = {"type": "keyword"}
    requests.put(
        f"{OPENSEARCH_URL}/{index}",
        json={
            "mappings": {
                "properties": {
                    "traceId": keyword,
                    "spanId": keyword,
                    "parentSpanId": keyword,
                    "serviceName": keyword,
                    "startTime": {"type": "date_nanos"},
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
        },
        timeout=30,
    ).raise_for_status()
    now = datetime.now(timezone.utc).replace(microsecond=123000)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
    big = "a" * 32
    docs = [
        {
            "traceId": big,
            "spanId": f"{(i * 7) % 40:016d}",  # span ids out of time order
            "parentSpanId": "" if i == 0 else f"{0:016d}",
            "serviceName": "paging-svc",
            "name": "invoke_agent big" if i == 0 else f"tool {i}",
            # 15 spans nanoseconds apart in one millisecond, then one per millisecond.
            "startTime": _instant(stamp, f"{i:06d}") if i < 15 else f"{stamp[:-3]}{200 + i:03d}Z",
            "attributes": {
                "gen_ai.operation.name": "invoke_agent" if i == 0 else "execute_tool",
                "gen_ai.conversation.id": "paging-conversation",
            },
        }
        for i in range(40)
    ]
    others = [f"{t:032x}" for t in range(1, 5)]
    for n, trace_id in enumerate(others):
        docs.append(
            {
                "traceId": trace_id,
                "spanId": f"{100 + n:016d}",
                "parentSpanId": "",
                "serviceName": "paging-svc",
                "name": "invoke_agent other",
                # Same millisecond as the big trace's root, for two of them.
                "startTime": _instant(stamp, f"{900000 + n:06d}")
                if n < 2
                else f"{stamp[:-3]}{456 + n}Z",
                "attributes": {
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.conversation.id": "paging-conversation",
                },
            }
        )
    _bulk(index, docs)
    yield {"index": index, "big": big, "since": now - timedelta(minutes=1)}
    requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@pytest.mark.parametrize("page_size", PAGE_SIZES)
def test_it_ret_013_more_spans_in_one_millisecond_than_the_cap(
    one_millisecond_index, small_cap, page_size
):
    dsl, ppl = _retrievers(page_size, index=one_millisecond_index["index"])
    big = one_millisecond_index["big"]
    by_dsl, by_ppl = dsl.get_traces(big), ppl.get_traces(big)
    assert by_dsl == by_ppl
    spans = by_ppl.traces[0].spans
    assert len(spans) == 40 > small_cap
    assert len({s.span_id for s in spans}) == 40  # no duplicates
    in_one_ms = [s for s in spans if s.start_time[:23] == spans[0].start_time[:23]]
    assert len(in_one_ms) == 15 > small_cap
    whole = ppl.get_traces("paging-conversation")
    assert whole == dsl.get_traces("paging-conversation")
    assert len(whole.traces) == 5 and sum(len(t.spans) for t in whole.traces) == 44
    roots = ppl.list_root_spans(since=one_millisecond_index["since"], exclude_test_runs=False)
    assert roots == dsl.list_root_spans(
        since=one_millisecond_index["since"], exclude_test_runs=False
    )
    assert len(roots) == 5


@pytest.mark.parametrize("page_size", PAGE_SIZES)
def test_it_ret_014_limits_cap_the_result_across_pages(one_millisecond_index, small_cap, page_size):
    dsl, ppl = _retrievers(page_size, index=one_millisecond_index["index"])
    big = one_millisecond_index["big"]
    for max_spans in (1, small_cap, 10, 15, 39):
        by_dsl = dsl.get_traces(big, max_spans=max_spans)
        by_ppl = ppl.get_traces(big, max_spans=max_spans)
        assert by_dsl == by_ppl
        assert sum(len(t.spans) for t in by_ppl.traces) == max_spans
        assert by_ppl.truncated is True
    conversation = ppl.get_traces("paging-conversation", max_traces=2)
    assert conversation == dsl.get_traces("paging-conversation", max_traces=2)
    assert len(conversation.traces) == 2 and conversation.truncated is True
    since = one_millisecond_index["since"]
    for max_results in (1, 2, 3):
        kwargs = {"since": since, "max_results": max_results, "exclude_test_runs": False}
        assert len(ppl.list_root_spans(**kwargs)) == max_results
        assert ppl.list_root_spans(**kwargs) == dsl.list_root_spans(**kwargs)
    for retriever in (dsl, ppl):
        with pytest.raises(ValueError, match="max_spans must be a positive integer"):
            retriever.get_traces(big, max_spans=0)
        with pytest.raises(ValueError, match="max_traces must be a positive integer"):
            retriever.get_traces(big, max_traces=-1)
        assert retriever.list_root_spans(max_results=0) == []


def test_it_ret_013_sdk_trace_with_more_spans_than_the_cap(sdk, service, small_cap):
    """A real trace from register(): more spans than the cap, most in shared milliseconds."""
    sdk(batch=True)

    @observe(name="wide_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        enrich(session_id=f"paging-{service}")
        for i in range(30):
            with observe(f"step{i}", op=Op.EXECUTE_TOOL):
                pass
        return format(trace.get_current_span().get_span_context().trace_id, "032x")

    trace_ids = [agent() for _ in range(3)]
    flush()
    wait_for_spans(service, 3 * 31)
    dsl, ppl = _retrievers()
    for identifier in (trace_ids[0], f"paging-{service}"):
        by_dsl, by_ppl = dsl.get_traces(identifier), ppl.get_traces(identifier)
        assert by_dsl == by_ppl
    assert sum(len(t.spans) for t in by_ppl.traces) == 3 * 31
    roots = ppl.list_root_spans(services=[service], max_results=2)
    assert roots == dsl.list_root_spans(services=[service], max_results=2)
    assert len(roots) == 2
    found = ppl.find_evaluated_trace_ids(trace_ids)
    assert found == dsl.find_evaluated_trace_ids(trace_ids) == set()

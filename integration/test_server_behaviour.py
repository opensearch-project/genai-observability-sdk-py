# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Server behaviour the reads rely on, pinned on a real OpenSearch in both query
languages: how PPL unescapes the SDK's string literals, ``cast(<time> as string)``
of fractions that end in zeros, float literals in attribute filters, and DSL
``min``/``max`` on ``date_nanos`` when paging traces. Each test writes an index of
its own with the bulk API and deletes it afterwards.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL
from test_reads import ALL, LANGUAGES, SPAN_MAPPING, _at, _bulk, _every_page, _index, _span

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever


def _own(docs: list[dict[str, Any]], **properties: Any) -> Iterator[str]:
    index = f"sdkpy-server-{uuid.uuid4().hex[:10]}"
    _index(index, {**SPAN_MAPPING, **properties})
    _bulk(index, docs)
    try:
        yield index
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


# A quote, a doubled quote, a backslash before a quote, before a letter and at the end.
SESSION = "s'1\\2"
AGENT = "it's \\agent\\'"
TRACE = "t''\\n\\"
VALUE = "v\\'\"w\\\\"


def _tricky(trace_id: str, span_id: str, change: Any) -> dict[str, Any]:
    return _span(
        change(trace_id),
        span_id,
        "1Z",
        "2Z",
        gen_ai__operation__name="invoke_agent",
        gen_ai__conversation__id=change(SESSION),
        gen_ai__agent__name=change(AGENT),
        it__text=change(VALUE),
    )


@pytest.fixture(scope="module")
def escaped_index() -> Iterator[str]:
    # Decoys: the same values without their backslashes, and with them doubled (as the
    # literal would be read if the server did not unescape it).
    yield from _own(
        [
            _tricky(TRACE, "q1", lambda v: v),
            _tricky(TRACE + "-lost", "q2", lambda v: v.replace("\\", "")),
            _tricky(TRACE + "-kept", "q3", lambda v: v.replace("\\", "\\\\")),
        ]
    )


@LANGUAGES
def test_it_ret_058_quotes_and_backslashes_read_back_exactly(escaped_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=escaped_index, query_language=language)
    session = r.get_session(SESSION)
    assert session is not None
    assert [(t.trace_id, [s.span_id for s in t.spans]) for t in session.traces] == [(TRACE, ["q1"])]
    trace_record = r.get_trace(TRACE)
    assert trace_record is not None and [s.span_id for s in trace_record.spans] == ["q1"]
    assert [s.span_id for s in r.list_spans(**ALL, agent_name=AGENT)] == ["q1"]
    assert [s.span_id for s in r.list_spans(**ALL, attributes={"it.text": VALUE})] == ["q1"]
    assert [s.agent_name for s in r.list_spans(**ALL, trace_ids=TRACE)] == [AGENT]


@pytest.fixture(scope="module")
def zeros_index() -> Iterator[str]:
    # One trace per span: z0 on the whole millisecond, z5 and z51 within it, their
    # fractions ending in zeros.
    yield from _own(
        [
            _span("z0", "z0", "1.000Z", "3Z"),
            _span("z5", "z5", "1.000500Z", "3Z"),
            _span("z51", "z51", "1.000510Z", "3Z"),
        ]
    )


@LANGUAGES
def test_it_ret_059_sub_millisecond_bounds_on_fractions_that_end_in_zeros(zeros_index, language):
    r = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=zeros_index, query_language=language, page_size=1
    )

    def spans(start: str, end: str, **kw: Any) -> list[str]:
        return [s.span_id for s in r.list_spans(from_time=_at(start), to_time=_at(end), **kw)]

    # from_time inclusive, to_time exclusive, at each edge of 1.0005 and 1.00051.
    assert spans("1.0005", "1.00051") == ["z5"]
    assert spans("1.0005", "1.000511") == ["z5", "z51"]
    assert spans("1.000501", "2") == ["z51"]
    assert spans("1.00051", "2") == ["z51"]
    assert spans("1.000511", "2") == []
    assert spans("0", "1.0005") == ["z0"]
    assert spans("0", "1.000501") == ["z0", "z5"]
    assert spans("0", "1.00051") == ["z0", "z5"]
    assert spans("1", "1.001") == ["z0", "z5", "z51"]
    assert spans("1.000001", "1.001", sort=("startTime", "desc")) == ["z51", "z5"]
    # A trace by its start, at the same edges.
    assert r.get_trace("z5", from_time=_at("1.0005")) is not None
    assert r.get_trace("z5", from_time=_at("1.000501")) is None
    # Pages of one, keyed by those starts.
    assert _every_page(r.page_traces, "traces", **ALL, page_size=1) == ["z51", "z5", "z0"]
    asc = _every_page(r.page_traces, "traces", **ALL, page_size=1, sort=("startTime", "asc"))
    assert asc == ["z0", "z5", "z51"]


FLOATS = {"f15": 1.5, "f7": 1e-7, "f16": 1e16, "f21": 1e21}


@pytest.fixture(scope="module")
def floats_index() -> Iterator[str]:
    yield from _own(
        [_span(name, name, "1Z", "2Z", it__number=value) for name, value in FLOATS.items()],
        attributes={"properties": {"it": {"properties": {"number": {"type": "double"}}}}},
    )


@LANGUAGES
def test_it_ret_060_float_attribute_filters_match_exactly(floats_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=floats_index, query_language=language)

    def matching(value: float) -> list[str]:
        return [s.span_id for s in r.list_spans(**ALL, attributes={"it.number": value})]

    for name, value in FLOATS.items():
        assert matching(value) == [name], value
    assert matching(2.5) == []
    assert matching(1e-8) == []


def _start_trace(trace_id: str, start: str, end: str) -> list[dict[str, Any]]:
    """A root from ``start`` to ``end`` and a child inside it: the trace's earliest start
    and latest end are the root's."""
    return [
        _span(trace_id, f"{trace_id}-r", start, end),
        _span(trace_id, f"{trace_id}-c", "2.5Z", "3Z", parent=f"{trace_id}-r"),
    ]


@pytest.fixture(scope="module")
def nanos_index() -> Iterator[str]:
    # Six traces starting (and ending) within one millisecond, their ids in the reverse
    # order of their starts, and two at the next millisecond.
    docs = []
    for i, trace_id in enumerate(["n-f", "n-e", "n-d", "n-c", "n-b", "n-a"], start=1):
        docs += _start_trace(trace_id, f"2.000{i}00Z", f"4.000{i}00Z")
    docs += _start_trace("m-b", "2.001Z", "4.001Z") + _start_trace("m-a", "2.001Z", "4.001Z")
    yield from _own(docs)


NANO_TRACES = ["m-a", "m-b", "n-a", "n-b", "n-c", "n-d", "n-e", "n-f"]


@pytest.mark.parametrize(
    "sort",
    [None, ("startTime", "asc"), ("endTime", "desc"), ("endTime", "asc")],
    ids=lambda s: "-".join(s) if s else "default",
)
@pytest.mark.parametrize("page_size", [1, 4])
def test_it_ret_061_trace_pages_within_one_millisecond_dsl_as_ppl(nanos_index, sort, page_size):
    orders = {
        language: _every_page(
            OpenSearchTraceRetriever(
                host=OPENSEARCH_URL, index=nanos_index, query_language=language
            ).page_traces,
            "traces",
            **ALL,
            sort=sort,
            page_size=page_size,
        )
        for language in ("dsl", "ppl")
    }
    assert orders["dsl"] == orders["ppl"]
    assert sorted(orders["dsl"]) == NANO_TRACES  # each trace once
    # The two traces of the later millisecond come first newest first, last oldest first.
    later = orders["dsl"][-2:] if sort is not None and sort[1] == "asc" else orders["dsl"][:2]
    assert sorted(later) == ["m-a", "m-b"]

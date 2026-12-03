# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""page_traces() / page_sessions(): exact cursor-paged list reads (round 14).

The same data in both languages: DSL through dsl_fake.py, PPL through
ppl_fake.py (stats keys computed from its span rows), so a page is the same
in both.
"""

from __future__ import annotations

import base64
import json
import unittest.mock
from datetime import datetime, timezone
from typing import Any

import pytest

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever, TracePage
from opensearch_genai_observability_sdk_py import retrieval as rt

from . import dsl_fake
from .ppl_fake import FakePpl

DAY = "2026-03-01"
WINDOW = {
    "from_time": datetime(2026, 3, 1, 10, tzinfo=timezone.utc),
    "to_time": datetime(2026, 3, 1, 11, tzinfo=timezone.utc),
}
ORDERS = [
    ("startTime", "desc"),
    ("startTime", "asc"),
    ("endTime", "desc"),
    ("endTime", "asc"),
]


def _iso(clock: str) -> str:
    return f"{DAY}T10:{clock}Z"


def _ppl_time(clock: str) -> str:
    return f"{DAY} 10:{clock}"


# (trace, span, start, end, session): t0..t5, t2 and t3 tied at the same nanosecond
# on both keys; t5 has a span outside the window; t4 is in session b on its
# earliest span and a on a later one.
SPANS = [
    ("t0", "a", "00:01.000000000", "00:09.000000000", "a"),
    ("t0", "b", "00:02.000000000", "00:03.000000000", ""),
    ("t1", "a", "00:04.000000000", "00:05.000000000", "a"),
    ("t2", "a", "00:06.000000007", "00:07.000000007", "c"),
    ("t3", "a", "00:06.000000007", "00:07.000000007", "c"),
    ("t4", "a", "00:08.000000000", "00:08.500000000", "b"),
    ("t4", "b", "00:08.100000000", "00:08.200000000", "a"),
    ("t5", "a", "00:10.000000000", "00:11.000000000", "d"),
    ("t5", "b", "59:59.999000000", "59:59.999500000", ""),
]


def _dsl(spans=SPANS) -> OpenSearchTraceRetriever:
    docs = []
    for tid, sid, start, end, session in spans:
        extra = {"gen_ai__conversation__id": session} if session else {}
        docs.append(dsl_fake.span(tid, sid, _iso(start), _iso(end), **extra))
    return OpenSearchTraceRetriever(
        client=dsl_fake.FakeDsl(docs), query_language="dsl", page_size=2
    )


def _ppl(spans=SPANS) -> OpenSearchTraceRetriever:
    rows = [
        {
            "traceId": tid,
            "spanId": sid,
            "parentSpanId": "",
            "name": "span",
            "startTime": _ppl_time(start),
            "endTime": _ppl_time(end),
            "attributes": {"gen_ai": {"conversation": {"id": session}}} if session else {},
        }
        for tid, sid, start, end, session in spans
    ]
    client = unittest.mock.MagicMock()
    client.transport.perform_request.side_effect = FakePpl(spans=rows, by_trace_ids=True)
    return OpenSearchTraceRetriever(client=client, query_language="ppl", page_size=2)


def _all_pages(r: OpenSearchTraceRetriever, **kw: Any) -> list[list[str]]:
    pages, cursor = [], None
    while True:
        page = r.page_traces(cursor=cursor, **kw)
        pages.append([t.trace_id for t in page.traces])
        cursor = page.next_cursor
        if cursor is None:
            return pages


EXPECTED = {
    # Keys to the millisecond, ties by trace id in the same direction.
    ("startTime", "desc"): ["t5", "t4", "t3", "t2", "t1", "t0"],
    ("startTime", "asc"): ["t0", "t1", "t2", "t3", "t4", "t5"],
    ("endTime", "desc"): ["t5", "t0", "t4", "t3", "t2", "t1"],
    ("endTime", "asc"): ["t1", "t2", "t3", "t4", "t0", "t5"],
}


@pytest.mark.parametrize("sort", ORDERS)
@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_108_pages_return_each_trace_once_in_order(make, sort):
    pages = _all_pages(make(), page_size=4, sort=sort, **WINDOW)
    assert pages[0] == EXPECTED[sort][:4] and pages[1] == EXPECTED[sort][4:]
    assert len(pages) == 2
    # A page exactly full of the last traces: one more, empty page has no cursor.
    exact = _all_pages(make(), page_size=3, sort=sort, **WINDOW)
    assert [t for p in exact for t in p] == EXPECTED[sort]
    assert exact[-1] == [] or len(exact) == 2
    ones = _all_pages(make(), page_size=1, sort=sort, **WINDOW)
    assert [t for p in ones for t in p] == EXPECTED[sort]


def test_ut_ret_108_ppl_equals_dsl_with_filters_and_spans_read_whole():
    for make in (_dsl, _ppl):
        page = make().page_traces(page_size=10, **WINDOW)
        t5 = next(t for t in page.traces if t.trace_id == "t5")
        # Whole: the span outside the window too.
        assert sorted(s.span_id for s in t5.spans) == ["a", "b"]
        assert not any(t.truncated for t in page.traces)


def test_ut_ret_110_a_filtered_read_orders_traces_by_their_matching_spans():
    r = _dsl()
    # Window on the start of t0's second span only: t0 is keyed at 2 s.
    late = r.page_traces(
        from_time=datetime(2026, 3, 1, 10, 0, 2, tzinfo=timezone.utc),
        to_time=datetime(2026, 3, 1, 10, 0, 5, tzinfo=timezone.utc),
        sort=("startTime", "asc"),
    )
    assert [t.trace_id for t in late.traces] == ["t0", "t1"]
    assert len(late.traces[0].spans) == 2  # returned whole
    # A filter on one span: t4 matches by its session-a span only.
    by_session = r.page_traces(session_id="a", sort=("startTime", "asc"), **WINDOW)
    assert [t.trace_id for t in by_session.traces] == ["t0", "t1", "t4"]


def test_ut_ret_109_cursor_errors_and_the_frozen_default_window(monkeypatch):
    r = _dsl()
    first = r.page_traces(page_size=1, **WINDOW)
    assert first.next_cursor is not None
    with pytest.raises(ValueError, match="cursor does not match this query"):
        r.page_traces(page_size=1, cursor=first.next_cursor, services="other", **WINDOW)
    with pytest.raises(ValueError, match="cursor does not match this query"):
        r.page_traces(cursor=first.next_cursor, sort=("startTime", "asc"), **WINDOW)
    with pytest.raises(ValueError, match="cursor does not match this query"):
        r.page_sessions(cursor=first.next_cursor, **WINDOW)
    with pytest.raises(ValueError, match="cursor does not match this query"):
        r.page_traces(
            cursor=first.next_cursor,
            from_time=WINDOW["from_time"],
            to_time=datetime(2026, 3, 1, 12, tzinfo=timezone.utc),
        )
    for bad in ("", "!!!", base64.urlsafe_b64encode(b"[1]").decode(), 5):
        with pytest.raises(ValueError, match="not a valid page cursor"):
            r.page_traces(cursor=bad, **WINDOW)  # type: ignore[arg-type]
    body = json.loads(base64.urlsafe_b64decode(first.next_cursor + "=="))
    assert list(body) == ["v", "kind", "sort", "time_field", "window", "key", "q"]
    assert body["key"] == ["2026-03-01T10:00:10.000Z", "t5"]
    body["window"] = ["not a time", None]
    forged = base64.urlsafe_b64encode(json.dumps(body).encode()).decode()
    with pytest.raises(ValueError, match="not a valid page cursor"):
        r.page_traces(cursor=forged)
    body["window"] = [5, None]
    forged = base64.urlsafe_b64encode(json.dumps(body).encode()).decode()
    with pytest.raises(ValueError, match="not a valid page cursor"):
        r.page_traces(cursor=forged)
    # The default window is resolved on the first page and kept by the cursor.
    now = datetime(2026, 3, 1, 10, 10, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ANN001, ANN206
            return now

    monkeypatch.setattr(rt._sq, "datetime", Clock)
    page = r.page_traces(page_size=1)
    assert [t.trace_id for t in page.traces] == ["t5"]
    now = datetime(2026, 3, 1, 12, tzinfo=timezone.utc)  # the window has moved on
    nxt = r.page_traces(page_size=1, cursor=page.next_cursor)
    assert [t.trace_id for t in nxt.traces] == ["t4"]


def test_ut_ret_111_truncated_only_on_the_trace_the_budget_cuts():
    for make in (_dsl, _ppl):
        r = make()
        page = r.page_traces(page_size=10, max_spans=4, sort=("startTime", "asc"), **WINDOW)
        # t0 (2 spans), t1 (1), t2 (1) fit; t3 does not: it is left to the next page,
        # which reads it with a fresh budget. No trace is cut.
        assert [(t.trace_id, len(t.spans), t.truncated) for t in page.traces] == [
            ("t0", 2, False),
            ("t1", 1, False),
            ("t2", 1, False),
        ]
        nxt = r.page_traces(
            page_size=10, max_spans=4, sort=("startTime", "asc"), cursor=page.next_cursor, **WINDOW
        )
        assert [t.trace_id for t in nxt.traces] == ["t3", "t4"]
        # The first trace alone is larger than the budget: returned cut, and the next
        # page goes on after it.
        cut = r.page_traces(page_size=10, max_spans=1, sort=("startTime", "asc"), **WINDOW)
        assert [(t.trace_id, len(t.spans), t.truncated) for t in cut.traces] == [("t0", 1, True)]
        after = r.page_traces(
            page_size=1, max_spans=1, sort=("startTime", "asc"), cursor=cut.next_cursor, **WINDOW
        )
        assert [t.trace_id for t in after.traces] == ["t1"]


def test_ut_ret_111_a_trace_deleted_before_its_read_is_left_out(monkeypatch):
    r = _dsl()
    real = r._candidates

    def trace_keys(*args, **kw):
        keys = real(*args, **kw)
        # t1 is deleted between the key read and the span read.
        r._client.docs = [d for d in r._client.docs if d["traceId"] != "t1"]
        return keys

    monkeypatch.setattr(r, "_candidates", trace_keys)
    page = r.page_traces(page_size=10, sort=("startTime", "asc"), **WINDOW)
    assert "t1" not in [t.trace_id for t in page.traces]
    budget = r.page_traces(page_size=10, max_spans=3, sort=("startTime", "asc"), **WINDOW)
    assert [(t.trace_id, t.truncated) for t in budget.traces] == [("t0", False), ("t2", False)]
    assert r.page_traces(model="none", **WINDOW) == TracePage(traces=[], next_cursor=None)


def test_ut_ret_112_list_reads_are_the_first_page():
    for make in (_dsl, _ppl):
        r = make()
        assert r.list_traces(max_traces=3, **WINDOW) == r.page_traces(page_size=3, **WINDOW).traces
        assert (
            r.list_sessions(max_sessions=2, **WINDOW)
            == r.page_sessions(page_size=2, **WINDOW).sessions
        )
    with pytest.raises(ValueError, match="page_size must be a positive integer"):
        _dsl().page_traces(page_size=0)


def test_ut_ret_113_ppl_sessions_page_as_dsl(monkeypatch):
    """The session order in PPL (each session's own read is get_session(), checked
    on the DSL engine and in the integration tests)."""
    r = _ppl()
    monkeypatch.setattr(r, "_session", lambda sid, *_: rt.SessionRecord(session_id=sid))
    first = r.page_sessions(page_size=2, **WINDOW)
    rest = r.page_sessions(page_size=2, cursor=first.next_cursor, **WINDOW)
    assert [[s.session_id for s in p.sessions] for p in (first, rest)] == [["d", "b"], ["c", "a"]]
    assert rest.next_cursor is None


@pytest.mark.parametrize("make", [_dsl], ids=["dsl"])
def test_ut_ret_113_sessions_page_by_their_first_trace(make):
    r = make()
    # Sessions by the earliest start of their traces, newest first: d (t5 at 10 s),
    # b (t4, its earliest span's session, at 8 s), c (t2 and t3 at 6 s), a (t0 at 1 s).
    pages, cursor = [], None
    while True:
        page = r.page_sessions(page_size=2, cursor=cursor, **WINDOW)
        pages.append([s.session_id for s in page.sessions])
        cursor = page.next_cursor
        if cursor is None:
            break
    assert pages == [["d", "b"], ["c", "a"]]
    sessions = {s.session_id: s for s in r.page_sessions(page_size=10, **WINDOW).sessions}
    assert sorted(t.trace_id for t in sessions["c"].traces) == ["t2", "t3"]
    oldest = r.page_sessions(page_size=1, sort=("startTime", "asc"), **WINDOW)
    assert [s.session_id for s in oldest.sessions] == ["a"]
    only = r.page_sessions(session_ids=["b", "c"], **WINDOW)
    assert [s.session_id for s in only.sessions] == ["b", "c"]
    # The span budget is shared: d (two spans) uses it up.
    budget = r.page_sessions(page_size=10, max_spans=2, **WINDOW)
    assert [s.session_id for s in budget.sessions] == ["d"]


def test_ut_ret_113_session_ties_by_id_and_by_end():
    spans = [
        ("t1", "a", "00:01.000", "00:05.000", "y"),
        ("t2", "a", "00:01.000", "00:06.000", "x"),
    ]
    r = _dsl(spans)
    assert [s.session_id for s in r.page_sessions(**WINDOW).sessions] == ["y", "x"]
    by_end = r.page_sessions(sort=("endTime", "desc"), **WINDOW)
    assert [s.session_id for s in by_end.sessions] == ["x", "y"]


def test_ut_ret_109_a_cursor_with_a_bad_key_is_malformed():
    r = _dsl()
    body = json.loads(
        base64.urlsafe_b64decode(r.page_traces(page_size=1, **WINDOW).next_cursor + "==")
    )
    body["key"] = [1, "t5"]
    forged = base64.urlsafe_b64encode(json.dumps(body).encode()).decode()
    with pytest.raises(ValueError, match="not a valid page cursor"):
        r.page_traces(cursor=forged, **WINDOW)


def test_ut_ret_108_ppl_rows_without_a_key_and_unmapped_filters():
    from opensearchpy.exceptions import TransportError

    from .test_reads import _ppl_client, _rows

    client = _ppl_client(
        [
            _rows(["sdk_key", "traceId"], [None, "t1"], ["2026-03-01 10:00:01", ""]),
            _rows(["sdk_key", "traceId"]),
        ]
    )
    r = OpenSearchTraceRetriever(client=client, query_language="ppl")
    assert r._candidates(rt.SpanQuery(), ("startTime", True), 10) == []
    missing = TransportError(
        400, "error", {"error": {"reason": "Field [attributes.user.id] not found"}}
    )
    r = OpenSearchTraceRetriever(client=_ppl_client([missing]), query_language="ppl")
    assert r.page_traces(user_id="u", **WINDOW).traces == []


def test_ut_ret_108_dsl_traces_without_the_sort_field_are_left_out():
    docs = [
        dsl_fake.span("t1", "a", _iso("00:01.000"), _iso("00:02.000")),
        {"traceId": "t2", "spanId": "b", "startTime": _iso("00:03.000")},
    ]
    r = OpenSearchTraceRetriever(client=dsl_fake.FakeDsl(docs), query_language="dsl")
    assert [t.trace_id for t in r.page_traces(sort=("endTime", "desc"), **WINDOW).traces] == ["t1"]


def test_ut_ret_115_ppl_pages_any_number_of_traces_with_capped_rows():
    r = _ppl()
    r._client.transport.perform_request.side_effect.cap = 2
    assert _all_pages(r, page_size=5, **WINDOW) == [EXPECTED[("startTime", "desc")][:5], ["t0"]]


def test_ut_ret_114_offline_runs_are_left_out_per_trace_and_the_page_stays_full():
    spans = [
        ("t1", "a", "00:01.000", "00:02.000", ""),
        ("t2", "a", "00:03.000", "00:04.000", ""),
        ("t3", "a", "00:05.000", "00:06.000", ""),
        ("t4", "a", "00:07.000", "00:08.000", ""),
    ]
    r = _dsl(spans)
    # t3 and t4 are offline runs: one span of each carries the run id.
    for d in r._client.docs:
        if d["traceId"] in ("t3", "t4") and d["spanId"] == "a":
            d["attributes"]["test.suite.run.id"] = "run-1"
    r._client.docs.append(dsl_fake.span("t4", "b", _iso("00:07.500"), _iso("00:07.600")))
    page = r.page_traces(page_size=2, **WINDOW)
    # t4 and t3 are left out after the first aggregation; the read asks again for t1.
    assert [t.trace_id for t in page.traces] == ["t2", "t1"]
    assert page.next_cursor is None
    with_runs = r.page_traces(page_size=2, exclude_test_runs=False, **WINDOW)
    assert [t.trace_id for t in with_runs.traces] == ["t4", "t3"]


@pytest.mark.parametrize("sort", ORDERS)
@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_108_many_traces_in_one_millisecond(make, sort):
    spans = [(f"m{i}", "a", "00:01.000000" + str(i), "00:02.000000" + str(i), "") for i in range(7)]
    pages = _all_pages(make(spans), page_size=2, sort=sort, **WINDOW)
    ids = [f"m{i}" for i in range(7)]
    assert [t for p in pages for t in p] == (ids[::-1] if sort[1] == "desc" else ids)
    assert [len(p) for p in pages] == [2, 2, 2, 1]


def test_ut_ret_116_dsl_without_a_matching_index_reads_nothing():
    from opensearchpy.exceptions import NotFoundError

    class Missing(dsl_fake.FakeDsl):
        def search(self, index=None, body=None, **kw):
            if not kw.get("ignore_unavailable"):
                raise NotFoundError(404, "index_not_found_exception", {})
            return {"hits": {"hits": []}}

    r = OpenSearchTraceRetriever(client=Missing([]), query_language="dsl")
    assert r.page_traces(**WINDOW) == TracePage(traces=[], next_cursor=None)
    assert r.list_sessions(**WINDOW) == []


@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_117_page_sessions_past_the_candidate_limit_fails_clearly(make, monkeypatch):
    monkeypatch.setattr(rt, "_MAX_PAGED_TRACES", 3)
    r = make()
    with pytest.raises(ValueError, match="holds more than 10000 matching traces") as info:
        r.page_sessions(**WINDOW)
    # The same message in both languages: PPL has the same cap here.
    assert "query_language" not in str(info.value)


def test_ut_ret_109_the_default_window_is_frozen_on_both_ends(monkeypatch):
    now = datetime(2026, 3, 1, 10, 10, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ANN001, ANN206
            return now

    monkeypatch.setattr(rt._sq, "datetime", Clock)
    r = _dsl()
    first = r.page_traces(page_size=1)
    body = json.loads(base64.urlsafe_b64decode(first.next_cursor + "=="))
    assert body["window"] == ["2026-03-01T09:55:00.000Z", "2026-03-01T10:10:00.000Z"]
    # A trace that arrives after the first page, past its window's end, is not read.
    r._client.docs.append(dsl_fake.span("late", "l", _iso("12:00.000"), _iso("12:01.000")))
    now = datetime(2026, 3, 1, 10, 20, tzinfo=timezone.utc)
    rest = [t.trace_id for t in r.page_traces(page_size=10, cursor=first.next_cursor).traces]
    assert "late" not in rest and rest == ["t4", "t3", "t2", "t1", "t0"]


@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_118_traces_without_a_sort_key_are_no_candidates(make):
    spans = [
        ("t1", "a", "00:01.000", "00:02.000", ""),
        ("t2", "a", "00:03.000", "00:04.000", ""),
    ]
    r = make(spans)
    # t2's span has no endTime: it has no key when sorting by end.
    if make is _dsl:
        del next(d for d in r._client.docs if d["traceId"] == "t2")["endTime"]
    else:
        fake = r._client.transport.perform_request.side_effect
        next(d for d in fake.spans if d["traceId"] == "t2")["endTime"] = None
    page = r.page_traces(sort=("endTime", "asc"), **WINDOW)
    assert [t.trace_id for t in page.traces] == ["t1"]
    if make is _ppl:
        assert "| where isnotnull(sdk_raw)" in fake.queries[0]


def test_ut_ret_109_dates_are_checked_before_the_cursor():
    r = _dsl()
    cursor = r.page_traces(page_size=1, **WINDOW).next_cursor
    with pytest.raises(ValueError, match="from_time must be a datetime"):
        r.page_traces(cursor=cursor, from_time="yesterday")  # type: ignore[arg-type]


def test_ut_ret_119_the_query_hash_ignores_the_order_of_filter_values():
    r = _dsl()
    first = r.page_traces(
        page_size=1, services=["svc", "other"], attributes={"a": 1, "b": "x"}, **WINDOW
    )
    nxt = r.page_traces(
        page_size=1,
        services=["other", "svc"],
        attributes={"b": "x", "a": 1},
        cursor=first.next_cursor,
        **WINDOW,
    )
    assert nxt.traces == []  # no span has those attributes; the cursor is accepted
    assert rt._canonical({"b": [2, 1], "a": {"y": 1, "x": 2}}) == {
        "a": {"x": 2, "y": 1},
        "b": [1, 2],
    }


def test_ut_ret_113_a_session_holds_its_traces_by_start_whatever_the_sort():
    spans = [
        ("ta", "a", "00:01.000", "00:09.000", "s"),
        ("tb", "a", "00:02.000", "00:03.000", "s"),
    ]
    for sort in [("endTime", "desc"), ("endTime", "asc"), ("startTime", "desc")]:
        (session,) = _dsl(spans).page_sessions(sort=sort, **WINDOW).sessions
        assert [t.trace_id for t in session.traces] == ["ta", "tb"], sort


def test_ut_ret_113_session_traces_sort_on_their_time_not_its_text():
    # "...01Z" sorts after "...01.500Z" as text, before it as a time.
    docs = [
        dsl_fake.span(
            "tb", "b", f"{DAY}T10:00:01.500Z", f"{DAY}T10:00:02Z", gen_ai__conversation__id="s"
        ),
        dsl_fake.span(
            "ta", "a", f"{DAY}T10:00:01Z", f"{DAY}T10:00:03Z", gen_ai__conversation__id="s"
        ),
    ]
    r = OpenSearchTraceRetriever(client=dsl_fake.FakeDsl(docs), query_language="dsl")
    (session,) = r.page_sessions(**WINDOW).sessions
    assert [t.trace_id for t in session.traces] == ["ta", "tb"]


def test_ut_ret_109_the_first_page_reads_the_window_to_the_millisecond():
    r = _dsl()
    start = datetime(2026, 3, 1, 10, 0, 0, 999_600, tzinfo=timezone.utc)
    end = datetime(2026, 3, 1, 11, 0, 0, 400, tzinfo=timezone.utc)
    page = r.page_traces(page_size=1, from_time=start, to_time=end)
    bounds = json.dumps(r._client.bodies[0]["query"])
    assert "2026-03-01T10:00:00.999000Z" in bounds or "2026-03-01T10:00:00.999Z" in bounds
    nxt = r.page_traces(page_size=1, from_time=start, to_time=end, cursor=page.next_cursor)
    assert nxt.traces


def test_ut_ret_113_no_cursor_after_a_last_session_that_spends_the_budget():
    spans = [("t1", "a", "00:01.000", "00:02.000", "s")]
    page = _dsl(spans).page_sessions(max_spans=1, **WINDOW)
    assert [s.session_id for s in page.sessions] == ["s"]
    assert page.next_cursor is None


def test_ut_ret_108_ppl_keys_finer_than_a_millisecond_page_in_trace_id_order():
    # Five traces in one millisecond whose finer fractions run against their ids.
    spans = [(f"m{i}", "a", f"00:01.000{9 - i}00", f"00:02.000{9 - i}00", "") for i in range(5)]
    r = _ppl(spans)
    r._client.transport.perform_request.side_effect.sub_ms = True
    pages = _all_pages(r, page_size=2, sort=("startTime", "asc"), **WINDOW)
    assert pages == [["m0", "m1"], ["m2", "m3"], ["m4"]]


def test_ut_ret_116_ppl_without_a_matching_index_reads_nothing():
    from opensearchpy.exceptions import TransportError

    missing = {
        "error": {
            "reason": "no such index [nothing-*]",
            "type": "IndexNotFoundException",
            "code": "INDEX_NOT_FOUND",
        },
        "status": 404,
    }

    def answer(method, path, body=None, **_):
        raise TransportError(404, "IndexNotFoundException", missing)

    client = unittest.mock.MagicMock()
    client.transport.perform_request.side_effect = answer
    r = OpenSearchTraceRetriever(client=client, index="nothing-*", query_language="ppl")
    assert r.page_traces(**WINDOW) == TracePage(traces=[], next_cursor=None)
    assert r.page_sessions(**WINDOW).sessions == []
    assert r.list_spans(**WINDOW) == []
    assert r.list_root_spans(**WINDOW) == []
    assert r.get_trace("t1") is None
    assert r.get_session("s1") is None


@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_120_a_cut_trace_in_the_middle_defers_it_and_the_traces_after_it(make):
    r = make()
    by_end = {"sort": ("endTime", "desc"), "max_spans": 6, "page_size": 10, **WINDOW}
    # Newest end first: t5, t0, t4, t3, t2, t1. The read, by trace id, holds t0 to t4 and
    # cuts t4 (it reached max_spans + 1); t5, after it by id, was not read: first, it is
    # read alone.
    pages = []
    cursor = None
    while True:
        page = r.page_traces(cursor=cursor, **by_end)
        pages.append([(t.trace_id, t.truncated) for t in page.traces])
        cursor = page.next_cursor
        if cursor is None:
            break
    # t0 is whole; t4 (cut) ends the page, and t3, t2, t1 after it in the result order
    # are read on the next page, with t4, with a fresh budget.
    assert pages == [
        [("t5", False)],
        [("t0", False)],
        [("t4", False), ("t3", False), ("t2", False), ("t1", False)],
    ]


@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_120_get_trace_is_truncated_only_over_its_own_budget(make):
    r = make()
    whole = r.get_trace("t0", max_spans=2)
    assert whole is not None and (len(whole.spans), whole.truncated) == (2, False)
    cut = r.get_trace("t0", max_spans=1)
    assert cut is not None and (len(cut.spans), cut.truncated) == (1, True)
    assert r.get_trace("missing") is None


def test_ut_ret_121_a_first_trace_gone_by_its_own_read_is_skipped(monkeypatch):
    r = _dsl()
    real = r._read_traces
    reads: list[list[str]] = []

    def read_traces(trace_ids, max_spans):
        reads.append(list(trace_ids))
        if len(reads) == 2:
            # t5 is deleted before its own read.
            r._client.docs = [d for d in r._client.docs if d["traceId"] != "t5"]
        return real(trace_ids, max_spans)

    monkeypatch.setattr(r, "_read_traces", read_traces)
    page = r.page_traces(page_size=10, max_spans=5, **WINDOW)
    # The read cut t4, so t5 was read alone, and was gone: passed over; t4, then also
    # read alone, comes back whole.
    assert [t.trace_id for t in page.traces] == ["t4"]
    assert reads[:3] == [["t5", "t4", "t3", "t2", "t1", "t0"], ["t5"], ["t4"]]


@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_113_a_session_not_read_whole_ends_the_page(make):
    r = make()
    oldest = {"sort": ("startTime", "asc"), "page_size": 10, **WINDOW}
    pages = []
    cursor = None
    while True:
        page = r.page_sessions(cursor=cursor, max_spans=3, **oldest)
        pages.append([s.session_id for s in page.sessions])
        cursor = page.next_cursor
        if cursor is None:
            break
    assert pages == [["a"], ["c"], ["b"], ["d"]]
    # A first session over the budget is read alone: its traces by start up to the cut
    # one, which keeps what is left of the budget; the next page moves past it.
    first = r.page_sessions(max_spans=1, **oldest)
    (a,) = first.sessions
    assert (a.session_id, a.truncated) == ("a", True)
    assert [(t.trace_id, len(t.spans), t.truncated) for t in a.traces] == [("t0", 1, True)]
    nxt = r.page_sessions(max_spans=10, cursor=first.next_cursor, **oldest)
    assert [s.session_id for s in nxt.sessions][:1] == ["c"]
    # Read alone with 2 spans: t0 (2) is whole and spends the budget, so the cut t1 has
    # nothing left and is left out.
    spent = r.page_sessions(max_spans=2, **oldest)
    assert [[(t.trace_id, t.truncated) for t in x.traces] for x in spent.sessions] == [
        [("t0", False)]
    ]
    assert spent.sessions[0].truncated


def test_ut_ret_121_a_first_session_gone_by_its_own_read_ends_the_page(monkeypatch):
    r = _dsl()
    real = r._read_traces
    calls = []

    def read_traces(trace_ids, max_spans):
        calls.append(trace_ids)
        return real(trace_ids, max_spans) if len(calls) == 1 else ({}, None)

    monkeypatch.setattr(r, "_read_traces", read_traces)
    page = r.page_sessions(max_spans=1, sort=("startTime", "asc"), **WINDOW)
    # a is not read whole, read alone, and gone: skipped; the next page moves past it.
    assert page.sessions == [] and page.next_cursor is not None


@pytest.mark.parametrize("make", [_dsl, _ppl], ids=["dsl", "ppl"])
def test_ut_ret_113_a_page_ends_after_a_session_read_alone(make):
    r = make()
    # Newest first: d (t5), b (t4), c, a. The page's read cuts t4, so t5 (after it by id)
    # was not read: d is read alone, whole, and the page ends after it; b, c and a follow
    # on the next pages, none dropped.
    pages, cursor = [], None
    while True:
        page = r.page_sessions(page_size=10, max_spans=5, cursor=cursor, **WINDOW)
        pages.append([(s.session_id, s.truncated) for s in page.sessions])
        cursor = page.next_cursor
        if cursor is None:
            break
    assert [sid for p in pages for sid, _ in p] == ["d", "b", "c", "a"]
    assert pages[0] == [("d", False)]

# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Keyset paging of every retriever read, DSL (search_after) and PPL (where conditions)."""

from __future__ import annotations

import unittest.mock
from datetime import datetime, timezone

import pytest

from opensearch_genai_observability_sdk_py.retrieval import OpenSearchTraceRetriever

from .ppl_fake import FakePpl, span

_SINCE = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _ppl_retriever(fake: FakePpl, page_size: int = 1000) -> OpenSearchTraceRetriever:
    client = unittest.mock.MagicMock()
    client.transport.perform_request.side_effect = fake
    return OpenSearchTraceRetriever(client=client, page_size=page_size)


class FakeDsl:
    """``_search`` with ``search_after`` over span documents, and collapse with from/size."""

    def __init__(self, docs: list[dict], *, collapsed: list[dict] | None = None) -> None:
        self.docs = docs
        self.collapsed = collapsed or []
        self.bodies: list[dict] = []

    def __call__(self, *, index: str, body: dict, **_: object) -> dict:
        self.bodies.append(body)
        if "collapse" in body:
            start = body["from"]
            return {
                "hits": {
                    "hits": [{"_source": d} for d in self.collapsed[start : start + body["size"]]]
                }
            }
        key = lambda d: [d["startTime"], d["traceId"], d["spanId"]]  # noqa: E731
        docs = sorted(self.docs, key=key)
        if "search_after" in body:
            docs = [d for d in docs if key(d) > body["search_after"]]
        return {"hits": {"hits": [{"_source": d, "sort": key(d)} for d in docs[: body["size"]]]}}


def _dsl_retriever(fake: FakeDsl, page_size: int = 1000) -> OpenSearchTraceRetriever:
    client = unittest.mock.MagicMock()
    client.search.side_effect = fake
    return OpenSearchTraceRetriever(client=client, query_language="dsl", page_size=page_size)


def _doc(i: int, start: str = "2026-12-02T00:00:00.000000000Z") -> dict:
    return {"traceId": "t1", "spanId": f"s{i:03d}", "startTime": start, "attributes": {}}


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


class TestArguments:
    @pytest.mark.parametrize(
        ("value", "message"),
        [
            (0, "page_size must be an integer from 1 to 10000; got 0"),
            (10001, "page_size must be an integer from 1 to 10000; got 10001"),
            (True, "page_size must be an integer from 1 to 10000"),
            ("100", "page_size must be an integer from 1 to 10000"),
        ],
    )
    def test_ut_ret_009_page_size_is_checked(self, value, message):
        with pytest.raises(ValueError, match=message):
            OpenSearchTraceRetriever(client=unittest.mock.MagicMock(), page_size=value)

    @pytest.mark.parametrize(
        ("call", "message"),
        [
            (lambda r: r.get_traces("t", max_spans=-1), "max_spans must be a positive integer"),
            (lambda r: r.get_traces("t", max_traces=1.5), "max_traces must be a positive integer"),
            (lambda r: r.list_root_spans(max_results="5"), "max_results must be a number"),
            (lambda r: r.list_root_spans(max_results=True), "max_results must be a number"),
        ],
    )
    def test_ut_ret_025_limits_are_checked(self, call, message):
        with pytest.raises(ValueError, match=message):
            call(OpenSearchTraceRetriever(client=unittest.mock.MagicMock()))


# ---------------------------------------------------------------------------
# DSL: search_after
# ---------------------------------------------------------------------------


class TestDslPaging:
    def test_ut_ret_018_pages_with_search_after_until_an_empty_page(self):
        fake = FakeDsl([_doc(i) for i in range(7)])
        retriever = _dsl_retriever(fake, page_size=3)
        (trace,) = retriever.get_traces("t1").traces
        assert [s.span_id for s in trace.spans] == [f"s{i:03d}" for i in range(7)]
        spans = [b for b in fake.bodies if "aggs" not in b]
        assert [b["size"] for b in spans] == [3, 3, 3, 3]
        assert "search_after" not in spans[0]
        assert spans[1]["search_after"] == ["2026-12-02T00:00:00.000000000Z", "t1", "s002"]

    def test_ut_ret_016_a_limit_inside_a_page_is_not_passed(self):
        fake = FakeDsl([_doc(i) for i in range(10)])
        session = _dsl_retriever(fake, page_size=4).get_traces("t1", max_spans=6)
        assert sum(len(t.spans) for t in session.traces) == 6
        assert session.truncated is True
        sizes = [b["size"] for b in fake.bodies if "aggs" not in b]
        assert sizes == [4, 2]  # never asks past the limit

    def test_ut_ret_017_duplicates_are_dropped_and_stop_the_read(self):
        doc = _doc(1)
        client = unittest.mock.MagicMock()
        page = {"hits": {"hits": [{"_source": doc, "sort": [1]}, {"_source": doc, "sort": [1]}]}}
        client.search.side_effect = [{"aggregations": {}}, page, page]
        retriever = OpenSearchTraceRetriever(client=client, query_language="dsl", page_size=2)
        (trace,) = retriever.get_traces("t1").traces
        assert len(trace.spans) == 1
        assert client.search.call_count == 3  # the repeated page added nothing: stop

    def test_hits_without_sort_values_end_the_read(self):
        client = unittest.mock.MagicMock()
        client.search.side_effect = [
            {"aggregations": {}},
            {"hits": {"hits": [{"_source": _doc(1)}, {"_source": _doc(2)}]}},
        ]
        retriever = OpenSearchTraceRetriever(client=client, query_language="dsl", page_size=2)
        assert len(retriever.get_traces("t1").traces[0].spans) == 2

    def test_collapsed_roots_page_with_from(self):
        traces = [{"traceId": f"t{i}"} for i in range(5)]
        roots = [
            {"traceId": f"t{i}", "spanId": "r", "parentSpanId": "", "startTime": "x"}
            for i in range(5)
        ]
        client = unittest.mock.MagicMock()
        bodies: list[dict] = []

        def search(*, index, body, **_):
            bodies.append(body)
            rows = roots if "_source" not in body else traces
            return {
                "hits": {
                    "hits": [
                        {"_source": d} for d in rows[body["from"] : body["from"] + body["size"]]
                    ]
                }
            }

        client.search.side_effect = search
        retriever = OpenSearchTraceRetriever(client=client, query_language="dsl", page_size=2)
        found = retriever.list_root_spans(since=_SINCE, max_results=4)
        assert [r.trace_id for r in found] == ["t0", "t1", "t2", "t3"]
        step1 = [b for b in bodies if "_source" in b]
        assert [(b["from"], b["size"]) for b in step1] == [(0, 2), (2, 2)]


# ---------------------------------------------------------------------------
# PPL: keyset where conditions, past a silent row cap
# ---------------------------------------------------------------------------


def _ms_spans(count: int, ms: str = "2026-12-02 00:00:00.123", trace: str = "t1") -> list[dict]:
    """*count* spans in one millisecond, nanoseconds apart, span ids out of time order."""
    return [span(trace, f"s{(i * 7) % count:03d}", f"{ms}{i:06d}") for i in range(count)]


class TestPplPaging:
    def test_ut_ret_015_reads_past_a_silent_cap(self):
        spans = [span("t1", f"s{i:02d}", f"2026-12-02 00:00:{i:02d}.5") for i in range(20)]
        fake = FakePpl(spans=spans, cap=3)
        (trace,) = _ppl_retriever(fake).get_traces("t1").traces
        assert [s.span_id for s in trace.spans] == [f"s{i:02d}" for i in range(20)]
        # A short page (the cap) is not the end: reading stops at an empty one.
        assert len(fake.queries) == 1 + 7 + 1  # lookup, 7 pages of 3 or less, empty page
        assert fake.queries[-1].endswith(
            "and (cast(`startTime` as string) > '2026-12-02 00:00:19.5' or"
            " (cast(`startTime` as string) = '2026-12-02 00:00:19.5' and (traceId > 't1' or"
            " (traceId = 't1' and `spanId` > 's19')))) | sort `startTime`, traceId, `spanId`"
            " | head 1000"
        )

    def test_ut_ret_014_more_spans_in_one_millisecond_than_the_cap(self):
        spans = _ms_spans(11) + [span("t1", "later", "2026-12-02 00:00:00.124000001")]
        fake = FakePpl(spans=spans, cap=4)
        (trace,) = _ppl_retriever(fake).get_traces("t1").traces
        expected = sorted(spans, key=lambda s: s["startTime"])
        assert [s.span_id for s in trace.spans] == [s["spanId"] for s in expected]
        # The keyset compares the start time as text, to the nanosecond.
        assert "cast(`startTime` as string) > '2026-12-02 00:00:00.123000003'" in fake.queries[2]

    def test_ut_ret_016_a_limit_is_cut_by_start_time(self):
        spans = _ms_spans(9)
        fake = FakePpl(spans=spans, cap=2)
        session = _ppl_retriever(fake, page_size=2).get_traces("t1", max_spans=5)
        expected = sorted(spans, key=lambda s: s["startTime"])[:5]
        assert [s.span_id for s in session.traces[0].spans] == [s["spanId"] for s in expected]
        assert session.truncated is True
        heads = [int(q.rsplit("head ", 1)[1]) for q in fake.queries if "stats" not in q]
        assert max(heads) <= 2  # page_size

    def test_ut_ret_017_duplicate_rows_are_dropped(self):
        row = span("t1", "s1", "2026-12-02 00:00:00.5")
        fake = FakePpl(spans=[row, dict(row)])
        (trace,) = _ppl_retriever(fake).get_traces("t1").traces
        assert [s.span_id for s in trace.spans] == ["s1"]

    def test_rows_without_start_time_end_the_read(self):
        rows = [
            dict(span("t1", "a", "x"), startTime=None),
            dict(span("t1", "b", "x"), startTime=None),
        ]
        client = unittest.mock.MagicMock()
        page = {
            "schema": [{"name": "traceId"}, {"name": "spanId"}],
            "datarows": [[r["traceId"], r["spanId"]] for r in rows],
        }
        client.transport.perform_request.side_effect = [{"schema": [], "datarows": []}, page]
        session = OpenSearchTraceRetriever(client=client).get_traces("t1")
        assert sorted(s.span_id for s in session.traces[0].spans) == ["a", "b"]

    def test_aggregates_page_and_stop_on_a_null_key(self):
        rows = [{"latest": f"2026-12-02 00:00:0{9 - i}.000", "traceId": f"t{i}"} for i in range(2)]
        rows.append({"latest": None, "traceId": "tz"})  # sorts last
        spans = [span(f"t{i}", "r", f"2026-12-02 00:00:0{9 - i}.000") for i in range(2)]
        fake = FakePpl(aggregates={"latest": rows}, spans=spans, cap=3)
        roots = _ppl_retriever(fake).list_root_spans(since=_SINCE)
        assert [r.trace_id for r in roots] == ["t0", "t1"]
        # A page ending in a null key cannot be paged past: one aggregate read.
        assert sum("| stats " in q for q in fake.queries) == 1

    def test_ut_ret_015_aggregates_page_past_a_cap(self):
        rows = [{"latest": f"2026-12-02 00:00:0{9 - i}.000", "traceId": f"t{i}"} for i in range(5)]
        spans = [span(f"t{i}", "r", f"2026-12-02 00:00:0{9 - i}.000") for i in range(5)]
        fake = FakePpl(aggregates={"latest": rows}, spans=spans, cap=2)
        roots = _ppl_retriever(fake).list_root_spans(since=_SINCE)
        assert [r.trace_id for r in roots] == [f"t{i}" for i in range(5)]

    def test_ut_ret_016_aggregates_respect_the_limit(self):
        rows = [{"results": 1, "traceId": f"t{i}"} for i in range(6)]
        fake = FakePpl(aggregates={"results": rows}, cap=2)
        found = _ppl_retriever(fake).find_evaluated_trace_ids([f"t{i}" for i in range(4)])
        assert found == {"t0", "t1", "t2", "t3"}
        heads = [int(q.rsplit("head ", 1)[1]) for q in fake.queries]
        assert heads == [4, 2]

    def test_ut_ret_014_millisecond_ties_ordered_by_trace_id(self):
        """Two spans in one nanosecond: the keyset moves on by trace and span id."""
        spans = [
            span("t2", "b", "2026-12-02 00:00:00.000000001"),
            span("t1", "a", "2026-12-02 00:00:00.000000001"),
            span("t1", "c", "2026-12-02 00:00:00.000000001"),
        ]
        fake = FakePpl(spans=spans, cap=1)
        session = _ppl_retriever(fake).get_traces("t1")
        assert [s.span_id for t in session.traces for s in t.spans] == ["a", "c", "b"]


class TestIndicesWithoutSpanKeys:
    @pytest.mark.parametrize("missing", ["startTime", "traceId", "spanId"])
    def test_ut_ret_041_an_index_without_span_keys_has_no_spans(self, missing):
        from .test_ppl import _field_error

        fake = FakePpl(
            spans=[span("t1", "s1", "2026-12-02 00:00:00.5")], errors=[None, _field_error(missing)]
        )
        assert _ppl_retriever(fake).get_traces("t1").traces == []

    def test_ut_ret_041_aggregates_without_a_start_time_have_no_rows(self):
        from .test_ppl import _field_error

        fake = FakePpl(errors=[_field_error("startTime")])
        assert _ppl_retriever(fake).list_root_spans(since=_SINCE) == []


class TestRetryOnTimeout:
    """retry_on_timeout, with opensearch-py's real transport and a failing connection."""

    def _calls(self, error, **kwargs):
        from opensearchpy.connection import Urllib3HttpConnection

        calls = []

        def perform(*args, **_):
            calls.append(1)
            raise error

        retriever = OpenSearchTraceRetriever(
            host="http://localhost:1", query_language="dsl", max_retries=2, **kwargs
        )
        with unittest.mock.patch.object(Urllib3HttpConnection, "perform_request", perform):
            with pytest.raises(type(error)):
                retriever.find_evaluated_trace_ids(["t1"])
        return len(calls)

    def test_ut_ret_010_retry_on_timeout_false_fails_at_the_first_timeout(self):
        from opensearchpy.exceptions import ConnectionError as OSConnectionError
        from opensearchpy.exceptions import ConnectionTimeout

        assert self._calls(ConnectionTimeout("TIMEOUT", "t", None), retry_on_timeout=False) == 1
        refused = OSConnectionError("N/A", "refused", None)
        assert self._calls(refused, retry_on_timeout=False) == 3

    def test_ut_ret_011_retry_on_timeout_default_retries_a_timeout(self):
        from opensearchpy.exceptions import ConnectionTimeout

        assert self._calls(ConnectionTimeout("TIMEOUT", "t", None)) == 3


class TestEvaluatedIdsInPages:
    @pytest.mark.parametrize("language", ["ppl", "dsl"])
    def test_ut_ret_026_ids_are_looked_up_page_size_at_a_time(self, language):
        client = unittest.mock.MagicMock()
        client.transport.perform_request.return_value = {"schema": [], "datarows": []}
        client.search.return_value = {"aggregations": {"by_trace": {"buckets": [{"key": "t4"}]}}}
        retriever = OpenSearchTraceRetriever(client=client, query_language=language, page_size=2)
        found = retriever.find_evaluated_trace_ids(["t1", "t2", "t3", "t4", "t5", "t1"])
        if language == "ppl":
            queries = [
                c.kwargs["body"]["query"] for c in client.transport.perform_request.call_args_list
            ]
            assert [q.split("traceId in ")[1].split(")")[0] + ")" for q in queries] == [
                "('t1', 't2')",
                "('t3', 't4')",
                "('t5')",
            ]
            assert found == set()
        else:
            bodies = [c.kwargs["body"] for c in client.search.call_args_list]
            assert [b["query"]["bool"]["filter"][1]["terms"]["traceId"] for b in bodies] == [
                ["t1", "t2"],
                ["t3", "t4"],
                ["t5"],
            ]
            assert found == {"t4"}


class TestRootTies:
    def test_ut_ret_022_ties_at_the_same_nanosecond_are_ordered_by_trace_id_descending(self):
        stamp = "2026-12-02 00:00:00.000000001"
        rows = [{"latest": "2026-12-02 00:00:00.000", "traceId": t} for t in ("ta", "tc", "tb")]
        spans = [span(t, "r", stamp) for t in ("ta", "tb", "tc")]
        fake = FakePpl(aggregates={"latest": rows}, spans=spans)
        roots = _ppl_retriever(fake).list_root_spans(since=_SINCE)
        assert [r.trace_id for r in roots] == ["tc", "tb", "ta"]

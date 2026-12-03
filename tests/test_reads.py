# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The explicit reads: get_trace, get_session, list_spans, list_traces,
list_sessions, the shared filters and time ranges (round 6).

The read semantics run through the real DSL code against an in-memory
``_search`` (dsl_fake.py); the PPL side is checked on the queries it sends,
and both languages against OpenSearch in the integration tests.
"""

from __future__ import annotations

import functools
import json
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import MagicMock

import pytest

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever
from opensearch_genai_observability_sdk_py import _span_query as sq
from opensearch_genai_observability_sdk_py._internal import reset_warnings

from .dsl_fake import FakeDsl, span

T = "2026-03-01T10:00:0"


def _at(seconds: str) -> datetime:
    """A datetime at 10:00:0<seconds> on 2026-03-01 (UTC); ``seconds`` may have up to 6 decimals."""
    whole, _, fraction = seconds.partition(".")
    micros = int((fraction + "000000")[:6])
    return datetime(2026, 3, 1, 10, 0, int(whole), micros, tzinfo=timezone.utc)


# Three traces of one session, a trace of another session, an offline run.
DOCS = [
    span(
        "t1",
        "a1",
        f"{T}1.000000001Z",
        f"{T}5.000Z",
        name="invoke_agent planner",
        gen_ai__operation__name="invoke_agent",
        gen_ai__conversation__id="s1",
        gen_ai__agent__name="planner",
        user__id="u1",
        duration_ns=4_000_000_000,
        resource={"deployment.environment.name": "prod"},
    ),
    span(
        "t1",
        "b1",
        f"{T}2.000Z",
        f"{T}3.000Z",
        parent="a1",
        name="chat gpt",
        gen_ai__operation__name="chat",
        gen_ai__request__model="gpt",
        status=2,
        duration_ns=1_000_000_000,
    ),
    span(
        "t2",
        "a2",
        f"{T}3.000Z",
        f"{T}4.000Z",
        name="invoke_agent planner",
        gen_ai__operation__name="invoke_agent",
        gen_ai__conversation__id="s1",
        gen_ai__agent__name="planner",
        duration_ns=1_000_000_000,
    ),
    span(
        "t3",
        "a3",
        f"{T}6.000Z",
        f"{T}7.500Z",
        service="other",
        name="invoke_agent helper",
        gen_ai__operation__name="invoke_agent",
        conversation_id="s2",
        gen_ai__agent__name="helper",
        gen_ai__agent__version="2",
        duration_ns=1_500_000_000,
    ),
    span(
        "t4",
        "a4",
        f"{T}8.000Z",
        f"{T}9.000Z",
        name="invoke_agent planner",
        gen_ai__operation__name="invoke_agent",
        gen_ai__conversation__id="s1",
        test__suite__run__id="run-1",
        duration_ns=1_000_000_000,
    ),
]
ALL_TIME = {"from_time": _at("0")}


@pytest.fixture()
def dsl() -> OpenSearchTraceRetriever:
    return OpenSearchTraceRetriever(client=FakeDsl([dict(d) for d in DOCS]), query_language="dsl")


def _ids(records: list[Any]) -> list[str]:
    return [getattr(r, "trace_id", None) or r.session_id for r in records]


# ---------------------------------------------------------------------------
# get_trace / get_session
# ---------------------------------------------------------------------------


class TestGetTraceAndSession:
    def test_ut_ret_073_get_trace_returns_the_whole_trace_or_none(self, dsl):
        trace = dsl.get_trace("t1")
        assert [s.span_id for s in trace.spans] == ["a1", "b1"]
        assert dsl.get_trace("nope") is None

    def test_ut_ret_074_get_session_by_the_current_and_the_older_attribute(self, dsl):
        session = dsl.get_session("s1")
        assert [t.trace_id for t in session.traces] == ["t1", "t2", "t4"]
        assert all(len(t.spans) >= 1 for t in session.traces)
        assert not session.truncated
        assert [t.trace_id for t in dsl.get_session("s2").traces] == ["t3"]
        # No fallback to a trace id.
        assert dsl.get_session("t1") is None

    def test_ut_ret_074_get_session_limits_and_truncation(self, dsl):
        session = dsl.get_session("s1", max_traces=2)
        assert [t.trace_id for t in session.traces] == ["t1", "t2"]
        assert session.truncated
        cut = dsl.get_session("s1", max_spans=2)
        assert sum(len(t.spans) for t in cut.traces) == 2
        assert cut.truncated

    @pytest.mark.parametrize("method", ["get_trace", "get_session"])
    def test_ut_ret_077_ids_must_be_non_empty_strings(self, dsl, method):
        for bad in ("", None, 3):
            with pytest.raises(ValueError, match="must be a non-empty string"):
                getattr(dsl, method)(bad)

    def test_ut_ret_082_trace_reads_bound_the_whole_trace_by_its_start_or_end(self, dsl):
        # t1 starts at 1.000000001 and ends at 5.000: the bounds are exact.
        assert dsl.get_trace("t1", from_time=_at("1")) is not None
        assert dsl.get_trace("t1", from_time=_at("1.000001")) is None
        assert dsl.get_trace("t1", to_time=_at("1.000001")) is not None
        assert dsl.get_trace("t1", to_time=_at("1")) is None
        assert dsl.get_trace("t1", from_time=_at("4"), time_field="endTime") is not None
        assert dsl.get_trace("t1", from_time=_at("5.001"), time_field="endTime") is None
        assert dsl.get_trace("t1", to_time=_at("5"), time_field="endTime") is None
        assert dsl.get_trace("t1", to_time=_at("5.001"), time_field="endTime") is not None
        # The spans are never cut by the range.
        whole = dsl.get_trace("t1", from_time=_at("1"), to_time=_at("1.5"))
        assert [s.span_id for s in whole.spans] == ["a1", "b1"]

    def test_ut_ret_082_get_session_keeps_the_traces_in_the_range(self, dsl):
        session = dsl.get_session("s1", from_time=_at("2.5"), to_time=_at("8.5"))
        assert [t.trace_id for t in session.traces] == ["t2", "t4"]
        assert dsl.get_session("s1", from_time=_at("9.5")) is None

    def test_ut_ret_078_reads_by_id_have_no_default_window(self):
        old = [span("old", "x", "2020-01-01T00:00:00Z", gen_ai__conversation__id="sx")]
        r = OpenSearchTraceRetriever(client=FakeDsl(old), query_language="dsl")
        assert r.get_trace("old") is not None
        assert r.get_session("sx") is not None


# ---------------------------------------------------------------------------
# list_spans
# ---------------------------------------------------------------------------


class TestListSpans:
    def test_ut_ret_075_filters_by_trace_service_agent_operation_and_test_run(self, dsl):
        def ids(**kw):
            return [s.span_id for s in dsl.list_spans(**ALL_TIME, **kw)]

        assert ids() == ["a1", "b1", "a2", "a3", "a4"]
        assert ids(trace_ids="t1") == ["a1", "b1"]
        assert ids(trace_ids=["t2", "t3", "t2"]) == ["a2", "a3"]
        assert ids(services="other") == ["a3"]
        assert ids(agent_name=["helper"]) == ["a3"]
        assert ids(operation_name="chat") == ["b1"]
        assert ids(exclude_test_runs=True) == ["a1", "b1", "a2", "a3"]
        assert ids(max_results=2) == ["a1", "b1"]
        # A filter on a field no span has matches nothing.
        assert ids(attributes={"not.mapped": "x"}) == []

    def _ids(self, dsl, **kw):
        return [s.span_id for s in dsl.list_spans(**ALL_TIME, **kw)]

    def test_ut_ret_083_id_root_name_and_operation_filters(self, dsl):
        ids = functools.partial(self._ids, dsl)
        assert ids(span_ids=["b1", "a3"]) == ["b1", "a3"]
        assert ids(parent_span_id="a1") == ["b1"]
        assert ids(is_root=True) == ["a1", "a2", "a3", "a4"]
        assert ids(is_root=False) == ["b1"]
        assert ids(name="chat gpt") == ["b1"]
        assert ids(operation_name=["chat"]) == ["b1"]
        # Filters are combined with AND, on one span.
        assert ids(user_id="u1", operation_name="chat") == []
        # An empty list or blank values are no filter.
        assert ids(services=[], agent_name=["", " "]) == ids()

    def test_ut_ret_084_error_duration_service_agent_model_environment_user(self, dsl):
        ids = functools.partial(self._ids, dsl)
        assert ids(has_error=True) == ["b1"]
        assert ids(has_error=False) == ["a1", "a2", "a3", "a4"]
        assert ids(min_duration_ms=1500) == ["a1", "a3"]
        assert ids(max_duration_ms=1000) == ["b1", "a2", "a4"]
        assert ids(min_duration_ms=1000, max_duration_ms=1000) == ["b1", "a2", "a4"]
        assert ids(services="other") == ["a3"]
        assert ids(agent_name="helper", agent_version="2") == ["a3"]
        assert ids(model="gpt") == ["b1"]
        assert ids(environment="prod") == ["a1"]
        assert ids(user_id="u1") == ["a1"]

    def test_ut_ret_085_attribute_equality_and_leaving_out_test_runs(self, dsl):
        ids = functools.partial(self._ids, dsl)
        assert ids(attributes={"gen_ai.agent.name": "planner", "user.id": "u1"}) == ["a1"]
        assert ids(exclude_test_runs=True) == ["a1", "b1", "a2", "a3"]
        typed = FakeDsl(
            [
                span("t", "n", f"{T}1Z", gen_ai__usage__input_tokens=42, cached=True),
                span("t", "m", f"{T}2Z", gen_ai__usage__input_tokens=7, cached=False),
            ]
        )
        r = OpenSearchTraceRetriever(client=typed, query_language="dsl")
        assert [s.span_id for s in r.list_spans(**ALL_TIME, attributes={"cached": True})] == ["n"]
        numbers = r.list_spans(**ALL_TIME, attributes={"gen_ai.usage.input_tokens": 7})
        assert [s.span_id for s in numbers] == ["m"]

    def test_ut_ret_076_each_spans_own_time_is_bounded(self, dsl):
        def ids(**kw):
            return [s.span_id for s in dsl.list_spans(**kw)]

        assert ids(from_time=_at("1.000000"), to_time=_at("3")) == ["a1", "b1"]
        assert ids(from_time=_at("1.000001"), to_time=_at("3")) == ["b1"]
        assert ids(from_time=_at("3"), to_time=_at("6")) == ["a2"]
        # Ends in [4, 7.5): a2 (4.0) and a1 (5.0); a3 ends at 7.5, out. Listed by start.
        assert ids(from_time=_at("4"), to_time=_at("7.5"), time_field="endTime") == ["a1", "a2"]

    def test_ut_ret_086_list_spans_sorts_by_start_or_end_either_way(self, dsl):
        def ids(**kw):
            return [s.span_id for s in dsl.list_spans(**ALL_TIME, **kw)]

        assert ids(sort=("endTime", "desc")) == ["a4", "a3", "a1", "a2", "b1"]
        assert ids(sort=("endTime", "asc")) == ["b1", "a2", "a1", "a3", "a4"]
        assert ids(sort=("startTime", "desc")) == ["a4", "a3", "a2", "b1", "a1"]
        assert ids() == ["a1", "b1", "a2", "a3", "a4"]
        # Ties by trace and span id.
        tied = FakeDsl(
            [span("t2", "x", f"{T}1Z"), span("t1", "z", f"{T}1Z"), span("t1", "y", f"{T}1Z")]
        )
        r = OpenSearchTraceRetriever(client=tied, query_language="dsl")
        assert [s.span_id for s in r.list_spans(**ALL_TIME)] == ["y", "z", "x"]
        assert [s.span_id for s in r.list_spans(**ALL_TIME, sort=("startTime", "desc"))] == [
            "x",
            "z",
            "y",
        ]

    def test_ut_ret_083_list_spans_has_no_session_filter(self, dsl):
        with pytest.raises(TypeError, match="unexpected keyword argument 'session_id'"):
            dsl.list_spans(session_id="s1")  # type: ignore[call-arg]
        with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
            dsl.list_spans(nope=1)  # type: ignore[call-arg]

    def test_ut_ret_078_list_reads_default_to_the_last_15_minutes(self):
        now = datetime.now(timezone.utc)
        recent = (now - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        old = (now - timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        fake = FakeDsl(
            [
                span(
                    "new",
                    "n",
                    recent,
                    gen_ai__operation__name="invoke_agent",
                    gen_ai__conversation__id="s",
                ),
                span(
                    "old",
                    "o",
                    old,
                    gen_ai__operation__name="invoke_agent",
                    gen_ai__conversation__id="s",
                ),
            ]
        )
        r = OpenSearchTraceRetriever(client=fake, query_language="dsl")
        assert [s.trace_id for s in r.list_spans()] == ["new"]
        assert [t.trace_id for t in r.list_traces()] == ["new"]
        assert [s.trace_id for s in r.list_root_spans()] == ["new"]
        assert [[t.trace_id for t in s.traces] for s in r.list_sessions()] == [["new"]]
        # Any bound replaces the default window.
        assert [s.trace_id for s in r.list_spans(to_time=now)] == ["old", "new"]


# ---------------------------------------------------------------------------
# list_traces / list_sessions
# ---------------------------------------------------------------------------


class TestListTracesAndSessions:
    def test_ut_ret_088_a_trace_matches_when_one_span_matches_every_filter_and_is_whole(self, dsl):
        traces = dsl.list_traces(**ALL_TIME, model="gpt")
        assert _ids(traces) == ["t1"]
        assert [s.span_id for s in traces[0].spans] == ["a1", "b1"]
        # user.id is on a1, the model on b1: no single span has both.
        assert dsl.list_traces(**ALL_TIME, model="gpt", user_id="u1") == []

    def test_ut_ret_088_traces_newest_first_by_start_or_end_without_offline_runs(self, dsl):
        assert _ids(dsl.list_traces(**ALL_TIME)) == ["t3", "t2", "t1"]
        assert _ids(dsl.list_traces(**ALL_TIME, exclude_test_runs=False)) == [
            "t4",
            "t3",
            "t2",
            "t1",
        ]
        assert _ids(dsl.list_traces(**ALL_TIME, sort=("startTime", "asc"))) == ["t1", "t2", "t3"]
        assert _ids(dsl.list_traces(**ALL_TIME, sort=("endTime", "asc"))) == ["t2", "t1", "t3"]
        assert _ids(dsl.list_traces(**ALL_TIME, max_traces=1)) == ["t3"]
        cut = dsl.list_traces(**ALL_TIME, max_spans=2)
        assert sum(len(t.spans) for t in cut) == 2
        assert _ids(dsl.list_traces(**ALL_TIME, session_id="s2")) == ["t3"]

    def test_ut_ret_089_traces_are_selected_by_their_start_or_end(self, dsl):
        # t1 starts before 2 but has a span in [2, 6): it is not selected by start.
        assert _ids(dsl.list_traces(from_time=_at("2"), to_time=_at("6"))) == ["t2"]
        # By end: t1 ends at 5, t2 at 4, t3 at 7.5.
        by_end = dsl.list_traces(from_time=_at("4"), to_time=_at("7.5"), time_field="endTime")
        assert _ids(by_end) == ["t2", "t1"]
        assert dsl.list_traces(from_time=_at("9.5")) == []

    def test_ut_ret_090_sessions_of_the_selected_traces(self, dsl):
        sessions = dsl.list_sessions(**ALL_TIME)
        assert [s.session_id for s in sessions] == ["s2", "s1"]
        s1 = sessions[1]
        # The offline run's trace is left out of the session too.
        assert [t.trace_id for t in s1.traces] == ["t1", "t2"]
        with_runs = {
            s.session_id: s for s in dsl.list_sessions(**ALL_TIME, exclude_test_runs=False)
        }
        assert [t.trace_id for t in with_runs["s1"].traces] == ["t1", "t2", "t4"]
        assert [s.session_id for s in dsl.list_sessions(**ALL_TIME, session_id="s1")] == ["s1"]
        assert [s.session_id for s in dsl.list_sessions(**ALL_TIME, max_sessions=1)] == ["s2"]
        assert dsl.list_sessions(**ALL_TIME, model="nope") == []

    def test_ut_ret_090_session_limits(self, dsl):
        capped = dsl.list_sessions(**ALL_TIME, session_id="s1", max_traces=1)
        assert [t.trace_id for t in capped[0].traces] == ["t1"]
        assert capped[0].truncated
        # The span budget is shared: s2 (one span) uses it up, so s1 is not read.
        assert [s.session_id for s in dsl.list_sessions(**ALL_TIME, max_spans=1)] == ["s2"]
        cut = dsl.list_sessions(**ALL_TIME, session_id="s1", max_spans=1)
        assert sum(len(t.spans) for t in cut[0].traces) == 1
        assert cut[0].truncated

    def test_a_blank_session_id_and_a_session_gone_meanwhile_are_skipped(self, monkeypatch):
        docs = [
            span("t1", "a", f"{T}1.000Z", gen_ai__conversation__id=""),
            span("t2", "b", f"{T}2.000Z", gen_ai__conversation__id="s"),
        ]
        r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl")
        assert [s.session_id for s in r.list_sessions(**ALL_TIME)] == ["s"]
        # The session's traces were deleted between the two reads.
        monkeypatch.setattr(r, "_conversation_trace_ids", lambda *_: ([], False))
        assert r.list_sessions(**ALL_TIME) == []

    def test_a_session_whose_traces_all_leave_the_range_is_skipped(self, dsl):
        # t1 has a span at 2, in the range, but starts before it: its session has no trace.
        assert dsl.list_sessions(from_time=_at("2"), to_time=_at("2.5")) == []

    def test_list_root_spans_takes_the_shared_filters(self, dsl):
        roots = dsl.list_root_spans(**ALL_TIME, user_id="u1")
        assert [r.span_id for r in roots] == ["a1"]
        assert dsl.list_root_spans(**ALL_TIME, session_id="s2")[0].span_id == "a3"
        assert [r.span_id for r in dsl.list_root_spans(**ALL_TIME, time_field="endTime")] == [
            "a3",
            "a2",
            "a1",
        ]


# ---------------------------------------------------------------------------
# Checks and deprecations
# ---------------------------------------------------------------------------


class TestChecks:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"from_time": "2026-01-01"}, "from_time must be a datetime"),
            ({"to_time": 3}, "to_time must be a datetime"),
            ({"from_time": _at("2"), "to_time": _at("2")}, "from_time must be before to_time"),
            ({"time_field": "@timestamp"}, 'time_field must be "startTime" or "endTime"'),
        ],
    )
    def test_ut_ret_077_options_are_checked_before_any_request(self, kwargs, message):
        client = MagicMock()
        r = OpenSearchTraceRetriever(client=client, query_language="dsl")
        with pytest.raises(ValueError, match=message):
            r.list_spans(**kwargs)
        client.search.assert_not_called()

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"sort": ("startTime",)}, "sort must be"),
            ({"sort": ("name", "asc")}, "sort must be"),
            ({"sort": ("endTime", "up")}, "sort must be"),
            ({"max_results": 0}, "max_results must be a positive integer"),
            ({"services": 3}, "services must be a string or a list of strings"),
            ({"span_ids": ["a", 1]}, "span_ids must be a string or a list of strings"),
            ({"is_root": "yes"}, "is_root must be a boolean"),
            ({"exclude_test_runs": 1}, "exclude_test_runs must be a boolean"),
            ({"min_duration_ms": -1}, "min_duration_ms must be a number of milliseconds"),
            ({"max_duration_ms": True}, "max_duration_ms must be a number of milliseconds"),
            ({"max_duration_ms": float("nan")}, "max_duration_ms must be a number"),
            (
                {"min_duration_ms": 5, "max_duration_ms": 1},
                "min_duration_ms must not be greater than max_duration_ms",
            ),
            ({"attributes": ["x"]}, "attributes must be a dict"),
            ({"attributes": {"": 1}}, "is not an attribute name"),
            ({"attributes": {"x": None}}, 'the value of "x" must be a string, number or boolean'),
            ({"ppl_filter": "a = 1"}, 'ppl_filter needs query_language="ppl"'),
        ],
    )
    def test_ut_ret_087_filters_and_sorts_are_checked_before_any_request(self, kwargs, message):
        client = MagicMock()
        r = OpenSearchTraceRetriever(client=client, query_language="dsl")
        with pytest.raises(ValueError, match=message):
            r.list_spans(**kwargs)
        client.search.assert_not_called()

    @pytest.mark.parametrize(
        ("method", "kwargs"),
        [
            ("list_traces", {"max_traces": 0}),
            ("list_traces", {"max_spans": -1}),
            ("list_sessions", {"max_sessions": 0}),
            ("list_sessions", {"max_traces": 1.5}),
            ("get_trace", {"max_spans": 0}),
            ("get_session", {"max_traces": 0}),
        ],
    )
    def test_ut_ret_077_limits_are_positive_integers(self, method, kwargs):
        r = OpenSearchTraceRetriever(client=MagicMock(), query_language="dsl")
        args = ("x",) if method.startswith("get_") else ()
        with pytest.raises(ValueError, match="must be a positive integer"):
            getattr(r, method)(*args, **kwargs)

    def test_ut_ret_080_get_traces_still_returns_what_it_did_and_warns_once(self, dsl):
        reset_warnings()
        with pytest.warns(DeprecationWarning, match=r"get_traces\(\) is deprecated"):
            session = dsl.get_traces("s1")
        assert [t.trace_id for t in session.traces] == ["t1", "t2", "t4"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert [t.trace_id for t in dsl.get_traces("t3").traces] == ["t3"]
        assert dsl.get_traces("nope").traces == []

    def test_ut_ret_081_since_is_a_deprecated_alias_of_from_time(self, dsl):
        reset_warnings()
        with pytest.warns(DeprecationWarning, match=r"since=.*deprecated: pass from_time"):
            roots = dsl.list_root_spans(since=_at("5"))
        assert [r.span_id for r in roots] == ["a3"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert dsl.list_root_spans(since=_at("5")) == roots
        with pytest.raises(ValueError, match="pass from_time or since"):
            dsl.list_root_spans(since=_at("1"), from_time=_at("1"))
        with pytest.raises(ValueError, match="since must be before to_time"):
            dsl.list_root_spans(since=_at("5"), to_time=_at("5"))
        with pytest.raises(ValueError, match="since must be a datetime"):
            dsl.list_root_spans(since="yesterday")  # type: ignore[arg-type]

    def test_list_root_spans_checks_before_returning_nothing(self, dsl):
        assert dsl.list_root_spans(max_results=0) == []
        with pytest.raises(ValueError, match="from_time must be a datetime"):
            dsl.list_root_spans(max_results=0, from_time="x")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# find_evaluated_trace_ids in a time range
# ---------------------------------------------------------------------------


class TestEvaluatedInRange:
    RESULTS = [
        {"eventName": "gen_ai.evaluation.result", "traceId": "t1", "@timestamp": f"{T}1.000Z"},
        {"eventName": "gen_ai.evaluation.result", "traceId": "t2", "@timestamp": f"{T}5.000Z"},
    ]

    def test_ut_ret_079_only_results_in_the_range_count(self):
        r = OpenSearchTraceRetriever(client=FakeDsl(self.RESULTS), query_language="dsl")
        assert r.find_evaluated_trace_ids(["t1", "t2"]) == {"t1", "t2"}
        assert r.find_evaluated_trace_ids(["t1", "t2"], from_time=_at("2")) == {"t2"}
        assert r.find_evaluated_trace_ids(["t1", "t2"], to_time=_at("5")) == {"t1"}
        with pytest.raises(ValueError, match="from_time must be before to_time"):
            r.find_evaluated_trace_ids(["t1"], from_time=_at("5"), to_time=_at("1"))

    def test_ut_ret_079_ppl_bounds_the_result_timestamp(self):
        client = MagicMock()
        client.transport.perform_request.return_value = {
            "schema": [{"name": "results"}, {"name": "traceId"}],
            "datarows": [[1, "t2"]],
        }
        r = OpenSearchTraceRetriever(client=client, query_language="ppl")
        assert r.find_evaluated_trace_ids(["t1", "t2"], from_time=_at("2")) == {"t2"}
        query = client.transport.perform_request.call_args_list[0].kwargs["body"]["query"]
        assert "`@timestamp` >= '2026-03-01 10:00:02.000'" in query


# ---------------------------------------------------------------------------
# The PPL side of the reads
# ---------------------------------------------------------------------------


def _ppl_client(responses: list[Any]) -> MagicMock:
    """A client whose PPL answers are *responses* in order (a dict, or an error to raise)."""
    client = MagicMock()
    pending = list(responses)

    def perform(method, path, body=None, **_):
        answer = pending.pop(0) if pending else {"schema": [], "datarows": []}
        if isinstance(answer, Exception):
            raise answer
        return answer

    client.transport.perform_request.side_effect = perform
    return client


def _queries(client: MagicMock) -> list[str]:
    return [c.kwargs["body"]["query"] for c in client.transport.perform_request.call_args_list]


def _rows(columns: list[str], *rows: list[Any]) -> dict[str, Any]:
    return {"schema": [{"name": c} for c in columns], "datarows": [list(r) for r in rows]}


SPAN_COLUMNS = ["traceId", "spanId", "parentSpanId", "startTime", "endTime"]


class TestPplReads:
    def test_ut_ret_091_ppl_filter_and_sort_reach_the_ppl_query(self):
        client = _ppl_client(
            [_rows(SPAN_COLUMNS, ["t1", "s1", "", "2026-03-01 10:00:01", "2026-03-01 10:00:02"])]
        )
        r = OpenSearchTraceRetriever(client=client, query_language="ppl")
        spans = r.list_spans(
            **ALL_TIME,
            services="svc",
            attributes={"flag": True, "n": 2},
            is_root=True,
            ppl_filter="| where name = 'x|y'",
            sort=("endTime", "desc"),
        )
        assert [s.span_id for s in spans] == ["s1"]
        query = _queries(client)[0]
        assert "`serviceName` in ('svc')" in query
        assert "`attributes.flag` in (true)" in query and "`attributes.n` in (2)" in query
        assert "`parentSpanId` = ''" in query
        assert "(name = 'x|y')" in query
        assert "sort - `endTime`, - traceId, - `spanId`" in query

    def test_the_next_page_follows_the_sort_order(self):
        page = _rows(SPAN_COLUMNS, ["t1", "s1", "", "2026-03-01 10:00:01", "2026-03-01 10:00:09"])
        client = _ppl_client([page, _rows(SPAN_COLUMNS)])
        r = OpenSearchTraceRetriever(client=client, query_language="ppl", page_size=1)
        r.list_spans(**ALL_TIME, sort=("endTime", "desc"), max_results=5)
        second = _queries(client)[1]
        assert "cast(`endTime` as string) < '2026-03-01 10:00:09'" in second

    def test_an_unmapped_filter_field_matches_nothing(self):
        from opensearchpy.exceptions import TransportError

        missing = TransportError(
            400, "error", {"error": {"reason": "Field [attributes.user.id] not found"}}
        )
        client = _ppl_client([missing])
        r = OpenSearchTraceRetriever(client=client, query_language="ppl")
        assert r.list_spans(**ALL_TIME, user_id="u1") == []
        assert r.list_traces(**ALL_TIME, user_id="u1") == []

    def test_traces_and_their_bounds_are_read_with_stats(self):
        """list_traces() in PPL: a keyset walk over the spans, then stats per trace."""
        span_row = ["t1", "s1", "", "2026-03-01 10:00:01.5", None]
        walked: list[str] = []

        def answer(query: str) -> dict[str, Any]:
            if "stats min(`startTime`) as bound" in query:
                return _rows(["bound", "traceId"], ["2026-03-01 10:00:01.5", "t1"])
            if "stats count() as spans" in query:
                if "`startTime` < '2026-03-01 10:00:01.000'" in query:
                    return _rows(["spans", "traceId"])  # no span started before from_time
                if "isnotnull(`attributes.test.suite.run.id`)" in query:
                    return _rows(["spans", "traceId"])  # no offline run
                if "where" in query and "traceId > " in query:
                    return _rows(["spans", "traceId"])  # the next page
                return _rows(["spans", "traceId"], [1, "t1"])
            # A span read: the walk (first page) and the trace's own spans.
            walked.append(query)
            if "cast(`startTime` as string) <" in query or "cast(`startTime` as string) >" in query:
                return _rows(SPAN_COLUMNS)
            return _rows(SPAN_COLUMNS, span_row)

        client = MagicMock()
        client.transport.perform_request.side_effect = lambda m, p, body=None, **_: answer(
            body["query"]
        )
        r = OpenSearchTraceRetriever(client=client, query_language="ppl")
        traces = r.list_traces(from_time=_at("1"), services="svc")
        assert [t.trace_id for t in traces] == ["t1"]
        queries = _queries(client)
        assert any("`serviceName` in ('svc')" in q for q in queries)
        assert any("stats min(`startTime`) as bound by traceId" in q for q in queries)
        # The walk reads the spans newest first, in the time range.
        assert "sort - `startTime`, - traceId, - `spanId`" in walked[0]
        assert "`startTime` >= '2026-03-01 10:00:01.000'" in walked[0]

    def test_a_trace_read_on_an_unmapped_field_finds_nothing(self):
        from opensearchpy.exceptions import TransportError

        def missing(name: str) -> TransportError:
            return TransportError(400, "error", {"error": {"reason": f"Field [{name}] not found"}})

        client = _ppl_client([missing("endTime"), missing("attributes.x"), missing("@timestamp")])
        r = OpenSearchTraceRetriever(client=client, query_language="ppl")
        assert r._trace_bounds(["t1"], "endTime") == {}
        assert r._trace_ids_where(None, sq.SpanQuery(terms=[("attributes.x", ["1"])])) == set()
        assert r.find_evaluated_trace_ids(["t1"], from_time=_at("1")) == set()


class TestDslPrimitives:
    def test_bounds_of_traces_without_a_value_sort_first(self):
        fake = FakeDsl([{"traceId": "t1", "spanId": "s"}])
        r = OpenSearchTraceRetriever(client=fake, query_language="dsl")
        assert r._trace_bounds(["t1"], "startTime") == {"t1": ".000000000"}

    def test_trace_ids_are_looked_up_page_size_at_a_time(self):
        fake = FakeDsl([dict(d) for d in DOCS])
        r = OpenSearchTraceRetriever(client=fake, query_language="dsl", page_size=2)
        found = r._trace_ids_where(["t1", "t2", "t3"], sq.SpanQuery())
        assert found == {"t1", "t2", "t3"}
        sizes = [b["aggs"]["by_trace"]["terms"]["size"] for b in fake.bodies]
        assert sizes == [2, 1]


# ---------------------------------------------------------------------------
# The compiled filters
# ---------------------------------------------------------------------------


class TestCompiledFilters:
    def test_ut_ret_091_ppl_filter_is_one_boolean_expression(self):
        assert sq.ppl_filter_of("  | where a = 1 ") == "a = 1"
        assert sq.ppl_filter_of("WHERE a = 1") == "a = 1"
        assert sq.ppl_filter_of("whereabouts = 1") == "whereabouts = 1"
        assert sq.ppl_filter_of("a = 'x | y' and `b|c` = \"d|e\"") == (
            "a = 'x | y' and `b|c` = \"d|e\""
        )
        for bad in ("", "| where ", "where"):
            with pytest.raises(ValueError, match="must be a boolean expression"):
                sq.ppl_filter_of(bad)
        with pytest.raises(ValueError, match="a \\| outside quotes"):
            sq.ppl_filter_of("a = 1 | head 5")
        with pytest.raises(ValueError, match="ppl_filter must be a string"):
            sq.ppl_filter_of(5)

    def test_ut_ret_076_ppl_ranges_are_exact_below_the_millisecond(self):
        whole = sq.Range(from_time=_at("1.5"), to_time=_at("2"))
        assert sq.ppl_range(whole) == [
            "`startTime` >= '2026-03-01 10:00:01.500'",
            "`startTime` < '2026-03-01 10:00:02.000'",
        ]
        fine = sq.Range(field="endTime", from_time=_at("1.5004"), to_time=_at("2.000001"))
        start, end = sq.ppl_range(fine)
        assert start == (
            "`endTime` >= '2026-03-01 10:00:01.500' and (`endTime` >= '2026-03-01 10:00:01.501'"
            " or cast(`endTime` as string) >= '2026-03-01 10:00:01.5004')"
        )
        assert end == (
            "`endTime` < '2026-03-01 10:00:02.001' and (`endTime` < '2026-03-01 10:00:02.000'"
            " or cast(`endTime` as string) < '2026-03-01 10:00:02.000001')"
        )

    def test_dsl_ranges_keep_microseconds(self):
        (clause,) = sq.dsl_range(sq.Range(from_time=_at("1.5004"), to_time=_at("2")))
        assert clause == {
            "range": {
                "startTime": {
                    "gte": "2026-03-01T10:00:01.500400Z",
                    "lt": "2026-03-01T10:00:02.000Z",
                }
            }
        }

    def test_ppl_conditions_name_only_mapped_fields(self):
        q = sq.SpanQuery(
            session_ids=["s"],
            with_session=False,
            test_runs_only=True,
            has_error=False,
            exclude_test_runs=True,
            min_duration_ns=5,
            max_duration_ns=9,
            is_root=False,
            range=sq.Range(from_time=_at("1")),
        )
        conditions = sq.ppl_conditions(q, frozenset({"attributes.conversation_id"}))
        assert conditions is not None
        text = " and ".join(conditions)
        assert "`attributes.conversation_id`" not in text
        assert "`attributes.gen_ai.conversation.id` in ('s')" in text
        assert "isnotnull(`attributes.test.suite.run.id`)" in text
        assert "(isnull(`status.code`) or `status.code` != 2)" in text
        assert "durationInNanos >= 5" in text and "durationInNanos <= 9" in text
        assert "`parentSpanId` != ''" in text
        # A filter that cannot hold: None; an exclusion that cannot apply: left out.
        for field, query in [
            ("attributes.test.suite.run.id", q),
            ("durationInNanos", q),
            ("parentSpanId", q),
            ("startTime", q),
            ("status.code", sq.SpanQuery(has_error=True)),
        ]:
            assert sq.ppl_conditions(query, frozenset({field})) is None, field
        assert sq.ppl_conditions(sq.SpanQuery(has_error=True), frozenset()) == ["`status.code` = 2"]
        assert sq.ppl_conditions(sq.SpanQuery(min_duration_ns=3), frozenset()) == [
            "durationInNanos >= 3"
        ]
        assert sq.ppl_conditions(sq.SpanQuery(max_duration_ns=4), frozenset()) == [
            "durationInNanos <= 4"
        ]
        every_session_field = frozenset(sq.CONVERSATION_FIELDS)
        assert sq.ppl_conditions(sq.SpanQuery(with_session=True), every_session_field) is None
        assert (
            sq.ppl_conditions(
                sq.SpanQuery(has_error=False, exclude_test_runs=True),
                frozenset({"status.code", "attributes.test.suite.run.id"}),
            )
            == []
        )
        sessions = sq.ppl_conditions(sq.SpanQuery(with_session=True), frozenset())
        assert sessions == [
            "(isnotnull(`attributes.gen_ai.conversation.id`) or "
            "isnotnull(`attributes.conversation_id`) or "
            "isnotnull(`attributes.gen_ai.conversation_id`))"
        ]
        assert sq.ppl_conditions(sq.SpanQuery(trace_ids=["a", "b"]), frozenset()) == [
            "traceId in ('a', 'b')"
        ]

    def test_dsl_filters_of_every_clause(self):
        q = sq.SpanQuery(
            trace_ids=["a", "b"],
            session_ids=["s"],
            with_session=True,
            test_runs_only=True,
            is_root=True,
            has_error=False,
            min_duration_ns=1,
            exclude_test_runs=True,
        )
        flt, must_not = sq.dsl_filters(q)
        assert {"terms": {"traceId": ["a", "b"]}} in flt
        assert {"exists": {"field": "attributes.test.suite.run.id"}} in flt
        assert {"term": {"parentSpanId": ""}} in flt
        assert {"range": {"durationInNanos": {"gte": 1}}} in flt
        assert {"term": {"status.code": 2}} in must_not
        assert {"exists": {"field": "attributes.test.suite.run.id"}} in must_not

    def test_the_default_window_is_whole_milliseconds_and_naive_times_are_utc(self):
        window = sq.range_of(default_window=True)
        assert window.from_time is not None and window.from_time.microsecond % 1000 == 0
        assert datetime.now(timezone.utc) - window.from_time >= timedelta(minutes=15)
        naive = sq.range_of(datetime(2026, 1, 1, 12))
        assert naive.from_time == datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        other = sq.range_of(datetime(2026, 1, 1, 12, tzinfo=timezone(timedelta(hours=2))))
        assert other.from_time == datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
        assert sq.range_of(default_window=False).bounded is False
        assert sq.values_of("x", ("a", "a", "b")) == ["a", "b"]


def test_ut_ret_093_a_ppl_filter_honors_escaped_and_doubled_quotes():
    # A pipe after an escaped quote is outside the string: rejected.
    with pytest.raises(ValueError, match="outside quotes"):
        sq.ppl_filter_of(r"`name` = 'a\'' | fields traceId")
    with pytest.raises(ValueError, match="outside quotes"):
        sq.ppl_filter_of(r'`name` = "a\"" | head 1')
    # Inside the string, an escaped quote and a doubled one keep it open.
    assert sq.ppl_filter_of(r"`name` = 'it\'s | ok'") == r"`name` = 'it\'s | ok'"
    assert sq.ppl_filter_of("`name` = 'it''s | ok'") == "`name` = 'it''s | ok'"
    # An escaped backslash ends with the string's quote.
    assert sq.ppl_filter_of(r"`name` = 'a\\'") == r"`name` = 'a\\'"
    # A backslash in a backquoted name is not an escape.
    assert sq.ppl_filter_of(r"`a\` = 'x'") == r"`a\` = 'x'"
    with pytest.raises(ValueError, match="unterminated ' quote"):
        sq.ppl_filter_of("`name` = 'open")


class TestLargeWindows:
    """Windows with more traces or spans than one read returns (10000)."""

    def _busy(self, extra: list[dict]) -> OpenSearchTraceRetriever:
        # 10000 older traces of two spans each, then the docs under test.
        docs = []
        for i in range(10000):
            tid = f"old{i:05d}"
            docs += [
                span(tid, f"{tid}a", f"{T}1.000Z", gen_ai__conversation__id="old-session"),
                span(tid, f"{tid}b", f"{T}1.500Z", parent=f"{tid}a"),
            ]
        return OpenSearchTraceRetriever(client=FakeDsl(docs + extra), query_language="dsl")

    def test_ut_ret_094_the_newest_trace_is_found_in_a_window_of_more_than_10000(self):
        r = self._busy([span("newest", "n", f"{T}9.000Z", gen_ai__agent__name="needle")])
        (first,) = r.list_traces(**ALL_TIME, max_traces=1)
        assert first.trace_id == "newest"
        # A filter that only the newest trace matches finds it too.
        assert [t.trace_id for t in r.list_traces(**ALL_TIME, agent_name="needle")] == ["newest"]

    def test_ut_ret_096_the_newest_session_is_found_past_10000_session_spans(self):
        r = self._busy([span("newest", "n", f"{T}9.000Z", gen_ai__conversation__id="new-session")])
        sessions = r.list_sessions(**ALL_TIME, max_sessions=1, max_spans=50)
        assert [s.session_id for s in sessions] == ["new-session"]

    def test_ut_ret_095_max_spans_cuts_the_last_trace_and_marks_it(self, dsl):
        traces = dsl.list_traces(**ALL_TIME, max_spans=2)
        # Newest first: t3 and t2 (one span each) whole; the budget is spent, so t1 is
        # returned cut to nothing and marked, as the TypeScript SDK does.
        assert [(t.trace_id, len(t.spans), t.truncated) for t in traces] == [
            ("t3", 1, False),
            ("t2", 1, False),
            ("t1", 0, True),
        ]
        cut = dsl.list_traces(**ALL_TIME, max_spans=3, sort=("startTime", "asc"))
        # t1 has two spans, t2 one: t3 is cut to nothing and marked, and nothing after it is read.
        assert [(t.trace_id, len(t.spans), t.truncated) for t in cut] == [
            ("t1", 2, False),
            ("t2", 1, False),
            ("t3", 0, True),
        ]


def test_ut_ret_097_list_root_spans_ppl_orders_traces_by_their_newest_root_in_the_range():
    """Trace A has roots at 1 s and 9 s, B at 5 s; with to_time 6 s, B is newer."""
    columns = ["traceId", "spanId", "parentSpanId", "startTime", "attributes"]
    attrs = {"gen_ai": {"operation": {"name": "invoke_agent"}}}

    def answer(query: str) -> dict[str, Any]:
        if "stats max(`startTime`) as latest" in query:
            if "latest <" in query or "latest =" in query:
                return _rows(["latest", "traceId"])
            return _rows(
                ["latest", "traceId"],
                ["2026-03-01 10:00:05", "B"],
                ["2026-03-01 10:00:01", "A"],
            )
        if "cast(`startTime` as string) >" in query:
            return _rows(columns)
        return _rows(
            columns,
            ["A", "a1", "", "2026-03-01 10:00:01", attrs],
            ["B", "b1", "", "2026-03-01 10:00:05", attrs],
            ["A", "a2", "", "2026-03-01 10:00:09", attrs],
        )

    client = MagicMock()
    client.transport.perform_request.side_effect = lambda m, p, body=None, **_: answer(
        body["query"]
    )
    r = OpenSearchTraceRetriever(client=client, query_language="ppl")
    roots = r.list_root_spans(from_time=_at("0"), to_time=_at("6"))
    assert [root.trace_id for root in roots] == ["B", "A"]


def test_in_range_reads_the_documents_time_field():
    from opensearch_genai_observability_sdk_py.retrieval import _in_range

    doc = {"startTime": f"{T}5.000Z"}
    assert _in_range(doc, sq.NO_RANGE)
    assert not _in_range({}, sq.Range(from_time=_at("1")))
    assert not _in_range(doc, sq.Range(from_time=_at("6")))
    assert _in_range(doc, sq.Range(from_time=_at("5"), to_time=_at("5.001")))
    assert not _in_range(doc, sq.Range(to_time=_at("5")))


def test_a_listed_trace_deleted_before_its_spans_are_read_is_skipped(dsl, monkeypatch):
    real_counts = dsl._span_counts
    real_docs = dsl._span_docs

    def span_counts(trace_ids):
        counts = real_counts(trace_ids)
        counts.pop("t3", None)  # deleted between the walk and the count
        return counts

    monkeypatch.setattr(dsl, "_span_counts", span_counts)
    assert [t.trace_id for t in dsl.list_traces(**ALL_TIME)] == ["t2", "t1"]

    def span_docs(q, limit, sort=("startTime", False)):
        docs = real_docs(q, limit, sort)
        return [d for d in docs if d["traceId"] != "t2"]  # deleted after the count

    monkeypatch.setattr(dsl, "_span_counts", real_counts)
    monkeypatch.setattr(dsl, "_span_docs", span_docs)
    assert [t.trace_id for t in dsl.list_traces(**ALL_TIME)] == ["t3", "t1"]


def test_ut_ret_101_whole_traces_are_read_in_batches_not_one_request_per_trace(dsl, monkeypatch):
    real = dsl._span_docs
    reads: list[list[str]] = []

    def span_docs(q, limit, sort=("startTime", False)):
        reads.append(list(q.trace_ids or []))
        return real(q, limit, sort)

    monkeypatch.setattr(dsl, "_span_docs", span_docs)
    traces = dsl.list_traces(**ALL_TIME)
    assert [t.trace_id for t in traces] == ["t3", "t2", "t1"]
    assert reads == [["t3", "t2", "t1"]]
    # The budget is applied while grouping: t2 fits, t1 (two spans) is cut and read alone.
    reads.clear()
    cut = dsl.list_traces(**ALL_TIME, max_spans=3)
    assert [(t.trace_id, len(t.spans), t.truncated) for t in cut] == [
        ("t3", 1, False),
        ("t2", 1, False),
        ("t1", 1, True),
    ]
    assert reads == [["t3", "t2"], ["t1"]]
    # The first trace is over the budget: only it is read, cut.
    reads.clear()
    first = dsl.list_traces(**ALL_TIME, max_spans=1, sort=("startTime", "asc"))
    assert [(t.trace_id, len(t.spans), t.truncated) for t in first] == [("t1", 1, True)]
    assert reads == [["t1"]]


def test_the_walk_primitives_without_a_range_or_candidates(dsl):
    assert dsl._qualifying_traces([], sq.SpanQuery(), sq.NO_RANGE, True) == []
    walk = dsl._ordered_trace_ids(sq.SpanQuery(), ("startTime", True), lambda s: False)
    assert (walk.ids[:2], walk.capped) == (["t4", "t3"], False)  # t4 is the offline run


def test_ppl_span_counts_are_one_aggregation():
    client = _ppl_client([_rows(["spans", "traceId"], [2, "t1"]), _rows(["spans", "traceId"])])
    r = OpenSearchTraceRetriever(client=client, query_language="ppl")
    assert r._span_counts(["t1", "t2"]) == {"t1": 2}
    assert "| stats count() as spans by traceId" in _queries(client)[0]


def test_ut_ret_100_ppl_picks_the_session_of_each_traces_earliest_span():
    """One rule in both languages: the session value of the trace's earliest span
    with one (ties at the millisecond by the smaller value)."""
    from opensearchpy.exceptions import TransportError

    queries: list[str] = []
    columns = ["first", "traceId", "attributes.gen_ai.conversation.id", "sdk_session"]

    def answer(query: str) -> dict[str, Any]:
        queries.append(query)
        if "`attributes.gen_ai.conversation.id`" in query:
            if "traceId > " in query:
                return _rows(columns)
            return _rows(
                columns,
                ["2026-03-01 10:00:02", "t1", "a", "a"],
                ["2026-03-01 10:00:01", "t1", "z", "z"],
                ["2026-03-01 10:00:01", "t2", "", ""],
                ["2026-03-01 10:00:03", "t3", "y", "y"],
                ["2026-03-01 10:00:03.0004", "t3", "x", "x"],
                [None, "t5", "a", "a"],
                ["2026-03-01 10:00:09", "t5", "b", "b"],
                ["2026-03-01 10:00:01", "t4", "m", "m"],
                ["2026-03-01 10:00:02", "t4", "n", "n"],
            )
        # The older attributes are not mapped in this index.
        name = (
            "attributes.conversation_id"
            if "`attributes.conversation_id`" in query
            else "attributes.gen_ai.conversation_id"
        )
        raise TransportError(400, "error", {"error": {"reason": f"Field [{name}] not found"}})

    client = MagicMock()
    client.transport.perform_request.side_effect = lambda m, p, body=None, **_: answer(
        body["query"]
    )
    r = OpenSearchTraceRetriever(client=client, query_language="ppl")
    # A value without a start (t5's "a") sorts after every start.
    assert r._session_ids_of(["t1", "t2", "t3", "t4", "t5"], None) == {
        "t1": "z",
        "t3": "x",
        "t4": "m",
        "t5": "b",
    }
    assert (
        "stats min(`startTime`) as first by traceId, `attributes.gen_ai.conversation.id`"
        " | eval sdk_session = `attributes.gen_ai.conversation.id`" in queries[0]
    )
    assert "sort traceId, sdk_session | head 500" in queries[0]
    assert "isnotnull(`attributes.gen_ai.conversation.id`)" in queries[0]
    queries.clear()
    assert r._session_ids_of(["t1"], ["z"])["t1"] == "z"
    assert "`attributes.gen_ai.conversation.id` in ('z')" in queries[0]


def test_ut_ret_100_dsl_picks_the_session_of_each_traces_earliest_span():
    docs = [
        span("t1", "a", f"{T}1.000Z", gen_ai__conversation__id="z"),
        span("t1", "b", f"{T}2.000Z", parent="a", gen_ai__conversation__id="a"),
        span("t1", "c", f"{T}3.000Z", parent="a", gen_ai__conversation__id="a"),
    ]
    r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl")
    assert r._session_ids_of(["t1"], None) == {"t1": "z"}
    assert [s.session_id for s in r.list_sessions(**ALL_TIME)] == ["z"]


def test_ut_ret_099_the_walk_cursor_comes_from_the_sort_value_whatever_the_format():
    """Documents with epoch milliseconds or a +00:00 offset still walk in time order."""
    from opensearch_genai_observability_sdk_py.retrieval import _sort_value_time

    base = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
    epoch_ms = int(base.timestamp() * 1000)
    docs = [
        span("t1", "a", epoch_ms + 1000),  # epoch millis
        span("t2", "b", f"{T}3.000+00:00"),  # an offset
        span("t3", "c", f"{T}5.000Z"),
    ]
    r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl", page_size=1)
    assert [t.trace_id for t in r.list_traces(**ALL_TIME)] == ["t3", "t2", "t1"]
    assert [t.trace_id for t in r.list_traces(**ALL_TIME, max_traces=2)] == ["t3", "t2"]
    assert _sort_value_time(epoch_ms) == "2026-03-01T10:00:00.000000000Z"
    assert _sort_value_time(epoch_ms * 1_000_000 + 7) == "2026-03-01T10:00:00.000000007Z"
    assert _sort_value_time("2026-03-01T10:00:00Z") == "2026-03-01T10:00:00Z"
    assert _sort_value_time(None) == ""


def test_ut_ret_097_a_trace_the_second_read_misses_in_range_is_ordered_by_any_time():
    """A was picked by a root at 3 s that is deleted before the second read: no error,
    and A is ordered by its newest root at any time (9 s)."""
    columns = ["traceId", "spanId", "parentSpanId", "startTime", "attributes"]
    attrs = {"gen_ai": {"operation": {"name": "invoke_agent"}}}

    def answer(query: str) -> dict[str, Any]:
        if "stats max(`startTime`) as latest" in query:
            if "latest <" in query or "latest =" in query:
                return _rows(["latest", "traceId"])
            return _rows(
                ["latest", "traceId"],
                ["2026-03-01 10:00:05", "B"],
                ["2026-03-01 10:00:03", "A"],
            )
        if "cast(`startTime` as string) >" in query:
            return _rows(columns)
        return _rows(
            columns,
            ["B", "b1", "", "2026-03-01 10:00:05", attrs],
            ["A", "a2", "", "2026-03-01 10:00:09", attrs],
        )

    client = MagicMock()
    client.transport.perform_request.side_effect = lambda m, p, body=None, **_: answer(
        body["query"]
    )
    r = OpenSearchTraceRetriever(client=client, query_language="ppl")
    roots = r.list_root_spans(from_time=_at("0"), to_time=_at("6"))
    assert [root.trace_id for root in roots] == ["A", "B"]


@pytest.mark.parametrize("order", ["asc", "desc"])
def test_ut_ret_088_a_trace_with_no_bound_takes_no_slot(dsl, monkeypatch, order):
    """t2 is deleted between the walk and the bounds read: it takes no slot."""
    real = dsl._trace_bounds

    def bounds(trace_ids, field_name):
        found = real(trace_ids, field_name)
        found.pop("t2", None)
        return found

    monkeypatch.setattr(dsl, "_trace_bounds", bounds)
    traces = dsl.list_traces(**ALL_TIME, max_traces=3, sort=("startTime", order))
    expected = ["t1", "t3"] if order == "asc" else ["t3", "t1"]
    assert [t.trace_id for t in traces] == expected


class TestWalkPushdownAndCap:
    """UT-RET-102: the walk takes the filters and the session id where that is sound,
    and stops at its cap, marking the last result truncated."""

    @staticmethod
    def _walks(fake: FakeDsl) -> list[dict]:
        return [b for b in fake.bodies if "sort" in b and "aggs" not in b and b.get("size", 0)]

    def test_ut_ret_102_filters_go_into_the_walk_newest_start_first_and_oldest_end_first(self):
        for sort, pushed in [
            (("startTime", "desc"), True),
            (("endTime", "asc"), True),
            (("startTime", "asc"), False),
            (("endTime", "desc"), False),
        ]:
            fake = FakeDsl([dict(d) for d in DOCS])
            r = OpenSearchTraceRetriever(client=fake, query_language="dsl")
            traces = r.list_traces(**ALL_TIME, model="gpt", sort=sort)
            assert [t.trace_id for t in traces] == ["t1"], sort
            walk = json.dumps(self._walks(fake)[0]["query"])
            assert ("gen_ai.request.model" in walk) is pushed, sort
            # The range side every span keeps: start at or after from_time, no upper bound.
            assert '"lt"' not in walk or not pushed

    def test_ut_ret_102_list_sessions_takes_the_session_id_into_the_walk(self):
        fake = FakeDsl([dict(d) for d in DOCS])
        r = OpenSearchTraceRetriever(client=fake, query_language="dsl")
        assert [s.session_id for s in r.list_sessions(**ALL_TIME, session_id="s1")] == ["s1"]
        assert "gen_ai.conversation.id" in json.dumps(self._walks(fake)[0]["query"])

    def test_ut_ret_102_the_walk_stops_at_its_cap_and_marks_the_last_result(self, monkeypatch):
        from opensearch_genai_observability_sdk_py import retrieval

        docs = [
            span(f"t{i}", f"s{i}", f"{T}{i}.000Z", gen_ai__conversation__id=f"c{i}")
            for i in range(1, 6)
        ]
        r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl", page_size=1)
        whole = r.list_traces(**ALL_TIME, max_traces=5)
        assert [(t.trace_id, t.truncated) for t in whole][-1] == ("t1", False)
        monkeypatch.setattr(retrieval, "_WALK_MAX_SPANS", 3)
        traces = r.list_traces(**ALL_TIME, max_traces=5)
        assert [(t.trace_id, t.truncated) for t in traces] == [
            ("t5", False),
            ("t4", False),
            ("t3", True),
        ]
        sessions = r.list_sessions(**ALL_TIME, max_sessions=5)
        assert [(s.session_id, s.truncated) for s in sessions] == [
            ("c5", False),
            ("c4", False),
            ("c3", True),
        ]
        monkeypatch.setattr(retrieval, "_WALK_MAX_SPANS", 100_000)
        monkeypatch.setattr(retrieval, "_MAX_ROWS", 2)
        assert [t.truncated for t in r.list_traces(**ALL_TIME, max_traces=5)] == [False, True]
        # Nothing found before the cap: nothing to mark.
        monkeypatch.setattr(retrieval, "_MAX_ROWS", 10000)
        assert r.list_traces(**ALL_TIME, model="none") == []


def test_ut_ret_107_dsl_reads_one_bucket_the_earliest_session():
    docs = [
        span("t1", "a", f"{T}1.000Z", gen_ai__conversation__id="z"),
        span("t1", "b", f"{T}2.000Z", parent="a", gen_ai__conversation__id="a"),
        span("t1", "c", f"{T}3.000Z", parent="a", gen_ai__conversation__id="a"),
        # Two values at the same first start: the smaller one.
        span("t2", "d", f"{T}4.000Z", gen_ai__conversation__id="q"),
        span("t2", "e", f"{T}4.000Z", parent="d", gen_ai__conversation__id="p"),
    ]
    fake = FakeDsl(docs)
    r = OpenSearchTraceRetriever(client=fake, query_language="dsl")
    assert r._session_ids_of(["t1", "t2"], None) == {"t1": "z", "t2": "p"}
    terms = fake.bodies[-1]["aggs"]["by_trace"]["aggs"]["session"]["terms"]
    assert (terms["size"], terms["order"]) == (1, [{"first": "asc"}, {"_key": "asc"}])


def test_ut_ret_103_spans_added_since_the_count_cut_and_mark_that_trace(dsl, monkeypatch):
    real = dsl._span_counts

    def span_counts(trace_ids):
        counts = real(trace_ids)
        if "t1" in counts:
            counts["t1"] = 1  # t1's second span is added after the count
        return counts

    monkeypatch.setattr(dsl, "_span_counts", span_counts)
    traces = dsl.list_traces(**ALL_TIME)
    # The batch read takes one span over the count, earliest first: t1's two spans and
    # t2's. t3, first in the order, had all its spans cut: it is returned empty and
    # marked, and the read stops there.
    assert [(t.trace_id, len(t.spans), t.truncated) for t in traces] == [("t3", 0, True)]
    # Spans added to a trace whose read still matches its count: the last one is marked.
    monkeypatch.setattr(dsl, "_span_counts", real)
    real_docs = dsl._span_docs

    def span_docs(q, limit, sort=("startTime", False)):
        docs = real_docs(q, limit, sort)
        return docs + [span("t9", "late", f"{T}9.000Z")] if len(q.trace_ids or []) > 1 else docs

    monkeypatch.setattr(dsl, "_span_docs", span_docs)
    marked = dsl.list_traces(**ALL_TIME)
    assert [(t.trace_id, t.truncated) for t in marked] == [
        ("t3", False),
        ("t2", False),
        ("t1", True),
    ]


def test_ut_ret_106_ppl_paged_aggregates_dedupe_on_the_trace_not_the_whole_key():
    """t1's latest moves from 5 s to 3 s between the pages: it is read once."""
    columns = ["latest", "traceId"]
    client = _ppl_client(
        [
            _rows(columns, ["2026-03-01 10:00:05", "t1"], ["2026-03-01 10:00:04", "t2"]),
            _rows(columns, ["2026-03-01 10:00:03", "t1"], ["2026-03-01 10:00:02", "t3"]),
            _rows(columns),
        ]
    )
    r = OpenSearchTraceRetriever(client=client, query_language="ppl", page_size=2)
    rows = r._ppl_paged_aggregates(
        lambda missing: "source=x | stats max(`startTime`) as latest by traceId",
        [("latest", True), ("traceId", True)],
        10,
        (),
        set(),
    )
    assert [row["traceId"] for row in rows] == ["t1", "t2", "t3"]


class TestWalkWindowsAndCap:
    """A past window in a busy index; the cap only when the walk had more to read."""

    @staticmethod
    def _busy_after(n: int) -> list[dict]:
        return [
            span(f"new{i:02d}", f"n{i}", f"{T}5.{i:03d}Z", gen_ai__request__model="gpt")
            for i in range(n)
        ]

    @pytest.mark.parametrize("filters", [{}, {"model": "gpt"}])
    def test_ut_ret_104_a_past_start_window_skips_the_newer_spans(self, monkeypatch, filters):
        from opensearch_genai_observability_sdk_py import retrieval

        docs = self._busy_after(30) + [
            span("old", "o", f"{T}1.000Z", gen_ai__request__model="gpt"),
            span("old", "o2", f"{T}6.000Z", parent="o"),  # a span after the window
        ]
        r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl", page_size=2)
        monkeypatch.setattr(retrieval, "_WALK_MAX_SPANS", 5)
        traces = r.list_traces(from_time=_at("0"), to_time=_at("2"), **filters)
        assert [(t.trace_id, len(t.spans), t.truncated) for t in traces] == [("old", 2, False)]

    def test_ut_ret_105_no_cap_when_the_walk_read_everything(self, monkeypatch):
        from opensearch_genai_observability_sdk_py import retrieval

        docs = [span(f"t{i}", f"s{i}", f"{T}{i}.000Z") for i in range(1, 4)]
        r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl", page_size=1)
        monkeypatch.setattr(retrieval, "_WALK_MAX_SPANS", 3)
        traces = r.list_traces(**ALL_TIME, max_traces=5)
        assert [(t.trace_id, t.truncated) for t in traces] == [
            ("t3", False),
            ("t2", False),
            ("t1", False),
        ]

    def test_ut_ret_105_a_cap_with_nothing_found_warns_on_every_call(self, monkeypatch, caplog):
        from opensearch_genai_observability_sdk_py import retrieval

        docs = [span(f"t{i}", f"s{i}", f"{T}{i}.000Z") for i in range(1, 6)]
        r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl", page_size=1)
        monkeypatch.setattr(retrieval, "_WALK_MAX_SPANS", 2)
        with caplog.at_level("WARNING", logger=retrieval.__name__):
            assert r.list_traces(**ALL_TIME, model="none", sort=("startTime", "asc")) == []
            assert r.list_traces(**ALL_TIME, model="none", sort=("startTime", "asc")) == []
            assert r.list_sessions(**ALL_TIME, sort=("startTime", "asc")) == []
            # With results, the last one is marked instead.
            assert r.list_traces(**ALL_TIME, sort=("startTime", "asc"))[-1].truncated
        tail = " spans / 2 traces without finishing; narrow the time range or add filters."
        messages = [rec.getMessage() for rec in caplog.records]
        assert messages == [
            "list_traces(): stopped after 2" + tail,
            "list_traces(): stopped after 2" + tail,
            "list_sessions(): stopped after 2" + tail,
        ]


def test_ut_ret_107_dsl_a_value_without_a_start_sorts_last():
    docs = [
        {"traceId": "t1", "spanId": "a", "attributes": {"gen_ai.conversation.id": "a"}},
        span("t1", "b", f"{T}9.000Z", gen_ai__conversation__id="b"),
    ]
    r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl")
    assert r._session_ids_of(["t1"], None) == {"t1": "b"}


def test_ut_ret_104_a_start_range_selects_by_a_matching_span_that_starts_in_it():
    docs = [
        span("t1", "a", f"{T}1.000Z"),
        span("t1", "b", f"{T}6.000Z", parent="a", gen_ai__request__model="gpt"),
    ]
    r = OpenSearchTraceRetriever(client=FakeDsl(docs), query_language="dsl")
    window = {"from_time": _at("0"), "to_time": _at("2")}
    # t1 starts in the window, but its only matching span starts after it.
    assert r.list_traces(**window, model="gpt") == []
    assert [t.trace_id for t in r.list_traces(**window)] == ["t1"]

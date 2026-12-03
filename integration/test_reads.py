# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The explicit reads (get_trace, get_session, list_spans, list_traces,
list_sessions), their filters and time ranges, in both query languages.

Spans with exact nanosecond times go into an index of their own, so every
bound and order can be checked to the nanosecond; one flow sends real agent
runs through register() and Data Prepper.
"""

from __future__ import annotations

import base64
import json
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL, flush, wait_for_spans
from opentelemetry import trace
from test_paging import CAP, _set_size_limit

from opensearch_genai_observability_sdk_py import Op, OpenSearchTraceRetriever, observe

DAY = "2026-03-01T10:00:0"
KEYWORD = {"type": "keyword"}


def _at(seconds: str) -> datetime:
    """A datetime at 10:00:0<seconds> on 2026-03-01 (UTC); ``seconds`` may have up to 6 decimals."""
    whole, _, fraction = seconds.partition(".")
    micros = int((fraction + "000000")[:6])
    return datetime(2026, 3, 1, 10, 0, int(whole), micros, tzinfo=timezone.utc)


def _span(
    trace_id: str,
    span_id: str,
    start: str,
    end: str,
    *,
    parent: str = "",
    service: str = "reads-svc",
    name: str = "invoke_agent planner",
    status: int = 0,
    resource: dict[str, Any] | None = None,
    **attributes: Any,
) -> dict[str, Any]:
    def nanos(text: str) -> int:
        clock, _, fraction = text.rstrip("Z").partition(".")
        whole = datetime.fromisoformat(clock + "+00:00").timestamp()
        return int(whole) * 10**9 + int(fraction.ljust(9, "0"))

    return {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent,
        "serviceName": service,
        "name": name,
        "startTime": f"{DAY}{start}",
        "endTime": f"{DAY}{end}",
        "durationInNanos": nanos(f"{DAY}{end}") - nanos(f"{DAY}{start}"),
        "status": {"code": status},
        "resource": {"attributes": resource or {}},
        "attributes": {k.replace("__", "."): v for k, v in attributes.items()},
    }


DOCS = [
    _span(
        "t1",
        "a1",
        "1.000000001Z",
        "5Z",
        gen_ai__operation__name="invoke_agent",
        gen_ai__conversation__id="s1",
        gen_ai__agent__name="planner",
        user__id="u1",
        resource={"deployment.environment.name": "prod"},
    ),
    _span(
        "t1",
        "b1",
        "2Z",
        "3Z",
        parent="a1",
        name="chat gpt",
        status=2,
        gen_ai__operation__name="chat",
        gen_ai__request__model="gpt",
    ),
    _span(
        "t2",
        "a2",
        "3Z",
        "4Z",
        gen_ai__operation__name="invoke_agent",
        gen_ai__conversation__id="s1",
        gen_ai__agent__name="planner",
    ),
    _span(
        "t3",
        "a3",
        "6Z",
        "7.500Z",
        service="reads-other",
        name="invoke_agent helper",
        gen_ai__operation__name="invoke_agent",
        conversation_id="s2",
        gen_ai__agent__name="helper",
        gen_ai__agent__version="2",
    ),
    _span(
        "t4",
        "a4",
        "8Z",
        "9Z",
        gen_ai__operation__name="invoke_agent",
        gen_ai__conversation__id="s1",
        test__suite__run__id="run-1",
    ),
]
ALL = {"from_time": _at("0"), "to_time": _at("9.999")}


def _bulk(index: str, docs: list[dict[str, Any]]) -> None:
    lines = []
    for doc in docs:
        lines += [json.dumps({"index": {"_index": index}}), json.dumps(doc)]
    response = requests.post(
        f"{OPENSEARCH_URL}/_bulk",
        params={"refresh": "true"},
        data="\n".join(lines) + "\n",
        headers={"Content-Type": "application/x-ndjson"},
        timeout=60,
    )
    response.raise_for_status()
    assert not response.json()["errors"]


def _index(name: str, properties: dict[str, Any]) -> None:
    requests.put(
        f"{OPENSEARCH_URL}/{name}",
        json={
            "mappings": {
                "dynamic_templates": [
                    {"strings": {"match_mapping_type": "string", "mapping": KEYWORD}}
                ],
                "properties": properties,
            }
        },
        timeout=30,
    ).raise_for_status()


SPAN_MAPPING = {
    "traceId": KEYWORD,
    "spanId": KEYWORD,
    "parentSpanId": KEYWORD,
    "serviceName": KEYWORD,
    "name": KEYWORD,
    "startTime": {"type": "date_nanos"},
    "endTime": {"type": "date_nanos"},
    "durationInNanos": {"type": "long"},
    "status": {"properties": {"code": {"type": "integer"}}},
}


@pytest.fixture()
def small_cap() -> Iterator[int]:
    """``plugins.query.size_limit`` lowered for the test, then reset."""
    _set_size_limit(CAP)
    try:
        yield CAP
    finally:
        _set_size_limit(None)


@pytest.fixture(scope="module")
def spans_index() -> Iterator[str]:
    index = f"sdkpy-reads-{uuid.uuid4().hex[:10]}"
    _index(index, SPAN_MAPPING)
    _bulk(index, DOCS)
    yield index
    requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


def _both(index: str, **kwargs: Any) -> list[OpenSearchTraceRetriever]:
    return [
        OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=lang, **kwargs)
        for lang in ("dsl", "ppl")
    ]


def _shape(value: Any) -> Any:
    """Records as comparable data (raw documents left out: PPL and DSL key order differ)."""
    if value is None:
        return None
    if isinstance(value, list):
        return [_shape(v) for v in value]
    if hasattr(value, "spans"):
        return (value.trace_id, [s.span_id for s in value.spans])
    if hasattr(value, "traces"):
        return (value.session_id, _shape(value.traces), value.truncated)
    return (value.trace_id, value.span_id, value.start_time)


LANGUAGES = pytest.mark.parametrize("language", ["dsl", "ppl"])


@LANGUAGES
def test_it_ret_038_get_session_get_trace_and_list_spans_read_the_agent_runs(spans_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    session = r.get_session("s1")
    assert [(t.trace_id, [s.span_id for s in t.spans]) for t in session.traces] == [
        ("t1", ["a1", "b1"]),
        ("t2", ["a2"]),
        ("t4", ["a4"]),
    ]
    assert [t.trace_id for t in r.get_session("s2").traces] == ["t3"]  # the older attribute
    assert [s.span_id for s in r.get_trace("t1").spans] == ["a1", "b1"]
    assert [s.span_id for s in r.list_spans(**ALL, trace_ids=["t2", "t3"])] == ["a2", "a3"]
    assert r.get_trace("nope") is None
    assert r.get_session("nope") is None
    assert r.get_session("t1") is None  # no fallback to a trace id
    assert r.list_spans(**ALL, trace_ids="nope") == []


@LANGUAGES
def test_it_ret_039_time_bounds_cut_exactly_in_every_read(spans_index, language, small_cap):
    r = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=spans_index, query_language=language, page_size=2
    )

    def spans(**kw: Any) -> list[str]:
        return [s.span_id for s in r.list_spans(**kw)]

    # a1 starts at 1.000000001: after 1.000, before 1.000001 (microseconds).
    assert spans(from_time=_at("1"), to_time=_at("2")) == ["a1"]
    assert spans(from_time=_at("1.000001"), to_time=_at("2.001")) == ["b1"]
    assert spans(from_time=_at("0"), to_time=_at("1.000000")) == []
    assert spans(from_time=_at("2"), to_time=_at("3")) == ["b1"]  # to_time exclusive
    assert spans(from_time=_at("3"), to_time=_at("4"), time_field="endTime") == ["b1"]
    assert spans(**ALL, sort=("endTime", "desc")) == ["a4", "a3", "a1", "a2", "b1"]
    # Whole traces, bounded by their start or end; their spans never cut.
    assert r.get_trace("t1", from_time=_at("1")) is not None
    assert r.get_trace("t1", from_time=_at("1.000001")) is None
    assert r.get_trace("t1", to_time=_at("5"), time_field="endTime") is None
    assert [s.span_id for s in r.get_trace("t1", to_time=_at("1.5")).spans] == ["a1", "b1"]
    # t1 starts before 2 but has a span in [2, 6): it is selected by that span.
    assert [t.trace_id for t in r.list_traces(from_time=_at("2"), to_time=_at("6"))] == [
        "t2",
        "t1",
    ]
    by_end = r.list_traces(from_time=_at("4"), to_time=_at("7.5"), time_field="endTime")
    assert [t.trace_id for t in by_end] == ["t2", "t1"]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"exclude_test_runs": False},
        {"services": "reads-other"},
        {"agent_name": ["planner", "helper"]},
        {"agent_version": "2"},
        {"operation_name": "chat"},
        {"model": "gpt"},
        {"environment": "prod"},
        {"user_id": "u1"},
        {"is_root": False},
        {"has_error": True},
        {"has_error": False},
        {"min_duration_ms": 1500},
        {"max_duration_ms": 1000},
        {"parent_span_id": "a1"},
        {"span_ids": ["a2", "b1"]},
        {"name": "invoke_agent helper"},
        {"attributes": {"gen_ai.agent.name": "planner", "user.id": "u1"}},
        {"attributes": {"not.mapped": "x"}},
        {"sort": ("endTime", "asc")},
    ],
    ids=lambda o: ",".join(o) or "none",
)
def test_it_ret_040_dsl_and_ppl_agree_on_every_read_and_filter(spans_index, options):
    dsl, ppl = _both(spans_index)
    span_options = {k: v for k, v in options.items()}
    for read in ("list_spans", "list_traces", "list_sessions"):
        got = [_shape(getattr(r, read)(**ALL, **span_options)) for r in (dsl, ppl)]
        assert got[0] == got[1], (read, options)
    roots = {k: v for k, v in options.items() if k != "sort"}
    assert _shape(dsl.list_root_spans(**ALL, **roots)) == _shape(
        ppl.list_root_spans(**ALL, **roots)
    )
    for session in ("s1", "s2"):
        assert _shape(dsl.get_session(session)) == _shape(ppl.get_session(session))


@LANGUAGES
def test_it_ret_040_traces_and_sessions_by_one_matching_span(spans_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    (trace_record,) = r.list_traces(**ALL, model="gpt")
    assert [s.span_id for s in trace_record.spans] == ["a1", "b1"]  # returned whole
    assert r.list_traces(**ALL, model="gpt", user_id="u1") == []  # no one span has both
    assert [t.trace_id for t in r.list_traces(**ALL)] == ["t3", "t2", "t1"]
    sessions = r.list_sessions(**ALL)
    assert [(s.session_id, [t.trace_id for t in s.traces]) for s in sessions] == [
        ("s2", ["t3"]),
        ("s1", ["t1", "t2"]),
    ]
    assert [s.session_id for s in r.list_sessions(**ALL, session_id="s1")] == ["s1"]
    if language == "ppl":
        chats = r.list_spans(
            **ALL, ppl_filter="| where `attributes.gen_ai.operation.name` = 'chat'"
        )
        assert [s.span_id for s in chats] == ["b1"]
        helpers = r.list_traces(**ALL, ppl_filter="name = 'invoke_agent helper'")
        assert [t.trace_id for t in helpers] == ["t3"]


@pytest.fixture(scope="module")
def results_index() -> Iterator[str]:
    index = f"sdkpy-reads-results-{uuid.uuid4().hex[:10]}"
    _index(index, {"traceId": KEYWORD, "eventName": KEYWORD, "@timestamp": {"type": "date"}})
    _bulk(
        index,
        [
            {
                "eventName": "gen_ai.evaluation.result",
                "traceId": "t1",
                "@timestamp": f"{DAY}1.000Z",
            },
            {
                "eventName": "gen_ai.evaluation.result",
                "traceId": "t2",
                "@timestamp": f"{DAY}5.000Z",
            },
        ],
    )
    yield index
    requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_041_find_evaluated_trace_ids_counts_only_results_in_the_range(
    results_index, language
):
    r = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, evaluation_index=results_index, query_language=language
    )
    ids = ["t1", "t2", "t3"]
    assert r.find_evaluated_trace_ids(ids) == {"t1", "t2"}
    assert r.find_evaluated_trace_ids(ids, from_time=_at("1.001")) == {"t2"}
    assert r.find_evaluated_trace_ids(ids, from_time=_at("1")) == {"t1", "t2"}
    assert r.find_evaluated_trace_ids(ids, to_time=_at("5")) == {"t1"}


@LANGUAGES
def test_it_ret_042_options_are_checked_before_any_request(language):
    # Nothing listens on this port: any request would fail with a connection error.
    with __import__("socket").socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = f"http://127.0.0.1:{probe.getsockname()[1]}"
    r = OpenSearchTraceRetriever(host=closed, query_language=language, max_retries=0)
    for call, message in (
        (lambda: r.list_spans(from_time=_at("2"), to_time=_at("1")), "from_time must be before"),
        (lambda: r.list_traces(max_traces=0), "max_traces must be a positive integer"),
        (lambda: r.get_trace(""), "trace_id must be a non-empty string"),
        (lambda: r.list_sessions(sort=("name", "asc")), "sort must be"),
        (lambda: r.list_root_spans(since=_at("1"), from_time=_at("1")), "since"),
        (lambda: r.list_spans(services=3), "services must be a string or a list of strings"),
        (lambda: r.list_spans(is_root="yes"), "is_root must be a boolean"),
        (lambda: r.list_spans(min_duration_ms=-1), "must be a number of milliseconds"),
        (lambda: r.list_spans(min_duration_ms=5, max_duration_ms=1), "must not be greater"),
        (lambda: r.list_spans(attributes=["x"]), "attributes must be a dict"),
        (lambda: r.list_spans(attributes={"": 1}), "is not an attribute name"),
        (lambda: r.list_spans(attributes={"x": None}), "must be a string, number or boolean"),
        (lambda: r.list_spans(time_field="@timestamp"), "time_field must be"),
        (lambda: r.list_spans(from_time="today"), "from_time must be a datetime"),
        (lambda: r.list_traces(sort=("endTime", "up")), "sort must be"),
        (lambda: r.get_session(""), "session_id must be a non-empty string"),
        (lambda: r.list_sessions(max_sessions=0), "max_sessions must be a positive integer"),
    ):
        with pytest.raises(ValueError, match=message):
            call()
    bad_filter = "outside quotes" if language == "ppl" else 'needs query_language="ppl"'
    with pytest.raises(ValueError, match=bad_filter):
        r.list_spans(ppl_filter="a = 1 | head 1")
    if language == "ppl":
        for expression, message in (
            ("| where ", "must be a boolean expression"),
            (5, "ppl_filter must be a string"),
        ):
            with pytest.raises(ValueError, match=message):
                r.list_spans(ppl_filter=expression)  # type: ignore[arg-type]


@LANGUAGES
def test_it_ret_042_the_deprecated_since_and_get_traces_still_work(spans_index, language):
    from opensearch_genai_observability_sdk_py._internal import reset_warnings

    reset_warnings()  # each is warned once per process
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    with pytest.warns(DeprecationWarning):
        old = r.list_root_spans(since=_at("5"))
    assert _shape(old) == _shape(r.list_root_spans(from_time=_at("5")))
    with pytest.warns(DeprecationWarning):
        session = r.get_traces("s1")
    assert [t.trace_id for t in session.traces] == ["t1", "t2", "t4"]


def test_it_ret_040_real_agent_runs_through_data_prepper(sdk, service, monkeypatch):
    """Spans as Data Prepper stores them: resource attributes, status, durations."""
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "deployment.environment.name=it-reads")
    sdk(batch=False)
    session = f"session-{uuid.uuid4().hex[:8]}"

    @observe(name="reads_agent", op=Op.INVOKE_AGENT)
    def agent(question: str) -> str:
        trace.get_current_span().set_attribute("gen_ai.conversation.id", session)
        trace.get_current_span().set_attribute("user.id", "reader-1")
        return tool(question)

    @observe(name="lookup", op=Op.EXECUTE_TOOL)
    def tool(question: str) -> str:
        time.sleep(0.02)
        if question == "boom":
            raise ValueError("tool failed")
        return question

    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    agent("ok")
    with pytest.raises(ValueError):
        agent("boom")
    flush()
    wait_for_spans(service, 4)
    for r in _both("otel-v1-apm-span-*"):
        recent = {"from_time": started, "services": service}
        assert len(r.list_spans(**recent, environment="it-reads")) == 4
        (failed,) = r.list_traces(**recent, has_error=True, operation_name="execute_tool")
        assert len(failed.spans) == 2
        assert len(r.list_spans(**recent, min_duration_ms=15, operation_name="execute_tool")) == 2
        (one,) = r.list_sessions(**recent, user_id="reader-1")
        assert (one.session_id, len(one.traces)) == (session, 2)
        assert r.get_session(session, from_time=started) is not None


def _span_ids(r: OpenSearchTraceRetriever, **kw: Any) -> list[str]:
    return [s.span_id for s in r.list_spans(**ALL, **kw)]


@LANGUAGES
def test_it_ret_043_id_root_name_and_operation_filters(spans_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    assert _span_ids(r, trace_ids="t1") == ["a1", "b1"]
    assert _span_ids(r, span_ids=["b1", "a3"]) == ["b1", "a3"]
    assert _span_ids(r, parent_span_id="a1") == ["b1"]
    assert _span_ids(r, is_root=True) == ["a1", "a2", "a3", "a4"]
    assert _span_ids(r, is_root=False) == ["b1"]
    assert _span_ids(r, name="invoke_agent helper") == ["a3"]
    assert _span_ids(r, operation_name="chat") == ["b1"]
    with pytest.raises(TypeError, match="session_id"):
        r.list_spans(session_id="s1")  # type: ignore[call-arg]


@LANGUAGES
def test_it_ret_044_error_duration_agent_model_environment_user_attribute_filters(
    spans_index, language
):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    assert _span_ids(r, has_error=True) == ["b1"]
    assert _span_ids(r, has_error=False) == ["a1", "a2", "a3", "a4"]
    assert _span_ids(r, min_duration_ms=1500) == ["a1", "a3"]
    assert _span_ids(r, max_duration_ms=1000) == ["b1", "a2", "a4"]
    assert _span_ids(r, agent_name="helper", agent_version="2") == ["a3"]
    assert _span_ids(r, model="gpt") == ["b1"]
    assert _span_ids(r, environment="prod") == ["a1"]
    assert _span_ids(r, user_id="u1") == ["a1"]
    assert _span_ids(r, attributes={"gen_ai.agent.name": "planner", "user.id": "u1"}) == ["a1"]
    assert _span_ids(r, attributes={"not.mapped": "x"}) == []
    assert _span_ids(r, exclude_test_runs=True) == ["a1", "b1", "a2", "a3"]


@LANGUAGES
def test_it_ret_045_sort_and_whole_traces_by_one_matching_span(spans_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    assert _span_ids(r, sort=("endTime", "desc")) == ["a4", "a3", "a1", "a2", "b1"]
    assert _span_ids(r, sort=("startTime", "desc")) == ["a4", "a3", "a2", "b1", "a1"]
    traces = r.list_traces(**ALL, sort=("endTime", "asc"))
    assert [t.trace_id for t in traces] == ["t2", "t1", "t3"]
    (whole,) = r.list_traces(**ALL, has_error=True)
    assert (whole.trace_id, [s.span_id for s in whole.spans]) == ("t1", ["a1", "b1"])
    assert r.list_traces(**ALL, has_error=True, user_id="u1") == []


@LANGUAGES
def test_it_ret_046_a_ppl_filter_is_anded_in_ppl_and_rejected_in_dsl(spans_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    expression = "| where `attributes.gen_ai.agent.name` = 'planner'"
    if language == "dsl":
        with pytest.raises(ValueError, match='ppl_filter needs query_language="ppl"'):
            r.list_spans(**ALL, ppl_filter=expression)
        return
    assert _span_ids(r, ppl_filter=expression) == ["a1", "a2"]
    assert _span_ids(r, ppl_filter=expression, user_id="u1") == ["a1"]
    assert [
        t.trace_id for t in r.list_traces(**ALL, ppl_filter="durationInNanos > 1400000000")
    ] == [
        "t3",
        "t1",
    ]


@LANGUAGES
def test_it_ret_047_the_walk_finds_the_newest_traces_page_by_page(spans_index, language, small_cap):
    """With pages of one span and the cluster cap lowered, the order still holds."""
    r = OpenSearchTraceRetriever(
        host=OPENSEARCH_URL, index=spans_index, query_language=language, page_size=1
    )
    assert [t.trace_id for t in r.list_traces(**ALL, max_traces=2)] == ["t3", "t2"]
    assert [t.trace_id for t in r.list_traces(**ALL, agent_name="planner")] == ["t2", "t1"]
    sessions = r.list_sessions(**ALL, max_sessions=1)
    assert [s.session_id for s in sessions] == ["s2"]


@LANGUAGES
def test_it_ret_048_max_spans_marks_the_trace_it_cuts(spans_index, language):
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=spans_index, query_language=language)
    # t1 (2 spans) fits; t2 does not and is left to the next page.
    traces = r.list_traces(**ALL, max_spans=2, sort=("startTime", "asc"))
    assert [(t.trace_id, len(t.spans), t.truncated) for t in traces] == [("t1", 2, False)]
    # A first trace over the whole budget is returned with the spans that fit.
    cut = r.list_traces(**ALL, max_spans=1, sort=("startTime", "asc"))
    assert [(t.trace_id, len(t.spans), t.truncated) for t in cut] == [("t1", 1, True)]


def _own_index(docs: list[dict[str, Any]]) -> str:
    index = f"sdkpy-reads-own-{uuid.uuid4().hex[:10]}"
    _index(index, SPAN_MAPPING)
    _bulk(index, docs)
    return index


@LANGUAGES
def test_it_ret_049_the_newest_session_is_found_when_every_span_carries_its_id(language, small_cap):
    docs = []
    for i in range(4):  # older traces, every span stamped with the old session
        docs += [
            _span(f"o{i}", f"o{i}{j}", f"{i}.00{j}Z", f"{i}.00{j}Z", gen_ai__conversation__id="old")
            for j in range(3)
        ]
    docs.append(_span("n", "n0", "8Z", "8Z", gen_ai__conversation__id="new"))
    index = _own_index(docs)
    try:
        r = OpenSearchTraceRetriever(
            host=OPENSEARCH_URL, index=index, query_language=language, page_size=2
        )
        sessions = r.list_sessions(**ALL, max_sessions=1)
        assert [s.session_id for s in sessions] == ["new"]
        assert [s.session_id for s in r.list_sessions(**ALL)] == ["new", "old"]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_050_roots_are_ordered_by_their_newest_span_in_the_range(language):
    agent = {"gen_ai__operation__name": "invoke_agent"}
    index = _own_index(
        [
            _span("A", "a1", "1Z", "1.5Z", **agent),
            _span("A", "a2", "9Z", "9.5Z", **agent),
            _span("B", "b1", "5Z", "5.5Z", **agent),
        ]
    )
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
        roots = r.list_root_spans(from_time=_at("0"), to_time=_at("6"))
        assert [root.trace_id for root in roots] == ["B", "A"]
        assert [root.trace_id for root in r.list_root_spans(**ALL)] == ["A", "B"]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


def _paged_index() -> tuple[str, list[dict[str, Any]]]:
    docs = []
    for i in range(3 * CAP + 2):
        session = "s-new" if i == 0 else f"s-{i % 3}"
        docs.append(
            _span(
                f"t{i:02d}",
                f"s{i}",
                f"{i % 5}.00{i % 3}Z",
                f"{i % 7}.5Z",
                gen_ai__conversation__id=session,
            )
        )
    return _own_index(docs), docs


def _every_page(read: Any, items: str, **kw: Any) -> list[str]:
    seen, cursor = [], None
    while True:
        page = read(cursor=cursor, **kw)
        records = getattr(page, items)
        seen += [getattr(x, "trace_id", None) or x.session_id for x in records]
        cursor = page.next_cursor
        if cursor is None:
            return seen


def test_it_ret_052_paging_past_the_size_limit_in_every_order_ppl_as_dsl(small_cap):
    """page_traces() past plugins.query.size_limit, each trace once, in every order,
    the same in both languages."""
    index, docs = _paged_index()
    try:
        readers = {
            lang: OpenSearchTraceRetriever(
                host=OPENSEARCH_URL, index=index, query_language=lang, page_size=2
            )
            for lang in ("dsl", "ppl")
        }
        for sort in [None, ("startTime", "asc"), ("endTime", "asc"), ("endTime", "desc")]:
            orders = {
                lang: _every_page(r.page_traces, "traces", **ALL, sort=sort, page_size=CAP)
                for lang, r in readers.items()
            }
            assert orders["dsl"] == orders["ppl"], sort
            assert sorted(orders["dsl"]) == sorted(d["traceId"] for d in docs), sort
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_053_cursor_pages_of_traces_and_sessions(language):
    index, docs = _paged_index()
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
        sessions = _every_page(r.page_sessions, "sessions", **ALL, page_size=2)
        assert sorted(sessions) == ["s-0", "s-1", "s-2", "s-new"]
        only = r.page_sessions(**ALL, session_ids=["s-new"])
        assert [s.session_id for s in only.sessions] == ["s-new"]
        assert [t.trace_id for t in only.sessions[0].traces] == ["t00"]
        first = r.page_traces(**ALL, page_size=3)
        assert len(first.traces) == 3 and first.next_cursor is not None
        with pytest.raises(ValueError, match="cursor does not match this query"):
            r.page_traces(**ALL, page_size=3, cursor=first.next_cursor, services="other")
        with pytest.raises(ValueError, match="not a valid page cursor"):
            r.page_traces(**ALL, cursor="not-a-cursor")
        forged = json.loads(base64.urlsafe_b64decode(first.next_cursor + "=="))
        forged["key"][0] = "yesterday"
        text = base64.urlsafe_b64encode(json.dumps(forged).encode()).decode()
        with pytest.raises(ValueError, match="not a valid page cursor"):
            r.page_traces(**ALL, cursor=text)
        # Pages of one through traces tied at the same millisecond (t00, t05, t10, ...
        # share a start), and a span budget that cuts a trace and sends the next
        # page on after it.
        ones = _every_page(r.page_traces, "traces", **ALL, page_size=1)
        assert sorted(ones) == sorted(d["traceId"] for d in docs)
        cut = r.page_traces(**ALL, page_size=5, max_spans=1)
        assert [(len(t.spans), t.truncated) for t in cut.traces] == [(1, False)]
        assert cut.next_cursor is not None
        budget = r.page_sessions(**ALL, page_size=4, max_spans=1)
        assert len(budget.sessions) == 1 and budget.next_cursor is not None
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


def _delete_trace(index: str, trace_id: str) -> None:
    requests.post(
        f"{OPENSEARCH_URL}/{index}/_delete_by_query",
        params={"refresh": "true"},
        json={"query": {"term": {"traceId": trace_id}}},
        timeout=30,
    ).raise_for_status()


@LANGUAGES
def test_it_ret_053_the_default_window_is_frozen_across_pages(language):
    """No bounds: the last 15 minutes of the first page, kept by its cursor."""
    now = datetime.now(timezone.utc)
    docs = []
    for i in range(3):
        doc = _span(f"w{i}", f"s{i}", "1Z", "1Z", gen_ai__conversation__id=f"ws{i}")
        doc["startTime"] = doc["endTime"] = (now - timedelta(minutes=i + 1)).isoformat()
        docs.append(doc)
    old = _span("old", "o", "1Z", "1Z")  # 2026-03-01: outside the window
    index = _own_index([*docs, old])
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
        assert _every_page(r.page_traces, "traces", page_size=1) == ["w0", "w1", "w2"]
        assert _every_page(r.page_sessions, "sessions", page_size=2) == ["ws0", "ws1", "ws2"]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_053_many_traces_in_one_millisecond(language):
    index = _own_index([_span(f"m{i}", f"s{i}", "2.000Z", "3Z") for i in range(5)])
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
        for sort in [None, ("startTime", "asc")]:
            ids = _every_page(r.page_traces, "traces", **ALL, sort=sort, page_size=1)
            expected = [f"m{i}" for i in range(5)]
            assert ids == (expected if sort else expected[::-1]), sort
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_054_session_pages_within_a_span_budget(language):
    # Sessions newest first: c (one trace of 2 spans), b (two traces of 1), a (one of 3),
    # x; their trace ids sort in that order too (the page's read is by trace id). And a
    # trace without a session, which no session holds.
    docs = [
        _span("t1c", "c1", "8Z", "8Z", gen_ai__conversation__id="c"),
        _span("t1c", "c2", "8.5Z", "8.5Z", parent="c1"),
        _span("t2b1", "b1", "6Z", "6Z", gen_ai__conversation__id="b"),
        _span("t2b2", "b2", "5Z", "5Z", gen_ai__conversation__id="b"),
        _span("t3a", "a1", "2Z", "2Z", gen_ai__conversation__id="a"),
        _span("t3a", "a2", "2.1Z", "2.1Z", parent="a1"),
        _span("t3a", "a3", "2.2Z", "2.2Z", parent="a1"),
        _span("t9n", "n", "7Z", "7Z"),
        # Two session values: x on its earliest span, b on a later one. It is x's.
        _span("t4x", "x1", "1Z", "1Z", gen_ai__conversation__id="x"),
        _span("t4x", "x2", "1.5Z", "1.5Z", parent="x1", gen_ai__conversation__id="b"),
    ]
    index = _own_index(docs)
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)

        def page(**kw: Any) -> list[tuple[str, list[str], bool]]:
            sessions = r.page_sessions(**ALL, page_size=10, **kw).sessions
            return [(s.session_id, [t.trace_id for t in s.traces], s.truncated) for s in sessions]

        # c fits; b's first trace is over what is left: b moves to the next page.
        assert page(max_spans=2) == [("c", ["t1c"], False)]
        # c and b fit, a is over the budget: the page ends before it.
        assert page(max_spans=4) == [("c", ["t1c"], False), ("b", ["t2b2", "t2b1"], False)]
        # The budget spent exactly by the last session: no cursor.
        exact = r.page_sessions(**ALL, page_size=10, max_spans=9)
        assert len(exact.sessions) == 4 and exact.next_cursor is None
        assert [s.session_id for s in exact.sessions] == ["c", "b", "a", "x"]
        # The budget across pages: every session once, in order.
        assert _every_page(r.page_sessions, "sessions", **ALL, page_size=2, max_spans=3) == [
            "c",
            "b",
            "a",
            "x",
        ]
        # A session id filter (b's trace tx has x as its session: not b's).
        only = r.page_sessions(**ALL, session_ids=["b", "x"], sort=("endTime", "asc"))
        assert [(s.session_id, [t.trace_id for t in s.traces]) for s in only.sessions] == [
            ("x", ["t4x"]),
            ("b", ["t2b2", "t2b1"]),
        ]
        # b alone with 1 span: read alone, it is cut, and returned truncated with its
        # earliest trace by start (t2b2), cut to the span left.
        oldest_first = r.page_sessions(
            **ALL, page_size=10, max_spans=1, session_ids=["b"], sort=("startTime", "asc")
        )
        assert [(s.session_id, s.truncated) for s in oldest_first.sessions] == [("b", True)]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_053_more_candidates_than_one_read_places(language, monkeypatch):
    from opensearch_genai_observability_sdk_py import retrieval

    index = _own_index([_span(f"t{i}", f"s{i}", f"{i}Z", f"{i}Z") for i in range(5)])
    monkeypatch.setattr(retrieval, "_MAX_PAGED_TRACES", 3)
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
        with pytest.raises(ValueError, match="matching traces: narrow the time range") as info:
            r.page_sessions(**ALL)
        assert "query_language" not in str(info.value)
        if language == "dsl":
            with pytest.raises(ValueError, match="query_language='ppl'"):
                r.page_traces(**ALL)
        else:
            assert len(_every_page(r.page_traces, "traces", **ALL, page_size=2)) == 5
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_055_traces_that_change_while_a_page_is_read(language, monkeypatch):
    """Spans deleted, or added, between the reads of a page on the real cluster."""
    docs = [
        _span("t1", "a", "1Z", "1Z"),
        _span("t1", "b", "1.5Z", "1.5Z", parent="a"),
        _span("t2", "c", "2Z", "2Z"),
        _span("t3", "d", "3Z", "3Z"),
        _span("t3", "e", "3.5Z", "3.5Z", parent="d"),
    ]
    index = _own_index(docs)
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
        asc = {"sort": ("startTime", "asc")}

        # t2 is deleted after the candidates were read: passed over.
        real_candidates = r._candidates

        def candidates(*args: Any, **kw: Any) -> Any:
            found = real_candidates(*args, **kw)
            _delete_trace(index, "t2")
            return found

        monkeypatch.setattr(r, "_candidates", candidates)
        assert [t.trace_id for t in r.page_traces(**ALL, **asc).traces] == ["t1", "t3"]
        monkeypatch.setattr(r, "_candidates", real_candidates)

        # t1 opens the page over the budget and is deleted after its count: skipped, and
        # the walk goes on with t3, over the budget too, truncated.
        real_counts = r._span_counts

        def counts_then_delete(trace_ids: list[str]) -> dict[str, int]:
            counts = real_counts(trace_ids)
            if "t1" in counts:
                _delete_trace(index, "t1")
            return counts

        monkeypatch.setattr(r, "_span_counts", counts_then_delete)
        page = r.page_traces(**ALL, **asc, max_spans=1)
        assert [(t.trace_id, len(t.spans), t.truncated) for t in page.traces] == [("t3", 1, True)]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_055_trace_pages_offline_runs_and_filters_on_the_matching_spans(language):
    docs = [
        _span("big", "g1", "8Z", "9.9Z"),
        *[_span("big", f"g{i}", f"8.{i}Z", "9.9Z", parent="g1") for i in range(2, 6)],
        _span("a2", "a", "5Z", "6Z"),
        _span("b1", "b", "3Z", "3.0004Z"),
        # The newest traces are offline runs.
        _span("run1", "r1", "9Z", "9Z", test__suite__run__id="run"),
        _span("run2", "r2", "9.5Z", "9.5Z", test__suite__run__id="run"),
    ]
    index = _own_index(docs)
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)
        # A first trace over the budget is returned truncated; the next page goes on.
        page = r.page_traces(**ALL, max_spans=4)
        assert [(t.trace_id, len(t.spans), t.truncated) for t in page.traces] == [("big", 4, True)]
        nxt = r.page_traces(**ALL, max_spans=4, cursor=page.next_cursor)
        assert [t.trace_id for t in nxt.traces] == ["a2", "b1"]
        # Offline runs are left out, and the first page is still full.
        assert [t.trace_id for t in r.page_traces(**ALL, page_size=2).traces] == ["big", "a2"]
        with_runs = r.page_traces(**ALL, page_size=2, exclude_test_runs=False)
        assert [t.trace_id for t in with_runs.traces] == ["run2", "run1"]
        # Filters on the matching spans: a duration, and a PPL expression.
        assert [t.trace_id for t in r.page_traces(**ALL, max_duration_ms=0.5).traces] == ["b1"]
        if language == "ppl":
            only = r.page_traces(**ALL, ppl_filter="`traceId` = 'a2'")
            assert [t.trace_id for t in only.traces] == ["a2"]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)


@LANGUAGES
def test_it_ret_056_empty_patterns_and_an_invalid_ppl_filter(language):
    nothing = f"sdkpy-nothing-{uuid.uuid4().hex[:8]}-*"
    r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=nothing, query_language=language)
    assert r.page_traces(**ALL).traces == [] and r.page_traces(**ALL).next_cursor is None
    assert r.page_sessions(**ALL).sessions == []
    message = (
        "unterminated ' quote" if language == "ppl" else 'ppl_filter needs query_language="ppl"'
    )
    with pytest.raises(ValueError, match=message):
        r.page_traces(**ALL, ppl_filter="`name` = 'open")


@LANGUAGES
def test_it_ret_057_the_span_budget_fits_traces_by_start(language):
    """get_session, a first session over the budget, get_trace, a full trace page."""
    docs = [
        _span("a1", "a1x", "1Z", "1Z", gen_ai__conversation__id="s-a"),
        _span("a1", "a1y", "1.1Z", "1.1Z", parent="a1x"),
        _span("b1", "b1x", "2Z", "2Z", gen_ai__conversation__id="s-b"),
        _span("a2", "a2x", "3Z", "3Z", gen_ai__conversation__id="s-a"),
        _span("a2", "a2y", "3.1Z", "3.1Z", parent="a2x"),
        *[
            _span("big", f"g{i}", f"5.{i}Z", f"5.{i}Z", parent="" if i == 0 else "g0")
            for i in range(6)
        ],
    ]
    index = _own_index(docs)
    try:
        r = OpenSearchTraceRetriever(host=OPENSEARCH_URL, index=index, query_language=language)

        def shape(traces: list[Any]) -> list[tuple[str, int, bool]]:
            return [(t.trace_id, len(t.spans), t.truncated) for t in traces]

        # s-a holds a1 (2 spans, first) and a2 (2): a budget of 3 keeps a1 whole and a2's
        # first span.
        cut = [("a1", 2, False), ("a2", 1, True)]
        session = r.get_session("s-a", max_spans=3)
        assert session is not None and (shape(session.traces), session.truncated) == (cut, True)
        bounded = r.get_session("s-a", **ALL, max_spans=3)
        assert bounded is not None and shape(bounded.traces) == cut
        page = r.page_sessions(**ALL, session_ids=["s-a"], max_spans=3)
        assert [(x.session_id, x.truncated, shape(x.traces)) for x in page.sessions] == [
            ("s-a", True, cut)
        ]
        assert page.next_cursor is None
        big = r.get_trace("big", max_spans=2)
        assert big is not None and big.truncated
        whole = r.get_trace("big", max_spans=6)
        assert whole is not None and not whole.truncated
        # big (6) fits 7; a2 (2) does not: the page ends before it, and the next page
        # starts with it.
        traces = r.page_traces(**ALL, max_spans=7)
        assert shape(traces.traces) == [("big", 6, False)]
        nxt = r.page_traces(**ALL, max_spans=7, cursor=traces.next_cursor)
        assert [t.trace_id for t in nxt.traces] == ["a2", "b1", "a1"]
    finally:
        requests.delete(f"{OPENSEARCH_URL}/{index}", timeout=30)

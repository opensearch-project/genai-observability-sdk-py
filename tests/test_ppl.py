# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""OpenSearchTraceRetriever(query_language="ppl") and the PPL helpers."""

from __future__ import annotations

import unittest.mock
from datetime import datetime, timezone

import pytest
from opensearchpy.exceptions import ConnectionError as OSConnectionError
from opensearchpy.exceptions import NotFoundError, RequestError

from opensearch_genai_observability_sdk_py import _ppl
from opensearch_genai_observability_sdk_py import retrieval as retrieval_mod
from opensearch_genai_observability_sdk_py.retrieval import OpenSearchTraceRetriever

from .ppl_fake import FakePpl

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resp(columns: list[str], *rows: list) -> dict:
    return {
        "schema": [{"name": c, "type": "string"} for c in columns],
        "datarows": [list(r) for r in rows],
        "total": len(rows),
        "size": len(rows),
    }


def _span_row(
    trace_id: str = "t1",
    span_id: str = "s1",
    parent: str = "",
    op: str = "invoke_agent",
    start: str = "2026-12-02 00:35:01.490194281",
) -> dict:
    """A PPL span row, nested as PPL returns object fields."""
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent,
        "name": f"{op} agent",
        "startTime": start,
        "endTime": "2026-12-02 00:35:02",
        "serviceName": "svc",
        "traceGroup": None,
        "events": None,
        "links": None,
        "attributes": {
            "gen_ai": {
                "operation": {"name": op},
                "agent": {"name": "travel_planner", "version": "v2"},
                "input": {
                    "messages": '[{"role": "user", "parts": [{"type": "text", "content": "hi"}]}]'
                },
                "usage": {"input_tokens": 3},
            },
            "derived": {"gen_ai": {"is_root": True}},
        },
        "resource": {"attributes": {"service": {"name": "svc"}}, "droppedAttributesCount": 0},
    }


def _rows_resp(*docs: dict) -> dict:
    columns = list(docs[0]) if docs else ["traceId"]
    return _resp(columns, *[[d.get(c) for c in columns] for d in docs])


def _field_error(name: str) -> RequestError:
    return RequestError(
        400,
        "FIELD_NOT_FOUND",
        {
            "error": {
                "reason": f"Field [{name}] not found.",
                "code": "FIELD_NOT_FOUND",
                "context": {"requested_field": name, "available_fields": ["traceId"]},
            },
            "status": 400,
        },
    )


def _index_error() -> NotFoundError:
    return NotFoundError(
        404,
        "INDEX_NOT_FOUND",
        {"error": {"reason": "no such index [x]", "code": "INDEX_NOT_FOUND"}, "status": 404},
    )


@pytest.fixture
def retriever():
    client = unittest.mock.MagicMock()
    r = OpenSearchTraceRetriever(client=client, query_language="ppl")
    r._ppl_mock = client.transport.perform_request
    return r


def _queries(retriever) -> list[str]:
    calls = retriever._ppl_mock.call_args_list
    for c in calls:
        assert c.args[:2] == ("POST", "/_plugins/_ppl")
    return [c.kwargs["body"]["query"] for c in calls]


# ---------------------------------------------------------------------------
# Helpers module
# ---------------------------------------------------------------------------


class TestPplHelpers:
    def test_ut_ret_039_quote_escapes_backslash_and_quote(self):
        # One escape character, as in the TypeScript SDK: a quote is \' and a backslash is \\.
        assert _ppl.quote("it's") == r"'it\'s'"
        assert _ppl.quote("a\\b") == r"'a\\b'"
        assert _ppl.quote("a\\'b") == r"'a\\\'b'"
        assert _ppl.quote(3) == "'3'"

    def test_quote_list(self):
        assert _ppl.quote_list(["a", "b'"]) == r"('a', 'b\'')"

    def test_field_backticks_and_drops_backticks(self):
        assert _ppl.field("attributes.gen_ai.agent.name") == "`attributes.gen_ai.agent.name`"
        assert _ppl.field("a`b") == "`ab`"

    def test_ut_ret_126_source_quotes_each_index(self):
        assert _ppl.source("otel-v1-apm-span-*") == "source=`otel-v1-apm-span-*`"
        assert _ppl.source("a-*, b-* ,") == "source=`a-*`,`b-*`"
        assert _ppl.source(" spans-a*, spans`b ,, ") == "source=`spans-a*`,`spansb`"

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            ({"error": {"context": {"requested_field": "attributes.x"}}}, "attributes.x"),
            ({"error": {"reason": "Field [attributes.y] not found."}}, "attributes.y"),
            (
                {
                    "error": {
                        "reason": "Invalid Query",
                        "details": "can't resolve Symbol(namespace=FIELD_NAME, "
                        "name=attributes.z) in type env",
                    }
                },
                "attributes.z",
            ),
            ({"error": "Field [`attributes.q`] not found."}, "attributes.q"),
            ({"error": {"context": "not a dict", "reason": "other"}}, None),
            ("Field [plain] not found", "plain"),
            ("something else", None),
            (None, None),
        ],
    )
    def test_missing_field(self, error, expected):
        assert _ppl.missing_field(error) == expected

    def test_is_index_not_found(self):
        assert _ppl.is_index_not_found({"error": {"code": "INDEX_NOT_FOUND"}})
        assert _ppl.is_index_not_found("no such index [x]")
        assert not _ppl.is_index_not_found({"error": {"code": "FIELD_NOT_FOUND"}})

    def test_ut_ret_062_rows(self):
        assert _ppl.rows(_resp(["a", "b"], [1, 2], [3, None])) == [
            {"a": 1, "b": 2},
            {"a": 3, "b": None},
        ]
        assert _ppl.rows({}) == []

    def test_ut_ret_029_to_document_matches_source_shape(self):
        doc = _ppl.to_document(_span_row())
        assert doc["startTime"] == "2026-12-02T00:35:01.490194281Z"
        assert doc["endTime"] == "2026-12-02T00:35:02Z"
        assert doc["attributes"]["gen_ai.agent.name"] == "travel_planner"
        assert doc["attributes"]["derived.gen_ai.is_root"] is True
        assert doc["attributes"]["gen_ai.usage.input_tokens"] == 3
        assert doc["resource"] == {
            "attributes": {"service.name": "svc"},
            "droppedAttributesCount": 0,
        }
        assert doc["events"] == [] and doc["links"] == []
        assert "traceGroup" not in doc

    def test_to_document_events_and_links(self):
        row = {
            "events": [
                {
                    "name": "e",
                    "time": "2026-12-02 00:00:00.5",
                    "attributes": {"gen_ai": {"input": {"messages": "[]"}}, "none": None},
                    "droppedAttributesCount": None,
                },
                "not-an-object",
            ],
            "links": [{"traceId": "t", "attributes": "kept"}],
        }
        doc = _ppl.to_document(row)
        assert doc["events"] == [
            {
                "name": "e",
                "time": "2026-12-02T00:00:00.500Z",
                "attributes": {"gen_ai.input.messages": "[]"},
            },
            "not-an-object",
        ]
        assert doc["links"] == [{"traceId": "t", "attributes": "kept"}]

    def test_to_document_dotted_columns(self):
        doc = _ppl.to_document(
            {
                "attributes.gen_ai.agent.name": "a",
                "resource.attributes.service.name": "svc",
                "instrumentationScope.attributes.k": 1,
                "status.code": 0,
                "time": 1700000000,
            }
        )
        assert doc == {
            "attributes": {"gen_ai.agent.name": "a"},
            "resource": {"attributes": {"service.name": "svc"}},
            "instrumentationScope": {"attributes": {"k": 1}},
            "status.code": 0,
            "time": 1700000000,
        }

    def test_to_document_keeps_non_object_containers(self):
        doc = _ppl.to_document({"attributes": "x", "resource": "y", "events": "z"})
        assert doc == {"attributes": "x", "resource": "y", "events": "z"}

    @pytest.mark.parametrize(
        ("ppl", "iso"),
        [
            ("2026-12-02 00:35:01.88727724", "2026-12-02T00:35:01.887277240Z"),
            ("2026-12-02 00:35:01.88727", "2026-12-02T00:35:01.887270Z"),
            ("2026-12-02 00:35:01.887", "2026-12-02T00:35:01.887Z"),
            ("2026-12-02 00:35:01", "2026-12-02T00:35:01Z"),
        ],
    )
    def test_timestamp_fraction_is_padded_like_data_prepper(self, ppl, iso):
        assert _ppl.to_document({"startTime": ppl}) == {"startTime": iso}

    def test_time_key_orders_to_the_nanosecond(self):
        keys = [
            _ppl.time_key(t)
            for t in ("2026-12-02T00:00:01.5Z", "2026-12-02T00:00:01.400000001Z", None)
        ]
        assert keys[0] > keys[1] > keys[2]
        assert _ppl.time_key("2026-12-02T00:00:01Z") == "2026-12-02T00:00:01.000000000"

    def test_to_document_keeps_iso_timestamps(self):
        doc = _ppl.to_document({"startTime": "2026-12-02T00:00:00Z"})
        assert doc == {"startTime": "2026-12-02T00:00:00Z"}


# ---------------------------------------------------------------------------
# Constructor
# ---------------------------------------------------------------------------


class TestQueryLanguage:
    def test_ut_ret_012_default_is_ppl(self):
        client = unittest.mock.MagicMock()
        client.transport.perform_request.return_value = _resp(["first_start", "traceId"])
        r = OpenSearchTraceRetriever(client=client)
        assert r.query_language == "ppl"
        r.get_traces("t1")
        client.search.assert_not_called()
        assert client.transport.perform_request.call_args.args[:2] == ("POST", "/_plugins/_ppl")

    def test_dsl_on_request(self):
        client = unittest.mock.MagicMock()
        client.search.return_value = {"hits": {"hits": []}}
        r = OpenSearchTraceRetriever(client=client, query_language="dsl")
        assert r.query_language == "dsl"
        assert r.list_root_spans() == []
        client.transport.perform_request.assert_not_called()

    def test_ppl(self, retriever):
        assert retriever.query_language == "ppl"

    def test_ut_ret_057_invalid_language(self):
        with pytest.raises(ValueError, match="query_language must be one of ppl, dsl"):
            OpenSearchTraceRetriever(client=unittest.mock.MagicMock(), query_language="sql")


# ---------------------------------------------------------------------------
# get_traces
# ---------------------------------------------------------------------------


class TestGetTracesPpl:
    def test_conversation_then_full_traces(self, retriever):
        fake = FakePpl(
            aggregates={
                "first_start": [
                    {"first_start": "2026-12-02 00:00:00.000", "traceId": "t1"},
                    {"first_start": "2026-12-02 00:00:01.000", "traceId": "t2"},
                ]
            },
            spans=[_span_row("t1", "s1"), _span_row("t2", "s2")],
        )
        retriever._ppl_mock.side_effect = fake
        session = retriever.get_traces("conv'1")
        assert [t.trace_id for t in session.traces] == ["t1", "t2"]
        assert session.truncated is False
        span = session.traces[0].spans[0]
        assert span.agent_name == "travel_planner"
        assert span.agent_version == "v2"
        assert span.input_messages[0].content == "hi"
        assert span.start_time == "2026-12-02T00:35:01.490194281Z"
        assert fake.queries[0] == (
            "source=`otel-v1-apm-span-*` | where `attributes.gen_ai.conversation.id` = 'conv\\'1'"
            " or `attributes.conversation_id` = 'conv\\'1'"
            " or `attributes.gen_ai.conversation_id` = 'conv\\'1'"
            " | stats min(`startTime`) as first_start by traceId"
            " | sort first_start, traceId | head 1000"  # page_size
        )
        # The lookup pages until a page is empty.
        assert fake.queries[1].endswith(
            "by traceId | where (`first_start` > '2026-12-02 00:00:01.000' or"
            " (`first_start` = '2026-12-02 00:00:01.000' and (`traceId` > 't2')))"
            " | sort first_start, traceId | head 999"  # 1001 wanted, 2 read
        )
        assert fake.queries[2] == (
            "source=`otel-v1-apm-span-*` | where (traceId in ('t1', 't2'))"
            " | sort `startTime`, traceId, `spanId` | head 1000"
        )

    def test_conversation_lookup_is_bounded(self, retriever):
        rows = [{"first_start": f"2026-12-02 00:00:0{i}.000", "traceId": f"t{i}"} for i in range(4)]
        fake = FakePpl(aggregates={"first_start": rows}, spans=[_span_row("t0"), _span_row("t1")])
        retriever._ppl_mock.side_effect = fake
        session = retriever.get_traces("conv", max_traces=2)
        assert session.truncated is True
        assert fake.queries[0].endswith("| head 3")
        assert "('t0', 't1')" in fake.queries[1]

    def test_no_conversation_falls_back_to_trace_id(self, retriever):
        fake = FakePpl(spans=[_span_row("t1")])
        retriever._ppl_mock.side_effect = fake
        session = retriever.get_traces("t1", max_spans=5)
        assert len(session.traces) == 1
        assert fake.queries[1] == (
            "source=`otel-v1-apm-span-*` | where (traceId = 't1')"
            " | sort `startTime`, traceId, `spanId` | head 5"
        )

    def test_unmapped_conversation_fields_fall_back_to_trace_id(self, retriever):
        fake = FakePpl(
            spans=[_span_row("t1")],
            errors=[
                _field_error("attributes.gen_ai.conversation.id"),
                _field_error("attributes.conversation_id"),
                _field_error("attributes.gen_ai.conversation_id"),
            ],
        )
        retriever._ppl_mock.side_effect = fake
        session = retriever.get_traces("t1")
        assert len(session.traces) == 1
        # Three tries of the lookup, one field fewer each, then the trace id read.
        assert "attributes.conversation_id" not in fake.queries[2].split("|")[1]
        assert fake.queries[3].startswith("source=`otel-v1-apm-span-*` | where (traceId = 't1')")

    def test_ut_ret_038_a_legacy_conversation_field_is_found(self, retriever):
        fake = FakePpl(
            aggregates={
                "first_start": [{"first_start": "2026-12-02 00:00:00.000", "traceId": "t9"}]
            },
            spans=[_span_row("t9")],
            errors=[_field_error("attributes.gen_ai.conversation.id")],
        )
        retriever._ppl_mock.side_effect = fake
        assert [t.trace_id for t in retriever.get_traces("old-conv").traces] == ["t9"]
        assert fake.queries[1].startswith(
            "source=`otel-v1-apm-span-*` | where `attributes.conversation_id` = 'old-conv'"
        )

    @pytest.mark.parametrize("kwargs", [{"max_spans": 0}, {"max_traces": 0}, {"max_spans": True}])
    def test_ut_ret_025_limits_must_be_positive_integers(self, retriever, kwargs):
        name = next(iter(kwargs))
        with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
            retriever.get_traces("t1", **kwargs)
        retriever._ppl_mock.assert_not_called()

    def test_unknown_field_error_of_a_span_query_is_raised(self, retriever):
        retriever._ppl_mock.side_effect = [_resp(["traceId"]), _field_error("attributes.other")]
        with pytest.raises(RequestError):
            retriever.get_traces("t1")

    def test_missing_span_index_is_raised(self, retriever):
        retriever._ppl_mock.side_effect = _index_error()
        with pytest.raises(NotFoundError):
            retriever.get_traces("t1")

    def test_error_without_info_is_raised(self, retriever):
        retriever._ppl_mock.side_effect = OSConnectionError("N/A", "refused", None)
        with pytest.raises(OSConnectionError):
            retriever.get_traces("t1")


# ---------------------------------------------------------------------------
# list_root_spans
# ---------------------------------------------------------------------------

_ROOT_RULE = (
    "((`attributes.derived.gen_ai.is_root` = true and (isnull(`attributes.gen_ai.operation.name`)"
    " or `attributes.gen_ai.operation.name` in ('invoke_agent', 'invoke_workflow',"
    " 'create_agent'))) or (`parentSpanId` = '' and `attributes.gen_ai.operation.name` in"
    " ('invoke_agent', 'invoke_workflow', 'create_agent')))"
)
_SINCE = datetime(2026, 12, 2, 0, 0, 0, tzinfo=timezone.utc)


class TestListRootSpansPpl:
    def test_two_queries_and_root_choice(self, retriever):
        marked_late = _span_row("t1", "late", parent="http", start="2026-12-02 00:00:02")
        marked_early = _span_row("t1", "early", parent="http", start="2026-12-02 00:00:01")
        parentless = _span_row("t2", "root", start="2026-12-02 00:00:03")
        child_marked = _span_row("t2", "child", parent="root", start="2026-12-02 00:00:04")
        fake = FakePpl(
            aggregates={
                "latest": [
                    {"latest": "2026-12-02 00:00:04.000", "traceId": "t2"},
                    {"latest": "2026-12-02 00:00:02.000", "traceId": "t1"},
                ]
            },
            spans=[marked_early, marked_late, parentless, child_marked],
        )
        retriever._ppl_mock.side_effect = fake
        roots = retriever.list_root_spans(since=_SINCE, max_results=7)
        assert [(r.trace_id, r.span_id) for r in roots] == [("t2", "root"), ("t1", "early")]
        assert fake.queries[0] == (
            f"source=`otel-v1-apm-span-*` | where {_ROOT_RULE}"
            " and isnull(`attributes.test.suite.run.id`)"
            " and `startTime` >= '2026-12-02 00:00:00.000'"
            " | stats max(`startTime`) as latest by traceId | sort - latest, - traceId | head 7"
        )
        spans = [q for q in fake.queries if "| stats " not in q]
        assert spans[0] == (
            f"source=`otel-v1-apm-span-*` | where ({_ROOT_RULE}"
            " and isnull(`attributes.test.suite.run.id`)"
            " and traceId in ('t2', 't1')) | sort `startTime`, traceId, `spanId` | head 1000"
        )

    def test_ut_ret_022_traces_are_ordered_by_newest_span_to_the_nanosecond(self, retriever):
        """PPL stats round to the millisecond: the order comes from the spans."""
        fake = FakePpl(
            aggregates={
                "latest": [
                    {"latest": "2026-12-02 00:00:00.000", "traceId": "ta"},
                    {"latest": "2026-12-02 00:00:00.000", "traceId": "tb"},
                ]
            },
            spans=[
                _span_row("ta", "a", start="2026-12-02 00:00:00.000000001"),
                _span_row("tb", "b", start="2026-12-02 00:00:00.000000002"),
            ],
        )
        retriever._ppl_mock.side_effect = fake
        roots = retriever.list_root_spans(since=_SINCE)
        assert [r.trace_id for r in roots] == ["tb", "ta"]

    def test_millisecond_ties_are_cut_to_the_nanosecond(self, retriever):
        """A full page fetches every trace tied with its last one at that millisecond."""
        fake = FakePpl(
            aggregates={
                "latest": [
                    {"latest": "2026-12-02 00:00:00.000", "traceId": "ta"},
                    {"latest": "2026-12-02 00:00:00.000", "traceId": "tb"},
                ]
            },
            spans=[
                _span_row("ta", "a", start="2026-12-02 00:00:00.000000001"),
                _span_row("tb", "b", start="2026-12-02 00:00:00.000000002"),
            ],
        )
        retriever._ppl_mock.side_effect = fake
        (root,) = retriever.list_root_spans(since=_SINCE, max_results=1)
        assert root.trace_id == "tb"
        assert fake.queries[0].endswith("| sort - latest, - traceId | head 1")
        assert fake.queries[1].endswith(
            "by traceId | where latest = '2026-12-02 00:00:00.000' | sort - traceId | head 1000"
        )

    def test_full_page_without_a_timestamp_is_not_refetched(self, retriever):
        fake = FakePpl(
            aggregates={"latest": [{"latest": None, "traceId": "ta"}]}, spans=[_span_row("ta")]
        )
        retriever._ppl_mock.side_effect = fake
        assert [r.trace_id for r in retriever.list_root_spans(since=_SINCE, max_results=1)] == [
            "ta"
        ]
        assert sum("| stats " in q for q in fake.queries) == 1

    def test_ut_ret_021_parentless_root_after_marked_span_wins(self, retriever):
        fake = FakePpl(
            aggregates={"latest": [{"latest": "2026-12-02 00:00:02.000", "traceId": "t1"}]},
            spans=[
                _span_row("t1", "marked", parent="x", start="2026-12-02 00:00:01"),
                _span_row("t1", "root", start="2026-12-02 00:00:02"),
            ],
        )
        retriever._ppl_mock.side_effect = fake
        assert [r.span_id for r in retriever.list_root_spans(since=_SINCE)] == ["root"]

    def test_ut_ret_020_filters(self, retriever):
        retriever._ppl_mock.return_value = _resp(["latest", "traceId"])
        retriever.list_root_spans(
            since=_SINCE,
            services=["a", "b"],
            agent_name="travel'planner",
            exclude_test_runs=False,
        )
        (query,) = _queries(retriever)
        assert "`serviceName` in ('a', 'b')" in query
        assert "`attributes.gen_ai.agent.name` in ('travel\\'planner')" in query
        assert "test.suite.run.id" not in query

    def test_ut_ret_028_unmapped_fields_are_dropped_one_by_one(self, retriever):
        fake = FakePpl(
            aggregates={"latest": [{"latest": "2026-12-02 00:00:00.000", "traceId": "t1"}]},
            spans=[_span_row("t1")],
            errors=[
                _field_error("attributes.derived.gen_ai.is_root"),
                _field_error("attributes.test.suite.run.id"),
            ],
        )
        retriever._ppl_mock.side_effect = fake
        roots = retriever.list_root_spans(since=_SINCE)
        assert [r.span_id for r in roots] == ["s1"]
        queries = fake.queries
        assert "is_root" in queries[0]
        assert "is_root" not in queries[1] and "test.suite.run.id" in queries[1]
        assert "is_root" not in queries[2] and "test.suite.run.id" not in queries[2]
        assert queries[2].startswith(
            "source=`otel-v1-apm-span-*` | where ((`parentSpanId` = '' and"
        )
        # Later pages and step 2 start from the fields step 1 found missing.
        assert not any("is_root" in q or "test.suite.run.id" in q for q in queries[3:])

    def test_unmapped_operation_keeps_the_marker_branch(self, retriever):
        retriever._ppl_mock.side_effect = [
            _field_error("attributes.gen_ai.operation.name"),
            _resp(["latest", "traceId"]),
        ]
        assert retriever.list_root_spans(since=_SINCE) == []
        assert (
            "where ((`attributes.derived.gen_ai.is_root` = true)) and" in (_queries(retriever)[1])
        )

    def test_no_root_fields_means_no_roots(self, retriever, monkeypatch):
        monkeypatch.setattr(retrieval_mod, "_root_hint_logged", True)
        retriever._ppl_mock.side_effect = [
            _field_error("attributes.derived.gen_ai.is_root"),
            _field_error("attributes.gen_ai.operation.name"),
        ]
        assert retriever.list_root_spans(since=_SINCE) == []
        assert len(_queries(retriever)) == 2

    @pytest.mark.parametrize(
        ("field", "kwargs"),
        [
            ("serviceName", {"services": ["svc"]}),
            ("attributes.gen_ai.agent.name", {"agent_name": "a"}),
        ],
    )
    def test_unmapped_filter_field_means_no_roots(self, retriever, field, kwargs):
        retriever._ppl_mock.side_effect = [_field_error(field)]
        assert retriever.list_root_spans(since=_SINCE, **kwargs) == []
        assert len(_queries(retriever)) == 1

    def test_filter_field_unmapped_in_step_two_means_no_roots(self, retriever):
        retriever._ppl_mock.side_effect = [
            _resp(["latest", "traceId"], ["x", "t1"]),
            _field_error("serviceName"),
        ]
        assert retriever.list_root_spans(since=_SINCE, services=["svc"]) == []

    def test_same_field_error_twice_is_raised(self, retriever):
        retriever._ppl_mock.side_effect = [
            _field_error("attributes.test.suite.run.id"),
            _field_error("attributes.test.suite.run.id"),
        ]
        # The second error names a field already left out: something else is wrong.
        with pytest.raises(RequestError):
            retriever.list_root_spans(since=_SINCE, exclude_test_runs=True)

    def test_ut_ret_030_default_since_and_max_results_cap(self):
        client = unittest.mock.MagicMock()
        retriever = OpenSearchTraceRetriever(client=client, page_size=10000)
        retriever._ppl_mock = client.transport.perform_request
        retriever._ppl_mock.return_value = _resp(["latest", "traceId"])
        retriever.list_root_spans(max_results=50000)
        (query,) = _queries(retriever)
        assert query.endswith("| head 10000")
        assert "`startTime` >= '20" in query


# ---------------------------------------------------------------------------
# find_evaluated_trace_ids
# ---------------------------------------------------------------------------


class TestFindEvaluatedPpl:
    def test_query_and_result(self, retriever):
        fake = FakePpl(
            aggregates={
                "results": [
                    {"results": 2, "traceId": "t1"},
                    {"results": 1, "traceId": "other"},
                ]
            }
        )
        retriever._ppl_mock.side_effect = fake
        found = retriever.find_evaluated_trace_ids(
            ["t1", "t2"], evaluator="judge", evaluation_name="relevance"
        )
        assert found == {"t1"}
        assert fake.queries[0] == (
            "source=`otel-v1-genai-evaluation*` | where `eventName` = 'gen_ai.evaluation.result'"
            " and `attributes.opensearch.gen_ai.evaluation.evaluator.name` = 'judge'"
            " and `attributes.gen_ai.evaluation.name` = 'relevance'"
            " and traceId in ('t1', 't2') | stats count() as results by traceId"
            " | sort traceId | head 2"
        )

    def test_ut_ret_027_missing_index_is_nothing_evaluated(self, retriever):
        retriever._ppl_mock.side_effect = _index_error()
        assert retriever.find_evaluated_trace_ids(["t1"]) == set()

    @pytest.mark.parametrize(
        ("field", "kwargs"),
        [
            ("attributes.opensearch.gen_ai.evaluation.evaluator.name", {"evaluator": "j"}),
            ("attributes.gen_ai.evaluation.name", {"evaluation_name": "n"}),
            ("eventName", {}),
            ("traceId", {}),
        ],
    )
    def test_unmapped_field_is_nothing_evaluated(self, retriever, field, kwargs):
        retriever._ppl_mock.side_effect = [_field_error(field)]
        assert retriever.find_evaluated_trace_ids(["t1"], **kwargs) == set()

    def test_ut_ret_031_other_errors_are_raised(self, retriever):
        retriever._ppl_mock.side_effect = RequestError(400, "bad", {"error": "syntax error"})
        with pytest.raises(RequestError):
            retriever.find_evaluated_trace_ids(["t1"])

    def test_no_trace_ids(self, retriever):
        assert retriever.find_evaluated_trace_ids([]) == set()
        retriever._ppl_mock.assert_not_called()


# ---------------------------------------------------------------------------
# A cluster without the SQL plugin
# ---------------------------------------------------------------------------

# What OpenSearch 3.10 answers when the SQL plugin is removed.
_NO_PPL = RequestError(
    400,
    "no handler found for uri [/_plugins/_ppl] and method [POST]",
    {"error": "no handler found for uri [/_plugins/_ppl] and method [POST]"},
)


class TestNoPplEndpoint:
    @pytest.mark.parametrize(
        "read",
        [
            lambda r: r.get_traces("t1"),
            lambda r: r.list_root_spans(),
            lambda r: r.find_evaluated_trace_ids(["t1"]),
        ],
        ids=["get_traces", "list_root_spans", "find_evaluated_trace_ids"],
    )
    def test_ut_ret_013_points_to_dsl(self, retriever, read):
        retriever._ppl_mock.side_effect = _NO_PPL
        with pytest.raises(RuntimeError) as info:
            read(retriever)
        assert str(info.value) == (
            "OpenSearch has no PPL endpoint (/_plugins/_ppl). Install the SQL plugin, "
            'or pass query_language="dsl"'
        )
        assert info.value.__cause__ is _NO_PPL

    def test_detection(self):
        assert _ppl.is_ppl_unavailable(400, _NO_PPL.info)
        assert _ppl.is_ppl_unavailable(405, "No handler found for uri [/_plugins/_ppl]")
        assert _ppl.is_ppl_unavailable(404, "Not Found")  # a proxy without the route
        assert not _ppl.is_ppl_unavailable(404, {"error": {"code": "INDEX_NOT_FOUND"}})
        assert not _ppl.is_ppl_unavailable(400, {"error": {"code": "FIELD_NOT_FOUND"}})
        assert not _ppl.is_ppl_unavailable(500, "no handler found for uri")

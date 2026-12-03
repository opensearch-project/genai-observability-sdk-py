# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for retrieval.py — message parsing and span doc mapping."""

import json
import unittest.mock

import pytest

from opensearch_genai_observability_sdk_py import retrieval as retrieval_mod
from opensearch_genai_observability_sdk_py.retrieval import (
    Message,
    OpenSearchTraceRetriever,
    SpanRecord,
    _extract_messages_from_doc,
    _parse_messages,
    map_span_doc,
)


def _msg(role: str, content: str) -> str:
    """Build a GenAI semconv message JSON string."""
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": content}]}])


def _msgs(*pairs: tuple[str, str]) -> str:
    """Build multi-message JSON string from (role, content) pairs."""
    return json.dumps([{"role": r, "parts": [{"type": "text", "content": c}]} for r, c in pairs])


# ---------------------------------------------------------------------------
# _parse_messages
# ---------------------------------------------------------------------------


class TestParseMessages:
    def test_ut_ret_033_valid_message(self):
        result = _parse_messages(_msg("user", "hello"))
        assert result == [Message(role="user", content="hello")]

    def test_multiple_messages(self):
        result = _parse_messages(_msgs(("user", "hi"), ("assistant", "hey")))
        assert len(result) == 2
        assert result[0].role == "user"
        assert result[1].role == "assistant"

    def test_multiple_text_parts_joined(self):
        raw = json.dumps(
            [
                {
                    "role": "user",
                    "parts": [
                        {"type": "text", "content": "a"},
                        {"type": "text", "content": "b"},
                    ],
                }
            ]
        )
        result = _parse_messages(raw)
        assert result[0].content == "a\nb"

    def test_non_text_parts_skipped(self):
        raw = json.dumps(
            [
                {
                    "role": "user",
                    "parts": [
                        {"type": "image", "content": "data"},
                        {"type": "text", "content": "hi"},
                    ],
                }
            ]
        )
        result = _parse_messages(raw)
        assert result[0].content == "hi"

    def test_no_text_parts_skips_message(self):
        raw = json.dumps(
            [
                {
                    "role": "user",
                    "parts": [{"type": "image", "content": "data"}],
                }
            ]
        )
        assert _parse_messages(raw) == []

    def test_empty_string(self):
        assert _parse_messages("") == []

    def test_none(self):
        assert _parse_messages(None) == []

    def test_ut_ret_042_invalid_json(self):
        assert _parse_messages("not json") == []

    def test_ut_ret_044_missing_role_defaults_unknown(self):
        raw = json.dumps([{"parts": [{"type": "text", "content": "hi"}]}])
        assert _parse_messages(raw)[0].role == "unknown"

    def test_plain_string_is_not_a_message(self):
        """A JSON-encoded plain string (some instrumentations) is skipped, not a crash."""
        assert _parse_messages(json.dumps("Simulated response")) == []
        assert _parse_messages(json.dumps(["text", {"role": "user", "parts": []}])) == []


# ---------------------------------------------------------------------------
# _extract_messages_from_doc
# ---------------------------------------------------------------------------


class TestExtractMessagesFromDoc:
    def test_events_format(self):
        doc = {
            "attributes": {},
            "events": [
                {
                    "attributes": {
                        "gen_ai.input.messages": _msg("user", "q"),
                        "gen_ai.output.messages": _msg("assistant", "a"),
                    }
                }
            ],
        }
        inp, out = _extract_messages_from_doc(doc)
        assert inp[0].content == "q"
        assert out[0].content == "a"

    def test_span_attrs_format(self):
        doc = {
            "attributes": {
                "gen_ai.input.messages": _msg("user", "q"),
                "gen_ai.output.messages": _msg("assistant", "a"),
            },
        }
        inp, out = _extract_messages_from_doc(doc)
        assert inp[0].content == "q"
        assert out[0].content == "a"

    def test_ut_ret_034_events_take_priority_over_attrs(self):
        doc = {
            "attributes": {
                "gen_ai.input.messages": _msg("user", "attr"),
            },
            "events": [
                {
                    "attributes": {
                        "gen_ai.input.messages": _msg("user", "event"),
                    }
                }
            ],
        }
        inp, _ = _extract_messages_from_doc(doc)
        assert inp[0].content == "event"

    def test_ut_ret_045_falls_back_to_attrs_when_no_events(self):
        doc = {
            "attributes": {
                "gen_ai.input.messages": _msg("user", "attr"),
            },
            "events": [],
        }
        inp, _ = _extract_messages_from_doc(doc)
        assert inp[0].content == "attr"

    def test_ut_ret_046_empty_doc(self):
        inp, out = _extract_messages_from_doc({"attributes": {}})
        assert inp == []
        assert out == []


# ---------------------------------------------------------------------------
# map_span_doc
# ---------------------------------------------------------------------------


class TestMapSpanDoc:
    def test_ut_ret_047_basic_mapping(self):
        doc = {
            "traceId": "abc123",
            "spanId": "span1",
            "parentSpanId": "parent1",
            "name": "invoke_agent Weather",
            "startTime": "2026-01-01T00:00:00Z",
            "endTime": "2026-01-01T00:00:01Z",
            "attributes": {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": "Weather",
                "gen_ai.request.model": "claude-sonnet-4",
                "gen_ai.usage.input_tokens": 100,
                "gen_ai.usage.output_tokens": 50,
            },
        }
        span = map_span_doc(doc)
        assert span.trace_id == "abc123"
        assert span.span_id == "span1"
        assert span.operation_name == "invoke_agent"
        assert span.agent_name == "Weather"
        assert span.model == "claude-sonnet-4"
        assert span.input_tokens == 100
        assert span.output_tokens == 50

    def test_tool_span(self):
        doc = {
            "traceId": "t1",
            "spanId": "s1",
            "parentSpanId": "",
            "name": "execute_tool get_weather",
            "startTime": "",
            "endTime": "",
            "attributes": {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "get_weather",
                "gen_ai.tool.call.arguments": '{"city": "Mumbai"}',
                "gen_ai.tool.call.result": "25C sunny",
            },
        }
        span = map_span_doc(doc)
        assert span.tool_name == "get_weather"
        assert span.tool_call_arguments == '{"city": "Mumbai"}'
        assert span.tool_call_result == "25C sunny"

    def test_ut_ret_048_missing_fields_default(self):
        span = map_span_doc({})
        assert span.trace_id == ""
        assert span.operation_name == ""
        assert span.input_tokens == 0
        assert span.output_tokens == 0
        assert span.input_messages == []
        assert span.output_messages == []

    def test_ut_ret_050_agent_name_and_version(self):
        doc = {"attributes": {"gen_ai.agent.name": "Weather", "gen_ai.agent.version": "v2"}}
        span = map_span_doc(doc)
        assert span.agent_name == "Weather"
        assert span.agent_version == "v2"

    def test_positional_fields_keep_their_order(self):
        """agent_version is the last field: positional construction is unchanged."""
        span = SpanRecord("t", "s", "", "chat x", "st", "et", "chat", "agent", "gpt-4o")
        assert span.agent_name == "agent"
        assert span.model == "gpt-4o"
        assert span.agent_version == ""

    def test_agent_version_missing_is_empty(self):
        assert map_span_doc({"attributes": {"gen_ai.agent.name": "Weather"}}).agent_version == ""

    def test_ut_ret_032_ids_and_times_are_read_from_the_data_prepper_names_only(self):
        span = map_span_doc(
            {
                "trace_id": "t",
                "span_id": "s",
                "parent_span_id": "p",
                "start_time": "a",
                "traceId": None,
            }
        )
        # snake_case fields are not span fields: no read queries them.
        assert (span.trace_id, span.span_id, span.parent_span_id, span.start_time) == (
            "",
            "",
            "",
            "",
        )
        span = map_span_doc({"traceId": "t", "spanId": "s", "startTime": "a", "endTime": "b"})
        assert (span.trace_id, span.span_id, span.start_time, span.end_time) == ("t", "s", "a", "b")

    def test_raw_preserved(self):
        doc = {"traceId": "t1", "custom_field": "value"}
        span = map_span_doc(doc)
        assert span.raw["custom_field"] == "value"


# ---------------------------------------------------------------------------
# OpenSearchTraceRetriever (mocked OpenSearch client)
# ---------------------------------------------------------------------------


def _span_doc(
    trace_id="t1",
    span_id="s1",
    parent_span_id="",
    name="invoke_agent test",
    operation_name="invoke_agent",
    agent_name="TestAgent",
    input_content="hello",
    output_content="world",
    agent_version="v1",
    marked=False,
):
    """Build a minimal OpenSearch span doc for testing."""
    attributes = {
        "gen_ai.operation.name": operation_name,
        "gen_ai.agent.name": agent_name,
        "gen_ai.agent.version": agent_version,
        "gen_ai.input.messages": _msg("user", input_content),
        "gen_ai.output.messages": _msg("assistant", output_content),
    }
    if marked:
        attributes["derived.gen_ai.is_root"] = True
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent_span_id,
        "name": name,
        "startTime": "2026-01-01T00:00:00Z",
        "endTime": "2026-01-01T00:00:01Z",
        "attributes": attributes,
    }


def _hits(docs):
    return {"hits": {"hits": [{"_source": d} for d in docs]}}


def _trace_buckets(*trace_ids, other=0):
    """Response of the conversation lookup (trace ids, earliest first)."""
    return {
        "aggregations": {
            "by_trace": {
                "sum_other_doc_count": other,
                "buckets": [{"key": t, "doc_count": 1} for t in trace_ids],
            }
        }
    }


class TestRetrieverConstructor:
    def test_ut_ret_060_a_missing_opensearch_client_fails_at_construction(self):
        import unittest.mock

        with unittest.mock.patch.dict("sys.modules", {"opensearchpy": None}):
            with pytest.raises(ImportError, match="opensearch-py") as info:
                OpenSearchTraceRetriever(host="https://localhost:9200")
        assert "pip install opensearch-genai-observability-sdk-py[opensearch]" in str(info.value)

    def test_default_params(self):
        with unittest.mock.patch("opensearchpy.OpenSearch"):
            retriever = OpenSearchTraceRetriever()
            assert retriever._index == "otel-v1-apm-span-*"

    def test_ut_ret_011_default_client_options_retry_on_timeout(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(host="https://localhost:9200")
        kwargs = mock_cls.call_args.kwargs
        assert kwargs == {
            "hosts": ["https://localhost:9200"],
            "use_ssl": True,
            "verify_certs": True,
            "retry_on_timeout": True,
        }

    def test_ut_ret_037_retry_on_timeout_must_be_a_boolean(self):
        with pytest.raises(ValueError, match="retry_on_timeout must be a boolean; got 'yes'"):
            OpenSearchTraceRetriever(retry_on_timeout="yes")

    def test_ut_ret_055_basic_auth_uses_the_default_connection_class(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(host="https://localhost:9200", auth=("u", "p"))
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["http_auth"] == ("u", "p")
        assert "connection_class" not in kwargs

    def test_ut_ret_006_timeout_and_retries_are_passed_to_the_client(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(
                host="https://localhost:9200", timeout=60, max_retries=5, retry_on_timeout=True
            )
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["timeout"] == 60
        assert kwargs["max_retries"] == 5
        assert kwargs["retry_on_timeout"] is True

    def test_zero_retries_and_retry_on_timeout_false_are_passed(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(max_retries=0, retry_on_timeout=False)
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["max_retries"] == 0
        assert kwargs["retry_on_timeout"] is False

    def test_options_apply_to_a_real_client(self):
        retriever = OpenSearchTraceRetriever(
            host="https://example.us-east-1.aoss.amazonaws.com",
            timeout=60,
            max_retries=5,
            retry_on_timeout=True,
            client_options={"pool_maxsize": 4},
        )
        transport = retriever._client.transport
        assert transport.max_retries == 5
        assert transport.retry_on_timeout is True
        assert transport.connection_pool.connections[0].timeout == 60

    def test_options_apply_with_sigv4_auth(self):
        from opensearchpy import RequestsAWSV4SignerAuth, RequestsHttpConnection

        auth = unittest.mock.MagicMock(spec=RequestsAWSV4SignerAuth)
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(
                host="https://example.us-east-1.aoss.amazonaws.com", auth=auth, timeout=30
            )
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["http_auth"] is auth
        assert kwargs["connection_class"] is RequestsHttpConnection
        assert kwargs["timeout"] == 30

    def test_ut_ret_006_client_options_are_passed_through(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(client_options={"pool_maxsize": 20, "http_compress": True})
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["pool_maxsize"] == 20
        assert kwargs["http_compress"] is True
        assert kwargs["hosts"] == ["https://localhost:9200"]

    @pytest.mark.parametrize(
        "key",
        [
            "hosts",
            "use_ssl",
            "verify_certs",
            "http_auth",
            "connection_class",
            "timeout",
            "max_retries",
            "retry_on_timeout",
        ],
    )
    def test_ut_ret_007_client_options_cannot_set_a_retriever_argument(self, key):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            with pytest.raises(ValueError, match=f"client_options cannot set {key}"):
                OpenSearchTraceRetriever(client_options={key: "x"})
        mock_cls.assert_not_called()

    def test_reserved_client_options_are_listed_sorted(self):
        with unittest.mock.patch("opensearchpy.OpenSearch"):
            with pytest.raises(ValueError, match="cannot set timeout, verify_certs;"):
                OpenSearchTraceRetriever(client_options={"verify_certs": False, "timeout": 5})

    @pytest.mark.parametrize("timeout", [0, -1, -0.5])
    def test_ut_ret_035_timeout_must_be_positive(self, timeout):
        with unittest.mock.patch("opensearchpy.OpenSearch"):
            with pytest.raises(ValueError, match="timeout must be greater than 0"):
                OpenSearchTraceRetriever(timeout=timeout)

    def test_ut_ret_036_max_retries_cannot_be_negative(self):
        with unittest.mock.patch("opensearchpy.OpenSearch"):
            with pytest.raises(ValueError, match="max_retries must be 0 or more"):
                OpenSearchTraceRetriever(max_retries=-1)

    def test_ut_ret_008_client_is_used_as_is(self):
        client = unittest.mock.MagicMock()
        client.search.return_value = {"aggregations": {"by_trace": {"buckets": [{"key": "t1"}]}}}
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            retriever = OpenSearchTraceRetriever(
                index="my-spans-*",
                evaluation_index="my-evals*",
                client=client,
                query_language="dsl",
            )
        mock_cls.assert_not_called()
        assert retriever._client is client
        assert retriever._index == "my-spans-*"
        assert retriever._evaluation_index == "my-evals*"
        assert retriever.find_evaluated_trace_ids(["t1"]) == {"t1"}
        assert client.search.call_args.kwargs["index"] == "my-evals*"

    def test_client_does_not_need_opensearchpy_import(self):
        client = unittest.mock.MagicMock()
        with unittest.mock.patch.dict("sys.modules", {"opensearchpy": None}):
            retriever = OpenSearchTraceRetriever(client=client)
        assert retriever._client is client

    @pytest.mark.parametrize(
        "name, value",
        [
            ("host", "https://other:9200"),
            ("auth", ("admin", "admin")),
            ("verify_certs", False),
            ("timeout", 60),
            ("max_retries", 5),
            ("retry_on_timeout", False),
            ("client_options", {"pool_maxsize": 20}),
        ],
    )
    def test_ut_ret_008_client_cannot_be_combined_with_client_arguments(self, name, value):
        with pytest.raises(ValueError, match=f"uses the client as is; set {name} on the client"):
            OpenSearchTraceRetriever(client=unittest.mock.MagicMock(), **{name: value})

    def test_client_conflicts_are_all_named(self):
        with pytest.raises(ValueError, match="set auth, timeout on the client"):
            OpenSearchTraceRetriever(client=unittest.mock.MagicMock(), auth=("a", "b"), timeout=5)


class TestGetSession:
    @pytest.fixture
    def retriever(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            r = OpenSearchTraceRetriever(host="https://localhost:9200", query_language="dsl")
            r._mock_client = mock_cls.return_value
            return r

    def _bodies(self, retriever):
        return [c.kwargs["body"] for c in retriever._mock_client.search.call_args_list]

    def test_happy_path_conversation_id(self, retriever):
        docs = [_span_doc(trace_id="t1", span_id="s1")]
        retriever._mock_client.search.side_effect = [_trace_buckets("t1"), _hits(docs)]

        session = retriever.get_traces("conv_123")
        assert session.session_id == "conv_123"
        assert len(session.traces) == 1
        assert len(session.traces[0].spans) == 1
        assert session.traces[0].spans[0].agent_name == "TestAgent"
        assert session.traces[0].spans[0].agent_version == "v1"

    def test_ut_ret_024_conversation_returns_full_traces(self, retriever):
        """The conversation's trace ids are looked up, then every span of those traces."""
        docs = [
            _span_doc(trace_id="t1", span_id="root1"),
            _span_doc(
                trace_id="t1", span_id="chat1", parent_span_id="root1", operation_name="chat"
            ),
            _span_doc(
                trace_id="t1",
                span_id="tool1",
                parent_span_id="root1",
                operation_name="execute_tool",
            ),
            _span_doc(trace_id="t2", span_id="root2"),
            _span_doc(
                trace_id="t2", span_id="chat2", parent_span_id="root2", operation_name="chat"
            ),
        ]
        retriever._mock_client.search.side_effect = [_trace_buckets("t1", "t2"), _hits(docs)]

        session = retriever.get_traces("conv_123")
        assert [t.trace_id for t in session.traces] == ["t1", "t2"]
        assert [len(t.spans) for t in session.traces] == [3, 2]
        assert session.truncated is False

        lookup, fetch = self._bodies(retriever)
        assert lookup["size"] == 0
        assert lookup["query"] == {
            "bool": {
                "should": [
                    {"term": {"attributes.gen_ai.conversation.id": "conv_123"}},
                    {"term": {"attributes.conversation_id": "conv_123"}},
                    {"term": {"attributes.gen_ai.conversation_id": "conv_123"}},
                ],
                "minimum_should_match": 1,
            }
        }
        by_trace = lookup["aggs"]["by_trace"]
        assert by_trace["terms"]["field"] == "traceId"
        assert by_trace["terms"]["order"] == {"first_start": "asc"}
        assert by_trace["aggs"]["first_start"] == {"min": {"field": "startTime"}}
        assert fetch["query"] == {"bool": {"filter": [{"terms": {"traceId": ["t1", "t2"]}}]}}
        assert fetch["sort"] == [
            {"startTime": {"order": "asc", "unmapped_type": "date"}},
            {"traceId": {"order": "asc", "unmapped_type": "keyword"}},
            {"spanId": {"order": "asc", "unmapped_type": "keyword"}},
        ]
        assert fetch["size"] == 1000  # page_size

    def test_ut_ret_025_conversation_trace_lookup_is_bounded(self, retriever):
        retriever._mock_client.search.side_effect = [
            _trace_buckets("t1", "t2", other=3),
            _hits([_span_doc(trace_id="t1"), _span_doc(trace_id="t2", span_id="s2")]),
        ]
        session = retriever.get_traces("conv_123", max_traces=2)
        lookup = self._bodies(retriever)[0]
        assert lookup["aggs"]["by_trace"]["terms"]["size"] == 2
        assert session.truncated is True

    def test_conversation_shape_matches_trace_id(self, retriever):
        """By conversation and by trace id give the same TraceRecord for a trace."""
        docs = [
            _span_doc(trace_id="t1", span_id="root1"),
            _span_doc(
                trace_id="t1", span_id="chat1", parent_span_id="root1", operation_name="chat"
            ),
        ]
        retriever._mock_client.search.side_effect = [
            _trace_buckets("t1"),
            _hits(docs),
            {"aggregations": {"by_trace": {"buckets": []}}},  # "t1" is not a conversation id
            _hits(docs),
        ]
        by_conversation = retriever.get_traces("conv_123")
        by_trace = retriever.get_traces("t1")
        assert by_conversation.traces == by_trace.traces

    def test_session_not_found_returns_empty(self, retriever):
        retriever._mock_client.search.side_effect = [_trace_buckets(), _hits([])]
        session = retriever.get_traces("nonexistent")
        assert session.session_id == "nonexistent"
        assert session.traces == []

    def test_multiple_traces_grouped(self, retriever):
        docs = [
            _span_doc(trace_id="t1", span_id="s1"),
            _span_doc(trace_id="t1", span_id="s2"),
            _span_doc(trace_id="t2", span_id="s3"),
        ]
        retriever._mock_client.search.side_effect = [_trace_buckets("t1", "t2"), _hits(docs)]

        session = retriever.get_traces("conv_123")
        assert len(session.traces) == 2
        spans_by_trace = {t.trace_id: len(t.spans) for t in session.traces}
        assert spans_by_trace == {"t1": 2, "t2": 1}

    def test_ut_ret_024_fallback_to_trace_id(self, retriever):
        """When no span carries the conversation id, falls back to traceId."""
        retriever._mock_client.search.side_effect = [
            {"aggregations": {}},  # conversation_id miss
            _hits([_span_doc(trace_id="t1")]),  # traceId hit
        ]
        session = retriever.get_traces("t1")
        assert len(session.traces) == 1
        assert self._bodies(retriever)[1]["query"] == {
            "bool": {"filter": [{"term": {"traceId": "t1"}}]}
        }

    def test_opensearch_error_propagates(self, retriever):
        retriever._mock_client.search.side_effect = Exception("connection refused")
        with pytest.raises(Exception, match="connection refused"):
            retriever.get_traces("conv_123")

    def test_messages_parsed_from_spans(self, retriever):
        docs = [_span_doc(input_content="question", output_content="answer")]
        retriever._mock_client.search.side_effect = [_trace_buckets("t1"), _hits(docs)]

        session = retriever.get_traces("conv_123")
        span = session.traces[0].spans[0]
        assert span.input_messages[0].content == "question"
        assert span.output_messages[0].content == "answer"


# ---------------------------------------------------------------------------
# list_traces
# ---------------------------------------------------------------------------


class TestListRootSpans:
    """list_root_spans(): one agent root per trace, two queries."""

    @pytest.fixture
    def retriever(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            r = OpenSearchTraceRetriever(host="https://localhost:9200", query_language="dsl")
            r._mock_client = mock_cls.return_value
            return r

    @staticmethod
    def _mock_search(retriever, trace_ids, roots=()):
        """Step 1 returns one (collapsed) hit per trace id, step 2 the roots.

        Each step pages until a page is empty.
        """
        pages = [_hits([{"traceId": t} for t in trace_ids])]
        if trace_ids:
            pages += [_hits([]), _hits(list(roots))] + ([_hits([])] if roots else [])
        retriever._mock_client.search.side_effect = pages

    @staticmethod
    def _bodies(retriever):
        """The first page of each step (later pages have ``from`` > 0)."""
        bodies = [c.kwargs["body"] for c in retriever._mock_client.search.call_args_list]
        return [b for b in bodies if not b.get("from")]

    def test_returns_root_spans_in_trace_order(self, retriever):
        roots = [_span_doc(trace_id="t2", span_id="r2"), _span_doc(trace_id="t1", span_id="r1")]
        self._mock_search(retriever, ["t1", "t2"], roots)
        results = retriever.list_root_spans()
        assert [(r.trace_id, r.span_id) for r in results] == [("t1", "r1"), ("t2", "r2")]

    def test_ut_ret_019_agent_root_condition(self, retriever):
        """Marked agent operation or marked span without one, or a parentless agent operation."""
        self._mock_search(retriever, [])
        retriever.list_root_spans()
        (body,) = self._bodies(retriever)
        rule = body["query"]["bool"]["filter"][0]["bool"]
        assert rule["minimum_should_match"] == 1
        assert rule["should"] == [
            {
                "bool": {
                    "filter": [{"term": {"attributes.derived.gen_ai.is_root": True}}],
                    "should": [
                        {
                            "terms": {
                                "attributes.gen_ai.operation.name": [
                                    "invoke_agent",
                                    "invoke_workflow",
                                    "create_agent",
                                ]
                            }
                        },
                        {
                            "bool": {
                                "must_not": [
                                    {"exists": {"field": "attributes.gen_ai.operation.name"}}
                                ]
                            }
                        },
                    ],
                    "minimum_should_match": 1,
                }
            },
            {
                "bool": {
                    "filter": [
                        {"term": {"parentSpanId": ""}},
                        {
                            "terms": {
                                "attributes.gen_ai.operation.name": [
                                    "invoke_agent",
                                    "invoke_workflow",
                                    "create_agent",
                                ]
                            }
                        },
                    ]
                }
            },
        ]
        # No bare parentSpanId filter: an HTTP server root must not be required.
        assert {"term": {"parentSpanId": ""}} not in body["query"]["bool"]["filter"]

    def test_ut_ret_019_judge_chat_root_is_not_an_agent_root(self, retriever):
        """A marked parentless chat span (a traced judge) matches neither branch."""
        self._mock_search(retriever, [])
        retriever.list_root_spans()
        rule = json.dumps(self._bodies(retriever)[0]["query"]["bool"]["filter"][0])
        assert '"chat"' not in rule

    def test_ut_ret_020_test_runs_are_excluded_by_default(self, retriever):
        self._mock_search(retriever, ["t1"], [_span_doc(trace_id="t1")])
        retriever.list_root_spans()
        for body in self._bodies(retriever):
            assert body["query"]["bool"]["must_not"] == [
                {"exists": {"field": "attributes.test.suite.run.id"}}
            ]

    def test_test_runs_can_be_included(self, retriever):
        self._mock_search(retriever, ["t1"], [_span_doc(trace_id="t1")])
        retriever.list_root_spans(exclude_test_runs=False)
        for body in self._bodies(retriever):
            assert body["query"]["bool"].get("must_not", []) == []

    @pytest.mark.parametrize(
        ("agent_name", "expected"),
        [
            ("travel_planner", ["travel_planner"]),
            (["a", "b", "a", " "], ["a", "b"]),
            (("a",), ["a"]),
        ],
    )
    def test_ut_ret_020_filters_by_agent_name(self, retriever, agent_name, expected):
        self._mock_search(retriever, ["t1"], [_span_doc(trace_id="t1")])
        retriever.list_root_spans(agent_name=agent_name)
        for body in self._bodies(retriever):
            assert {"terms": {"attributes.gen_ai.agent.name": expected}} in body["query"]["bool"][
                "filter"
            ]

    def test_empty_agent_name_list_is_no_filter(self, retriever):
        self._mock_search(retriever, [])
        retriever.list_root_spans(agent_name=[])
        (body,) = self._bodies(retriever)
        assert "attributes.gen_ai.agent.name" not in json.dumps(body)

    def test_ut_ret_020_naive_and_non_utc_since_are_utc(self, retriever):
        from datetime import datetime, timedelta, timezone

        retriever._mock_client.search.return_value = _hits([])
        retriever.list_root_spans(since=datetime(2026, 3, 16, 12, 0, 0))
        plus2 = timezone(timedelta(hours=2))
        retriever.list_root_spans(since=datetime(2026, 3, 16, 14, 0, 0, 250000, tzinfo=plus2))
        ranges = [
            [c for c in b["query"]["bool"]["filter"] if "range" in c][0]["range"]["startTime"]
            for b in self._bodies(retriever)
        ]
        assert ranges == [
            {"gte": "2026-03-16T12:00:00.000Z"},
            {"gte": "2026-03-16T12:00:00.250Z"},
        ]

    def test_traces_are_collapsed_to_max_results(self, retriever):
        """Step 1 asks for max_results distinct traces, not max_results * 2 spans."""
        self._mock_search(retriever, ["t1"], [_span_doc(trace_id="t1")])
        retriever.list_root_spans(max_results=7)
        first, second = self._bodies(retriever)
        assert first["size"] == 7
        assert first["collapse"] == {"field": "traceId"}
        assert first["sort"] == [
            {"startTime": {"order": "desc", "unmapped_type": "date"}},
            {"traceId": {"order": "desc", "unmapped_type": "keyword"}},
        ]
        assert second["collapse"] == {"field": "traceId"}
        assert second["size"] == 1

    def test_ut_ret_021_root_lookup_prefers_parentless_then_earliest(self, retriever):
        """Step 2: the parentless agent root wins, else the earliest marked span."""
        self._mock_search(retriever, ["t1"], [_span_doc(trace_id="t1")])
        retriever.list_root_spans()
        second = self._bodies(retriever)[1]
        assert second["sort"] == [
            {"_score": "desc"},
            {"startTime": {"order": "asc", "unmapped_type": "date"}},
            {"spanId": {"order": "asc", "unmapped_type": "keyword"}},
        ]
        assert second["query"]["bool"]["should"] == [
            {"constant_score": {"filter": {"term": {"parentSpanId": ""}}}}
        ]
        assert {"terms": {"traceId": ["t1"]}} in second["query"]["bool"]["filter"]

    def test_root_lookup_is_not_bounded_by_since(self, retriever):
        """A root that started before `since` is still returned for its trace."""
        self._mock_search(retriever, ["t1"], [_span_doc(trace_id="t1")])
        retriever.list_root_spans()
        first, second = self._bodies(retriever)
        assert any("range" in c for c in first["query"]["bool"]["filter"])
        assert not any("range" in c for c in second["query"]["bool"]["filter"])

    def test_one_record_per_trace(self, retriever):
        """Two marked agents of one trace (two services): one record, the one step 2 picked."""
        a = _span_doc(trace_id="t1", span_id="a", parent_span_id="http", marked=True)
        self._mock_search(retriever, ["t1"], [a])
        assert [r.span_id for r in retriever.list_root_spans()] == ["a"]

    def test_ut_ret_020_filters_by_services(self, retriever):
        self._mock_search(retriever, ["t1"], [_span_doc(trace_id="t1")])
        retriever.list_root_spans(services=["weather-agent"])
        for body in self._bodies(retriever):
            terms = [c for c in body["query"]["bool"]["filter"] if "terms" in c]
            assert {"terms": {"serviceName": ["weather-agent"]}} in terms

    def test_no_service_filter(self, retriever):
        self._mock_search(retriever, [])
        retriever.list_root_spans()
        (body,) = self._bodies(retriever)
        assert not [c for c in body["query"]["bool"]["filter"][1:] if "terms" in c]

    def test_since_datetime(self, retriever):
        from datetime import datetime, timezone

        self._mock_search(retriever, [])
        ts = datetime(2026, 3, 16, 12, 0, 0, tzinfo=timezone.utc)
        retriever.list_root_spans(since=ts)
        (body,) = self._bodies(retriever)
        range_clause = [c for c in body["query"]["bool"]["filter"] if "range" in c]
        assert range_clause[0]["range"]["startTime"]["gte"] == "2026-03-16T12:00:00.000Z"

    def test_returns_marked_agent_span_behind_http_root(self, retriever):
        """An HTTP-rooted trace is listed by its marked agent span, with agent and messages."""
        agent = _span_doc(
            trace_id="t1",
            span_id="agent",
            parent_span_id="http",
            name="invoke_agent travel_planner",
            agent_name="travel_planner",
            marked=True,
        )
        self._mock_search(retriever, ["t1"], [agent])
        (root,) = retriever.list_root_spans()
        assert root.span_id == "agent"
        assert root.agent_name == "travel_planner"
        assert root.agent_version == "v1"
        assert root.input_messages[0].content == "hello"

    def test_ut_ret_023_empty_results_log_the_rule_once(self, retriever, caplog, monkeypatch):
        monkeypatch.setattr(retrieval_mod, "_root_hint_logged", False)
        caplog.set_level("INFO", logger=retrieval_mod.__name__)
        retriever._mock_client.search.return_value = _hits([])
        assert retriever.list_root_spans() == []
        assert retriever.list_root_spans() == []
        hints = [r for r in caplog.records if "found no agent roots" in r.getMessage()]
        assert len(hints) == 1
        assert hints[0].levelname == "INFO"
        assert "mark_agent_root()" in hints[0].getMessage()
        assert "invoke_agent" in hints[0].getMessage()
        assert retriever._mock_client.search.call_count == 2  # no root lookup without traces

    def test_ut_ret_030_zero_max_results_does_not_query(self, retriever):
        assert retriever.list_root_spans(max_results=0) == []
        retriever._mock_client.search.assert_not_called()


# ---------------------------------------------------------------------------
# get_traces truncation
# ---------------------------------------------------------------------------


class TestGetTraceTruncation:
    @pytest.fixture
    def retriever(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            r = OpenSearchTraceRetriever(host="https://localhost:9200", query_language="dsl")
            r._mock_client = mock_cls.return_value
            return r

    def test_truncated_when_at_limit(self, retriever):
        docs = [_span_doc(trace_id="t1", span_id=f"s{i}") for i in range(5)]
        retriever._mock_client.search.side_effect = [_trace_buckets("t1"), _hits(docs)]
        session = retriever.get_traces("t1", max_spans=5)
        assert session.truncated is True

    def test_not_truncated_when_under_limit(self, retriever):
        docs = [_span_doc(trace_id="t1") for _ in range(3)]
        retriever._mock_client.search.side_effect = [_trace_buckets("t1"), _hits(docs)]
        session = retriever.get_traces("t1", max_spans=5)
        assert session.truncated is False


# ---------------------------------------------------------------------------
# find_evaluated_trace_ids
# ---------------------------------------------------------------------------


class TestFindEvaluatedTraceIds:
    @pytest.fixture
    def retriever(self):
        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            r = OpenSearchTraceRetriever(host="https://localhost:9200", query_language="dsl")
            r._mock_client = mock_cls.return_value
            return r

    def test_ut_ret_053_empty_input(self, retriever):
        assert retriever.find_evaluated_trace_ids([]) == set()
        retriever._mock_client.search.assert_not_called()

    def test_ut_ret_051_event_results_from_evaluation_index(self, retriever):
        retriever._mock_client.search.return_value = {
            "aggregations": {
                "by_trace": {"buckets": [{"key": "t1"}, {"key": "t2"}]},
            }
        }
        assert retriever.find_evaluated_trace_ids(["t1", "t2", "t3"]) == {"t1", "t2"}
        # One query, against the evaluation index only (no span fallback)
        assert retriever._mock_client.search.call_count == 1
        call = retriever._mock_client.search.call_args
        assert call.kwargs["index"] == "otel-v1-genai-evaluation*"
        assert call.kwargs["ignore_unavailable"] is True

    def test_only_grade_events_count(self, retriever):
        """Test case / run events in the same index are not evaluation results."""
        retriever._mock_client.search.return_value = {"aggregations": {}}
        retriever.find_evaluated_trace_ids(["t1"])
        query = retriever._mock_client.search.call_args.kwargs["body"]["query"]["bool"]
        assert {"term": {"eventName": "gen_ai.evaluation.result"}} in query["filter"]

    def test_ut_ret_027_missing_index_is_not_an_error(self, retriever):
        """ignore_unavailable / allow_no_indices make a missing index return no buckets."""
        retriever._mock_client.search.return_value = {"hits": {"hits": []}}
        assert retriever.find_evaluated_trace_ids(["t1"]) == set()
        call = retriever._mock_client.search.call_args
        assert call.kwargs["allow_no_indices"] is True
        assert call.kwargs["ignore_unavailable"] is True

    @pytest.mark.parametrize(
        "error", [ConnectionError("connection refused"), PermissionError("403"), ValueError("x")]
    )
    def test_ut_ret_031_other_errors_raise(self, retriever, error):
        """Auth / connection / mapping errors must not look like "nothing evaluated"."""
        retriever._mock_client.search.side_effect = error
        with pytest.raises(type(error)):
            retriever.find_evaluated_trace_ids(["t1", "t3"])

    def test_ut_ret_026_no_filter_counts_any_evaluator(self, retriever):
        retriever._mock_client.search.return_value = {"aggregations": {}}
        retriever.find_evaluated_trace_ids(["t1"])
        filters = retriever._mock_client.search.call_args.kwargs["body"]["query"]["bool"]["filter"]
        assert filters == [
            {"term": {"eventName": "gen_ai.evaluation.result"}},
            {"terms": {"traceId": ["t1"]}},
        ]

    def test_evaluator_filter(self, retriever):
        retriever._mock_client.search.return_value = {
            "aggregations": {"by_trace": {"buckets": [{"key": "t1"}]}}
        }
        found = retriever.find_evaluated_trace_ids(["t1", "t2"], evaluator="answer_quality_judge")
        assert found == {"t1"}
        filters = retriever._mock_client.search.call_args.kwargs["body"]["query"]["bool"]["filter"]
        assert {
            "term": {
                "attributes.opensearch.gen_ai.evaluation.evaluator.name": "answer_quality_judge"
            }
        } in filters
        assert not any("attributes.gen_ai.evaluation.name" in f.get("term", {}) for f in filters)

    def test_evaluation_name_filter(self, retriever):
        retriever._mock_client.search.return_value = {"aggregations": {}}
        retriever.find_evaluated_trace_ids(["t1"], evaluation_name="answer_quality")
        filters = retriever._mock_client.search.call_args.kwargs["body"]["query"]["bool"]["filter"]
        assert {"term": {"attributes.gen_ai.evaluation.name": "answer_quality"}} in filters
        assert not any(
            "attributes.opensearch.gen_ai.evaluation.evaluator.name" in f.get("term", {})
            for f in filters
        )

    def test_ut_ret_026_evaluator_and_evaluation_name_filters(self, retriever):
        retriever._mock_client.search.return_value = {"aggregations": {}}
        retriever.find_evaluated_trace_ids(["t1"], evaluator="judge", evaluation_name="quality")
        filters = retriever._mock_client.search.call_args.kwargs["body"]["query"]["bool"]["filter"]
        assert {"term": {"attributes.opensearch.gen_ai.evaluation.evaluator.name": "judge"}} in (
            filters
        )
        assert {"term": {"attributes.gen_ai.evaluation.name": "quality"}} in filters

    def test_none_evaluated(self, retriever):
        retriever._mock_client.search.return_value = {"aggregations": {}}
        assert retriever.find_evaluated_trace_ids(["t1", "t2"]) == set()


def test_first_event_with_messages_wins():
    doc = {
        "events": [
            {"attributes": {"gen_ai.input.messages": _msgs(("user", "first"))}},
            {
                "attributes": {
                    "gen_ai.input.messages": _msgs(("user", "second")),
                    "gen_ai.output.messages": _msgs(("assistant", "answer")),
                }
            },
        ]
    }
    inputs, outputs = retrieval_mod._extract_messages_from_doc(doc)
    assert [m.content for m in inputs] == ["first"]
    assert [m.content for m in outputs] == ["answer"]


# ---------------------------------------------------------------------------
# SigV4 auth shorthand and object form
# ---------------------------------------------------------------------------


class TestSigV4Auth:
    @pytest.fixture
    def aws_env(self, monkeypatch, tmp_path):
        # Test-only: botocore reads an empty config, not this machine's ~/.aws/config.
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_PROFILE", raising=False)
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDUNITTEST")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unit-test-secret")
        monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
        monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
        monkeypatch.delenv("AWS_REGION", raising=False)
        return monkeypatch

    def _signer(self, **kwargs):
        from opensearchpy import RequestsAWSV4SignerAuth, RequestsHttpConnection

        with unittest.mock.patch("opensearchpy.OpenSearch") as mock_cls:
            OpenSearchTraceRetriever(**kwargs)
        call = mock_cls.call_args.kwargs
        assert call["connection_class"] is RequestsHttpConnection
        assert isinstance(call["http_auth"], RequestsAWSV4SignerAuth)
        return call["http_auth"]

    @pytest.mark.parametrize(
        ("env", "region"),
        [
            ({"AWS_DEFAULT_REGION": "eu-west-1", "AWS_REGION": "us-east-1"}, "eu-west-1"),
            ({"AWS_REGION": "us-east-1"}, "us-east-1"),
        ],
    )
    def test_ut_ret_002_shorthand_resolves_region_service_and_credentials(
        self, aws_env, env, region
    ):
        for key, value in env.items():
            aws_env.setenv(key, value)
        signer = self._signer(host="https://search-x.us-east-1.es.amazonaws.com", auth="aws_sigv4")
        assert (signer.signer.region, signer.service) == (region, "es")
        assert signer.signer.credentials.access_key == "AKIDUNITTEST"

    @pytest.mark.parametrize(
        ("host", "service"),
        [
            ("https://abc.us-east-1.aoss.amazonaws.com", "aoss"),
            ("https://ABC.us-east-1.AOSS.amazonaws.com.", "aoss"),
            ("abc.us-east-1.aoss.amazonaws.com:443", "aoss"),
            ("https://search-x.us-east-1.es.amazonaws.com", "es"),
            ("https://aoss.amazonaws.com.example.org", "es"),
            ("https://abc.us-east-1.aoss-fips.amazonaws.com", "aoss"),  # FIPS endpoint
        ],
    )
    def test_ut_ret_003_service_is_inferred_from_the_host(self, host, service):
        from opensearch_genai_observability_sdk_py.retrieval import sigv4_service_for_host

        assert sigv4_service_for_host(host) == service

    def test_ut_ret_001_object_form_sets_region_service_and_credentials(self, aws_env):
        from botocore.credentials import Credentials

        from opensearch_genai_observability_sdk_py import AwsSigV4Auth

        creds = Credentials("AKIDGIVEN", "given-secret")
        signer = self._signer(
            host="https://search-x.es.amazonaws.com",
            auth=AwsSigV4Auth(region="ap-south-1", service="aoss", credentials=creds),
        )
        assert (signer.signer.region, signer.service) == ("ap-south-1", "aoss")
        assert signer.signer.credentials is creds

    def test_ut_ret_098_the_region_falls_back_to_the_botocore_config(self, aws_env, tmp_path):
        config = tmp_path / "config"
        config.write_text("[default]\nregion = eu-north-1\n")
        aws_env.setenv("AWS_CONFIG_FILE", str(config))
        signer = self._signer(host="https://search-x.es.amazonaws.com", auth="aws_sigv4")
        assert signer.signer.region == "eu-north-1"

    def test_ut_ret_098_the_profile_order_home_path_and_comments_of_the_config(
        self, aws_env, tmp_path
    ):
        (tmp_path / "config").write_text(
            "[default]\nregion = eu-north-1 # the default\n"
            "[profile first]\nregion = us-west-2 ;a note\n"
            "[profile second]\nregion = sa-east-1\n"
        )
        aws_env.setenv("HOME", str(tmp_path))
        aws_env.setenv("AWS_CONFIG_FILE", "~/config")
        aws_env.delenv("AWS_PROFILE", raising=False)
        aws_env.delenv("AWS_DEFAULT_PROFILE", raising=False)
        host = "https://search-x.es.amazonaws.com"
        assert self._signer(host=host, auth="aws_sigv4").signer.region == "eu-north-1"
        aws_env.setenv("AWS_PROFILE", "second")
        assert self._signer(host=host, auth="aws_sigv4").signer.region == "sa-east-1"
        aws_env.setenv("AWS_DEFAULT_PROFILE", "first")
        assert self._signer(host=host, auth="aws_sigv4").signer.region == "us-west-2"

    def test_ut_ret_092_a_credential_provider_error_keeps_its_own_message(self, aws_env):
        from botocore.exceptions import ProfileNotFound

        aws_env.setenv("AWS_REGION", "us-east-1")
        error = ProfileNotFound(profile="missing")
        with unittest.mock.patch("botocore.session.Session.get_credentials", side_effect=error):
            with pytest.raises(ProfileNotFound):
                OpenSearchTraceRetriever(host="https://search-x.es.amazonaws.com", auth="aws_sigv4")

    def test_ut_ret_004_missing_region(self, aws_env):
        with pytest.raises(RuntimeError) as info:
            OpenSearchTraceRetriever(auth="aws_sigv4")
        assert str(info.value) == (
            "No AWS region found. Set the region via the 'region' parameter, "
            "AWS_DEFAULT_REGION or AWS_REGION environment variable."
        )

    def test_ut_ret_005_missing_credentials(self, aws_env):
        from opensearch_genai_observability_sdk_py import AwsSigV4Auth

        aws_env.setenv("AWS_REGION", "us-east-1")
        with unittest.mock.patch("botocore.session.Session.get_credentials", return_value=None):
            with pytest.raises(RuntimeError) as info:
                OpenSearchTraceRetriever(auth=AwsSigV4Auth())
        assert str(info.value) == (
            "No AWS credentials found. Configure credentials via environment variables "
            "(AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY), ~/.aws/credentials, or an IAM role."
        )

    @pytest.mark.parametrize(
        ("auth", "message"),
        [
            ("sigv4", 'auth must be \\(username, password\\), "aws_sigv4"'),
        ],
    )
    def test_ut_ret_040_invalid_auth(self, auth, message):
        with pytest.raises(ValueError, match=message):
            OpenSearchTraceRetriever(auth=auth)

    def test_ut_ret_040_invalid_service(self, aws_env):
        from opensearch_genai_observability_sdk_py import AwsSigV4Auth

        with pytest.raises(ValueError, match='auth.service must be "es" or "aoss"; got \'s3\''):
            OpenSearchTraceRetriever(auth=AwsSigV4Auth(region="us-east-1", service="s3"))

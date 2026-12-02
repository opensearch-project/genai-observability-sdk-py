# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Retrieve GenAI trace data from OpenSearch.

Framework-agnostic: works with any agent library that emits OTel GenAI
semantic convention spans indexed by Data Prepper into ``otel-v1-apm-span-*``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal

from opensearch_genai_observability_sdk_py import _ppl
from opensearch_genai_observability_sdk_py.enrich import AGENT_ROOT_ATTRIBUTE
from opensearch_genai_observability_sdk_py.score import (
    EVAL_EVALUATOR_NAME_KEY,
    EVALUATION_EVENT_NAME,
)

if TYPE_CHECKING:
    from opensearchpy import RequestsAWSV4SignerAuth

logger = logging.getLogger(__name__)

# list_root_spans() lists a trace by its agent root: a span marked with
# derived.gen_ai.is_root (by Data Prepper, an SDK or the user) that is an agent
# operation or has no operation, for example the agent span below an HTTP
# server span, or a trace root (no parent) that is an agent operation. Data
# Prepper also marks a parentless chat span, such as a traced LLM judge's: a
# model or tool call is never an agent root.
_AI_ROOT_FIELD = f"attributes.{AGENT_ROOT_ATTRIBUTE}"
_OPERATION_FIELD = "attributes.gen_ai.operation.name"
_AGENT_OPERATIONS = ("invoke_agent", "invoke_workflow", "create_agent")
_AGENT_NAME_FIELD = "attributes.gen_ai.agent.name"
# Stamped on the agent root spans of evaluate() cases and Benchmark.case().
_TEST_RUN_FIELD = "attributes.test.suite.run.id"
_CONVERSATION_FIELD = "attributes.gen_ai.conversation.id"
_TRACE_ID_FIELD = "traceId"
_SERVICE_FIELD = "serviceName"
_PARENT_FIELD = "parentSpanId"
_START_FIELD = "startTime"
_EVENT_NAME_FIELD = "eventName"
_EVALUATOR_FIELD = f"attributes.{EVAL_EVALUATOR_NAME_KEY}"
_EVALUATION_NAME_FIELD = "attributes.gen_ai.evaluation.name"

QUERY_LANGUAGES = ("ppl", "dsl")
# Upper bound on the rows one query returns (the OpenSearch default result window).
_MAX_ROWS = 10000

_ROOT_RULE_HINT = (
    "list_root_spans() found no agent roots. A root is a span without a parent whose "
    "gen_ai.operation.name is invoke_agent, invoke_workflow or create_agent, or a span "
    "marked derived.gen_ai.is_root that is an agent operation or has no operation "
    "(not an LLM or tool call). Call "
    "mark_agent_root() in the agent's span, or trace the agent with "
    "@observe(op=Op.INVOKE_AGENT). Roots of evaluate() and Benchmark runs are left "
    "out unless exclude_test_runs=False."
)
_root_hint_logged = False

# Upper bound on the traces get_traces() collects for one conversation.
DEFAULT_MAX_CONVERSATION_TRACES = 1000


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class Message:
    """A single user or assistant message extracted from a span."""

    role: str
    content: str


@dataclass
class SpanRecord:
    """Normalised view of one OpenSearch span document."""

    trace_id: str
    span_id: str
    parent_span_id: str
    name: str
    start_time: str
    end_time: str
    operation_name: str  # invoke_agent | execute_tool | chat
    agent_name: str = ""
    model: str = ""
    input_messages: list[Message] = field(default_factory=list)
    output_messages: list[Message] = field(default_factory=list)
    tool_name: str = ""
    tool_call_arguments: str = ""
    tool_call_result: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    # Last, so positional construction of the earlier fields keeps working.
    agent_version: str = ""


@dataclass
class TraceRecord:
    """All spans sharing a single traceId."""

    trace_id: str
    spans: list[SpanRecord] = field(default_factory=list)


@dataclass
class SessionRecord:
    """All traces for a session (conversation)."""

    session_id: str
    traces: list[TraceRecord] = field(default_factory=list)
    truncated: bool = False


# ---------------------------------------------------------------------------
# Mapper: raw OpenSearch doc → SpanRecord
# ---------------------------------------------------------------------------


def _parse_messages(raw: str | list | None) -> list[Message]:
    """Parse a JSON-encoded messages string into Message objects.

    Handles the GenAI semconv ``[{"role": ..., "parts": [{"content": ...}]}]``
    format used by both span attributes and event attributes.
    """
    if not raw:
        return []
    try:
        items = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError):
        return []
    messages: list[Message] = []
    for item in items if isinstance(items, list) else [items]:
        if not isinstance(item, dict):
            continue  # not a GenAI message, for example a JSON-encoded plain string
        role = item.get("role", "unknown")
        parts = item.get("parts", [])
        text_parts = [
            p.get("content", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"
        ]
        if text_parts:
            messages.append(Message(role=role, content="\n".join(text_parts)))
    return messages


def _extract_messages_from_doc(doc: dict[str, Any]) -> tuple[list[Message], list[Message]]:
    """Extract input/output messages from a span doc, trying events first then attributes."""
    attrs = doc.get("attributes", {})
    events = doc.get("events", [])

    input_msgs: list[Message] = []
    output_msgs: list[Message] = []

    # Format 1 & 2: events (latest GenAI conventions)
    for evt in events:
        evt_attrs = evt.get("attributes", {})
        if not input_msgs and "gen_ai.input.messages" in evt_attrs:
            input_msgs = _parse_messages(evt_attrs["gen_ai.input.messages"])
        if not output_msgs and "gen_ai.output.messages" in evt_attrs:
            output_msgs = _parse_messages(evt_attrs["gen_ai.output.messages"])

    # Format 3: span attributes
    if not input_msgs:
        input_msgs = _parse_messages(attrs.get("gen_ai.input.messages"))
    if not output_msgs:
        output_msgs = _parse_messages(attrs.get("gen_ai.output.messages"))

    return input_msgs, output_msgs


def map_span_doc(doc: dict[str, Any]) -> SpanRecord:
    """Convert a raw OpenSearch span document to a SpanRecord."""
    attrs = doc.get("attributes", {})
    input_msgs, output_msgs = _extract_messages_from_doc(doc)

    return SpanRecord(
        trace_id=doc.get("traceId", ""),
        span_id=doc.get("spanId", ""),
        parent_span_id=doc.get("parentSpanId", ""),
        name=doc.get("name", ""),
        start_time=doc.get("startTime", ""),
        end_time=doc.get("endTime", ""),
        operation_name=attrs.get("gen_ai.operation.name", ""),
        agent_name=attrs.get("gen_ai.agent.name", ""),
        agent_version=str(attrs.get("gen_ai.agent.version", "") or ""),
        model=attrs.get("gen_ai.request.model", "") or attrs.get("gen_ai.response.model", ""),
        input_messages=input_msgs,
        output_messages=output_msgs,
        tool_name=attrs.get("gen_ai.tool.name", ""),
        tool_call_arguments=attrs.get("gen_ai.tool.call.arguments", ""),
        tool_call_result=attrs.get("gen_ai.tool.call.result", ""),
        input_tokens=attrs.get("gen_ai.usage.input_tokens", 0) or 0,
        output_tokens=attrs.get("gen_ai.usage.output_tokens", 0) or 0,
        raw=doc,
    )


def _agent_root_query() -> dict[str, Any]:
    """Marked agent operation or marked span without one, or a parentless agent operation."""
    return {
        "bool": {
            "should": [
                {
                    "bool": {
                        "filter": [{"term": {_AI_ROOT_FIELD: True}}],
                        "should": [
                            {"terms": {_OPERATION_FIELD: list(_AGENT_OPERATIONS)}},
                            {"bool": {"must_not": [{"exists": {"field": _OPERATION_FIELD}}]}},
                        ],
                        "minimum_should_match": 1,
                    }
                },
                {
                    "bool": {
                        "filter": [
                            {"term": {_PARENT_FIELD: ""}},
                            {"terms": {_OPERATION_FIELD: list(_AGENT_OPERATIONS)}},
                        ]
                    }
                },
            ],
            "minimum_should_match": 1,
        }
    }


def _names(value: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """One name or a list of names, without blanks or duplicates, in order."""
    if value is None:
        return []
    items = [value] if isinstance(value, str) else list(value)
    return [n for n in dict.fromkeys(str(i) for i in items) if n.strip()]


def _root_filters(
    services: list[str], agent_names: list[str], exclude_test_runs: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(filter, must_not)`` clauses of list_root_spans() other than the root rule."""
    filters: list[dict[str, Any]] = [_agent_root_query()]
    if services:
        filters.append({"terms": {_SERVICE_FIELD: services}})
    if agent_names:
        filters.append({"terms": {_AGENT_NAME_FIELD: agent_names}})
    must_not = [{"exists": {"field": _TEST_RUN_FIELD}}] if exclude_test_runs else []
    return filters, must_not


def _ppl_root_condition(missing: frozenset[str]) -> str | None:
    """The agent root rule as a PPL condition, without the fields not mapped yet.

    ``None`` when neither branch can match (no marker and no operation name).
    """
    op = _ppl.field(_OPERATION_FIELD)
    branches = []
    if _AI_ROOT_FIELD not in missing:
        marked = f"{_ppl.field(_AI_ROOT_FIELD)} = true"
        if _OPERATION_FIELD not in missing:
            agent_op = f"isnull({op}) or {op} in {_ppl.quote_list(_AGENT_OPERATIONS)}"
            marked = f"{marked} and ({agent_op})"
        branches.append(f"({marked})")
    if _OPERATION_FIELD not in missing:
        branches.append(
            f"({_ppl.field(_PARENT_FIELD)} = '' and {op} in {_ppl.quote_list(_AGENT_OPERATIONS)})"
        )
    if not branches:
        return None
    return "(" + " or ".join(branches) + ")"


def _utc(value: datetime) -> datetime:
    """``value`` in UTC; a naive datetime is taken as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _ppl_time(value: datetime) -> str:
    """A UTC timestamp literal PPL compares with a date field."""
    return _ppl.quote(_utc(value).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])


def _log_root_hint_once() -> None:
    global _root_hint_logged
    if not _root_hint_logged:
        _root_hint_logged = True
        logger.info(_ROOT_RULE_HINT)


# ---------------------------------------------------------------------------
# OpenSearch client wrapper
# ---------------------------------------------------------------------------


_DEFAULT_HOST = "https://localhost:9200"

# Client arguments that OpenSearchTraceRetriever sets from its own parameters.
_RESERVED_CLIENT_OPTIONS = frozenset(
    {
        "hosts",
        "use_ssl",
        "verify_certs",
        "http_auth",
        "connection_class",
        "timeout",
        "max_retries",
        "retry_on_timeout",
    }
)


class OpenSearchTraceRetriever:
    """Query OpenSearch for GenAI trace spans and return SessionRecords.

    Args:
        host: OpenSearch endpoint (e.g. ``https://localhost:9200``).
        index: Index pattern for span data.
        evaluation_index: Index pattern for evaluation results
            (``gen_ai.evaluation.result`` events routed by Data Prepper).
        auth: Authentication: either a ``(username, password)`` tuple for
            basic auth, or a ``RequestsAWSV4SignerAuth`` instance for SigV4.
        verify_certs: Whether to verify TLS certificates.
        timeout: Seconds to wait for each request (opensearch-py's ``timeout``).
            ``None`` keeps the opensearch-py default, 10 seconds. Raise it for a
            backend that can be slow to answer, such as an OpenSearch Serverless
            collection that is scaling up.
        max_retries: Retries per request on a connection error, and on a timeout
            when ``retry_on_timeout`` is ``True``. ``None`` keeps the
            opensearch-py default, 3.
        retry_on_timeout: Whether a timed-out request is retried. ``None`` keeps
            the opensearch-py default, ``False``.
        client_options: Other keyword arguments for ``opensearchpy.OpenSearch``,
            for example ``{"pool_maxsize": 20}``. ``hosts``, ``use_ssl``,
            ``verify_certs``, ``http_auth``, ``connection_class``, ``timeout``,
            ``max_retries`` and ``retry_on_timeout`` are set by the arguments
            above and cannot be given here.
        client: An ``opensearchpy.OpenSearch`` client to use as is, for full
            control. When given, ``host``, ``auth``, ``verify_certs`` and the
            other client arguments cannot be set: configure them on the client.
        query_language: How spans, traces, sessions and evaluation results
            are read: ``"ppl"`` (default) uses PPL (``POST /_plugins/_ppl``),
            the query language of the OpenSearch Dashboards Evaluations pages,
            which also works on backends that read trace data through PPL
            only. ``"dsl"`` uses the ``_search`` API, for clusters without
            the SQL plugin. Both return the same records. A filter on a field
            that no document has yet matches nothing in both.

    Raises:
        ValueError: ``query_language`` is not ``"ppl"`` or ``"dsl"``, or a
            client option is invalid.

    With ``"ppl"``, a read on a cluster without the SQL plugin (which serves
    ``/_plugins/_ppl``) raises ``RuntimeError`` naming
    ``query_language="dsl"``.
    """

    def __init__(
        self,
        host: str = _DEFAULT_HOST,
        index: str = "otel-v1-apm-span-*",
        evaluation_index: str = "otel-v1-genai-evaluation*",
        auth: tuple[str, str] | RequestsAWSV4SignerAuth | None = None,
        verify_certs: bool = True,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        retry_on_timeout: bool | None = None,
        client_options: dict[str, Any] | None = None,
        client: Any = None,
        query_language: Literal["ppl", "dsl"] = "ppl",
    ):
        if query_language not in QUERY_LANGUAGES:
            raise ValueError(
                f"query_language must be one of {', '.join(QUERY_LANGUAGES)}; "
                f"got {query_language!r}"
            )
        self._index = index
        self._evaluation_index = evaluation_index
        self._query_language = query_language
        if client is not None:
            configured = {
                "host": host != _DEFAULT_HOST,
                "auth": auth is not None,
                "verify_certs": verify_certs is not True,
                "timeout": timeout is not None,
                "max_retries": max_retries is not None,
                "retry_on_timeout": retry_on_timeout is not None,
                "client_options": client_options is not None,
            }
            conflicts = [name for name, is_set in configured.items() if is_set]
            if conflicts:
                raise ValueError(
                    "OpenSearchTraceRetriever(client=...) uses the client as is; "
                    f"set {', '.join(conflicts)} on the client instead"
                )
            self._client = client
            return

        try:
            from opensearchpy import OpenSearch
        except ImportError as e:
            raise ImportError(
                "opensearch-py is required for retrieval. "
                "Install with: pip install opensearch-genai-observability-sdk-py[opensearch]"
            ) from e

        if timeout is not None and timeout <= 0:
            raise ValueError(f"timeout must be greater than 0, got {timeout}")
        if max_retries is not None and max_retries < 0:
            raise ValueError(f"max_retries must be 0 or more, got {max_retries}")
        reserved = sorted(set(client_options or {}) & _RESERVED_CLIENT_OPTIONS)
        if reserved:
            raise ValueError(
                f"client_options cannot set {', '.join(reserved)}; use the "
                "OpenSearchTraceRetriever argument of the same purpose instead"
            )

        kwargs: dict[str, Any] = dict(client_options or {})
        kwargs.update(
            hosts=[host],
            use_ssl=host.startswith("https"),
            verify_certs=verify_certs,
        )
        if auth:
            kwargs["http_auth"] = auth
            # SigV4 auth requires the requests-based connection class.
            if not isinstance(auth, tuple):
                kwargs["connection_class"] = self._get_requests_connection()
        if timeout is not None:
            kwargs["timeout"] = timeout
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        if retry_on_timeout is not None:
            kwargs["retry_on_timeout"] = retry_on_timeout

        self._client = OpenSearch(**kwargs)

    @property
    def query_language(self) -> str:
        """``"ppl"`` or ``"dsl"``: how this retriever reads."""
        return self._query_language

    @staticmethod
    def _get_requests_connection() -> Any:
        from opensearchpy import RequestsHttpConnection

        return RequestsHttpConnection

    def get_traces(
        self,
        identifier: str,
        max_spans: int = 10000,
        *,
        max_traces: int = DEFAULT_MAX_CONVERSATION_TRACES,
    ) -> SessionRecord:
        """Retrieve all spans of a conversation's traces, or of one trace.

        Looks up the traces whose spans carry ``gen_ai.conversation.id`` =
        *identifier* (earliest first), then fetches every span of those
        traces, so each ``TraceRecord`` holds the whole trace (model calls,
        tools, and the agent span) exactly as ``get_traces(trace_id)`` does.
        If no span has that conversation id, *identifier* is treated as a
        ``traceId``.

        Args:
            identifier: A conversation/session ID or a trace ID.
            max_spans: Maximum spans to fetch, over all traces.
            max_traces: Maximum traces to collect for a conversation (the
                earliest ones).

        ``SessionRecord.truncated`` is ``True`` when either limit was reached.
        """
        trace_ids, more_traces = self._conversation_trace_ids(identifier, max_traces)
        if trace_ids:
            docs = self._query_by_trace_ids(trace_ids, max_spans)
        else:
            docs = self._query_by_trace_id(identifier, max_spans)
        if not docs:
            return SessionRecord(session_id=identifier)

        session = self._build_session(identifier, docs)
        session.truncated = more_traces or len(docs) >= max_spans
        return session

    def list_root_spans(
        self,
        *,
        services: list[str] | None = None,
        since: datetime | None = None,
        max_results: int = 50,
        agent_name: str | list[str] | None = None,
        exclude_test_runs: bool = True,
    ) -> list[SpanRecord]:
        """List the agent roots of recent traces, newest first, one per trace.

        A span is an agent root when it is marked with
        ``derived.gen_ai.is_root`` (by Data Prepper, ``mark_agent_root()`` or
        the user) and its ``gen_ai.operation.name`` is an agent operation
        (``invoke_agent``, ``invoke_workflow`` or ``create_agent``) or unset,
        or when it has no parent and is an agent operation. A model or tool
        call, such as a traced LLM judge's own parentless ``chat`` span, is
        not listed, even when Data Prepper marks it. For an agent behind an HTTP handler this
        returns the marked agent span (with its messages and agent name), not
        the HTTP server span.

        Each trace is listed once: by its parentless agent root when it has
        one, else by its earliest marked span (for example when the agents
        of several services in one trace are marked). Traces are picked by
        their newest matching span since *since*; the returned root may have
        started earlier.

        Every filter runs on the server, before ``max_results`` is applied,
        so a page is never filled with roots that the filters would drop.

        When nothing matches, one INFO line per process names this rule.
        Indices where the marker is not mapped yet (no marked span so far)
        are fine: the marker condition matches nothing there.

        Args:
            services: Only return traces from these service names.
            since: Only return traces with an agent root started after this
                time. Defaults to 15 minutes ago. A naive datetime is UTC.
            max_results: Maximum number of traces (root spans) to return.
            agent_name: Only return roots of this agent, or of these agents
                (``gen_ai.agent.name`` of the root span).
            exclude_test_runs: Leave out roots that carry
                ``test.suite.run.id``: the agent runs of ``evaluate()`` cases
                and ``Benchmark.case()``. Default ``True``, so an online
                evaluation judges real traffic only. Pass ``False`` to list
                them too.
        """
        if max_results <= 0:
            return []
        if since is None:
            since = datetime.now(timezone.utc) - timedelta(minutes=15)
        service_names = _names(services)
        agent_names = _names(agent_name)
        limit = min(max_results, _MAX_ROWS)
        if self._query_language == "ppl":
            docs = self._ppl_root_docs(since, limit, service_names, agent_names, exclude_test_runs)
        else:
            docs = self._dsl_root_docs(since, limit, service_names, agent_names, exclude_test_runs)
        if not docs:
            _log_root_hint_once()
        return [map_span_doc(d) for d in docs]

    def _dsl_root_docs(
        self,
        since: datetime,
        limit: int,
        services: list[str],
        agent_names: list[str],
        exclude_test_runs: bool,
    ) -> list[dict]:
        since_iso = _utc(since).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        filters, must_not = _root_filters(services, agent_names, exclude_test_runs)

        # 1. Up to `limit` distinct traces with an agent root since `since`.
        traces_body = {
            "size": limit,
            "_source": [_TRACE_ID_FIELD],
            "sort": [{_START_FIELD: "desc"}],
            "collapse": {"field": _TRACE_ID_FIELD},
            "query": {
                "bool": {
                    "filter": [*filters, {"range": {_START_FIELD: {"gte": since_iso}}}],
                    "must_not": must_not,
                }
            },
        }
        found = (d.get(_TRACE_ID_FIELD) for d in self._search(traces_body))
        trace_ids = [t for t in dict.fromkeys(found) if t]
        if not trace_ids:
            return []

        # 2. The root of each of those traces, at any time: the parentless
        # agent root (scores 1) first, else the earliest marked span.
        roots_body = {
            "size": len(trace_ids),
            "sort": [{"_score": "desc"}, {_START_FIELD: "asc"}],
            "collapse": {"field": _TRACE_ID_FIELD},
            "query": {
                "bool": {
                    "filter": [*filters, {"terms": {_TRACE_ID_FIELD: trace_ids}}],
                    "must_not": must_not,
                    "should": [{"constant_score": {"filter": {"term": {_PARENT_FIELD: ""}}}}],
                }
            },
        }
        by_trace = {d.get(_TRACE_ID_FIELD): d for d in self._search(roots_body)}
        return [by_trace[t] for t in trace_ids if t in by_trace]

    def _ppl_root_conditions(
        self,
        missing: frozenset[str],
        services: list[str],
        agent_names: list[str],
        exclude_test_runs: bool,
    ) -> list[str] | None:
        """The PPL ``where`` conditions of list_root_spans(); ``None`` if nothing can match."""
        root = _ppl_root_condition(missing)
        if root is None:
            return None
        conditions = [root]
        if services:
            if _SERVICE_FIELD in missing:
                return None
            conditions.append(f"{_ppl.field(_SERVICE_FIELD)} in {_ppl.quote_list(services)}")
        if agent_names:
            if _AGENT_NAME_FIELD in missing:
                return None
            conditions.append(f"{_ppl.field(_AGENT_NAME_FIELD)} in {_ppl.quote_list(agent_names)}")
        if exclude_test_runs and _TEST_RUN_FIELD not in missing:
            conditions.append(f"isnull({_ppl.field(_TEST_RUN_FIELD)})")
        return conditions

    def _ppl_root_docs(
        self,
        since: datetime,
        limit: int,
        services: list[str],
        agent_names: list[str],
        exclude_test_runs: bool,
    ) -> list[dict]:
        optional = (
            _AI_ROOT_FIELD,
            _OPERATION_FIELD,
            _SERVICE_FIELD,
            _AGENT_NAME_FIELD,
            _TEST_RUN_FIELD,
        )

        # 1. Up to `limit` distinct traces with an agent root since `since`, by
        # their newest root. PPL aggregates timestamps to the millisecond: when
        # the page is full, every trace tied with the last one at that
        # millisecond is fetched too, ordered to the nanosecond below, and the
        # page is cut to `limit` again.
        def traces_query(cutoff: str | None) -> Callable[[frozenset[str]], str | None]:
            def build(missing: frozenset[str]) -> str | None:
                conditions = self._ppl_root_conditions(
                    missing, services, agent_names, exclude_test_runs
                )
                if conditions is None:
                    return None
                conditions.append(f"{_ppl.field(_START_FIELD)} >= {_ppl_time(since)}")
                tail = f" | where latest >= {_ppl.quote(cutoff)}" if cutoff else ""
                return (
                    f"{_ppl.source(self._index)} | where {' and '.join(conditions)}"
                    f" | stats max({_ppl.field(_START_FIELD)}) as latest by {_TRACE_ID_FIELD}"
                    f"{tail} | sort - latest | head {_MAX_ROWS if cutoff else limit}"
                )

            return build

        learned: set[str] = set()
        rows = self._ppl_rows(traces_query(None), optional, learned=learned)
        if len(rows) >= limit and rows[-1].get("latest"):
            rows = self._ppl_rows(traces_query(str(rows[-1]["latest"])), optional, learned=learned)
        found = (r.get(_TRACE_ID_FIELD) for r in rows)
        trace_ids = [t for t in dict.fromkeys(found) if t]
        if not trace_ids:
            return []

        # 2. The matching spans of those traces, at any time; the root of
        # each is its parentless agent root, else its earliest marked span.
        def roots_query(missing: frozenset[str]) -> str | None:
            conditions = self._ppl_root_conditions(
                missing, services, agent_names, exclude_test_runs
            )
            if conditions is None:
                return None
            conditions.append(f"{_TRACE_ID_FIELD} in {_ppl.quote_list(trace_ids)}")
            return (
                f"{_ppl.source(self._index)} | where {' and '.join(conditions)}"
                f" | sort {_ppl.field(_START_FIELD)} | head {_MAX_ROWS}"
            )

        by_trace: dict[str, dict] = {}
        newest: dict[str, str] = {}
        for doc in map(_ppl.to_document, self._ppl_rows(roots_query, optional, learned=learned)):
            tid = doc.get(_TRACE_ID_FIELD, "")
            newest[tid] = max(newest.get(tid, ""), _ppl.time_key(doc.get(_START_FIELD)))
            current = by_trace.get(tid)
            # Rows come earliest first: keep the first, unless a parentless one follows.
            if current is None or (current.get(_PARENT_FIELD) and not doc.get(_PARENT_FIELD)):
                by_trace[tid] = doc
        # PPL aggregates timestamps to the millisecond: order the traces by
        # their newest matching span to the nanosecond, as DSL does.
        found_ids = [t for t in trace_ids if t in by_trace]
        found_ids.sort(key=lambda t: newest[t], reverse=True)
        return [by_trace[t] for t in found_ids[:limit]]

    def find_evaluated_trace_ids(
        self,
        trace_ids: list[str],
        *,
        evaluator: str | None = None,
        evaluation_name: str | None = None,
    ) -> set[str]:
        """Return the subset of trace_ids that already have an evaluation result.

        Looks for ``gen_ai.evaluation.result`` events in the evaluation index,
        matched on ``traceId``. Test case and run events in the same index are
        not evaluation results and are ignored. A missing evaluation index means
        nothing is evaluated yet and returns an empty set.

        Without a filter, a result from any evaluator counts. Pass *evaluator*
        and/or *evaluation_name* so a job skips only the traces it scored
        itself, not those another evaluator scored.

        Args:
            trace_ids: The traces to check.
            evaluator: Only count results of this evaluator
                (``opensearch.gen_ai.evaluation.evaluator.name``, the
                ``evaluator=`` of ``score()``).
            evaluation_name: Only count results with this name
                (``gen_ai.evaluation.name``, the ``name`` of ``score()``).

        Raises:
            Exception: Any other search error (connection, auth, mapping) from
                the OpenSearch client. It is not turned into an empty set, so
                a failed lookup never looks like "nothing evaluated" and
                callers do not re-run judges and write duplicate results.
        """
        if not trace_ids:
            return set()
        if self._query_language == "ppl":
            return self._ppl_evaluated_trace_ids(trace_ids, evaluator, evaluation_name)
        filters: list[dict] = [
            {"term": {"eventName": EVALUATION_EVENT_NAME}},
            {"terms": {"traceId": trace_ids}},
        ]
        if evaluator:
            filters.append({"term": {f"attributes.{EVAL_EVALUATOR_NAME_KEY}": evaluator}})
        if evaluation_name:
            filters.append({"term": {"attributes.gen_ai.evaluation.name": evaluation_name}})
        body = {
            "size": 0,
            "query": {"bool": {"filter": filters}},
            "aggs": {
                "by_trace": {"terms": {"field": "traceId", "size": len(trace_ids)}},
            },
        }
        # A missing index (or pattern with no match) returns no hits instead of an error.
        resp = self._client.search(
            index=self._evaluation_index,
            body=body,
            ignore_unavailable=True,
            allow_no_indices=True,
        )
        aggs = resp.get("aggregations", {})
        wanted = set(trace_ids)
        found = {b["key"] for b in aggs.get("by_trace", {}).get("buckets", [])}
        return found & wanted

    def _ppl_evaluated_trace_ids(
        self, trace_ids: list[str], evaluator: str | None, evaluation_name: str | None
    ) -> set[str]:
        def query(missing: frozenset[str]) -> str | None:
            filters = [(_EVENT_NAME_FIELD, EVALUATION_EVENT_NAME)]
            if evaluator:
                filters.append((_EVALUATOR_FIELD, evaluator))
            if evaluation_name:
                filters.append((_EVALUATION_NAME_FIELD, evaluation_name))
            if _TRACE_ID_FIELD in missing or any(name in missing for name, _ in filters):
                return None  # no result has the field yet
            conditions = [f"{_ppl.field(name)} = {_ppl.quote(value)}" for name, value in filters]
            conditions.append(f"{_TRACE_ID_FIELD} in {_ppl.quote_list(trace_ids)}")
            return (
                f"{_ppl.source(self._evaluation_index)} | where {' and '.join(conditions)}"
                f" | stats count() as results by {_TRACE_ID_FIELD} | head {len(trace_ids)}"
            )

        optional = (_TRACE_ID_FIELD, _EVENT_NAME_FIELD, _EVALUATOR_FIELD, _EVALUATION_NAME_FIELD)
        rows = self._ppl_rows(query, optional, missing_index_ok=True)
        return {str(r.get(_TRACE_ID_FIELD)) for r in rows} & set(trace_ids)

    # --- queries ---

    def _conversation_trace_ids(
        self, conversation_id: str, max_traces: int
    ) -> tuple[list[str], bool]:
        """Trace ids with a span carrying the conversation id, earliest first.

        Returns the ids and whether more traces exist than *max_traces*.
        """
        if self._query_language == "ppl":
            if max_traces <= 0:
                return [], False

            def query(missing: frozenset[str]) -> str | None:
                if _CONVERSATION_FIELD in missing:
                    return None  # no span has a conversation id yet
                return (
                    f"{_ppl.source(self._index)}"
                    f" | where {_ppl.field(_CONVERSATION_FIELD)} = {_ppl.quote(conversation_id)}"
                    f" | stats min({_ppl.field(_START_FIELD)}) as first_start by {_TRACE_ID_FIELD}"
                    f" | sort first_start | head {min(max_traces, _MAX_ROWS - 1) + 1}"
                )

            rows = self._ppl_rows(query, (_CONVERSATION_FIELD,))
            ids = [r[_TRACE_ID_FIELD] for r in rows if r.get(_TRACE_ID_FIELD)]
            return ids[:max_traces], len(ids) > max_traces
        body = {
            "size": 0,
            "query": {"term": {_CONVERSATION_FIELD: conversation_id}},
            "aggs": {
                "by_trace": {
                    "terms": {
                        "field": "traceId",
                        "size": max_traces,
                        "order": {"first_start": "asc"},
                    },
                    "aggs": {"first_start": {"min": {"field": "startTime"}}},
                },
            },
        }
        resp = self._client.search(index=self._index, body=body)
        agg = resp.get("aggregations", {}).get("by_trace", {})
        ids = [b["key"] for b in agg.get("buckets", [])]
        return ids, bool(agg.get("sum_other_doc_count", 0))

    def _query_by_trace_ids(self, trace_ids: list[str], size: int) -> list[dict]:
        if self._query_language == "ppl":
            return self._ppl_spans(f"{_TRACE_ID_FIELD} in {_ppl.quote_list(trace_ids)}", size)
        body = {
            "size": size,
            "query": {"terms": {"traceId": trace_ids}},
            "sort": [{"startTime": "asc"}],
        }
        return self._search(body)

    def _query_by_trace_id(self, trace_id: str, size: int) -> list[dict]:
        if self._query_language == "ppl":
            return self._ppl_spans(f"{_TRACE_ID_FIELD} = {_ppl.quote(trace_id)}", size)
        body = {
            "size": size,
            "query": {"term": {"traceId": trace_id}},
            "sort": [{"startTime": "asc"}],
        }
        return self._search(body)

    def _search(self, body: dict) -> list[dict]:
        resp = self._client.search(index=self._index, body=body)
        return [hit["_source"] for hit in resp.get("hits", {}).get("hits", [])]

    def _ppl_spans(self, condition: str, size: int) -> list[dict]:
        """Spans matching a PPL condition, earliest first, as span documents."""
        if size <= 0:
            return []
        query = (
            f"{_ppl.source(self._index)} | where {condition}"
            f" | sort {_ppl.field(_START_FIELD)} | head {min(size, _MAX_ROWS)}"
        )
        return [_ppl.to_document(r) for r in self._ppl_rows(lambda _missing: query, ())]

    def _ppl_rows(
        self,
        build: Callable[[frozenset[str]], str | None],
        optional_fields: tuple[str, ...],
        *,
        missing_index_ok: bool = False,
        learned: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run the PPL query ``build(missing)`` and return its rows.

        ``build`` gets the optional fields known not to be mapped and returns
        the query, or ``None`` when nothing can match without them. When
        OpenSearch answers that one of *optional_fields* is not mapped, the
        query is built again without it. With *missing_index_ok*, an index
        that does not exist yet returns no rows. Any other error is raised.
        *learned* holds the fields already known not to be mapped, and gets
        the ones found here, so a later query of the same call skips them.
        """
        from opensearchpy.exceptions import TransportError

        missing: frozenset[str] = frozenset(learned or ())
        while True:
            query = build(missing)
            if query is None:
                return []
            try:
                resp = self._client.transport.perform_request(
                    "POST", _ppl.PPL_PATH, body={"query": query}
                )
            except TransportError as e:
                body = e.info if e.info is not None else e.error
                name = _ppl.missing_field(body)
                if name in optional_fields and name not in missing:
                    missing = missing | {name}
                    if learned is not None:
                        learned.add(name)
                    continue
                if missing_index_ok and _ppl.is_index_not_found(body):
                    return []
                if _ppl.is_ppl_unavailable(body):
                    raise RuntimeError(
                        "OpenSearchTraceRetriever reads with PPL by default, but this "
                        f"cluster does not serve POST {_ppl.PPL_PATH} (the SQL plugin is "
                        "not installed or not enabled). Install the SQL plugin, or pass "
                        'query_language="dsl" to read with the _search API.'
                    ) from e
                raise
            return _ppl.rows(resp)

    # --- assembly ---

    @staticmethod
    def _build_session(session_id: str, docs: list[dict]) -> SessionRecord:
        traces_by_id: dict[str, TraceRecord] = {}
        for doc in docs:
            span = map_span_doc(doc)
            tid = span.trace_id
            if tid not in traces_by_id:
                traces_by_id[tid] = TraceRecord(trace_id=tid)
            traces_by_id[tid].spans.append(span)

        return SessionRecord(
            session_id=session_id,
            traces=list(traces_by_id.values()),
        )

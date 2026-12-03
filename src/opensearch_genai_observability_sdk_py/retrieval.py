# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Retrieve GenAI trace data from OpenSearch.

Framework-agnostic: works with any agent library that emits OTel GenAI
semantic convention spans indexed by Data Prepper into ``otel-v1-apm-span-*``.
"""

from __future__ import annotations

import base64
import binascii
import functools
import hashlib
import json
import logging
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from opensearch_genai_observability_sdk_py import _ppl
from opensearch_genai_observability_sdk_py import _span_query as _sq
from opensearch_genai_observability_sdk_py._internal import config_region, first_warnings
from opensearch_genai_observability_sdk_py._span_query import (
    ListSpansFilters,
    Range,
    RootSpanFilters,
    SortOrder,
    SpanFilters,
    SpanQuery,
    TimeField,
)
from opensearch_genai_observability_sdk_py.enrich import AGENT_ROOT_ATTRIBUTE
from opensearch_genai_observability_sdk_py.score import (
    EVAL_EVALUATOR_NAME_KEY,
    EVALUATION_EVENT_NAME,
)

if TYPE_CHECKING:
    from opensearchpy import RequestsAWSV4SignerAuth
    from typing_extensions import Unpack

logger = logging.getLogger(__name__)

# list_root_spans() lists a trace by its agent root: a span marked with
# derived.gen_ai.is_root (by Data Prepper, an SDK or the user) that is an agent
# operation or has no operation, for example the agent span below an HTTP
# server span, or a trace root (no parent) that is an agent operation. Data
# Prepper also marks a parentless chat span, such as a traced LLM judge's: a
# model or tool call is never an agent root.
_AI_ROOT_FIELD = f"attributes.{AGENT_ROOT_ATTRIBUTE}"
_OPERATION_FIELD = _sq.OPERATION_FIELD
_AGENT_OPERATIONS = ("invoke_agent", "invoke_workflow", "create_agent")
_AGENT_NAME_FIELD = _sq.AGENT_NAME_FIELD
# Stamped on the agent root spans of evaluate() cases and Benchmark.case().
_TEST_RUN_FIELD = _sq.TEST_RUN_FIELD
# The conversation id, and the attribute names older SDK versions wrote, also looked up.
_CONVERSATION_FIELDS = _sq.CONVERSATION_FIELDS
_TRACE_ID_FIELD = _sq.TRACE_ID_FIELD
_SPAN_ID_FIELD = _sq.SPAN_ID_FIELD
_SERVICE_FIELD = _sq.SERVICE_FIELD
_PARENT_FIELD = _sq.PARENT_FIELD
_START_FIELD = _sq.START_FIELD
_NO_RANGE = _sq.NO_RANGE
# list_spans() takes every shared filter but the session id.
_NO_SESSION_FILTER = frozenset({"session_id"})
_EVENT_NAME_FIELD = "eventName"
_EVALUATOR_FIELD = f"attributes.{EVAL_EVALUATOR_NAME_KEY}"
_EVALUATION_NAME_FIELD = "attributes.gen_ai.evaluation.name"

QUERY_LANGUAGES = ("ppl", "dsl")
# Ceiling on what one call returns: spans of get_traces(), traces of a
# conversation, roots of list_root_spans(). Larger limits are cut to it.
_MAX_ROWS = 10000
# The most session values a PPL session read takes per trace (DSL takes the first one only).
_MAX_SESSIONS_PER_TRACE = 100
# The session value column of a PPL session aggregation.
_PPL_SESSION = "sdk_session"
# Rows per request (``page_size=``): every read pages, keyset on
# (startTime, traceId, spanId), with search_after (DSL) or where (PPL).
DEFAULT_PAGE_SIZE = 1000


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _limit(name: str, value: Any) -> int:
    """A limit argument: a positive integer, cut to ``_MAX_ROWS`` (same rule as TypeScript)."""
    if not _is_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")
    return min(int(value), _MAX_ROWS)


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
    #: ``True`` when ``max_spans`` cut this trace's spans. In list_traces() it is
    #: the last trace returned: the traces after it were not read.
    truncated: bool = False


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
    format used by both span attributes and event attributes, one message
    object instead of a list, and plain ``{"role": ..., "content": "..."}``
    messages. Items that are not objects, and messages without text, are
    skipped.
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
        role = item.get("role") or "unknown"
        parts = item.get("parts") or []
        text_parts = [
            p.get("content", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"
        ]
        if text_parts:
            messages.append(Message(role=role, content="\n".join(text_parts)))
        elif isinstance(item.get("content"), str) and item["content"]:
            # Plain content, as some instrumentations write it.
            messages.append(Message(role=role, content=item["content"]))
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


def _field_of(doc: dict[str, Any], name: str) -> str:
    """A span id or time field (Data Prepper's camelCase name), as text."""
    value = doc.get(name)
    return "" if value is None else str(value)


def _parent_of(doc: dict[str, Any]) -> str:
    return _field_of(doc, "parentSpanId")


def map_span_doc(doc: dict[str, Any]) -> SpanRecord:
    """Convert a raw OpenSearch span document to a SpanRecord.

    Ids and times are read from the Data Prepper names (``traceId``,
    ``spanId``, ``parentSpanId``, ``startTime``, ``endTime``), the fields
    every read queries.
    """
    attrs = doc.get("attributes", {})
    input_msgs, output_msgs = _extract_messages_from_doc(doc)

    return SpanRecord(
        trace_id=_field_of(doc, "traceId"),
        span_id=_field_of(doc, "spanId"),
        parent_span_id=_parent_of(doc),
        name=doc.get("name", ""),
        start_time=_field_of(doc, "startTime"),
        end_time=_field_of(doc, "endTime"),
        operation_name=attrs.get("gen_ai.operation.name", ""),
        agent_name=attrs.get("gen_ai.agent.name", ""),
        agent_version=str(attrs.get("gen_ai.agent.version", "") or ""),
        # The model that answered wins over the one requested.
        model=attrs.get("gen_ai.response.model", "") or attrs.get("gen_ai.request.model", ""),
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


def _sort_value_time(value: Any) -> str:
    """The ISO time of a DSL sort value of a time field: epoch milliseconds (date) or
    nanoseconds (date_nanos); text is returned as it is."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return "" if value is None else str(value)
    nanos = int(value) if abs(value) >= 10**15 else int(value) * 1_000_000
    seconds, fraction = divmod(nanos, 10**9)
    stamp = datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    return f"{stamp}.{fraction:09d}Z"


def _in_range(doc: dict[str, Any], range_: Range) -> bool:
    """Whether a span document's time field (``range_.field``) is in the range."""
    if not range_.bounded:
        return True
    value = doc.get(range_.field)
    if value is None:
        return False
    key = _ppl.time_key(value)
    if range_.from_time is not None and key < _ppl.time_key(_sq.iso(range_.from_time)):
        return False
    return range_.to_time is None or key < _ppl.time_key(_sq.iso(range_.to_time))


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
    if _OPERATION_FIELD not in missing and _PARENT_FIELD not in missing:
        branches.append(
            f"({_ppl.field(_PARENT_FIELD)} = '' and {op} in {_ppl.quote_list(_AGENT_OPERATIONS)})"
        )
    if not branches:
        return None
    return "(" + " or ".join(branches) + ")"


def _keyset_after(keys: list[tuple[str, bool]], last: dict[str, Any]) -> str:
    """PPL condition for rows after *last* in the order of *keys* (``(column, descending)``)."""
    (name, desc), rest = keys[0], keys[1:]
    value = _ppl.quote(last[name])
    beyond = f"{_ppl.field(name)} {'<' if desc else '>'} {value}"
    if not rest:
        return f"({beyond})"
    return f"({beyond} or ({_ppl.field(name)} = {value} and {_keyset_after(rest, last)}))"


@dataclass
class TracePage:
    """One page of page_traces(): the traces, and the cursor of the next page
    (``None`` on the last page)."""

    traces: list[TraceRecord]
    next_cursor: str | None = None


@dataclass
class SessionPage:
    """One page of page_sessions(): the sessions, and the cursor of the next page
    (``None`` on the last page)."""

    sessions: list[SessionRecord]
    next_cursor: str | None = None


_CURSOR_MISMATCH = "cursor does not match this query; start without a cursor"
_CURSOR_INVALID = "cursor is not a valid page cursor: pass the next_cursor of a previous page"
# The most candidate traces one page read aggregates (DSL: one terms bucket each).
_MAX_PAGED_TRACES = 10000
_TOO_MANY_SESSION_TRACES = (
    f"the time range holds more than {_MAX_PAGED_TRACES} matching traces: narrow the time"
    " range or add filters"
)
_TOO_MANY_TRACES = (
    f"the time range holds more than {_MAX_PAGED_TRACES} matching traces: narrow the time"
    " range or add filters (or read with query_language='ppl')"
)
# The aggregated key column of a PPL candidate read.
_PPL_KEY = "sdk_key"
# The start time as text, the keyset column of a PPL whole-trace read.
_PPL_PAGE_KEY = "sdk_page_key"


# Ids per request (DSL terms, PPL in lists).
_ID_CHUNK = 1000


def _chunks(ids: list[str]) -> list[list[str]]:
    """*ids* in chunks of ``_ID_CHUNK``."""
    return [ids[i : i + _ID_CHUNK] for i in range(0, len(ids), _ID_CHUNK)]


def _is_after(item: tuple[str, str], after: tuple[str, str], descending: bool) -> bool:
    """Whether *item* (key, id) comes strictly after *after* in the order."""
    return item < after if descending else item > after


def _iso_ms(value: str) -> str:
    """``YYYY-MM-DDTHH:MM:SS.mmmZ`` (UTC, to the millisecond) of an ISO time."""
    key = _ppl.time_key(value)
    return key[:23].replace(" ", "T", 1) + "Z"


def _moment(iso: str) -> datetime:
    return datetime.strptime(iso[:23], "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc)


def _epoch_ms(iso: str) -> int:
    """The epoch milliseconds of an ISO time with milliseconds."""
    delta = _moment(iso) - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return delta.days * 86_400_000 + delta.seconds * 1000 + delta.microseconds // 1000


def _ppl_ms(iso: str) -> str:
    """The PPL timestamp literal (to the millisecond) of an ISO time with milliseconds."""
    return iso[:23].replace("T", " ", 1)


def _cursor_time(value: datetime | None) -> str | None:
    """A window bound as in a cursor: ISO, UTC, to the millisecond (as JavaScript writes it)."""
    if value is None:
        return None
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _ms_range(range_: Range) -> Range:
    """*range_* with its bounds cut to the millisecond (what a cursor keeps)."""

    def ms(value: datetime | None) -> datetime | None:
        return (
            None if value is None else value.replace(microsecond=value.microsecond // 1000 * 1000)
        )

    return Range(field=range_.field, from_time=ms(range_.from_time), to_time=ms(range_.to_time))


def _parse_cursor_time(value: str | None) -> datetime | None:
    return None if value is None else _moment(value)


def _is_iso_ms(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        _moment(value)
    except ValueError:
        return False
    return True


def _canonical(value: Any) -> Any:
    """*value* as plain JSON in one order: dict keys sorted, lists sorted (attribute
    entries and term values are sets), recursively."""
    if isinstance(value, dict):
        return {k: _canonical(value[k]) for k in sorted(value)}
    if isinstance(value, list | tuple):
        items = [_canonical(v) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, default=str))
    return value


def _canonical_filters(q: SpanQuery) -> dict[str, Any]:
    """The filters of a span query as plain JSON, in one order, without the time range."""
    described = asdict(q)
    described.pop("range")
    return {k: _canonical(described[k]) for k in sorted(described) if described[k] is not None}


def _query_hash(parts: list[Any]) -> str:
    """The query hash of a cursor: the first 16 hex digits of the SHA-256 of the JSON of
    *parts* (index, query language, time field, sort field and order, the given time
    range, the filters). A cursor works only with the query it came from."""
    text = json.dumps(parts, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _encode_cursor(
    kind: str, sort: tuple[str, bool], range_: Range, last: tuple[str, str], query_hash: str
) -> str:
    """A page cursor: base64url (no padding) of the JSON ``{"v":1,"kind":...,
    "sort":[field,order],"time_field":...,"window":[from|null,to|null],"key":[iso,id],
    "q":hash}``, keys in that order, no spaces. ``window`` is the resolved range (the
    default window frozen on the first page), ``key`` the last item's key (ISO, to the
    millisecond) and trace or session id."""
    body = {
        "v": 1,
        "kind": kind,
        "sort": [sort[0], "desc" if sort[1] else "asc"],
        "time_field": range_.field,
        "window": [_cursor_time(range_.from_time), _cursor_time(range_.to_time)],
        "key": [last[0], last[1]],
        "q": query_hash,
    }
    raw = json.dumps(body, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _decode_cursor(cursor: Any) -> dict[str, Any]:
    """The fields of a cursor of _encode_cursor(); a ValueError for anything else."""
    body: Any = None
    if isinstance(cursor, str):
        try:
            body = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        except (ValueError, binascii.Error):
            body = None
    sort = body.get("sort") if isinstance(body, dict) else None
    window = body.get("window") if isinstance(body, dict) else None
    key = body.get("key") if isinstance(body, dict) else None
    valid = (
        isinstance(body, dict)
        and body.get("v") == 1
        and body.get("kind") in ("traces", "sessions")
        and isinstance(sort, list)
        and len(sort) == 2
        and sort[0] in _sq.TIME_FIELDS
        and sort[1] in ("asc", "desc")
        and body.get("time_field") in _sq.TIME_FIELDS
        and isinstance(window, list)
        and len(window) == 2
        and all(w is None or _is_iso_ms(w) for w in window)
        and isinstance(key, list)
        and len(key) == 2
        and _is_iso_ms(key[0])
        and isinstance(key[1], str)
        and isinstance(body.get("q"), str)
    )
    if not valid:
        raise ValueError(_CURSOR_INVALID)
    return dict(body)


def _log_root_hint_once() -> None:
    global _root_hint_logged
    if not _root_hint_logged:
        _root_hint_logged = True
        logger.info(_ROOT_RULE_HINT)


# ---------------------------------------------------------------------------
# OpenSearch client wrapper
# ---------------------------------------------------------------------------


_DEFAULT_HOST = "https://localhost:9200"

# Error texts shared with the TypeScript SDK.
MISSING_PPL_MESSAGE = (
    "OpenSearch has no PPL endpoint (/_plugins/_ppl). Install the SQL plugin, "
    'or pass query_language="dsl"'
)
NO_REGION_MESSAGE = (
    "No AWS region found. Set the region via the 'region' parameter, "
    "AWS_DEFAULT_REGION or AWS_REGION environment variable."
)
NO_CREDENTIALS_MESSAGE = (
    "No AWS credentials found. Configure credentials via environment variables "
    "(AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY), ~/.aws/credentials, or an IAM role."
)
AWS_SIGV4 = "aws_sigv4"
_SIGV4_SERVICES = ("es", "aoss")


@dataclass(frozen=True)
class AwsSigV4Auth:
    """SigV4 signing of the retriever's requests (Amazon OpenSearch Service and Serverless).

    ``auth="aws_sigv4"`` is the same as ``AwsSigV4Auth()``.

    Args:
        region: AWS region. Default: ``AWS_DEFAULT_REGION``, else ``AWS_REGION``.
        service: ``"aoss"`` (OpenSearch Serverless) or ``"es"`` (OpenSearch
            Service). Default: ``"aoss"`` when the host ends in
            ``.aoss.amazonaws.com``, else ``"es"``.
        credentials: botocore credentials. Default: the botocore session's
            (environment, shared files, IAM role).
    """

    region: str | None = None
    service: str | None = None
    credentials: Any = None


def sigv4_service_for_host(host: str) -> str:
    """The SigV4 service of a host: ``"aoss"`` for OpenSearch Serverless (its FIPS
    endpoints included), else ``"es"``."""
    from urllib.parse import urlparse

    hostname = (urlparse(host if "://" in host else f"//{host}").hostname or "").rstrip(".").lower()
    serverless = (".aoss.amazonaws.com", ".aoss-fips.amazonaws.com")
    return "aoss" if hostname.endswith(serverless) else "es"


def _sigv4_signer(auth: AwsSigV4Auth, host: str) -> Any:
    """A ``RequestsAWSV4SignerAuth`` for *auth*, with its defaults resolved."""
    import os

    if auth.service is not None and auth.service not in _SIGV4_SERVICES:
        raise ValueError(f'auth.service must be "es" or "aoss"; got {auth.service!r}')
    import botocore.session

    session = botocore.session.get_session()
    # The option, else AWS_DEFAULT_REGION, else AWS_REGION, else the botocore
    # config (~/.aws/config), as the SigV4 exporters resolve it.
    region = (
        auth.region
        or os.environ.get("AWS_DEFAULT_REGION")
        or os.environ.get("AWS_REGION")
        or config_region(session)
    )
    if not region:
        raise RuntimeError(NO_REGION_MESSAGE)
    credentials = auth.credentials
    if credentials is None:
        # None only when no provider found credentials; a provider's own error
        # (an unknown profile, a failed refresh) is raised as it is.
        credentials = session.get_credentials()
        if credentials is None:
            raise RuntimeError(NO_CREDENTIALS_MESSAGE)
    from opensearchpy import RequestsAWSV4SignerAuth

    return RequestsAWSV4SignerAuth(
        credentials, region, auth.service or sigv4_service_for_host(host)
    )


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
        "headers",
        "ca_certs",
        "client_cert",
        "client_key",
    }
)

RetrieverHeaders = dict[str, str] | Callable[[], dict[str, str]]
AUTHORIZATION_CONFLICT_MESSAGE = (
    "headers cannot set Authorization together with auth (basic or SigV4): "
    "use one authentication method"
)


def _checked_headers(headers: Any, has_auth: bool) -> dict[str, str]:
    """Headers as a dict of strings, without an Authorization header next to ``auth``."""
    if not isinstance(headers, dict):
        raise ValueError("headers must be a dict of string values, or a function returning one")
    for name, value in headers.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise ValueError(f'headers: the value of "{name}" must be a string')
    if has_auth and any(name.lower() == "authorization" for name in headers):
        raise ValueError(AUTHORIZATION_CONFLICT_MESSAGE)
    return dict(headers)


def _check_tls(ca_certs: Any, client_cert: Any, client_key: Any, verify_certs: bool) -> None:
    """TLS options: PEM paths, the certificate and key together, no CA with checks off.

    Each file is read now, so an unreadable one fails at construction.
    """
    for option, value in (
        ("ca_certs", ca_certs),
        ("client_cert", client_cert),
        ("client_key", client_key),
    ):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{option} must be the path of a PEM file")
    if (client_cert is None) != (client_key is None):
        raise ValueError("client_cert and client_key must be given together")
    if ca_certs is not None and verify_certs is False:
        raise ValueError(
            "ca_certs cannot be combined with verify_certs=False "
            "(a CA is for verifying the server certificate)"
        )
    for option, value in (
        ("ca_certs", ca_certs),
        ("client_cert", client_cert),
        ("client_key", client_key),
    ):
        if value is None:
            continue
        try:
            with open(value, encoding="utf-8") as fh:
                fh.read()
        except (OSError, UnicodeDecodeError) as e:
            reason = e.strerror if isinstance(e, OSError) and e.strerror else str(e)
            raise ValueError(f'Cannot read {option} "{value}": {reason}') from e


def _headers_connection(base: Any, headers_fn: Callable[[], dict[str, str]], has_auth: bool) -> Any:
    """``base`` (an opensearch-py connection class) that calls ``headers_fn`` for every request.

    The function's headers go under the request's own; with SigV4 the signer
    runs after, so they are signed too.
    """

    class HeadersConnection(base):  # type: ignore[misc, valid-type]
        def perform_request(  # type: ignore[no-untyped-def]
            self,
            method,
            url,
            params=None,
            body=None,
            timeout=None,
            ignore=(),
            headers=None,
            **kwargs,
        ):
            merged = {**_checked_headers(headers_fn(), has_auth), **(headers or {})}
            return super().perform_request(
                method, url, params, body, timeout=timeout, ignore=ignore, headers=merged, **kwargs
            )

    return HeadersConnection


class OpenSearchTraceRetriever:
    """Query OpenSearch for GenAI trace spans and return SessionRecords.

    Args:
        host: OpenSearch endpoint (e.g. ``https://localhost:9200``).
        index: Index pattern for span data.
        evaluation_index: Index pattern for evaluation results
            (``gen_ai.evaluation.result`` events routed by Data Prepper).
        auth: Authentication: a ``(username, password)`` tuple for basic
            auth; or SigV4: ``"aws_sigv4"`` (region from ``AWS_DEFAULT_REGION``
            / ``AWS_REGION``, service from the host, botocore credentials), an
            ``AwsSigV4Auth`` to set the region, service or credentials, or an
            ``opensearchpy.RequestsAWSV4SignerAuth``.
        verify_certs: Whether to verify TLS certificates.
        timeout: Seconds to wait for each request (opensearch-py's ``timeout``).
            ``None`` keeps the opensearch-py default, 10 seconds. Raise it for a
            backend that can be slow to answer, such as an OpenSearch Serverless
            collection that is scaling up.
        max_retries: Retries per request on a connection error, and on a timeout
            when ``retry_on_timeout`` is ``True``. ``None`` keeps the
            opensearch-py default, 3.
        retry_on_timeout: Whether a timed-out request is retried, up to
            ``max_retries`` times. ``None`` (default) means ``True``, so a
            cold-starting OpenSearch Serverless collection does not fail the
            first read. With ``False`` a timeout fails at once; other
            connection errors are still retried.
        client_options: Other keyword arguments for ``opensearchpy.OpenSearch``,
            for example ``{"pool_maxsize": 20}``. ``hosts``, ``use_ssl``,
            ``verify_certs``, ``http_auth``, ``connection_class``, ``timeout``,
            ``max_retries``, ``retry_on_timeout``, ``headers``, ``ca_certs``,
            ``client_cert`` and ``client_key`` are set by the arguments of the
            same name and cannot be given here.
        headers: Headers sent with every request, for bearer tokens (JWT,
            OIDC), API keys or a proxy's auth header: a dict of strings, or a
            function returning one, called for every request so a
            short-lived token can be refreshed. An ``Authorization`` header
            cannot be combined with ``auth`` (basic or SigV4); with SigV4 the
            other headers are signed too.
        ca_certs: Path of a PEM file of CA certificates that verify the
            server's certificate (a private CA). Not with ``verify_certs=False``.
        client_cert: Path of a PEM client certificate, for TLS client
            authentication (mTLS). Given together with ``client_key``.
        client_key: Path of the PEM private key of ``client_cert``.
            The three files are read at construction: an unreadable one
            raises ``ValueError`` naming the option and the path.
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

        page_size: Rows per request, 1 to 10000 (default 1000). Every read pages until
            its limit is reached or a page comes back empty, on the keyset
            ``(startTime, traceId, spanId)``: ``search_after`` with DSL,
            ``where`` conditions with PPL. A PPL page is also cut by the
            cluster's ``plugins.query.size_limit``; paging reads past it.

    Raises:
        ValueError: ``query_language`` is not ``"ppl"`` or ``"dsl"``,
            ``page_size`` is not an integer from 1 to 10000, or a client
            option is invalid.

    With ``"ppl"``, a read on a cluster without the SQL plugin (which serves
    ``/_plugins/_ppl``) raises ``RuntimeError`` naming
    ``query_language="dsl"``.
    """

    def __init__(
        self,
        host: str = _DEFAULT_HOST,
        index: str = "otel-v1-apm-span-*",
        evaluation_index: str = "otel-v1-genai-evaluation*",
        auth: tuple[str, str] | str | AwsSigV4Auth | RequestsAWSV4SignerAuth | None = None,
        verify_certs: bool = True,
        *,
        timeout: float | None = None,
        max_retries: int | None = None,
        retry_on_timeout: bool | None = None,
        client_options: dict[str, Any] | None = None,
        client: Any = None,
        query_language: Literal["ppl", "dsl"] = "ppl",
        page_size: int = DEFAULT_PAGE_SIZE,
        headers: RetrieverHeaders | None = None,
        ca_certs: str | None = None,
        client_cert: str | None = None,
        client_key: str | None = None,
    ):
        if query_language not in QUERY_LANGUAGES:
            raise ValueError(
                f"query_language must be one of {', '.join(QUERY_LANGUAGES)}; "
                f"got {query_language!r}"
            )
        if not _is_int(page_size) or not 1 <= page_size <= _MAX_ROWS:
            raise ValueError(
                f"page_size must be an integer from 1 to {_MAX_ROWS}; got {page_size!r}"
            )
        self._page_size = page_size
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
                "headers": headers is not None,
                "ca_certs": ca_certs is not None,
                "client_cert": client_cert is not None,
                "client_key": client_key is not None,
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
        if retry_on_timeout is None:
            retry_on_timeout = True
        if not isinstance(retry_on_timeout, bool):
            raise ValueError(f"retry_on_timeout must be a boolean; got {retry_on_timeout!r}")
        if isinstance(auth, str):
            if auth != AWS_SIGV4:
                raise ValueError(
                    f'auth must be (username, password), "{AWS_SIGV4}", AwsSigV4Auth or '
                    f"RequestsAWSV4SignerAuth; got {auth!r}"
                )
            auth = AwsSigV4Auth()
        has_auth = bool(auth)
        if headers is not None and not callable(headers):
            headers = _checked_headers(headers, has_auth)
        _check_tls(ca_certs, client_cert, client_key, verify_certs)
        if isinstance(auth, AwsSigV4Auth):
            auth = _sigv4_signer(auth, host)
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
        connection_class: Any = None
        if auth:
            kwargs["http_auth"] = auth
            # SigV4 auth requires the requests-based connection class.
            if not isinstance(auth, tuple):
                connection_class = self._get_requests_connection()
        if callable(headers):
            from opensearchpy import Urllib3HttpConnection

            connection_class = _headers_connection(
                connection_class or Urllib3HttpConnection, headers, has_auth
            )
        elif headers:
            kwargs["headers"] = headers
        if connection_class is not None:
            kwargs["connection_class"] = connection_class
        for option, value in (
            ("ca_certs", ca_certs),
            ("client_cert", client_cert),
            ("client_key", client_key),
        ):
            if value is not None:
                kwargs[option] = value
        if timeout is not None:
            kwargs["timeout"] = timeout
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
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

    # --- explicit reads ---

    def get_trace(
        self,
        trace_id: str,
        *,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        max_spans: int = _MAX_ROWS,
    ) -> TraceRecord | None:
        """One whole trace: every span, earliest first, or ``None`` when it has no span.

        With a time range (``from_time`` inclusive, ``to_time`` exclusive; a
        naive datetime is UTC) the trace is returned only when its start (the
        earliest span ``startTime``) or, with ``time_field="endTime"``, its end
        (the latest span ``endTime``) is in the range; its spans are never cut
        by the range. There is no default range.

        Raises:
            ValueError: an empty ``trace_id``, an invalid time range, or
                ``max_spans`` not a positive integer.
        """
        if not isinstance(trace_id, str) or not trace_id:
            raise ValueError("trace_id must be a non-empty string")
        size = _limit("max_spans", max_spans)
        range_ = _sq.range_of(from_time, to_time, time_field)
        if range_.bounded and trace_id not in self._traces_in_range([trace_id], range_):
            return None
        by_trace, cut, _ = self._read_traces([trace_id], size)
        spans = by_trace.get(trace_id)
        if spans is None:
            return None
        return TraceRecord(trace_id=trace_id, spans=spans, truncated=cut is not None)

    def get_session(
        self,
        session_id: str,
        *,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        max_spans: int = _MAX_ROWS,
        max_traces: int = DEFAULT_MAX_CONVERSATION_TRACES,
    ) -> SessionRecord | None:
        """The whole traces of a session, or ``None`` when it has none.

        A session's traces are those with a span carrying the session id
        (``gen_ai.conversation.id``, or the attribute older SDK versions
        wrote), earliest first, at most ``max_traces``, each with every span.
        With a time range, only the traces whose start (or, with
        ``time_field="endTime"``, end) is in the range. There is no fallback
        to a trace id and no default range. ``truncated`` is ``True`` when
        ``max_spans`` or ``max_traces`` was reached.

        Raises:
            ValueError: an empty ``session_id``, an invalid time range, or a
                limit not a positive integer.
        """
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("session_id must be a non-empty string")
        size = _limit("max_spans", max_spans)
        max_traces = _limit("max_traces", max_traces)
        range_ = _sq.range_of(from_time, to_time, time_field)
        return self._session(session_id, range_, max_traces, size)

    def list_spans(
        self,
        *,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        max_results: int = 1000,
        sort: SortOrder | None = None,
        **filters: Unpack[ListSpansFilters],
    ) -> list[SpanRecord]:
        """Spans matching every filter given, earliest first by default.

        Each span's own ``startTime`` (or ``endTime``, per ``time_field``) must
        be in the time range: ``from_time`` inclusive, ``to_time`` exclusive,
        by default the last 15 minutes. The filters are the shared
        ``SpanFilters``, all of them plain per-span matches combined with AND,
        except ``session_id``, which list_spans() does not take.
        ``exclude_test_runs`` defaults to ``False`` here. ``sort`` is
        ``(field, order)``, default ``("startTime", "asc")``; ties by trace
        and span id. At most ``max_results`` spans (default 1000, at most
        10000).

        Raises:
            ValueError: an invalid filter, time range, sort or limit, or
                ``ppl_filter`` with ``query_language="dsl"``.
            TypeError: an unknown keyword argument (``session_id`` included).
        """
        limit = _limit("max_results", max_results)
        q = self._query(
            filters,
            _sq.range_of(from_time, to_time, time_field, default_window=True),
            exclude_test_runs=False,
            method="list_spans",
            without=_NO_SESSION_FILTER,
        )
        return [map_span_doc(d) for d in self._span_docs(q, limit, _sq.sort_of(sort, "asc"))]

    def page_traces(
        self,
        *,
        cursor: str | None = None,
        page_size: int = 50,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        sort: SortOrder | None = None,
        max_spans: int = _MAX_ROWS,
        **filters: Unpack[SpanFilters],
    ) -> TracePage:
        """One page of the traces with a span that matches every filter, newest first.

        A trace is selected by its matching spans: the spans whose
        ``time_field`` (``startTime`` by default) is in the time range (by
        default the last 15 minutes, resolved on the first page and kept by
        the cursor) and that pass every filter (``SpanFilters``, all on the
        same span). Traces are ordered by the earliest ``startTime`` of their
        matching spans, or the latest ``endTime`` with ``sort=("endTime",
        ...)``, default ``("startTime", "desc")``; ties by trace id, in the
        same direction. Each trace is returned whole (every span, earliest
        first) within ``max_spans`` spans for the page: the traces that fit by
        their span counts, in result order; the first that does not fit ends
        the page (the next page reads it with a fresh budget), and a first one
        over the budget is returned with ``max_spans`` spans and
        ``truncated=True``. Spans that arrive after the count can only cut the
        trace read last by id (returned ``truncated=True``). The default window is
        ``[now - 15 minutes, now)`` of the first page, kept by the cursor.
        Paging over a window still receiving spans can repeat or skip a trace
        whose spans arrive late (its key moves); page over a window that
        ended a few minutes ago for stable results.

        ``page_size`` (1 to 10000, default 50) traces per page. Pass the
        page's ``next_cursor`` to read the next one; it is ``None`` on the
        last page. A cursor works only with the query it came from.

        Raises:
            ValueError: an invalid filter, time range, sort, limit or cursor,
                or ``ppl_filter`` with ``query_language="dsl"``.
            TypeError: an unknown keyword argument.
        """
        page_size = _limit("page_size", page_size)
        max_spans = _limit("max_spans", max_spans)
        q, sort_, after, query_hash = self._paged_query(
            "traces", cursor, from_time, to_time, time_field, sort, filters, "page_traces"
        )
        page = self._candidates(q, sort_, page_size + 1, after)
        ids = [tid for _, tid in page[:page_size]]
        # A trace not read whole ends the page before it: the next page reads it with a
        # fresh budget. Only a first trace over the budget is returned, truncated.
        traces, up_to = self._page_of_traces(ids, max_spans)
        # More when the page had more candidates, or when the read stopped before its last one.
        more = len(page) > page_size or (bool(ids) and up_to != ids[-1])
        last = next((c for c in page if c[1] == up_to), None)
        next_cursor = (
            _encode_cursor("traces", sort_, q.range, last, query_hash)
            if more and last is not None
            else None
        )
        return TracePage(traces=traces, next_cursor=next_cursor)

    def list_traces(
        self,
        *,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        max_traces: int = 50,
        max_spans: int = _MAX_ROWS,
        sort: SortOrder | None = None,
        **filters: Unpack[SpanFilters],
    ) -> list[TraceRecord]:
        """The first page of page_traces() with ``page_size=max_traces`` (default 50).

        Raises:
            ValueError: an invalid filter, time range, sort or limit, or
                ``ppl_filter`` with ``query_language="dsl"``.
            TypeError: an unknown keyword argument.
        """
        return self.page_traces(
            page_size=_limit("max_traces", max_traces),
            from_time=from_time,
            to_time=to_time,
            time_field=time_field,
            sort=sort,
            max_spans=max_spans,
            **filters,
        ).traces

    def page_sessions(
        self,
        *,
        cursor: str | None = None,
        page_size: int = 50,
        session_ids: str | list[str] | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        sort: SortOrder | None = None,
        max_traces: int = DEFAULT_MAX_CONVERSATION_TRACES,
        max_spans: int = _MAX_ROWS,
        **filters: Unpack[SpanFilters],
    ) -> SessionPage:
        """One page of the sessions of the traces page_traces() selects.

        The session of a trace is the session value of its earliest span
        that carries one (``gen_ai.conversation.id``, else an older SDK's
        attribute; ties by the smaller value; with ``session_ids``, only
        those). Sessions are ordered by the earliest (or, with ``endTime``,
        latest) sort key of their selected traces, ties by session id; each
        holds its selected traces (the earliest keys first when
        ``max_traces``, default 1000, cuts them), whole, by start time,
        earliest first. Sessions fit by their traces' span counts in result
        order within ``max_spans``; the first that does not fit ends the page,
        and a first one over the budget keeps its traces by start time while
        they fit, then the next one with what is left, ``truncated=True``.
        Paging over a
        window still receiving spans can repeat or skip a session whose spans
        arrive late. Paged as
        page_traces().

        Raises:
            ValueError: an invalid filter, time range, sort, limit or cursor,
                or ``ppl_filter`` with ``query_language="dsl"``.
            TypeError: an unknown keyword argument.
        """
        page_size = _limit("page_size", page_size)
        max_traces = _limit("max_traces", max_traces)
        budget = _limit("max_spans", max_spans)
        if session_ids is not None:
            filters = {**filters, "session_id": session_ids}  # type: ignore[typeddict-item]
        q, sort_, after, query_hash = self._paged_query(
            "sessions", cursor, from_time, to_time, time_field, sort, filters, "page_sessions"
        )
        field_name, descending = sort_
        # Every candidate trace of the window (at most _MAX_PAGED_TRACES) with its session,
        # to place each session exactly: its key is the earliest of its traces' keys by
        # start, the latest by end.
        candidates = self._candidates(
            q, sort_, _MAX_PAGED_TRACES + 1, too_many=_TOO_MANY_SESSION_TRACES
        )
        if len(candidates) > _MAX_PAGED_TRACES:
            raise ValueError(_TOO_MANY_SESSION_TRACES)
        session_of = self._session_ids_of([tid for _, tid in candidates], q.session_ids)
        by_session: dict[str, list[tuple[str, str]]] = {}
        for candidate in candidates:
            sid = session_of.get(candidate[1])
            if sid is not None:
                by_session.setdefault(sid, []).append(candidate)
        pick = min if field_name == _START_FIELD else max
        ordered = sorted(
            ((pick(k for k, _ in traces), sid) for sid, traces in by_session.items()),
            reverse=descending,
        )
        rest = [x for x in ordered if after is None or _is_after(x, after, descending)]
        # The page's sessions, each with its traces earliest key first (at most
        # max_traces): their span counts, the sessions that fit max_spans in result order,
        # then one read of their traces. A session whose traces are all gone is skipped and
        # the walk goes on (counted page_size sessions at a time).

        def held(item: tuple[str, str]) -> tuple[tuple[str, str], list[str], int]:
            ids = [tid for _, tid in sorted(by_session[item[1]])]
            return item, ids[:max_traces], len(ids)

        fitted: list[tuple[tuple[str, str], list[str], int, int]] = []
        used = 0
        consumed = 0
        cut = False
        partial: tuple[tuple[str, str], list[TraceRecord], bool] | None = None
        while consumed < len(rest) and len(fitted) < page_size and not cut and partial is None:
            batch = [held(x) for x in rest[consumed : consumed + page_size - len(fitted)]]
            counts = self._span_counts([t for _, ids, _ in batch for t in ids])
            for item, ids, total in batch:
                live = [t for t in ids if t in counts]
                size = sum(counts[t] for t in live)
                if live and used + size > budget:
                    if fitted:
                        cut = True
                        break
                    # A first session over the budget: its traces in start order while they
                    # fit, then the next one with what is left of the budget, truncated.
                    consumed += 1
                    traces, complete = self._first_session(live, counts, budget)
                    partial = (item, traces, not complete or total > max_traces)
                    break
                consumed += 1
                if not live:
                    continue  # every trace of it gone since it was found: skipped
                fitted.append((item, live, total, consumed))
                used += size
        by_trace, read_cut, unread = self._read_traces(
            [t for _, ids, _, _ in fitted for t in ids], budget
        )
        # The page ends before the first session with a trace the overflow left unread
        # (first: its traces are read alone).
        at = next(
            (i for i, (_, ids, _, _) in enumerate(fitted) if any(t in unread for t in ids)), None
        )
        if at is not None:
            consumed = fitted[max(at, 1) - 1][3]
            cut = at > 0
            if at == 0:
                # The first session, read again alone in start order with fresh counts.
                item, ids, total, _ = fitted[0]
                fresh = self._span_counts(ids)
                live = [t for t in ids if t in fresh]
                traces, complete = self._first_session(live, fresh, budget)
                partial = (item, traces, not complete or total > max_traces)
                fitted = []
            else:
                fitted = fitted[:at]

        def by_start(t: TraceRecord) -> tuple[str, str]:
            return _ppl.time_key(t.spans[0].start_time), t.trace_id

        sessions: list[SessionRecord] = []
        last: tuple[str, str] | None = None
        for item, ids, total, _ in fitted:
            last = item
            traces = sorted(
                (
                    TraceRecord(trace_id=t, spans=by_trace[t], truncated=t == read_cut)
                    for t in ids
                    if t in by_trace
                ),
                key=by_start,
            )
            if not traces:
                continue
            sessions.append(
                SessionRecord(
                    session_id=item[1],
                    traces=traces,
                    truncated=total > max_traces or any(t.truncated for t in traces),
                )
            )
        if partial is not None:
            last = partial[0]
            if partial[1]:
                sessions.append(
                    SessionRecord(
                        session_id=partial[0][1],
                        traces=sorted(partial[1], key=by_start),
                        truncated=partial[2],
                    )
                )
        # The last consumed session, also one skipped as gone.
        if partial is None and consumed > 0:
            last = rest[consumed - 1]
        placed = consumed
        next_cursor = (
            _encode_cursor("sessions", sort_, q.range, last, query_hash)
            if (cut or len(rest) > placed) and last is not None
            else None
        )
        return SessionPage(sessions=sessions, next_cursor=next_cursor)

    def list_sessions(
        self,
        *,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        max_sessions: int = 50,
        max_traces: int = DEFAULT_MAX_CONVERSATION_TRACES,
        max_spans: int = _MAX_ROWS,
        sort: SortOrder | None = None,
        **filters: Unpack[SpanFilters],
    ) -> list[SessionRecord]:
        """The first page of page_sessions() with ``page_size=max_sessions`` (default 50).

        Raises:
            ValueError: an invalid filter, time range, sort or limit, or
                ``ppl_filter`` with ``query_language="dsl"``.
            TypeError: an unknown keyword argument.
        """
        return self.page_sessions(
            page_size=_limit("max_sessions", max_sessions),
            from_time=from_time,
            to_time=to_time,
            time_field=time_field,
            sort=sort,
            max_traces=max_traces,
            max_spans=max_spans,
            **filters,
        ).sessions

    # --- paged reads ---

    def _paged_query(
        self,
        kind: str,
        cursor: str | None,
        from_time: datetime | None,
        to_time: datetime | None,
        time_field: str,
        sort: SortOrder | None,
        filters: Mapping[str, Any],
        method: str,
    ) -> tuple[SpanQuery, tuple[str, bool], tuple[str, str] | None, str]:
        """The query of a page, its sort, the key the page starts after, and its hash.

        Without a cursor the window is resolved now (the default 15 minutes
        when no bound is given); with one, the window the first page resolved
        (frozen in the cursor), so every page reads the same window.
        """
        sort_ = _sq.sort_of(sort, "desc")
        # To the millisecond, as the cursor keeps it, so every page reads the same window.
        given = _ms_range(_sq.range_of(from_time, to_time, time_field))
        unranged = self._query(filters, _NO_RANGE, exclude_test_runs=True, method=method)
        query_hash = _query_hash(
            [
                self._index,
                self._query_language,
                given.field,
                sort_[0],
                "desc" if sort_[1] else "asc",
                _cursor_time(given.from_time),
                _cursor_time(given.to_time),
                _canonical_filters(unranged),
            ]
        )
        if cursor is None:
            range_ = _ms_range(_sq.range_of(from_time, to_time, time_field, default_window=True))
            start = range_.from_time
            if not given.bounded and start is not None:
                # The default window ends now too, so every page reads the same spans.
                end = start + _sq.DEFAULT_TIME_WINDOW
                range_ = Range(field=range_.field, from_time=start, to_time=end)
            return unranged.but(range=range_), sort_, None, query_hash
        decoded = _decode_cursor(cursor)
        if decoded["kind"] != kind or decoded["q"] != query_hash:
            raise ValueError(_CURSOR_MISMATCH)
        frozen_from, frozen_to = decoded["window"]
        range_ = Range(
            field=decoded["time_field"],
            from_time=_parse_cursor_time(frozen_from),
            to_time=_parse_cursor_time(frozen_to),
        )
        key, item_id = decoded["key"]
        return unranged.but(range=range_), sort_, (key, item_id), query_hash

    def _candidates(
        self,
        q: SpanQuery,
        sort: tuple[str, bool],
        limit: int,
        after: tuple[str, str] | None = None,
        too_many: str = _TOO_MANY_TRACES,
    ) -> list[tuple[str, str]]:
        """The candidate traces of *q* as ``(key, trace id)``, in *sort* order after
        *after* (a keyset on the key and trace id), at most *limit*.

        A candidate has at least one matching span (the window and every
        filter); its key is the earliest start (sorting on ``startTime``) or
        the latest end (``endTime``) of its matching spans, to the millisecond
        (both engines aggregate times to it), as ISO text. One aggregation per
        request; with ``exclude_test_runs``, the traces of offline runs are
        left out and the read asks again after the last one when that left
        the page short.
        """
        matching = q.but(exclude_test_runs=False)
        found: list[tuple[str, str]] = []
        last = after
        while True:
            want = limit - len(found)
            batch = self._candidate_batch(matching, sort, want, last, too_many)
            runs = (
                self._trace_ids_where([t for _, t in batch], SpanQuery(test_runs_only=True))
                if q.exclude_test_runs and batch
                else set()
            )
            found.extend(c for c in batch if c[1] not in runs)
            if len(batch) < want or len(found) >= limit:
                return found
            last = batch[-1]

    def _candidate_batch(
        self,
        q: SpanQuery,
        sort: tuple[str, bool],
        limit: int,
        after: tuple[str, str] | None,
        too_many: str = _TOO_MANY_TRACES,
    ) -> list[tuple[str, str]]:
        """One request of ``_candidates()``: at most *limit* candidates after *after*."""
        field_name, descending = sort
        fn = "min" if field_name == _START_FIELD else "max"
        if self._query_language == "dsl":
            query = _sq.dsl_query(q)
            if after is None:
                return self._dsl_candidates(query, sort, limit, too_many=too_many)
            # A bucket_selector tests numbers only, not the trace id, so the keyset is two
            # requests: the traces tied at the last key with a trace id past it (a span-level
            # range on traceId, exact: every span of a trace has its id), then the traces
            # with a key past it.
            k0 = _epoch_ms(after[0])
            past_id = {"lt" if descending else "gt": after[1]}
            tied = {"bool": {"filter": [query, {"range": {_TRACE_ID_FIELD: past_id}}]}}
            ties = self._dsl_candidates(tied, sort, limit, "params.k == params.k0", k0, too_many)
            if len(ties) >= limit:
                return ties
            beyond = "params.k < params.k0" if descending else "params.k > params.k0"
            past = self._dsl_candidates(query, sort, limit - len(ties), beyond, k0, too_many)
            return ties + past

        def base(missing: frozenset[str]) -> str | None:
            conditions = _sq.ppl_conditions(q, missing)
            if conditions is None:
                return None
            where = f" | where {' and '.join(conditions)}" if conditions else ""
            # A trace whose spans have no value of the sort field has no key: left out. The
            # key at the millisecond, as a fixed-width string (so the keyset, the sort and the
            # cursor agree also when the engine aggregates below the millisecond).
            return (
                f"{_ppl.source(self._index)}{where}"
                f" | stats {fn}({_ppl.field(field_name)}) as sdk_raw by {_TRACE_ID_FIELD}"
                " | where isnotnull(sdk_raw)"
                f" | eval {_PPL_KEY} = substring("
                "date_format(sdk_raw, '%Y-%m-%d %H:%i:%s.%f'), 1, 23)"
            )

        keys = [(_PPL_KEY, descending), (_TRACE_ID_FIELD, descending)]
        having = None
        if after is not None:
            literal = _ppl_ms(after[0])
            having = _keyset_after(keys, {_PPL_KEY: literal, _TRACE_ID_FIELD: after[1]})
        # PPL returns at most plugins.query.size_limit rows: the paged read asks again
        # after the last row until the page is full or a request returns nothing.
        # An index pattern that matches no index has no candidates.
        rows = self._ppl_paged_aggregates(
            base, keys, limit, _sq.ppl_fields(q), set(), having=having, missing_index_ok=True
        )
        out = []
        for row in rows:
            value = row.get(_PPL_KEY)
            tid = str(row.get(_TRACE_ID_FIELD) or "")
            if value is not None and tid:
                out.append((f"{str(value).replace(' ', 'T', 1)}Z", tid))
        return out

    def _dsl_candidates(
        self,
        query: dict[str, Any],
        sort: tuple[str, bool],
        limit: int,
        selector: str | None = None,
        k0: int | None = None,
        too_many: str = _TOO_MANY_TRACES,
    ) -> list[tuple[str, str]]:
        """One DSL candidate aggregation: the traces of *query* as terms buckets with
        their key, those the *selector* script keeps (on the key and *k0*), sorted by
        key then trace id, at most *limit*. Every candidate is one bucket, so the
        selector and the sort see them all; past ``_MAX_PAGED_TRACES`` it raises
        rather than read a part."""
        field_name, descending = sort
        fn = "min" if field_name == _START_FIELD else "max"
        order = "desc" if descending else "asc"
        sub: dict[str, Any] = {"k": {fn: {"field": field_name}}}
        if selector is not None:
            sub["after"] = {
                "bucket_selector": {
                    "buckets_path": {"k": "k"},
                    "script": {"source": selector, "params": {"k0": k0}},
                }
            }
        sub["page"] = {
            "bucket_sort": {
                "sort": [{"k": {"order": order}}, {"_key": {"order": order}}],
                "size": limit,
            }
        }
        body = {
            "size": 0,
            "query": query,
            "aggs": {
                "by_trace": {
                    "terms": {"field": _TRACE_ID_FIELD, "size": _MAX_PAGED_TRACES},
                    "aggs": sub,
                }
            },
        }
        # No index (or a pattern matching none) has no candidates.
        response = self._client.search(
            index=self._index, body=body, ignore_unavailable=True, allow_no_indices=True
        )
        by_trace = response.get("aggregations", {}).get("by_trace", {})
        if by_trace.get("sum_other_doc_count", 0) > 0:
            raise ValueError(too_many)
        # A trace whose spans have no value of the sort field has no key (null) and cannot
        # be ordered: bucket_sort and bucket_selector skip it (their default gap_policy).
        return [
            (_iso_ms(_sort_value_time(int(b["k"]["value"]))), str(b["key"]))
            for b in by_trace.get("buckets", [])
        ]

    def _span_counts(self, trace_ids: list[str]) -> dict[str, int]:
        """The number of spans of each trace of *trace_ids* that has any (one aggregation
        per ``_ID_CHUNK`` ids). A trace with none (gone since it was found) is absent."""
        counts: dict[str, int] = {}
        for chunk in _chunks(trace_ids):
            if self._query_language == "dsl":
                body = {
                    "size": 0,
                    "query": {"terms": {_TRACE_ID_FIELD: chunk}},
                    "aggs": {"by_trace": {"terms": {"field": _TRACE_ID_FIELD, "size": len(chunk)}}},
                }
                resp = self._client.search(
                    index=self._index, body=body, ignore_unavailable=True, allow_no_indices=True
                )
                for b in resp.get("aggregations", {}).get("by_trace", {}).get("buckets", []):
                    counts[str(b["key"])] = int(b["doc_count"])
                continue

            def base(missing: frozenset[str], chunk: list[str] = chunk) -> str:
                return (
                    f"{_ppl.source(self._index)}"
                    f" | where {_TRACE_ID_FIELD} in {_ppl.quote_list(chunk)}"
                    f" | stats count() as spans by {_TRACE_ID_FIELD}"
                )

            rows = self._ppl_paged_aggregates(
                base, [(_TRACE_ID_FIELD, False)], len(chunk), (), set(), missing_index_ok=True
            )
            for row in rows:
                counts[str(row.get(_TRACE_ID_FIELD))] = int(row.get("spans") or 0)
        return counts

    def _read_traces(
        self, trace_ids: list[str], max_spans: int
    ) -> tuple[dict[str, list[SpanRecord]], str | None, set[str]]:
        """One read of the spans of *trace_ids*, sorted by trace id, then start time and
        span id (``_ID_CHUNK`` ids per request, in id order; paged under the cluster's row
        cap), at most ``max_spans + 1``, grouped by trace. More than *max_spans* spans
        (spans that arrived after a count) can only cut the trace read last, by id: the
        cut trace (second), its spans up to *max_spans* in all. The unread traces (third)
        are the ones the overflow left out: those after the cut by id, and the cut trace
        itself when none of its spans fit."""
        by_trace: dict[str, list[SpanRecord]] = {}
        if not trace_ids:
            return by_trace, None, set()
        limit = max_spans + 1
        docs: list[dict] = []
        for chunk in _chunks(sorted(trace_ids)):
            if len(docs) >= limit:
                break
            docs.extend(self._by_trace_docs(chunk, limit - len(docs)))
        cut = str(docs[max_spans].get(_TRACE_ID_FIELD)) if len(docs) > max_spans else None
        for doc in docs[:max_spans]:
            span = map_span_doc(doc)
            by_trace.setdefault(span.trace_id, []).append(span)
        unread = set() if cut is None else {t for t in trace_ids if t >= cut and t not in by_trace}
        return by_trace, cut, unread

    def _by_trace_docs(self, trace_ids: list[str], limit: int) -> list[dict]:
        """Up to *limit* spans of *trace_ids*, sorted by trace id, start time, span id."""
        q = SpanQuery(trace_ids=trace_ids)
        if self._query_language == "dsl":
            by = [
                {_TRACE_ID_FIELD: {"order": "asc", "unmapped_type": "keyword"}},
                {_START_FIELD: {"order": "asc", "unmapped_type": "date"}},
                {_SPAN_ID_FIELD: {"order": "asc", "unmapped_type": "keyword"}},
            ]
            return self._dsl_span_docs(_sq.dsl_query(q), limit, by=by)

        def base(missing: frozenset[str]) -> str:
            return (
                f"{_ppl.source(self._index)}"
                f" | where {_TRACE_ID_FIELD} in {_ppl.quote_list(trace_ids)}"
                f" | eval {_PPL_PAGE_KEY} = cast({_ppl.field(_START_FIELD)} as string)"
            )

        keys = [(_TRACE_ID_FIELD, False), (_PPL_PAGE_KEY, False), (_SPAN_ID_FIELD, False)]
        # (A missing startTime, or index, has no spans: the paged read answers nothing.)
        rows = self._ppl_paged_aggregates(
            base,
            keys,
            limit,
            (),
            set(),
            missing_index_ok=True,
            unique=(_TRACE_ID_FIELD, _SPAN_ID_FIELD),
        )
        docs = []
        for row in rows:
            row.pop(_PPL_PAGE_KEY, None)
            docs.append(_ppl.to_document(row))
        return docs

    def _first_session(
        self, live: list[str], counts: dict[str, int], budget: int
    ) -> tuple[list[TraceRecord], bool]:
        """A first session's traces within *budget*: in start order while they fit by
        their counts (read once), then the next one with what is left of the budget,
        truncated; and whether the session came back whole."""
        starts = self._trace_starts(live)
        order = sorted(live, key=lambda t: (starts.get(t, "~"), t))
        used = 0
        k = 0
        while k < len(order) and used + counts[order[k]] <= budget:
            used += counts[order[k]]
            k += 1
        taken = order[:k]
        # Read with the whole budget: spans that arrived after the count still fit it.
        by_trace, cut, unread = self._read_traces(taken, budget) if taken else ({}, None, set())
        traces = [
            TraceRecord(trace_id=t, spans=by_trace[t], truncated=t == cut)
            for t in taken
            if t in by_trace
        ]
        spent = sum(len(t.spans) for t in traces)
        overflow = cut is not None or bool(unread)
        if not overflow and k < len(order) and budget > spent:
            tail = self._span_docs(SpanQuery(trace_ids=[order[k]]), budget - spent)
            if tail:
                spans = [map_span_doc(d) for d in tail]
                traces.append(TraceRecord(trace_id=order[k], spans=spans, truncated=True))
        return traces, not overflow and k == len(order)

    def _trace_starts(self, trace_ids: list[str]) -> dict[str, str]:
        """The earliest span start of each trace of *trace_ids* (a sortable time key), by
        aggregation, ``_ID_CHUNK`` ids per request."""
        starts: dict[str, str] = {}
        for chunk in _chunks(trace_ids):
            if self._query_language == "dsl":
                body = {
                    "size": 0,
                    "query": {"terms": {_TRACE_ID_FIELD: chunk}},
                    "aggs": {
                        "by_trace": {
                            "terms": {"field": _TRACE_ID_FIELD, "size": len(chunk)},
                            "aggs": {"first": {"min": {"field": _START_FIELD}}},
                        }
                    },
                }
                resp = self._client.search(
                    index=self._index, body=body, ignore_unavailable=True, allow_no_indices=True
                )
                for b in resp.get("aggregations", {}).get("by_trace", {}).get("buckets", []):
                    value = (b.get("first") or {}).get("value")
                    # A trace without a start sorts last.
                    starts[str(b["key"])] = (
                        _ppl.time_key(_sort_value_time(int(value)))
                        if isinstance(value, int | float)
                        else "~"
                    )
                continue

            def base(missing: frozenset[str], chunk: list[str] = chunk) -> str:
                return (
                    f"{_ppl.source(self._index)}"
                    f" | where {_TRACE_ID_FIELD} in {_ppl.quote_list(chunk)}"
                    f" | stats min({_ppl.field(_START_FIELD)}) as first by {_TRACE_ID_FIELD}"
                )

            rows = self._ppl_paged_aggregates(
                base, [(_TRACE_ID_FIELD, False)], len(chunk), (), set(), missing_index_ok=True
            )
            for row in rows:
                first = row.get("first")
                starts[str(row.get(_TRACE_ID_FIELD))] = (
                    "~" if first is None else _ppl.time_key(_ppl.iso_time(first))
                )
        return starts

    def _page_of_traces(
        self, trace_ids: list[str], max_spans: int
    ) -> tuple[list[TraceRecord], str | None]:
        """A page of whole traces in result order (*trace_ids*), and the last id it covers:
        their span counts, the traces that fit *max_spans* in result order, then one read
        of those. The first trace that does not fit ends the page (the next page starts
        with it); a first trace over the budget is read alone, up to *max_spans* spans,
        truncated. Spans arriving after the count can overflow the read: the trace read
        last by id is returned truncated, and the page ends before the first trace in
        result order the overflow left unread. A trace gone since it was found is
        skipped."""

        def alone(trace_id: str) -> tuple[list[TraceRecord], str | None]:
            by_trace, cut, _ = self._read_traces([trace_id], max_spans)
            spans = by_trace.get(trace_id)
            if spans is None:
                return [], trace_id
            return [
                TraceRecord(trace_id=trace_id, spans=spans, truncated=cut is not None)
            ], trace_id

        counts = self._span_counts(trace_ids)
        fit: list[str] = []
        used = 0
        up_to: str | None = None
        for trace_id in trace_ids:
            n = counts.get(trace_id)
            if n is not None and used + n > max_spans:
                if fit:
                    break
                # A first trace over the whole budget: its earliest spans, truncated.
                return alone(trace_id)
            up_to = trace_id
            if n is None:
                continue
            fit.append(trace_id)
            used += n
        by_trace, cut, unread = self._read_traces(fit, max_spans)
        # The page ends before the first trace the overflow left unread (first: read alone).
        at = next((i for i, t in enumerate(fit) if t in unread), None)
        if at == 0:
            return alone(fit[0])
        if at is not None:
            fit = fit[:at]
            up_to = fit[-1]
        traces = [
            TraceRecord(trace_id=t, spans=by_trace[t], truncated=t == cut)
            for t in fit
            if t in by_trace
        ]
        return traces, up_to

    def get_traces(
        self,
        identifier: str,
        max_spans: int = 10000,
        *,
        max_traces: int = DEFAULT_MAX_CONVERSATION_TRACES,
    ) -> SessionRecord:
        """Deprecated: use ``get_session(session_id)`` or ``get_trace(trace_id)``.

        Retrieves all spans of a conversation's traces, or of one trace: the
        traces whose spans carry ``gen_ai.conversation.id`` = *identifier*
        (earliest first, at most *max_traces*), each whole; if no span has
        that conversation id, *identifier* is read as a ``traceId``.
        ``SessionRecord.truncated`` is ``True`` when a limit was reached.
        Warns once per process (``DeprecationWarning``).

        Raises:
            ValueError: ``max_spans`` or ``max_traces`` is not a positive integer.
        """
        if first_warnings("retriever-deprecated", ["get_traces"]):
            warnings.warn(
                "get_traces() is deprecated: use get_session(session_id) or get_trace(trace_id)",
                DeprecationWarning,
                stacklevel=2,
            )
        max_spans = _limit("max_spans", max_spans)
        max_traces = _limit("max_traces", max_traces)
        # Deprecated, unchanged: a missing span index raises, as it did.
        trace_ids, more_traces = self._conversation_trace_ids(
            identifier, max_traces, missing_index_ok=False
        )
        docs = self._span_docs(SpanQuery(trace_ids=trace_ids or [identifier]), max_spans)
        if not docs:
            return SessionRecord(session_id=identifier)
        return SessionRecord(
            session_id=identifier,
            traces=self._group(docs),
            truncated=more_traces or len(docs) >= max_spans,
        )

    def list_root_spans(
        self,
        *,
        services: str | list[str] | None = None,
        since: datetime | None = None,
        max_results: int = 50,
        agent_name: str | list[str] | None = None,
        exclude_test_runs: bool = True,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
        time_field: TimeField = "startTime",
        **filters: Unpack[RootSpanFilters],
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
        their newest matching span in the time range; the returned root may
        have started earlier.

        Every filter runs on the server, before ``max_results`` is applied,
        so a page is never filled with roots that the filters would drop.
        The filters (``services``, ``agent_name``, ``exclude_test_runs`` and
        the other ``SpanFilters``) apply to the root spans.

        When nothing matches, one INFO line per process names this rule.
        Indices where the marker is not mapped yet (no marked span so far)
        are fine: the marker condition matches nothing there.

        Args:
            services: Only return traces from these service names.
            since: Deprecated alias of ``from_time`` (warned once); cannot be
                combined with it.
            max_results: Maximum number of traces (root spans) to return, at
                most 10000; 0 or less returns ``[]`` without a query.
            agent_name: Only return roots of this agent, or of these agents
                (``gen_ai.agent.name`` of the root span).
            exclude_test_runs: Leave out roots that carry
                ``test.suite.run.id``: the agent runs of ``evaluate()`` cases
                and ``Benchmark.case()``. Default ``True``, so an online
                evaluation judges real traffic only. Pass ``False`` to list
                them too.
            from_time: Only roots whose ``time_field`` is at or after this
                time. With neither ``from_time`` nor ``to_time``, the last 15
                minutes. A naive datetime is UTC.
            to_time: Only roots whose ``time_field`` is before this time.
            time_field: ``"startTime"`` (default) or ``"endTime"`` of the root.
        """
        if isinstance(max_results, bool) or not isinstance(max_results, int | float):
            raise ValueError(f"max_results must be a number; got {max_results!r}")
        if since is not None and first_warnings("retriever-deprecated", ["since"]):
            warnings.warn(
                "list_root_spans(since=...) is deprecated: pass from_time (the same, inclusive)",
                DeprecationWarning,
                stacklevel=2,
            )
        range_ = _sq.range_of(from_time, to_time, time_field, since=since, default_window=True)
        q = self._query(
            {**filters, "services": services, "agent_name": agent_name},
            range_,
            exclude_test_runs=exclude_test_runs,
            method="list_root_spans",
        )
        if max_results <= 0:
            return []
        limit = min(int(max_results), _MAX_ROWS)
        if self._query_language == "ppl":
            docs = self._ppl_root_docs(q, limit)
        else:
            docs = self._dsl_root_docs(q, limit)
        if not docs:
            _log_root_hint_once()
        return [map_span_doc(d) for d in docs]

    # --- reads of trace ids ---

    def _query(
        self,
        filters: Mapping[str, Any],
        range_: Range,
        *,
        exclude_test_runs: bool,
        method: str,
        without: frozenset[str] = frozenset(),
    ) -> SpanQuery:
        return _sq.query_of(
            dict(filters),
            range_,
            exclude_test_runs_default=exclude_test_runs,
            language=self._query_language,
            method=method,
            without=without,
        )

    def _session(
        self,
        session_id: str,
        range_: Range,
        max_traces: int,
        size: int,
    ) -> SessionRecord | None:
        """A session's whole traces in the range (see get_session()), or ``None``."""
        narrowed = range_.bounded
        trace_ids, more = self._conversation_trace_ids(
            session_id, _MAX_ROWS if narrowed else max_traces
        )
        if narrowed:
            in_range = self._traces_in_range(trace_ids, range_)
            trace_ids = [t for t in trace_ids if t in in_range]
            more = len(trace_ids) > max_traces
            trace_ids = trace_ids[:max_traces]
        if not trace_ids:
            return None
        # Its traces earliest first while they fit by their span counts, as a session page.
        counts = self._span_counts(trace_ids)
        live = [t for t in trace_ids if t in counts]
        used = 0
        fit: list[str] = []
        for trace_id in live:
            if used + counts[trace_id] > size:
                break
            fit.append(trace_id)
            used += counts[trace_id]
        if not fit and live:
            # The first trace alone is over the budget: its earliest spans.
            spans = [map_span_doc(d) for d in self._span_docs(SpanQuery(trace_ids=live[:1]), size)]
            traces = [TraceRecord(trace_id=live[0], spans=spans, truncated=True)]
            return SessionRecord(session_id=session_id, traces=traces, truncated=True)
        by_trace, cut, unread = self._read_traces(fit, size)
        traces = [
            TraceRecord(trace_id=t, spans=by_trace[t], truncated=t == cut)
            for t in fit
            if t in by_trace and t not in unread
        ]
        if not traces and not live:
            return None
        return SessionRecord(
            session_id=session_id,
            traces=traces,
            truncated=more or len(fit) < len(live) or cut is not None or bool(unread),
        )

    def _traces_in_range(self, trace_ids: list[str], range_: Range) -> set[str]:
        """The traces of *trace_ids* whose start or end is in the range, exact to the nanosecond.

        Decided on span fields: a trace starts at or after ``from_time`` when
        no span starts before it, and before ``to_time`` when some span does;
        it ends at or after ``from_time`` when some span ends at or after it,
        and before ``to_time`` when none does.
        """
        kept = set(trace_ids)
        name = range_.field

        def with_spans(bound: Range) -> set[str]:
            return self._trace_ids_where(trace_ids, SpanQuery(range=bound))

        if name == _START_FIELD:
            if range_.from_time is not None:
                kept -= with_spans(Range(field=name, to_time=range_.from_time))
            if range_.to_time is not None:
                kept &= with_spans(Range(field=name, to_time=range_.to_time))
        else:
            if range_.from_time is not None:
                kept &= with_spans(Range(field=name, from_time=range_.from_time))
            if range_.to_time is not None:
                kept -= with_spans(Range(field=name, from_time=range_.to_time))
        return kept

    def _trace_ids_where(
        self, trace_ids: list[str] | None, q: SpanQuery, limit: int = _MAX_ROWS
    ) -> set[str]:
        """The traces with a span matching *q*: among *trace_ids* (``page_size`` at a time),
        or without them in the whole index (at most *limit*)."""
        found: set[str] = set()
        if trace_ids is None:
            chunks: list[list[str] | None] = [None]
        else:
            chunks = [
                trace_ids[i : i + self._page_size]
                for i in range(0, len(trace_ids), self._page_size)
            ]
        for chunk in chunks:
            query = q if chunk is None else q.but(trace_ids=chunk)
            size = limit if chunk is None else len(chunk)
            if self._query_language == "dsl":
                body = {
                    "size": 0,
                    "query": _sq.dsl_query(query),
                    "aggs": {"by_trace": {"terms": {"field": _TRACE_ID_FIELD, "size": size}}},
                }
                resp = self._client.search(index=self._index, body=body)
                buckets = resp.get("aggregations", {}).get("by_trace", {}).get("buckets", [])
                found.update(str(b["key"]) for b in buckets)
            else:

                def base(missing: frozenset[str], query: SpanQuery = query) -> str | None:
                    conditions = _sq.ppl_conditions(query, missing)
                    if conditions is None:
                        return None
                    where = f" | where {' and '.join(conditions)}" if conditions else ""
                    return (
                        f"{_ppl.source(self._index)}{where}"
                        f" | stats count() as spans by {_TRACE_ID_FIELD}"
                    )

                rows = self._ppl_paged_aggregates(
                    base,
                    [(_TRACE_ID_FIELD, False)],
                    size,
                    _sq.ppl_fields(query),
                    set(),
                    missing_index_ok=True,
                )
                found.update(str(r.get(_TRACE_ID_FIELD) or "") for r in rows)
        found.discard("")
        return found

    def _session_ids_of(
        self, trace_ids: list[str], session_ids: list[str] | None
    ) -> dict[str, str]:
        """One session id per trace of *trace_ids*, by one rule in both languages: the
        session value of the trace's earliest span that carries one (the current
        attribute, else an older SDK's; among *session_ids* when given), earliest at the
        millisecond aggregations give, ties by the smaller value. Read by aggregation,
        ``page_size`` traces at a time."""
        found: dict[str, str] = {}
        for i in range(0, len(trace_ids), self._page_size):
            chunk = trace_ids[i : i + self._page_size]
            for field_name in _CONVERSATION_FIELDS:
                todo = [t for t in chunk if t not in found]
                if not todo:
                    break
                # Per trace, each session value with its earliest span start.
                firsts: list[tuple[str, str, str]] = []
                if self._query_language == "dsl":
                    flt: list[dict[str, Any]] = [
                        {"terms": {_TRACE_ID_FIELD: todo}},
                        {"exists": {"field": field_name}},
                    ]
                    if session_ids:
                        flt.append({"terms": {field_name: session_ids}})
                    body = {
                        "size": 0,
                        "query": {"bool": {"filter": flt}},
                        "aggs": {
                            "by_trace": {
                                "terms": {"field": _TRACE_ID_FIELD, "size": len(todo)},
                                "aggs": {
                                    "session": {
                                        # The session with the earliest span
                                        # first (ties by value): one bucket.
                                        "terms": {
                                            "field": field_name,
                                            "size": 1,
                                            "order": [{"first": "asc"}, {"_key": "asc"}],
                                        },
                                        "aggs": {"first": {"min": {"field": _START_FIELD}}},
                                    }
                                },
                            }
                        },
                    }
                    resp = self._client.search(index=self._index, body=body)
                    for b in resp.get("aggregations", {}).get("by_trace", {}).get("buckets", []):
                        for v in (b.get("session") or {}).get("buckets") or []:
                            first = (v.get("first") or {}).get("value")
                            firsts.append(
                                (
                                    str(b["key"]),
                                    str(v.get("key", "")),
                                    "" if first is None else _ppl.time_key(_sort_value_time(first)),
                                )
                            )
                else:

                    def base(
                        missing: frozenset[str],
                        field_name: str = field_name,
                        todo: list[str] = todo,
                    ) -> str | None:
                        if field_name in missing:
                            return None
                        column = _ppl.field(field_name)
                        match = (
                            f"{column} in {_ppl.quote_list(session_ids)}"
                            if session_ids
                            else f"isnotnull({column}) and {column} != ''"
                        )
                        return (
                            f"{_ppl.source(self._index)}"
                            f" | where {_TRACE_ID_FIELD} in {_ppl.quote_list(todo)} and {match}"
                            f" | stats min({_ppl.field(_START_FIELD)}) as first"
                            f" by {_TRACE_ID_FIELD}, {column}"
                            f" | eval {_PPL_SESSION} = {column}"
                        )

                    # Every (trace, session) pair of the chunk.
                    rows = self._ppl_paged_aggregates(
                        base,
                        [(_TRACE_ID_FIELD, False), (_PPL_SESSION, False)],
                        len(todo) * _MAX_SESSIONS_PER_TRACE,
                        (field_name,),
                        set(),
                        missing_index_ok=True,
                        unique=(_TRACE_ID_FIELD, _PPL_SESSION),
                    )
                    for row in rows:
                        value = row.get(_PPL_SESSION)
                        firsts.append(
                            (
                                str(row.get(_TRACE_ID_FIELD) or ""),
                                "" if value is None else str(value),
                                ""
                                if row.get("first") is None
                                else _ppl.time_key(_ppl.iso_time(row.get("first"))),
                            )
                        )
                best: dict[str, tuple[str, str]] = {}
                for tid, session, first in firsts:
                    if not tid or session == "":
                        continue  # an empty value is no session
                    # A value without a start sorts after every start.
                    key = (first[:23] or "~", session)
                    if tid not in best or key < best[tid]:
                        best[tid] = key
                for tid, (_, session) in best.items():
                    found[tid] = session
        return found

    @staticmethod
    def _group(docs: list[dict]) -> list[TraceRecord]:
        """Spans grouped by trace, traces in the order of their first span."""
        traces: dict[str, TraceRecord] = {}
        for doc in docs:
            span = map_span_doc(doc)
            if not span.trace_id:
                continue  # not a span of any trace
            traces.setdefault(span.trace_id, TraceRecord(trace_id=span.trace_id)).spans.append(span)
        return list(traces.values())

    # --- agent roots ---

    def _dsl_root_docs(self, q: SpanQuery, limit: int) -> list[dict]:
        in_range = _sq.dsl_query(q, _agent_root_query())

        # 1. Up to `limit` distinct traces with an agent root in the range.
        traces_body = {
            "_source": [_TRACE_ID_FIELD],
            "sort": [
                {_START_FIELD: {"order": "desc", "unmapped_type": "date"}},
                {_TRACE_ID_FIELD: {"order": "desc", "unmapped_type": "keyword"}},
            ],
            "collapse": {"field": _TRACE_ID_FIELD},
            "query": in_range,
        }
        found = (d.get(_TRACE_ID_FIELD) for d in self._search_collapsed(traces_body, limit))
        trace_ids = [t for t in dict.fromkeys(found) if t]
        if not trace_ids:
            return []

        # 2. The root of each of those traces, at any time: the parentless
        # agent root (scores 1) first, else the earliest marked span.
        # (_ID_CHUNK trace ids per request.)
        by_trace: dict[Any, dict] = {}
        for chunk in _chunks(trace_ids):
            any_time = _sq.dsl_query(
                q.but(range=_NO_RANGE), _agent_root_query(), {"terms": {_TRACE_ID_FIELD: chunk}}
            )
            any_time["bool"]["should"] = [
                {"constant_score": {"filter": {"term": {_PARENT_FIELD: ""}}}}
            ]
            roots_body = {
                "sort": [
                    {"_score": "desc"},
                    {_START_FIELD: {"order": "asc", "unmapped_type": "date"}},
                    {_SPAN_ID_FIELD: {"order": "asc", "unmapped_type": "keyword"}},
                ],
                "collapse": {"field": _TRACE_ID_FIELD},
                "query": any_time,
            }
            for d in self._search_collapsed(roots_body, len(chunk)):
                by_trace[d.get(_TRACE_ID_FIELD)] = d
        return [by_trace[t] for t in trace_ids if t in by_trace]

    def _ppl_root_docs(self, q: SpanQuery, limit: int) -> list[dict]:
        optional = (_AI_ROOT_FIELD, _OPERATION_FIELD, *_sq.ppl_fields(q))
        learned: set[str] = set()
        any_time = q.but(range=_NO_RANGE)

        def where(missing: frozenset[str], query: SpanQuery, *extra: str) -> str | None:
            root = _ppl_root_condition(missing)
            conditions = _sq.ppl_conditions(query, missing)
            if root is None or conditions is None:
                return None
            return " and ".join([root, *conditions, *extra])

        def traces_base(missing: frozenset[str]) -> str | None:
            condition = where(missing, q)
            if condition is None:
                return None
            return (
                f"{_ppl.source(self._index)} | where {condition}"
                f" | stats max({_ppl.field(_START_FIELD)}) as latest by {_TRACE_ID_FIELD}"
            )

        # 1. Up to `limit` distinct traces with an agent root in the range, by
        # their newest root, paged. PPL aggregates timestamps to the
        # millisecond: when the page is full, every trace tied with the last
        # one at that millisecond is fetched too, ordered to the nanosecond
        # below, and the page is cut to `limit` again.
        keys = [("latest", True), (_TRACE_ID_FIELD, True)]
        rows = self._ppl_paged_aggregates(
            traces_base, keys, limit, optional, learned, missing_index_ok=True
        )
        if len(rows) >= limit and rows[-1].get("latest"):
            cutoff = str(rows[-1]["latest"])
            ties = self._ppl_paged_aggregates(
                traces_base,
                [(_TRACE_ID_FIELD, True)],
                _MAX_ROWS,
                optional,
                learned,
                having=f"latest = {_ppl.quote(cutoff)}",
            )
            rows = [r for r in rows if str(r.get("latest")) != cutoff] + ties
        found = (r.get(_TRACE_ID_FIELD) for r in rows)
        trace_ids = [t for t in dict.fromkeys(found) if t]
        if not trace_ids:
            return []

        # 2. The matching spans of those traces, at any time; the root of
        # each is its parentless agent root, else its earliest marked span.
        def roots_condition(missing: frozenset[str], chunk: list[str]) -> str | None:
            return where(missing, any_time, f"{_TRACE_ID_FIELD} in {_ppl.quote_list(chunk)}")

        by_trace: dict[str, dict] = {}
        newest: dict[str, str] = {}
        newest_any: dict[str, str] = {}
        # (_ID_CHUNK trace ids per request.)
        # Sequentially, one shared cap.
        docs: list[dict] = []
        for chunk in _chunks(trace_ids):
            if len(docs) >= _MAX_ROWS:
                break
            docs.extend(
                self._ppl_span_docs(
                    functools.partial(roots_condition, chunk=chunk),
                    _MAX_ROWS - len(docs),
                    optional,
                    learned,
                )
            )
        for doc in docs:
            tid = doc.get(_TRACE_ID_FIELD, "")
            # Traces are ordered by their newest matching span in the range, as step 1
            # picked them (and as DSL orders them); spans out of it only choose the root.
            key = _ppl.time_key(doc.get(_START_FIELD))
            newest_any[tid] = max(newest_any.get(tid, ""), key)
            if _in_range(doc, q.range):
                newest[tid] = max(newest.get(tid, ""), key)
            current = by_trace.get(tid)
            # Docs come earliest first: keep the first, unless a parentless one follows.
            if current is None or (_parent_of(current) and not _parent_of(doc)):
                by_trace[tid] = doc
        # PPL aggregates timestamps to the millisecond: order the traces by
        # their newest matching span to the nanosecond, ties by trace id
        # (descending), as DSL does.
        found_ids = [t for t in trace_ids if t in by_trace]
        # Step 1 picked each trace by a matching span in the range, which this read
        # normally finds again; after a deletion between the reads (or past the read's
        # cap), the trace is ordered by its newest matching span at any time.
        found_ids.sort(key=lambda t: (newest.get(t, newest_any[t]), t), reverse=True)
        return [by_trace[t] for t in found_ids[:limit]]

    def find_evaluated_trace_ids(
        self,
        trace_ids: list[str],
        *,
        evaluator: str | None = None,
        evaluation_name: str | None = None,
        from_time: datetime | None = None,
        to_time: datetime | None = None,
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
            from_time: Only count results emitted at or after this time (the
                result's ``@timestamp``). No default range. A naive datetime
                is UTC.
            to_time: Only count results emitted before this time.

        The ids are looked up ``page_size`` at a time.

        Raises:
            ValueError: an invalid time range.
            Exception: Any other search error (connection, auth, mapping) from
                the OpenSearch client. It is not turned into an empty set, so
                a failed lookup never looks like "nothing evaluated" and
                callers do not re-run judges and write duplicate results.
        """
        range_ = _sq.range_of(from_time, to_time, field=_sq.RESULT_TIME_FIELD)
        wanted = list(dict.fromkeys(trace_ids))
        found: set[str] = set()
        # page_size trace ids per request.
        for i in range(0, len(wanted), self._page_size):
            chunk = wanted[i : i + self._page_size]
            if self._query_language == "ppl":
                found |= self._ppl_evaluated_trace_ids(chunk, evaluator, evaluation_name, range_)
            else:
                found |= self._dsl_evaluated_trace_ids(chunk, evaluator, evaluation_name, range_)
        return found

    def _dsl_evaluated_trace_ids(
        self,
        trace_ids: list[str],
        evaluator: str | None,
        evaluation_name: str | None,
        range_: Range,
    ) -> set[str]:
        filters: list[dict] = [
            {"term": {"eventName": EVALUATION_EVENT_NAME}},
            {"terms": {"traceId": trace_ids}},
            *_sq.dsl_range(range_),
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
        found = {b["key"] for b in aggs.get("by_trace", {}).get("buckets", [])}
        return found & set(trace_ids)

    def _ppl_evaluated_trace_ids(
        self,
        trace_ids: list[str],
        evaluator: str | None,
        evaluation_name: str | None,
        range_: Range,
    ) -> set[str]:
        def base(missing: frozenset[str]) -> str | None:
            filters = [(_EVENT_NAME_FIELD, EVALUATION_EVENT_NAME)]
            if evaluator:
                filters.append((_EVALUATOR_FIELD, evaluator))
            if evaluation_name:
                filters.append((_EVALUATION_NAME_FIELD, evaluation_name))
            if _TRACE_ID_FIELD in missing or any(name in missing for name, _ in filters):
                return None  # no result has the field yet
            if range_.bounded and range_.field in missing:
                return None
            conditions = [f"{_ppl.field(name)} = {_ppl.quote(value)}" for name, value in filters]
            conditions.append(f"{_TRACE_ID_FIELD} in {_ppl.quote_list(trace_ids)}")
            conditions.extend(_sq.ppl_range(range_))
            return (
                f"{_ppl.source(self._evaluation_index)} | where {' and '.join(conditions)}"
                f" | stats count() as results by {_TRACE_ID_FIELD}"
            )

        optional = (
            _TRACE_ID_FIELD,
            _EVENT_NAME_FIELD,
            _EVALUATOR_FIELD,
            _EVALUATION_NAME_FIELD,
            _sq.RESULT_TIME_FIELD,
        )
        rows = self._ppl_paged_aggregates(
            base,
            [(_TRACE_ID_FIELD, False)],
            len(trace_ids),
            optional,
            set(),
            missing_index_ok=True,
        )
        return {str(r.get(_TRACE_ID_FIELD)) for r in rows} & set(trace_ids)

    # --- queries ---

    def _conversation_trace_ids(
        self, conversation_id: str, max_traces: int, missing_index_ok: bool = True
    ) -> tuple[list[str], bool]:
        """Trace ids with a span carrying the conversation id, earliest first.

        Returns the ids and whether more traces exist than *max_traces*.
        """
        if self._query_language == "ppl":

            def base(missing: frozenset[str]) -> str | None:
                fields = [f for f in _CONVERSATION_FIELDS if f not in missing]
                if not fields:
                    return None  # no span has a conversation id yet
                match = " or ".join(
                    f"{_ppl.field(f)} = {_ppl.quote(conversation_id)}" for f in fields
                )
                return (
                    f"{_ppl.source(self._index)} | where {match}"
                    f" | stats min({_ppl.field(_START_FIELD)}) as first_start by {_TRACE_ID_FIELD}"
                )

            keys = [("first_start", False), (_TRACE_ID_FIELD, False)]
            wanted = min(max_traces, _MAX_ROWS - 1) + 1
            rows = self._ppl_paged_aggregates(
                base, keys, wanted, _CONVERSATION_FIELDS, set(), missing_index_ok=missing_index_ok
            )
            ids = [r[_TRACE_ID_FIELD] for r in rows if r.get(_TRACE_ID_FIELD)]
            return ids[:max_traces], len(ids) > max_traces
        body = {
            "size": 0,
            "query": {
                "bool": {
                    "should": [{"term": {f: conversation_id}} for f in _CONVERSATION_FIELDS],
                    "minimum_should_match": 1,
                }
            },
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

    def _span_docs(
        self, q: SpanQuery, limit: int, sort: tuple[str, bool] = (_START_FIELD, False)
    ) -> list[dict]:
        """Up to *limit* spans matching *q*, in *sort* order (``(field, descending)``), paged."""
        if self._query_language == "dsl":
            return self._dsl_span_docs(_sq.dsl_query(q), limit, sort)

        def build(missing: frozenset[str]) -> str | None:
            conditions = _sq.ppl_conditions(q, missing)
            return None if conditions is None else " and ".join(conditions)

        return self._ppl_span_docs(build, limit, _sq.ppl_fields(q), set(), sort)

    def _dsl_span_docs(
        self,
        query: dict[str, Any],
        limit: int,
        sort: tuple[str, bool] = (_START_FIELD, False),
        by: list[dict[str, Any]] | None = None,
    ) -> list[dict]:
        """Up to *limit* spans matching *query*, paged with ``search_after`` (on the
        sort keys *by* when given).

        Sorted by ``(field, traceId, spanId)`` in *sort* order, the same key
        as PPL, so the read is not bounded by the index's
        ``max_result_window``. Pages of ``page_size`` are read until one is
        empty or *limit* is reached; spans are deduplicated by
        ``(traceId, spanId)``.
        """
        field_name, descending = sort
        order = "desc" if descending else "asc"
        keys = by or [
            {field_name: {"order": order, "unmapped_type": "date"}},
            {_TRACE_ID_FIELD: {"order": order, "unmapped_type": "keyword"}},
            {_SPAN_ID_FIELD: {"order": order, "unmapped_type": "keyword"}},
        ]
        docs: dict[tuple[str, str], dict] = {}
        after: list[Any] | None = None
        while len(docs) < limit:
            body: dict[str, Any] = {
                "size": min(self._page_size, limit - len(docs)),
                "query": query,
                "sort": keys,
            }
            if after is not None:
                body["search_after"] = after
            hits = self._client.search(index=self._index, body=body).get("hits", {}).get("hits", [])
            before = len(docs)
            for hit in hits:
                src = hit.get("_source")
                if not isinstance(src, dict) or not src.get(_TRACE_ID_FIELD):
                    continue  # no document, or no trace id: not a span
                key = (str(src.get(_TRACE_ID_FIELD, "")), str(src.get(_SPAN_ID_FIELD, "")))
                docs.setdefault(key, src)
            if not hits or len(docs) == before or "sort" not in hits[-1]:
                break
            after = hits[-1]["sort"]
        return list(docs.values())[:limit]

    def _search_collapsed(self, body: dict[str, Any], limit: int) -> list[dict]:
        """Up to *limit* hits of a ``collapse`` query, paged with ``from`` / ``size``.

        A collapsed search cannot use ``search_after`` on another field; its
        limits stay within the result window (``_MAX_ROWS``).
        """
        docs: list[dict] = []
        while len(docs) < limit:
            size = min(self._page_size, limit - len(docs))
            resp = self._client.search(
                index=self._index, body={**body, "from": len(docs), "size": size}
            )
            hits = resp.get("hits", {}).get("hits", [])
            docs.extend(hit["_source"] for hit in hits if isinstance(hit.get("_source"), dict))
            if not hits:
                break
        return docs[:limit]

    def _ppl_span_docs(
        self,
        build: Callable[[frozenset[str]], str | None],
        limit: int,
        optional_fields: tuple[str, ...],
        learned: set[str],
        sort: tuple[str, bool] = (_START_FIELD, False),
    ) -> list[dict]:
        """Up to *limit* spans matching ``build(missing)``, in *sort* order (see
        ``_ppl_span_pages``)."""
        docs: list[dict] = []
        for page in self._ppl_span_pages(build, optional_fields, learned, sort, limit):
            docs.extend(page)
        return docs[:limit]

    def _ppl_span_pages(
        self,
        build: Callable[[frozenset[str]], str | None],
        optional_fields: tuple[str, ...],
        learned: set[str],
        sort: tuple[str, bool] = (_START_FIELD, False),
        limit: int | None = None,
    ) -> Iterator[list[dict]]:
        """Up to *limit* spans matching ``build(missing)``, in *sort* order, keyset paged.

        ``build`` returns the condition (``""`` for none), or ``None`` when
        nothing can match. PPL caps every answer at the cluster's
        ``plugins.query.size_limit`` without an error, so a short page may be
        a cap, not the end: pages of ``page_size`` are read until one comes
        back empty or *limit* is reached. Spans sort by
        ``(field, traceId, spanId)``; the next page starts after the last span
        read. The time is compared as ``cast(field as string)``: a timestamp
        literal compares only to the millisecond, its text to the nanosecond,
        so no span is skipped or read twice. Spans are also deduplicated by
        ``(traceId, spanId)``.
        """
        field_name, descending = sort
        time_field = _ppl.field(field_name)
        span = _ppl.field(_SPAN_ID_FIELD)
        time_text = f"cast({time_field} as string)"
        key_fields = (field_name, _TRACE_ID_FIELD, _SPAN_ID_FIELD)
        optional = (*optional_fields, *key_fields)
        minus = "- " if descending else ""
        beyond = "<" if descending else ">"
        order = f"{minus}{time_field}, {minus}{_TRACE_ID_FIELD}, {minus}{span}"
        docs: dict[tuple[str, str], dict] = {}
        after: tuple[str, str, str] | None = None
        while limit is None or len(docs) < limit:
            keyset = None
            if after is not None:
                time_value, trace_id, span_id = (_ppl.quote(v) for v in after)
                keyset = (
                    f"({time_text} {beyond} {time_value} or ({time_text} = {time_value} and "
                    f"({_TRACE_ID_FIELD} {beyond} {trace_id} or "
                    f"({_TRACE_ID_FIELD} = {trace_id} and {span} {beyond} {span_id}))))"
                )
            head = self._page_size if limit is None else min(self._page_size, limit - len(docs))

            def query(
                missing: frozenset[str], keyset: str | None = keyset, head: int = head
            ) -> str | None:
                if any(f in missing for f in key_fields):
                    return None  # not a span index: no spans
                condition = build(missing)
                if condition is None:
                    return None
                parts = [f"({condition})"] if condition else []
                if keyset:
                    parts.append(keyset)
                where = f" | where {' and '.join(parts)}" if parts else ""
                return f"{_ppl.source(self._index)}{where} | sort {order} | head {head}"

            # An index pattern that matches no index has no spans.
            rows = self._ppl_rows(query, optional, learned=learned, missing_index_ok=True)
            before = len(docs)
            page: list[dict] = []
            for row in rows:
                if not row.get(_TRACE_ID_FIELD):
                    continue  # no trace id: not a span
                key = (str(row.get(_TRACE_ID_FIELD, "")), str(row.get(_SPAN_ID_FIELD, "")))
                if key not in docs:
                    docs[key] = _ppl.to_document(row)
                    page.append(docs[key])
            if page:
                yield page
            last = rows[-1] if rows else {}
            if len(docs) == before or last.get(field_name) is None:
                break  # an empty page, nothing new, or no time to page on
            after = (
                str(last[field_name]),
                str(last.get(_TRACE_ID_FIELD, "")),
                str(last.get(_SPAN_ID_FIELD, "")),
            )

    def _ppl_paged_aggregates(
        self,
        build_base: Callable[[frozenset[str]], str | None],
        keys: list[tuple[str, bool]],
        limit: int,
        optional_fields: tuple[str, ...],
        learned: set[str],
        *,
        having: str | None = None,
        missing_index_ok: bool = False,
        unique: tuple[str, ...] = (_TRACE_ID_FIELD,),
    ) -> list[dict[str, Any]]:
        """Up to *limit* rows of a ``stats ... by`` query, keyset paged on *keys*.

        *keys* are ``(column, descending)`` pairs, unique together per row.
        The aggregated values are what the keyset compares, at the precision
        PPL computes them, so no row is skipped or read twice; rows are also
        deduplicated on *unique* (``traceId``, or a trace and a value of it),
        so a row whose aggregate changed between pages is not read twice. Pages are read
        until one is empty or *limit* is reached (a short page may be the
        cluster's ``plugins.query.size_limit``).
        """
        sort = ", ".join(f"- {name}" if desc else name for name, desc in keys)
        rows: list[dict[str, Any]] = []
        seen: set[Any] = set()
        last: dict[str, Any] | None = None
        while len(rows) < limit:
            conditions = [having] if having else []
            if last is not None:
                if any(last.get(name) is None for name, _ in keys):
                    break  # a null key cannot be paged past
                conditions.append(_keyset_after(keys, last))
            tail = f" | where {' and '.join(conditions)}" if conditions else ""
            head = min(self._page_size, limit - len(rows))

            def query(missing: frozenset[str], tail: str = tail, head: int = head) -> str | None:
                if _START_FIELD in missing or _TRACE_ID_FIELD in missing:
                    return None  # not a span (or result) index
                base = build_base(missing)
                if base is None:
                    return None
                return f"{base}{tail} | sort {sort} | head {head}"

            page = self._ppl_rows(
                query,
                (*optional_fields, _START_FIELD, _TRACE_ID_FIELD),
                learned=learned,
                missing_index_ok=missing_index_ok,
            )
            fresh = [r for r in page if tuple(r.get(name) for name in unique) not in seen]
            if not fresh:
                break
            for row in fresh[: limit - len(rows)]:
                seen.add(tuple(row.get(name) for name in unique))
                rows.append(row)
            last = page[-1]
        return rows

    def _ppl_rows(
        self,
        build: Callable[[frozenset[str]], str | None],
        optional_fields: tuple[str, ...],
        *,
        learned: set[str],
        missing_index_ok: bool = False,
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

        missing: frozenset[str] = frozenset(learned)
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
                    learned.add(name)
                    continue
                if missing_index_ok and _ppl.is_index_not_found(body):
                    return []
                if _ppl.is_ppl_unavailable(e.status_code, body):
                    raise RuntimeError(MISSING_PPL_MESSAGE) from e
                raise
            return _ppl.rows(resp)

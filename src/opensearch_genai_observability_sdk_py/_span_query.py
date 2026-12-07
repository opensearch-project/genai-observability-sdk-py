# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The span filters, time ranges and sort orders of the retriever's reads.

Checked once here and compiled to DSL clauses or PPL conditions, so every
read (spans, traces, sessions, agent roots) filters alike, and alike in both
query languages: the same rules as the TypeScript SDK.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal, TypedDict

from opensearch_genai_observability_sdk_py import _ppl

#: The span field a time range or a sort applies to (the span document's field names).
TimeField = Literal["startTime", "endTime"]
TIME_FIELDS: tuple[str, ...] = ("startTime", "endTime")

#: The order of a list read: ``(field, order)``, for example ``("endTime", "asc")``.
SortOrder = tuple[TimeField, Literal["asc", "desc"]]

TRACE_ID_FIELD = "traceId"
SPAN_ID_FIELD = "spanId"
PARENT_FIELD = "parentSpanId"
SERVICE_FIELD = "serviceName"
START_FIELD = "startTime"
END_FIELD = "endTime"
RESULT_TIME_FIELD = "@timestamp"
OPERATION_FIELD = "attributes.gen_ai.operation.name"
AGENT_NAME_FIELD = "attributes.gen_ai.agent.name"
TEST_RUN_FIELD = "attributes.test.suite.run.id"
CONVERSATION_FIELD = "attributes.gen_ai.conversation.id"
# Older SDK versions stored the conversation id under these attributes.
LEGACY_CONVERSATION_FIELDS = ("attributes.conversation_id", "attributes.gen_ai.conversation_id")
CONVERSATION_FIELDS = (CONVERSATION_FIELD, *LEGACY_CONVERSATION_FIELDS)
STATUS_FIELD = "status.code"
DURATION_FIELD = "durationInNanos"
# The error status code of a span (OTLP STATUS_CODE_ERROR).
ERROR_STATUS = 2

#: The window of the list reads when neither ``from_time`` nor ``to_time`` is given.
DEFAULT_TIME_WINDOW = timedelta(minutes=15)

# The string filters and the span fields they match, in one place.
TERM_FILTERS: tuple[tuple[str, str], ...] = (
    ("span_ids", SPAN_ID_FIELD),
    ("parent_span_id", PARENT_FIELD),
    ("name", "name"),
    ("operation_name", OPERATION_FIELD),
    ("services", SERVICE_FIELD),
    ("agent_name", AGENT_NAME_FIELD),
    ("agent_version", "attributes.gen_ai.agent.version"),
    ("model", "attributes.gen_ai.request.model"),
    ("environment", "resource.attributes.deployment.environment.name"),
    ("user_id", "attributes.user.id"),
)


class _CommonFilters(TypedDict, total=False):
    """The filters every list read takes (see ``SpanFilters``)."""

    #: Trace ids.
    trace_ids: str | list[str]
    #: Span ids.
    span_ids: str | list[str]
    #: Parent span ids.
    parent_span_id: str | list[str]
    #: ``True``: only spans without a parent; ``False``: only spans with one.
    is_root: bool
    #: Span names.
    name: str | list[str]
    #: ``gen_ai.operation.name``.
    operation_name: str | list[str]
    #: ``True``: only spans with an error status (``status.code`` 2); ``False``: only others.
    has_error: bool
    #: Only spans that took at least this long, in milliseconds (``durationInNanos``).
    min_duration_ms: float
    #: Only spans that took at most this long, in milliseconds.
    max_duration_ms: float
    #: ``gen_ai.agent.version``.
    agent_version: str | list[str]
    #: ``gen_ai.request.model``.
    model: str | list[str]
    #: ``deployment.environment.name`` (a resource attribute).
    environment: str | list[str]
    #: ``user.id``.
    user_id: str | list[str]
    #: Span attributes equal to these values, by attribute name (dotted keys).
    attributes: dict[str, str | int | float | bool]
    #: A PPL boolean expression, ANDed with the other filters. PPL only.
    ppl_filter: str


class ListSpansFilters(_CommonFilters, total=False):
    """The filters of list_spans(): every shared filter but ``session_id``."""

    #: Services (``serviceName``).
    services: str | list[str]
    #: ``gen_ai.agent.name``.
    agent_name: str | list[str]
    #: Leave out offline runs (``test.suite.run.id``): for span reads the spans
    #: that carry it, for trace and session reads the traces with such a span.
    exclude_test_runs: bool


class RootSpanFilters(_CommonFilters, total=False):
    """The shared filters list_root_spans() takes as keyword arguments, besides its
    own ``services``, ``agent_name`` and ``exclude_test_runs``."""

    #: Session ids (``gen_ai.conversation.id``, or the attribute older SDKs wrote).
    session_id: str | list[str]


class SpanFilters(ListSpansFilters, total=False):
    """Filters shared by the list reads, as keyword arguments.

    Span reads return the matching spans; trace and session reads return the
    whole traces with a span that matches every filter given. Each filter is
    a plain match on a span field; they are combined with AND. A string
    filter takes one value or a list (duplicates and blank values are
    dropped; an empty list is no filter). A filter on a field the index does
    not map matches nothing. list_spans() takes every filter but
    ``session_id``.
    """

    #: Session ids (``gen_ai.conversation.id``, or the attribute older SDKs wrote).
    session_id: str | list[str]


FILTER_NAMES = SpanFilters.__required_keys__ | SpanFilters.__optional_keys__


@dataclass(frozen=True)
class Range:
    """A checked time range: ``from_time`` inclusive, ``to_time`` exclusive, both UTC."""

    field: str = START_FIELD
    from_time: datetime | None = None
    to_time: datetime | None = None

    @property
    def bounded(self) -> bool:
        return self.from_time is not None or self.to_time is not None


NO_RANGE = Range()


@dataclass(frozen=True)
class SpanQuery:
    """What spans to read: every condition must hold."""

    range: Range = NO_RANGE
    trace_ids: list[str] | None = None
    session_ids: list[str] | None = None
    terms: list[tuple[str, list[Any]]] = dataclass_field(default_factory=list)
    is_root: bool | None = None
    has_error: bool | None = None
    min_duration_ns: int | None = None
    max_duration_ns: int | None = None
    ppl_filter: str | None = None
    exclude_test_runs: bool = False
    # Only spans that carry a test run id.
    test_runs_only: bool = False
    # Only spans that carry a session id.
    with_session: bool = False

    def but(self, **changes: Any) -> SpanQuery:
        return replace(self, **changes)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def utc(value: datetime) -> datetime:
    """``value`` in UTC; a naive datetime is taken as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def values_of(name: str, value: Any) -> list[str] | None:
    """A string filter's values: one or a list, duplicates and blanks dropped; ``None`` if none."""
    if value is None:
        return None
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list | tuple) and all(isinstance(v, str) for v in value):
        items = list(value)
    else:
        raise ValueError(f"{name} must be a string or a list of strings; got {value!r}")
    names = [v for v in dict.fromkeys(items) if v.strip()]
    return names or None


def _bool_of(name: str, value: Any) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean; got {value!r}")
    return value


def _duration_of(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a number of milliseconds, 0 or more; got {value!r}")
    return round(value * 1_000_000)


_UNBALANCED_PARENS = "ppl_filter has unbalanced parentheses outside quotes"


def ppl_filter_of(expression: Any) -> str:
    """A ``ppl_filter`` as one boolean expression: a leading ``where`` / ``| where`` dropped."""
    if not isinstance(expression, str):
        raise ValueError(f"ppl_filter must be a string; got {expression!r}")
    body = expression.strip()
    if body.startswith("|"):
        body = body[1:].lstrip()
    if body[:5].lower() == "where" and (len(body) == 5 or body[5].isspace()):
        body = body[5:].strip()
    if not body:
        raise ValueError("ppl_filter must be a boolean expression")
    # Quotes as PPL reads them: a backslash escapes the next character in a '...' or
    # "..." string (so \' does not end it), and a doubled quote is one quote
    # character (the string closes and opens again). Parentheses outside quotes must
    # balance: the expression is wrapped as ``(...)`` and ANDed with the SDK's own
    # conditions, which an early ``)`` would close.
    quote: str | None = None
    escaped = False
    depth = 0
    for ch in body:
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\" and quote != "`":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == "|":
            raise ValueError(
                "ppl_filter must be one boolean expression: "
                "a | outside quotes would start another command"
            )
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(_UNBALANCED_PARENS)
    if quote:
        raise ValueError(f"ppl_filter has an unterminated {quote} quote")
    if depth:
        raise ValueError(_UNBALANCED_PARENS)
    return body


def _time_of(name: str, value: Any) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise ValueError(f"{name} must be a datetime; got {value!r}")
    return utc(value)


def range_of(
    from_time: Any = None,
    to_time: Any = None,
    time_field: Any = START_FIELD,
    *,
    since: Any = None,
    default_window: bool = False,
    field: str | None = None,
) -> Range:
    """The checked time range of a read, with the default window when asked and none is given.

    ``since`` is the deprecated alias of ``from_time`` (the caller warns).
    """
    start = _time_of("from_time", from_time)
    end = _time_of("to_time", to_time)
    if time_field not in TIME_FIELDS:
        raise ValueError(f'time_field must be "startTime" or "endTime"; got {time_field!r}')
    if since is not None:
        if start is not None:
            raise ValueError("pass from_time or since (deprecated), not both")
        start = _time_of("since", since)
    if start is not None and end is not None and start >= end:
        name = "since" if since is not None else "from_time"
        raise ValueError(
            f"{name} must be before to_time; got {start.isoformat()} and {end.isoformat()}"
        )
    if default_window and start is None and end is None:
        now = datetime.now(timezone.utc) - DEFAULT_TIME_WINDOW
        start = now.replace(microsecond=now.microsecond // 1000 * 1000)
    return Range(field=field or time_field, from_time=start, to_time=end)


def sort_of(sort: Any, default_order: Literal["asc", "desc"]) -> tuple[str, bool]:
    """``(field, descending)`` of a checked sort, by default ``startTime`` in ``default_order``."""
    if sort is None:
        return START_FIELD, default_order == "desc"
    if (
        not isinstance(sort, tuple | list)
        or len(sort) != 2
        or sort[0] not in TIME_FIELDS
        or sort[1] not in ("asc", "desc")
    ):
        raise ValueError(
            'sort must be (field, order): field "startTime" or "endTime", '
            f'order "asc" or "desc"; got {sort!r}'
        )
    return str(sort[0]), sort[1] == "desc"


def query_of(
    filters: dict[str, Any],
    range_: Range,
    *,
    exclude_test_runs_default: bool,
    language: str,
    method: str,
    without: frozenset[str] = frozenset(),
) -> SpanQuery:
    """The span query of the shared filters (see ``SpanFilters``), checked.

    *without* names filters the read does not take (an unexpected keyword).
    """
    unknown = sorted(set(filters) - (FILTER_NAMES - without))
    if unknown:
        raise TypeError(f"{method}() got an unexpected keyword argument {unknown[0]!r}")
    terms: list[tuple[str, list[Any]]] = []
    for key, field_name in TERM_FILTERS:
        values = values_of(key, filters.get(key))
        if values:
            terms.append((field_name, list(values)))
    attributes = filters.get("attributes")
    if attributes is not None:
        if not isinstance(attributes, dict):
            raise ValueError("attributes must be a dict of attribute names to values")
        for key, value in attributes.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"attributes: {key!r} is not an attribute name")
            if not isinstance(value, str | int | float | bool):
                raise ValueError(
                    f'attributes: the value of "{key}" must be a string, number or boolean'
                )
            terms.append((f"attributes.{key}", [value]))
    min_ns = _duration_of("min_duration_ms", filters.get("min_duration_ms"))
    max_ns = _duration_of("max_duration_ms", filters.get("max_duration_ms"))
    if min_ns is not None and max_ns is not None and min_ns > max_ns:
        raise ValueError("min_duration_ms must not be greater than max_duration_ms")
    ppl_filter = None
    if filters.get("ppl_filter") is not None:
        if language != "ppl":
            raise ValueError('ppl_filter needs query_language="ppl"')
        ppl_filter = ppl_filter_of(filters["ppl_filter"])
    exclude = _bool_of("exclude_test_runs", filters.get("exclude_test_runs"))
    return SpanQuery(
        range=range_,
        trace_ids=values_of("trace_ids", filters.get("trace_ids")),
        session_ids=values_of("session_id", filters.get("session_id")),
        terms=terms,
        is_root=_bool_of("is_root", filters.get("is_root")),
        has_error=_bool_of("has_error", filters.get("has_error")),
        min_duration_ns=min_ns,
        max_duration_ns=max_ns,
        ppl_filter=ppl_filter,
        exclude_test_runs=exclude_test_runs_default if exclude is None else exclude,
    )


# ---------------------------------------------------------------------------
# DSL
# ---------------------------------------------------------------------------


def iso(value: datetime) -> str:
    """ISO 8601 UTC: milliseconds for a whole millisecond, else microseconds."""
    text = value.strftime("%Y-%m-%dT%H:%M:%S.%f")
    return (text[:-3] if value.microsecond % 1000 == 0 else text) + "Z"


def dsl_range(range_: Range) -> list[dict[str, Any]]:
    """The DSL range clause of a time range (none when unbounded)."""
    if not range_.bounded:
        return []
    bounds: dict[str, str] = {}
    if range_.from_time is not None:
        bounds["gte"] = iso(range_.from_time)
    if range_.to_time is not None:
        bounds["lt"] = iso(range_.to_time)
    return [{"range": {range_.field: bounds}}]


def _any_of(fields: tuple[str, ...], clause: Any) -> dict[str, Any]:
    return {"bool": {"should": [clause(f) for f in fields], "minimum_should_match": 1}}


def dsl_filters(q: SpanQuery) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The DSL ``(filter, must_not)`` clauses of a span query."""
    flt: list[dict[str, Any]] = []
    must_not: list[dict[str, Any]] = []
    if q.trace_ids:
        ids = q.trace_ids
        flt.append(
            {"term": {TRACE_ID_FIELD: ids[0]}}
            if len(ids) == 1
            else {"terms": {TRACE_ID_FIELD: ids}}
        )
    if q.session_ids:
        sessions = q.session_ids
        flt.append(_any_of(CONVERSATION_FIELDS, lambda f: {"terms": {f: sessions}}))
    if q.with_session:
        flt.append(_any_of(CONVERSATION_FIELDS, lambda f: {"exists": {"field": f}}))
    if q.test_runs_only:
        flt.append({"exists": {"field": TEST_RUN_FIELD}})
    for field_name, values in q.terms:
        flt.append({"terms": {field_name: values}})
    if q.is_root is not None:
        (flt if q.is_root else must_not).append({"term": {PARENT_FIELD: ""}})
    if q.has_error is not None:
        (flt if q.has_error else must_not).append({"term": {STATUS_FIELD: ERROR_STATUS}})
    if q.min_duration_ns is not None or q.max_duration_ns is not None:
        bounds: dict[str, int] = {}
        if q.min_duration_ns is not None:
            bounds["gte"] = q.min_duration_ns
        if q.max_duration_ns is not None:
            bounds["lte"] = q.max_duration_ns
        flt.append({"range": {DURATION_FIELD: bounds}})
    flt.extend(dsl_range(q.range))
    if q.exclude_test_runs:
        must_not.append({"exists": {"field": TEST_RUN_FIELD}})
    return flt, must_not


def dsl_query(q: SpanQuery, *extra: dict[str, Any]) -> dict[str, Any]:
    """The DSL ``bool`` query of a span query, with *extra* filter clauses."""
    flt, must_not = dsl_filters(q)
    body: dict[str, Any] = {"filter": [*extra, *flt]}
    if must_not:
        body["must_not"] = must_not
    return {"bool": body}


# ---------------------------------------------------------------------------
# PPL
# ---------------------------------------------------------------------------


def _ppl_literal(value: datetime) -> str:
    """The PPL text of a UTC time: fraction without trailing zeros, as ``cast(... as string)``."""
    text = value.strftime("%Y-%m-%d %H:%M:%S.%f").rstrip("0").rstrip(".")
    return _ppl.quote(text)


def _whole_ms(value: datetime) -> datetime:
    return value.replace(microsecond=value.microsecond // 1000 * 1000)


def _ppl_ms(value: datetime) -> str:
    return _ppl.quote(value.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])


def ppl_range(range_: Range) -> list[str]:
    """PPL conditions of a time range, exact to the nanosecond.

    PPL compares a time field with a literal at the field's full precision,
    but reads the literal to the millisecond only. A bound on a whole
    millisecond is a plain comparison; within the millisecond of a finer
    bound, the field's text decides (``cast(... as string)``, which has no
    trailing zeros, like the literal).
    """
    name = _ppl.field(range_.field)
    text = f"cast({name} as string)"
    conditions = []
    one_ms = timedelta(milliseconds=1)
    if range_.from_time is not None:
        start = range_.from_time
        floor = _whole_ms(start)
        if floor == start:
            conditions.append(f"{name} >= {_ppl_ms(start)}")
        else:
            conditions.append(
                f"{name} >= {_ppl_ms(floor)} and ({name} >= {_ppl_ms(floor + one_ms)}"
                f" or {text} >= {_ppl_literal(start)})"
            )
    if range_.to_time is not None:
        end = range_.to_time
        floor = _whole_ms(end)
        if floor == end:
            conditions.append(f"{name} < {_ppl_ms(end)}")
        else:
            conditions.append(
                f"{name} < {_ppl_ms(floor + one_ms)} and ({name} < {_ppl_ms(floor)}"
                f" or {text} < {_ppl_literal(end)})"
            )
    return conditions


def _ppl_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return repr(value)
    if isinstance(value, float):
        # PPL has no exponent literal (1e-07 is a syntax error): plain decimal, with a
        # point so a large value (1e21) is a decimal literal, not an integer over a long.
        text = format(Decimal(repr(value)), "f")
        return text if "." in text else f"{text}.0"
    return _ppl.quote(value)


def ppl_fields(q: SpanQuery) -> tuple[str, ...]:
    """Every field the PPL conditions of *q* may name (mapped or not)."""
    names = [
        *CONVERSATION_FIELDS,
        TEST_RUN_FIELD,
        PARENT_FIELD,
        STATUS_FIELD,
        DURATION_FIELD,
        START_FIELD,
        END_FIELD,
        *(name for name, _ in q.terms),
    ]
    if q.range.bounded:
        names.append(q.range.field)
    return tuple(dict.fromkeys(names))


def ppl_conditions(q: SpanQuery, missing: frozenset[str]) -> list[str] | None:
    """The PPL conditions of a span query, naming only mapped fields.

    ``None`` when nothing can match: a filter on a field the index does not
    map (in *missing*).
    """
    conditions: list[str] = []
    if q.trace_ids:
        ids = q.trace_ids
        conditions.append(
            f"{TRACE_ID_FIELD} = {_ppl.quote(ids[0])}"
            if len(ids) == 1
            else f"{TRACE_ID_FIELD} in {_ppl.quote_list(ids)}"
        )
    if q.session_ids or q.with_session:
        fields = [f for f in CONVERSATION_FIELDS if f not in missing]
        if not fields:
            return None
        sessions = q.session_ids
        branches = [
            f"{_ppl.field(f)} in {_ppl.quote_list(sessions)}"
            if sessions
            else f"isnotnull({_ppl.field(f)})"
            for f in fields
        ]
        conditions.append("(" + " or ".join(branches) + ")")
    if q.test_runs_only:
        if TEST_RUN_FIELD in missing:
            return None
        conditions.append(f"isnotnull({_ppl.field(TEST_RUN_FIELD)})")
    for field_name, values in q.terms:
        if field_name in missing:
            return None
        conditions.append(
            f"{_ppl.field(field_name)} in ({', '.join(_ppl_value(v) for v in values)})"
        )
    if q.is_root is not None:
        if PARENT_FIELD in missing:
            return None
        conditions.append(f"{_ppl.field(PARENT_FIELD)} {'=' if q.is_root else '!='} ''")
    if q.has_error is not None:
        status = _ppl.field(STATUS_FIELD)
        if q.has_error:
            if STATUS_FIELD in missing:
                return None
            conditions.append(f"{status} = {ERROR_STATUS}")
        elif STATUS_FIELD not in missing:
            conditions.append(f"(isnull({status}) or {status} != {ERROR_STATUS})")
    if q.min_duration_ns is not None or q.max_duration_ns is not None:
        if DURATION_FIELD in missing:
            return None
        if q.min_duration_ns is not None:
            conditions.append(f"{DURATION_FIELD} >= {q.min_duration_ns}")
        if q.max_duration_ns is not None:
            conditions.append(f"{DURATION_FIELD} <= {q.max_duration_ns}")
    if q.ppl_filter is not None:
        conditions.append(f"({q.ppl_filter})")
    if q.exclude_test_runs and TEST_RUN_FIELD not in missing:
        conditions.append(f"isnull({_ppl.field(TEST_RUN_FIELD)})")
    if q.range.bounded:
        if q.range.field in missing:
            return None
        conditions.extend(ppl_range(q.range))
    return conditions

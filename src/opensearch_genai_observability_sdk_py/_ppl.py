# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""PPL helpers for ``OpenSearchTraceRetriever(query_language="ppl")``.

Quoting of values and index names, the field errors that tell the reader a
field is not mapped yet, and the mapping of PPL rows back to the span and
event document shape that ``_search`` returns (``_source``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

PPL_PATH = "/_plugins/_ppl"

# Containers whose keys are OTel attribute names (dotted, stored as is in
# _source). PPL returns them as nested objects: they are flattened back.
_ATTRIBUTE_CONTAINERS = ("attributes",)
_NESTED_WITH_ATTRIBUTES = ("resource", "instrumentationScope")
_LISTS_WITH_ATTRIBUTES = ("events", "links")
_TIME_FIELDS = (
    "startTime",
    "endTime",
    "start_time",
    "end_time",
    "time",
    "observedTime",
    "@timestamp",
)

# "2026-12-02 00:35:01.490194281" (PPL) -> "2026-12-02T00:35:01.490194281Z" (_source).
_PPL_TIMESTAMP = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}(?:\.\d+)?)$")

# How PPL names a field it cannot find, across plugin versions.
_FIELD_ERRORS = (
    re.compile(r"Field \[([^\]]+)\] not found"),
    re.compile(r"can't resolve Symbol\(namespace=FIELD_NAME, name=([^)]+)\)"),
)


def quote(value: Any) -> str:
    """A PPL string literal: single quotes, with ``\\`` and ``'`` escaped."""
    text = str(value).replace("\\", "\\\\").replace("'", "''")
    return f"'{text}'"


def quote_list(values: Iterable[Any]) -> str:
    """``('a', 'b')`` for an ``in`` condition."""
    return "(" + ", ".join(quote(v) for v in values) + ")"


def field(name: str) -> str:
    """A field name in backticks, so dotted and special names parse."""
    return f"`{name.replace('`', '')}`"


def source(index: str) -> str:
    """``source=`` of an index, pattern or comma-separated list, each in backticks."""
    parts = [p.strip() for p in index.split(",") if p.strip()]
    return "source=" + ",".join(field(p) for p in parts)


def missing_field(error: Any) -> str | None:
    """The field a PPL error says is not mapped, else ``None``.

    ``error`` is the error body (``TransportError.info``) or its text.
    """
    if isinstance(error, dict):
        body = error.get("error", error)
        if isinstance(body, dict):
            context = body.get("context")
            if isinstance(context, dict) and context.get("requested_field"):
                return str(context["requested_field"])
            text = f"{body.get('reason', '')} {body.get('details', '')}"
        else:
            text = str(body)
    else:
        text = str(error)
    for pattern in _FIELD_ERRORS:
        match = pattern.search(text)
        if match:
            return match.group(1).strip("`")
    return None


def is_index_not_found(error: Any) -> bool:
    """Whether a PPL error says the index (or pattern) matches no index."""
    return (
        re.search(r"index_not_found|no such index|IndexNotFoundException", str(error), re.I)
        is not None
    )


def is_ppl_unavailable(status: Any, error: Any) -> bool:
    """Whether a PPL error says the cluster has no PPL endpoint (no SQL plugin).

    OpenSearch answers ``no handler found for uri [/_plugins/_ppl]`` (400 or
    405); a proxy or a service without the route answers 404, which is not
    about a missing index. The same rule as the TypeScript SDK.
    """
    if status not in (400, 404, 405):
        return False
    text = str(error)
    if "no handler found for uri" in text.lower():
        return True
    return status == 404 and not is_index_not_found(error)


def rows(response: dict[str, Any]) -> list[dict[str, Any]]:
    """PPL ``schema`` + ``datarows`` as one dict per row (column name -> value)."""
    names = [c.get("name", "") for c in response.get("schema", [])]
    return [dict(zip(names, row, strict=False)) for row in response.get("datarows", [])]


def _flatten(value: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"gen_ai": {"agent": {"name": "x"}}}`` -> ``{"gen_ai.agent.name": "x"}``."""
    flat: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, dict):
            flat.update(_flatten(item, f"{name}."))
        elif item is not None:
            flat[name] = item
    return flat


def _timestamp(value: Any) -> Any:
    """A PPL timestamp in the ISO 8601 form Data Prepper stores.

    PPL drops trailing zeros of the fraction (``.88727724``); Data Prepper
    writes 3, 6 or 9 digits (Java ``Instant``), so the fraction is padded to
    the next multiple of 3.
    """
    if isinstance(value, str):
        match = _PPL_TIMESTAMP.match(value)
        if match:
            clock, _, fraction = match.group(2).partition(".")
            if fraction:
                width = -(-len(fraction) // 3) * 3
                clock = f"{clock}.{fraction.ljust(width, '0')}"
            return f"{match.group(1)}T{clock}Z"
    return value


def iso_time(value: Any) -> str:
    """A PPL time as the ISO 8601 text Data Prepper stores (``""`` for none)."""
    return str(_timestamp(value)) if value is not None else ""


def time_key(value: Any) -> str:
    """Sort key of an ISO 8601 UTC timestamp, with the fraction padded to nanoseconds."""
    text = str(value or "").rstrip("Z")
    clock, _, fraction = text.partition(".")
    return f"{clock}.{fraction.ljust(9, '0')}"


def _with_flat_attributes(obj: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in obj.items() if v is not None}
    attrs = out.get("attributes")
    if isinstance(attrs, dict):
        out["attributes"] = _flatten(attrs)
    for name in _TIME_FIELDS:
        if name in out:
            out[name] = _timestamp(out[name])
    return out


def _put(doc: dict[str, Any], column: str, value: Any) -> None:
    """Put a column into the document, a dotted column into its container."""
    for container in _ATTRIBUTE_CONTAINERS:
        if column.startswith(f"{container}."):
            doc.setdefault(container, {})[column[len(container) + 1 :]] = value
            return
    for container in _NESTED_WITH_ATTRIBUTES:
        if column.startswith(f"{container}.attributes."):
            key = column[len(container) + len(".attributes.") :]
            doc.setdefault(container, {}).setdefault("attributes", {})[key] = value
            return
    doc[column] = value


def to_document(row: dict[str, Any]) -> dict[str, Any]:
    """Map one PPL row to the ``_source`` shape of the same span or event.

    PPL returns object fields as nested objects (``attributes.gen_ai.agent``
    ...) and timestamps as ``YYYY-MM-DD HH:MM:SS.fff``; ``_source`` keeps the
    attribute names dotted (``attributes["gen_ai.agent.name"]``) and ISO 8601
    timestamps. Columns without a value are left out, like absent fields,
    except ``events`` and ``links``: PPL returns an empty array as null, and
    they become ``[]`` again.
    """
    doc: dict[str, Any] = {}
    for column, value in row.items():
        if value is None:
            if column in _LISTS_WITH_ATTRIBUTES:
                doc[column] = []  # PPL returns an empty array as null
            continue
        if column in _ATTRIBUTE_CONTAINERS and isinstance(value, dict):
            doc.setdefault(column, {}).update(_flatten(value))
        elif column in _NESTED_WITH_ATTRIBUTES and isinstance(value, dict):
            doc[column] = _with_flat_attributes(value)
        elif column in _LISTS_WITH_ATTRIBUTES and isinstance(value, list):
            doc[column] = [_with_flat_attributes(v) if isinstance(v, dict) else v for v in value]
        elif column in _TIME_FIELDS:
            doc[column] = _timestamp(value)
        else:
            _put(doc, column, value)
    return doc

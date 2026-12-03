# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""An in-memory stand-in for the ``_search`` API, for the queries the retriever builds.

It evaluates ``bool`` (``filter``, ``must_not``, ``should`` with or without
``minimum_should_match``), ``term``, ``terms``, ``exists``, ``range`` and
``constant_score``; sorts (with ``unmapped_type``, ``_score`` and
``search_after``); ``collapse`` with ``from`` / ``size``; and ``terms``
aggregations with ``min`` / ``max`` sub-aggregations and their ``order``.
Times compare to the nanosecond, as on a ``date_nanos`` field.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

_MISSING = object()


def lookup(doc: dict[str, Any], path: str) -> Any:
    """A field of a span document: dotted names inside ``attributes`` containers kept whole."""
    if path in doc:
        return doc[path]
    head, _, rest = path.partition(".")
    if rest and isinstance(doc.get(head), dict):
        return lookup(doc[head], rest)
    return _MISSING


def _time_key(value: Any) -> str:
    """A sortable UTC time key, to the nanosecond, of the formats OpenSearch stores:
    ISO 8601 with Z or a +00:00 offset, or epoch milliseconds."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        stamp = datetime.fromtimestamp(value / 1000, timezone.utc)
        return stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(value % 1000):03d}000000"
    text = str(value).replace(" ", "T")
    if text.endswith("+00:00"):
        text = text[: -len("+00:00")]
    text = text.rstrip("Z")
    clock, _, fraction = text.partition(".")
    return f"{clock}.{fraction.ljust(9, '0')}"


def _epoch_ns(value: Any) -> int:
    """The sort value OpenSearch returns for a date_nanos field: epoch nanoseconds."""
    key = _time_key(value)
    clock, _, fraction = key.partition(".")
    seconds = int(datetime.fromisoformat(clock + "+00:00").timestamp())
    return seconds * 10**9 + int(fraction)


def _is_time(field: str) -> bool:
    return field in ("startTime", "endTime", "@timestamp")


def _matches(query: dict[str, Any], doc: dict[str, Any]) -> bool:
    ((kind, spec),) = query.items()
    if kind == "bool":
        if not all(_matches(q, doc) for q in spec.get("filter", [])):
            return False
        if any(_matches(q, doc) for q in spec.get("must_not", [])):
            return False
        should = spec.get("should", [])
        need = spec.get("minimum_should_match", 0)
        return sum(_matches(q, doc) for q in should) >= need
    if kind == "constant_score":
        return _matches(spec["filter"], doc)
    if kind == "term":
        ((field, value),) = spec.items()
        return lookup(doc, field) == value
    if kind == "terms":
        ((field, values),) = spec.items()
        return lookup(doc, field) in values
    if kind == "exists":
        return lookup(doc, spec["field"]) not in (_MISSING, None)
    if kind == "range":
        ((field, bounds),) = spec.items()
        value = lookup(doc, field)
        if value in (_MISSING, None):
            return False
        key = _time_key(value) if _is_time(field) else value
        conv = _time_key if _is_time(field) else (lambda v: v)
        if "gte" in bounds and not key >= conv(bounds["gte"]):
            return False
        if "lt" in bounds and not key < conv(bounds["lt"]):
            return False
        if "gt" in bounds and not key > conv(bounds["gt"]):
            return False
        return not ("lte" in bounds and not key <= conv(bounds["lte"]))
    raise AssertionError(f"query not supported by the fake: {kind}")


def _score(query: dict[str, Any], doc: dict[str, Any]) -> int:
    spec = query.get("bool", {})
    return sum(_matches(q, doc) for q in spec.get("should", []))


def _sort_key(doc: dict[str, Any], score: int, sort: list[dict[str, Any]]) -> list[Any]:
    key: list[Any] = []
    for clause in sort:
        ((field, spec),) = clause.items()
        if field == "_score":
            key.append(score)
            continue
        value = lookup(doc, field)
        if _is_time(field):
            # Time fields sort by epoch nanoseconds, as on date_nanos (the sort value returned).
            key.append(-1 if value in (_MISSING, None) else _epoch_ns(value))
            continue
        key.append("" if value in (_MISSING, None) else value)
    return key


def _ordered(docs: list[tuple[dict, int]], sort: list[dict[str, Any]]) -> list[tuple[dict, int]]:
    out = list(docs)
    for i in reversed(range(len(sort))):
        ((field, spec),) = sort[i].items()
        order = spec if isinstance(spec, str) else spec.get("order", "asc")
        out.sort(
            key=lambda pair, i=i: _sort_key(pair[0], pair[1], sort)[i], reverse=order == "desc"
        )
    return out


def _epoch_ms(value: Any) -> float:
    text = _time_key(value)
    clock, _, fraction = text.partition(".")
    seconds = datetime.fromisoformat(clock + "+00:00").timestamp()
    return seconds * 1000 + int(fraction[:3])


def _selected(selector: dict[str, Any], bucket: dict[str, Any]) -> bool:
    """A bucket_selector of the retriever's shape: ``params.k <op> params.k0``."""
    ((name, path),) = selector["buckets_path"].items()
    value = bucket[path]["value"]
    k0 = selector["script"]["params"]["k0"]
    op = selector["script"]["source"].split()[1]
    if value is None:
        return False
    return {"==": value == k0, "<": value < k0, ">": value > k0}[op]


def _bucket_sorted(spec: dict[str, Any], buckets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = list(buckets)
    for clause in reversed(spec.get("sort", [])):
        ((field, how),) = clause.items()
        desc = how.get("order") == "desc"
        if field == "_key":
            out.sort(key=lambda b: b["key"], reverse=desc)
        else:
            # Buckets without a value last either way.
            known = [b for b in out if b[field]["value"] is not None]
            known.sort(key=lambda b, f=field: b[f]["value"], reverse=desc)
            out = known + [b for b in out if b[field]["value"] is None]
    return out[: spec.get("size", len(out))]


class FakeDsl:
    """``client.search(index=..., body=...)`` over a list of span documents."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.docs = docs
        self.bodies: list[dict[str, Any]] = []

    def search(self, index: str | None = None, body: dict[str, Any] | None = None, **_: Any):
        body = body or {}
        self.bodies.append(body)
        query = body.get("query", {"bool": {}})
        hits = [(d, _score(query, d)) for d in self.docs if _matches(query, d)]
        if "aggs" in body:
            return {"aggregations": self._aggs(body["aggs"], [d for d, _ in hits])}
        sort = body.get("sort", [])
        hits = _ordered(hits, sort)
        if "collapse" in body:
            field = body["collapse"]["field"]
            seen: set[Any] = set()
            collapsed = []
            for d, s in hits:
                if lookup(d, field) not in seen:
                    seen.add(lookup(d, field))
                    collapsed.append((d, s))
            hits = collapsed
        if "search_after" in body:
            after = body["search_after"]
            hits = [(d, s) for d, s in hits if self._after(_sort_key(d, s, sort), after, sort)]
        start = body.get("from", 0)
        page = hits[start : start + body.get("size", 10)]
        return {"hits": {"hits": [{"_source": d, "sort": _sort_key(d, s, sort)} for d, s in page]}}

    @staticmethod
    def _after(key: list[Any], after: list[Any], sort: list[dict[str, Any]]) -> bool:
        for value, last, clause in zip(key, after, sort, strict=True):
            ((_, spec),) = clause.items()
            desc = (spec if isinstance(spec, str) else spec.get("order")) == "desc"
            if value != last:
                return value < last if desc else value > last
        return False

    def _composite(self, spec: dict[str, Any], docs: list[dict[str, Any]]) -> dict[str, Any]:
        """A composite aggregation on one terms source, paged on its key, with metrics."""
        composite = spec["composite"]
        ((source, source_spec),) = composite["sources"][0].items()
        field = source_spec["terms"]["field"]
        groups: dict[Any, list[dict]] = {}
        for d in docs:
            value = lookup(d, field)
            if value not in (_MISSING, None):
                groups.setdefault(value, []).append(d)
        keys = sorted(groups)
        if "after" in composite:
            keys = [k for k in keys if k > composite["after"][source]]
        keys = keys[: composite.get("size", 10)]
        buckets = []
        for key in keys:
            bucket: dict[str, Any] = {"key": {source: key}, "doc_count": len(groups[key])}
            for sub, sub_spec in spec.get("aggs", {}).items():
                ((fn, args),) = sub_spec.items()
                values = [
                    lookup(m, args["field"])
                    for m in groups[key]
                    if lookup(m, args["field"]) not in (_MISSING, None)
                ]
                picked = (min if fn == "min" else max)(values, key=_time_key) if values else None
                bucket[sub] = {"value": _epoch_ms(picked) if picked is not None else None}
            buckets.append(bucket)
        out: dict[str, Any] = {"buckets": buckets}
        if buckets:
            out["after_key"] = buckets[-1]["key"]
        return out

    def _aggs(self, aggs: dict[str, Any], docs: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, spec in aggs.items():
            if "composite" in spec:
                out[name] = self._composite(spec, docs)
                continue
            terms = spec["terms"]
            groups: dict[Any, list[dict]] = {}
            for d in docs:
                value = lookup(d, terms["field"])
                if value not in (_MISSING, None):
                    groups.setdefault(value, []).append(d)
            buckets = []
            for key, members in groups.items():
                bucket: dict[str, Any] = {"key": key, "doc_count": len(members)}
                for sub, sub_spec in spec.get("aggs", {}).items():
                    if "terms" in sub_spec:
                        bucket[sub] = self._aggs({sub: sub_spec}, members)[sub]
                        continue
                    if "bucket_selector" in sub_spec or "bucket_sort" in sub_spec:
                        continue  # pipelines: on the final buckets, below
                    ((fn, args),) = sub_spec.items()
                    values = [
                        lookup(m, args["field"])
                        for m in members
                        if lookup(m, args["field"]) not in (_MISSING, None)
                    ]
                    picked = (
                        (min if fn == "min" else max)(values, key=_time_key) if values else None
                    )
                    bucket[sub] = {"value": _epoch_ms(picked) if picked is not None else None}
                buckets.append(bucket)
            order = terms.get("order")
            if isinstance(order, list):
                # [{sub: direction}, {"_key": direction}]: the sub value, ties by key.
                ((sub, direction),) = order[0].items()
                buckets.sort(key=lambda b: b["key"], reverse=order[1]["_key"] == "desc")
                buckets.sort(
                    key=lambda b: (b[sub]["value"] is None, b[sub]["value"] or 0),
                    reverse=direction == "desc",
                )
            elif order:
                ((sub, direction),) = order.items()
                # A bucket without a value sorts as infinity, as OpenSearch's min does.
                buckets.sort(
                    key=lambda b: (
                        b[sub]["value"] is None,
                        b[sub]["value"] or 0,
                        b["key"],
                    ),
                    reverse=direction == "desc",
                )
            else:
                buckets.sort(key=lambda b: (-b["doc_count"], b["key"]))
            size = terms.get("size", 10)
            kept = buckets[:size]
            for sub_spec in spec.get("aggs", {}).values():
                if "bucket_selector" in sub_spec:
                    kept = [b for b in kept if _selected(sub_spec["bucket_selector"], b)]
            for sub_spec in spec.get("aggs", {}).values():
                if "bucket_sort" in sub_spec:
                    kept = _bucket_sorted(sub_spec["bucket_sort"], kept)
            out[name] = {
                "buckets": kept,
                "sum_other_doc_count": sum(b["doc_count"] for b in buckets[size:]),
            }
        return out


def span(
    trace_id: str,
    span_id: str,
    start: str,
    end: str | None = None,
    *,
    parent: str = "",
    service: str = "svc",
    name: str = "span",
    status: int | None = None,
    duration_ns: int | None = None,
    resource: dict[str, Any] | None = None,
    **attributes: Any,
) -> dict[str, Any]:
    """A span document as Data Prepper stores it (attribute keys with dots, ``__`` for ``.``)."""
    doc: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent,
        "serviceName": service,
        "name": name,
        "startTime": start,
        "endTime": end or start,
        "attributes": {k.replace("__", "."): v for k, v in attributes.items()},
    }
    if status is not None:
        doc["status"] = {"code": status}
    if duration_ns is not None:
        doc["durationInNanos"] = duration_ns
    if resource is not None:
        doc["resource"] = {"attributes": resource}
    return doc

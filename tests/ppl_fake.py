# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""A small stand-in for ``POST /_plugins/_ppl`` that pages like OpenSearch 3.10.

It answers the query shapes the retriever builds, from rows given up front:

* span reads (``| sort `startTime`, traceId, `spanId``` and the per-millisecond
  ``| sort traceId, `spanId```), with the keyset conditions the retriever adds;
* ``stats ... by traceId`` reads (``latest``, ``first_start``, ``results``), with
  the keyset and ``having`` conditions after ``stats``.

As in OpenSearch, a timestamp literal compares to the millisecond while rows
sort to the nanosecond, and every answer is cut to ``cap`` rows (the cluster's
``plugins.query.size_limit``) without an error. The retriever's base filter
(the part in parentheses) is not evaluated: the rows given are the matches.
"""

from __future__ import annotations

import re
from typing import Any

_TOKEN = re.compile(
    r"\s*(cast\(`startTime` as string\)|`[^`]+`|'(?:[^'\\]|\\.|'')*'|<=|>=|=|<|>|\(|\)"
    r"|and\b|or\b|[A-Za-z_]+)"
)
_SPAN_COLUMNS = ("traceId", "spanId", "parentSpanId", "startTime", "attributes")


def _ms(value: Any) -> str:
    """``YYYY-MM-DD HH:MM:SS.mmm`` of a PPL timestamp (the precision of literals)."""
    text = str(value)
    clock, _, fraction = text.partition(".")
    return f"{clock}.{fraction.ljust(3, '0')[:3]}"


def _nanos(value: Any) -> str:
    clock, _, fraction = str(value).partition(".")
    return f"{clock}.{fraction.ljust(9, '0')}"


def _unquote(literal: str) -> str:
    """The text of a PPL string literal, read as OpenSearch reads it.

    A backslash before a quote or a backslash, or a doubled enclosing quote,
    stands for that one character.
    """
    quote, body, out, i = literal[0], literal[1:-1], [], 0
    while i < len(body):
        ch = body[i]
        nxt = body[i + 1] if i + 1 < len(body) else ""
        if (ch == "\\" and nxt in ("'", '"', "\\")) or (ch == quote and nxt == quote):
            ch, i = nxt, i + 1
        out.append(ch)
        i += 1
    return "".join(out)


def _predicate(text: str, *, time_column: str | None, literal: str = "_nanos") -> Any:
    """Compile a retriever keyset condition to a function of a row."""
    tokens = _TOKEN.findall(text)
    out = []
    for tok in tokens:
        name = tok.strip("`")
        if tok.startswith("cast("):
            out.append("_nanos(r['startTime'])")  # its text, to the nanosecond
            continue
        if tok.startswith("'"):
            value = _unquote(tok)
            is_time = time_column and re.match(r"\d{4}-", value)
            out.append(f"{literal}({value!r})" if is_time else repr(value))
        elif tok == "=":
            out.append("==")
        elif tok in ("and", "or", "(", ")", "<", ">", "<=", ">="):
            out.append(tok)
        elif tok == "isnotnull":
            out.append("_notnull")
        else:
            out.append(f"_ms(r[{name!r}])" if name == time_column else f"r[{name!r}]")
    code = " ".join(out)

    def keep(r: dict[str, Any]) -> bool:
        try:
            env = {"_ms": _ms, "_nanos": _nanos, "_notnull": lambda v: v is not None}
            return bool(eval(code, env, {"r": r}))  # noqa: S307 - test helper, own input
        except TypeError:  # a null compared with a value: no match, as in SQL
            return False

    return keep


def _trace_ids_of(where: str) -> set[str] | None:
    """The trace ids of a ``traceId in (...)`` condition in the base filter, if any."""
    match = re.search(r"traceId in \(([^)]*)\)", where)
    if match:
        return {_unquote(v.strip()) for v in match.group(1).split(",")}
    one = re.search(r"traceId = ('(?:[^'\\]|\\.|'')*')", where)
    return {_unquote(one.group(1))} if one else None


def _extra_after_base(where: str) -> str:
    """The conditions after the retriever's parenthesized base filter."""
    depth = 0
    for i, ch in enumerate(where):
        depth += ch == "("
        depth -= ch == ")"
        if depth == 0:
            rest = where[i + 1 :].strip()
            return rest[len("and ") :] if rest.startswith("and ") else rest
    return ""


class FakePpl:
    def __init__(
        self,
        *,
        spans: list[dict[str, Any]] | None = None,
        aggregates: dict[str, list[dict[str, Any]]] | None = None,
        cap: int = 10000,
        errors: list[Exception | None] | None = None,
        by_trace_ids: bool = False,
    ) -> None:
        # by_trace_ids: also apply a base ``traceId in (...)`` condition to span reads.
        self.by_trace_ids = by_trace_ids
        # sub_ms: the engine aggregates times below the millisecond (the raw key keeps
        # the finer fraction; the retriever's eval cuts it to the millisecond).
        self.sub_ms = False
        self.errors = list(errors or [])
        self.spans = spans or []
        self.aggregates = aggregates or {}
        self.cap = cap
        self.queries: list[str] = []

    def __call__(self, method: str, path: str, body: dict[str, Any]) -> dict[str, Any]:
        query = body["query"]
        self.queries.append(query)
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:  # None: answer this one, raise a later one
                raise error
        head = int(re.search(r"\| head (\d+)$", query).group(1))  # type: ignore[union-attr]
        if " | stats " in query:
            rows = self._aggregate(query)
        elif "| eval sdk_page_key = cast(" in query:
            rows = self._by_trace(query)
        else:
            rows = self._spans(query)
        rows = rows[: min(head, self.cap)]
        columns = list(rows[0]) if rows else ["traceId"]
        return {
            "schema": [{"name": c} for c in columns],
            "datarows": [[r.get(c) for c in columns] for r in rows],
        }

    def _by_trace(self, query: str) -> list[dict[str, Any]]:
        """A whole-trace read: the spans of some traces sorted by trace id, start time
        (as text) and span id, with the keyset condition after the eval."""
        base, _, rest = query.partition(" | eval ")
        ids = _trace_ids_of(base)
        rows = [
            {**r, "sdk_page_key": _nanos(r["startTime"])}
            for r in self.spans
            if ids is None or r["traceId"] in ids
        ]
        for stage in rest.rsplit(" | sort ", 1)[0].split(" | ")[1:]:
            if stage.startswith("where "):
                keep = _predicate(stage[len("where ") :], time_column=None)
                rows = [r for r in rows if keep(r)]
        return sorted(rows, key=lambda r: (r["traceId"], r["sdk_page_key"], r["spanId"]))

    def _spans(self, query: str) -> list[dict[str, Any]]:
        where = query.split(" | where ", 1)[1].split(" | sort ", 1)[0]
        extra = _extra_after_base(where)
        keep = _predicate(extra, time_column="startTime") if extra else (lambda r: True)
        ids = _trace_ids_of(where) if self.by_trace_ids else None
        rows = [r for r in self.spans if keep(r) and (ids is None or r["traceId"] in ids)]
        return sorted(rows, key=lambda r: (_nanos(r["startTime"]), r["traceId"], r["spanId"]))

    def _aggregate(self, query: str) -> list[dict[str, Any]]:
        column = re.search(r" as (\w+) by traceId", query).group(1)  # type: ignore[union-attr]
        rows = list(self.aggregates.get(column, []))
        metric = re.search(r"(min|max)\(`(\w+)`\) as (\w+) by traceId", query)
        per_value = re.search(r"by traceId, `([^`]+)` \| eval (\w+) = ", query)
        if self.by_trace_ids and column not in self.aggregates and metric and per_value:
            # A (trace, value) read: each value of the field with its earliest start.
            fn, field, _ = metric.groups()
            path, alias = per_value.groups()
            ids = _trace_ids_of(query.split(" | stats ", 1)[0])
            firsts: dict[tuple[str, Any], list[str]] = {}
            for r in self.spans:
                value: Any = r
                for part in path.split("."):
                    value = value.get(part) if isinstance(value, dict) else None
                if value in (None, "") or (ids is not None and r["traceId"] not in ids):
                    continue
                firsts.setdefault((r["traceId"], value), []).append(r[field])
            rows = [
                {column: _ms(min(v, key=_nanos)), "traceId": t, path: val, alias: val}
                for (t, val), v in firsts.items()
            ]
        elif (
            self.by_trace_ids
            and "| stats count() as spans by traceId" in query
            and " and " not in query.split(" | stats ", 1)[0]
        ):
            # A span count of some traces (the retriever's budget read).
            ids = _trace_ids_of(query.split(" | stats ", 1)[0])
            per_trace: dict[str, int] = {}
            for r in self.spans:
                if ids is None or r["traceId"] in ids:
                    per_trace[r["traceId"]] = per_trace.get(r["traceId"], 0) + 1
            rows = [{"spans": n, "traceId": t} for t, n in per_trace.items()]
        elif self.by_trace_ids and column not in self.aggregates and metric:
            # Computed from the span rows (all of them match), to the millisecond.
            fn, field, _ = metric.groups()
            by_trace: dict[str, list[str]] = {}
            for r in self.spans:
                by_trace.setdefault(r["traceId"], []).append(r[field])
            pick = min if fn == "min" else max
            ids = _trace_ids_of(query.split(" | stats ", 1)[0])
            rows = []
            for tid, values in by_trace.items():
                known = [v for v in values if v is not None]
                if ids is None or tid in ids:
                    best = pick(known, key=_nanos) if known else None
                    key = None if best is None else (_nanos(best) if self.sub_ms else _ms(best))
                    row = {column: key, "traceId": tid, "spans": len(values)}
                    if "| eval sdk_key = substring(date_format(" in query:
                        # The key at the millisecond, as fixed-width text.
                        row["sdk_key"] = None if best is None else _nanos(best)[:23]
                    rows.append(row)
        # Every where stage after the stats (an eval only names a column computed above).
        after_stats = query.split(" by traceId", 1)[1].rsplit(" | sort ", 1)[0]
        for stage in after_stats.split(" | ")[1:]:
            if stage.startswith("where "):
                keep = _predicate(stage[len("where ") :], time_column=None)
                rows = [r for r in rows if keep(r)]
        sort = query.rsplit(" | sort ", 1)[1].split(" | head ", 1)[0]
        for part in reversed([p.strip() for p in sort.split(",")]):
            desc = part.startswith("- ")
            name = part[2:] if desc else part
            known = sorted(
                (r for r in rows if r[name] is not None), key=lambda r, n=name: r[n], reverse=desc
            )
            # Nulls sort last either way.
            rows = known + [r for r in rows if r[name] is None]
        return rows


def span(
    trace_id: str,
    span_id: str,
    start: str,
    *,
    parent: str = "",
    op: str = "invoke_agent",
) -> dict[str, Any]:
    """A PPL span row (nested attributes, PPL timestamp format)."""
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "parentSpanId": parent,
        "name": f"{op} {span_id}",
        "startTime": start,
        "attributes": {"gen_ai": {"operation": {"name": op}}},
    }

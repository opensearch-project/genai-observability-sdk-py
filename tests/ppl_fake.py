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
    return literal[1:-1].replace("''", "'").replace("\\\\", "\\")


def _predicate(text: str, *, time_column: str | None) -> Any:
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
            out.append(f"_nanos({value!r})" if is_time else repr(value))
        elif tok == "=":
            out.append("==")
        elif tok in ("and", "or", "(", ")", "<", ">", "<=", ">="):
            out.append(tok)
        else:
            out.append(f"_ms(r[{name!r}])" if name == time_column else f"r[{name!r}]")
    code = " ".join(out)

    def keep(r: dict[str, Any]) -> bool:
        try:
            env = {"_ms": _ms, "_nanos": _nanos}
            return bool(eval(code, env, {"r": r}))  # noqa: S307 - test helper, own input
        except TypeError:  # a null compared with a value: no match, as in SQL
            return False

    return keep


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
    ) -> None:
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
        else:
            rows = self._spans(query)
        rows = rows[: min(head, self.cap)]
        columns = list(rows[0]) if rows else ["traceId"]
        return {
            "schema": [{"name": c} for c in columns],
            "datarows": [[r.get(c) for c in columns] for r in rows],
        }

    def _spans(self, query: str) -> list[dict[str, Any]]:
        where = query.split(" | where ", 1)[1].split(" | sort ", 1)[0]
        extra = _extra_after_base(where)
        keep = _predicate(extra, time_column="startTime") if extra else (lambda r: True)
        rows = [r for r in self.spans if keep(r)]
        return sorted(rows, key=lambda r: (_nanos(r["startTime"]), r["traceId"], r["spanId"]))

    def _aggregate(self, query: str) -> list[dict[str, Any]]:
        column = re.search(r" as (\w+) by traceId", query).group(1)  # type: ignore[union-attr]
        rows = list(self.aggregates.get(column, []))
        after_stats = query.split(" by traceId", 1)[1]
        if after_stats.startswith(" | where "):
            extra = after_stats[len(" | where ") :].split(" | sort ", 1)[0]
            keep = _predicate(extra, time_column=None)
            rows = [r for r in rows if keep(r)]
        sort = query.rsplit(" | sort ", 1)[1].split(" | head ", 1)[0]
        for part in reversed([p.strip() for p in sort.split(",")]):
            desc = part.startswith("- ")
            name = part[2:] if desc else part
            known = sorted((r for r in rows if r[name] is not None), key=lambda r, n=name: r[n])
            # Nulls sort last either way.
            rows = (known[::-1] if desc else known) + [r for r in rows if r[name] is None]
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

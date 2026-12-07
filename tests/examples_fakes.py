# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Fake services for the example smoke tests (tests/test_examples_smoke.py).

One HTTP server on 127.0.0.1 stands in for everything an example talks to:

* an OTLP/HTTP receiver (``/v1/traces``, ``/v1/logs``, protobuf, optionally gzip) that
  keeps the spans and evaluation events it gets;
* a scripted model behind the Amazon Bedrock runtime API (``converse``,
  ``converse-stream`` in the AWS event-stream framing, ``invoke`` for Anthropic message
  bodies and Titan embeddings), the OpenAI chat completions API (plain and streamed) and
  the Anthropic messages API;
* an OpenSearch stand-in: ``POST /_plugins/_ppl`` over the spans and evaluation events
  received so far (a small PPL interpreter for the queries the SDK and the examples
  send), ``_search`` answered with no hits, and a cluster info document.

The scripted model plays the travel assistant: offered tools and no tool result since
the last user message, it calls every offered tool once (a ``city`` argument is the
capitalized word after "to", "in" or "for" in the user text, default Paris); after tool
results it answers with a short text built from them. Without tools it is a judge: it
answers one JSON object, an instance of the JSON schema in the prompt when there is one,
else an object with the fields the examples' judges read.
"""

from __future__ import annotations

import gzip
import json
import re
import struct
import threading
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote

from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

# --- OTLP -------------------------------------------------------------------------------


def _any_value(value: Any) -> Any:
    kind = value.WhichOneof("value")
    if kind is None:
        return None
    if kind == "array_value":
        return [_any_value(v) for v in value.array_value.values]
    if kind == "kvlist_value":
        return {kv.key: _any_value(kv.value) for kv in value.kvlist_value.values}
    if kind == "bytes_value":
        return value.bytes_value.hex()
    return getattr(value, kind)


def _attributes(items: Any) -> dict[str, Any]:
    return {kv.key: _any_value(kv.value) for kv in items}


def _ppl_time(nanos: int) -> str:
    """A PPL timestamp, ``YYYY-MM-DD HH:MM:SS.fffffffff`` (UTC)."""
    import datetime as _dt

    seconds, fraction = divmod(nanos, 1_000_000_000)
    clock = _dt.datetime.fromtimestamp(seconds, tz=_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    return f"{clock}.{fraction:09d}"


def decode_spans(body: bytes) -> list[dict[str, Any]]:
    request = ExportTraceServiceRequest.FromString(body)
    spans = []
    for resource_spans in request.resource_spans:
        resource = _attributes(resource_spans.resource.attributes)
        for scope_spans in resource_spans.scope_spans:
            for span in scope_spans.spans:
                spans.append(
                    {
                        "name": span.name,
                        "trace_id": span.trace_id.hex(),
                        "span_id": span.span_id.hex(),
                        "parent_span_id": span.parent_span_id.hex(),
                        "start": span.start_time_unix_nano,
                        "end": span.end_time_unix_nano,
                        "status_code": span.status.code,
                        "kind": span.kind,
                        "attributes": _attributes(span.attributes),
                        "resource": resource,
                        "scope": scope_spans.scope.name,
                    }
                )
    return spans


def decode_logs(body: bytes) -> list[dict[str, Any]]:
    request = ExportLogsServiceRequest.FromString(body)
    records = []
    for resource_logs in request.resource_logs:
        resource = _attributes(resource_logs.resource.attributes)
        for scope_logs in resource_logs.scope_logs:
            for record in scope_logs.log_records:
                records.append(
                    {
                        "event_name": record.event_name,
                        "trace_id": record.trace_id.hex(),
                        "span_id": record.span_id.hex(),
                        "time": record.time_unix_nano or record.observed_time_unix_nano,
                        "attributes": _attributes(record.attributes),
                        "body": _any_value(record.body),
                        "resource": resource,
                    }
                )
    return records


def _span_doc(span: dict[str, Any]) -> dict[str, Any]:
    """The span as Data Prepper indexes it, flat (dotted field names)."""
    doc: dict[str, Any] = {
        "traceId": span["trace_id"],
        "spanId": span["span_id"],
        "parentSpanId": span["parent_span_id"],
        "name": span["name"],
        "kind": span["kind"],
        "startTime": _ppl_time(span["start"]),
        "endTime": _ppl_time(span["end"]),
        "durationInNanos": span["end"] - span["start"],
        "serviceName": span["resource"].get("service.name", ""),
        "status.code": span["status_code"],
    }
    for key, value in span["attributes"].items():
        doc[f"attributes.{key}"] = value
    for key, value in span["resource"].items():
        doc[f"resource.attributes.{key}"] = value
    if not span["parent_span_id"] and span["attributes"].get("gen_ai.operation.name"):
        doc["attributes.derived.gen_ai.is_root"] = True
    return doc


def _log_doc(record: dict[str, Any]) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "eventName": record["event_name"],
        "traceId": record["trace_id"],
        "spanId": record["span_id"],
        "time": _ppl_time(record["time"]),
        "@timestamp": _ppl_time(record["time"]),
        "serviceName": record["resource"].get("service.name", ""),
    }
    for key, value in record["attributes"].items():
        doc[f"attributes.{key}"] = value
    return doc


def _nest(flat: dict[str, Any]) -> dict[str, Any]:
    """Dotted field names to nested objects (a leaf that clashes with an object is kept flat)."""
    out: dict[str, Any] = {}
    for key, value in flat.items():
        parts = key.split(".")
        node = out
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                node = None  # type: ignore[assignment]
                break
            node = child
        if node is not None and not isinstance(node.get(parts[-1]), dict):
            node[parts[-1]] = value
    return out


# --- A small PPL interpreter --------------------------------------------------------------

_TOKEN = re.compile(
    r"\s*(`[^`]*`|'(?:[^'\\]|\\.|'')*'|<=|>=|!=|==|=|<|>|\(|\)|,|-?\d+(?:\.\d+)?|[A-Za-z_@][\w.@]*)"
)


class _Expr:
    """Recursive-descent parser for PPL boolean and value expressions."""

    def __init__(self, text: str) -> None:
        self.tokens = [t for t in _TOKEN.findall(text) if t.strip()]
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.tokens[self.pos]
        if expected is not None and tok.lower() != expected:
            raise ValueError(f"PPL: expected {expected}, got {tok}")
        self.pos += 1
        return tok

    def parse(self) -> Any:
        node = self.or_()
        if self.peek() is not None:
            raise ValueError(f"PPL: unexpected {self.peek()}")
        return node

    def or_(self) -> Any:
        node = self.and_()
        while (self.peek() or "").lower() == "or":
            self.take()
            node = ("or", node, self.and_())
        return node

    def and_(self) -> Any:
        node = self.not_()
        while (self.peek() or "").lower() == "and":
            self.take()
            node = ("and", node, self.not_())
        return node

    def not_(self) -> Any:
        if (self.peek() or "").lower() == "not":
            self.take()
            return ("not", self.not_())
        return self.compare()

    def compare(self) -> Any:
        left = self.value()
        op = (self.peek() or "").lower()
        if op in ("=", "==", "!=", "<", ">", "<=", ">="):
            self.take()
            return ("cmp", op, left, self.value())
        if op == "in":
            self.take()
            self.take("(")
            items = [self.value()]
            while self.peek() == ",":
                self.take()
                items.append(self.value())
            self.take(")")
            return ("in", left, items)
        if op == "like":
            self.take()
            return ("like", left, self.value())
        return left

    def value(self) -> Any:
        tok = self.take()
        low = tok.lower()
        if tok == "(":
            node = self.or_()
            self.take(")")
            return node
        if tok.startswith("'"):
            return ("lit", tok[1:-1].replace("''", "'").replace("\\'", "'"))
        if re.fullmatch(r"-?\d+(?:\.\d+)?", tok):
            return ("lit", float(tok) if "." in tok else int(tok))
        if low in ("true", "false"):
            return ("lit", low == "true")
        if low == "null":
            return ("lit", None)
        if self.peek() == "(":  # a function call
            self.take("(")
            args = []
            while self.peek() != ")":
                arg = self.or_()
                if (self.peek() or "").lower() == "as":  # cast(x as string)
                    self.take()
                    self.take()
                args.append(arg)
                if self.peek() == ",":
                    self.take()
            self.take(")")
            return ("fn", low, args)
        return ("field", tok.strip("`"))


def _like(value: Any, pattern: str) -> bool:
    regex = "".join(".*" if c == "%" else "." if c == "_" else re.escape(c) for c in pattern)
    return isinstance(value, str) and re.fullmatch(regex, value, re.IGNORECASE) is not None


def _evaluate(node: Any, row: dict[str, Any]) -> Any:
    kind = node[0]
    if kind == "lit":
        return node[1]
    if kind == "field":
        return row.get(node[1])
    if kind == "and":
        return bool(_evaluate(node[1], row)) and bool(_evaluate(node[2], row))
    if kind == "or":
        return bool(_evaluate(node[1], row)) or bool(_evaluate(node[2], row))
    if kind == "not":
        return not _evaluate(node[1], row)
    if kind == "in":
        value = _evaluate(node[1], row)
        return value in [_evaluate(item, row) for item in node[2]]
    if kind == "like":
        return _like(_evaluate(node[1], row), _evaluate(node[2], row))
    if kind == "cmp":
        _, op, left, right = node
        a, b = _evaluate(left, row), _evaluate(right, row)
        if op in ("=", "=="):
            return a == b
        if op == "!=":
            return a is not None and a != b
        if a is None or b is None:
            return False
        try:
            return {"<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
        except TypeError:
            return {"<": str(a) < str(b), ">": str(a) > str(b)}.get(op, False)
    if kind == "fn":
        name, args = node[1], [_evaluate(a, row) for a in node[2]]
        if name == "isnull":
            return args[0] is None or args[0] == ""
        if name == "isnotnull":
            return not (args[0] is None or args[0] == "")
        if name == "cast":
            return None if args[0] is None else str(args[0])
        if name == "date_format":
            return args[0]
        if name == "substring":
            text = "" if args[0] is None else str(args[0])
            start = int(args[1]) - 1
            return text[start : start + int(args[2])] if len(args) > 2 else text[start:]
        if name in ("lower", "upper"):
            return None if args[0] is None else getattr(str(args[0]), name)()
        if name in ("abs",):
            return abs(args[0])
        raise ValueError(f"PPL: unsupported function {name}")
    raise ValueError(f"PPL: unsupported node {kind}")


def _split_pipes(query: str) -> list[str]:
    """Split a query at the pipes outside quotes and backticks."""
    parts, current, quote = [], [], ""
    for ch in query:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = ""
        elif ch in "'`":
            quote = ch
            current.append(ch)
        elif ch == "|":
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append("".join(current).strip())
    return parts


def _split_commas(text: str) -> list[str]:
    parts, depth, current = [], 0, []
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append("".join(current).strip())
    return [p for p in parts if p]


def _sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (1, "")
    return (0, value if isinstance(value, int | float) else str(value))


def run_ppl(query: str, docs_for: Any) -> dict[str, Any]:
    """Answer a PPL query: ``{"schema": [...], "datarows": [...]}``."""
    stages = _split_pipes(query)
    source = re.match(r"(?i)source\s*=\s*(.+)", stages[0])
    if source is None:
        raise ValueError(f"PPL: no source in {query}")
    rows = [dict(d) for d in docs_for(source.group(1).strip().strip("`"))]
    columns: list[str] | None = None
    for stage in stages[1:]:
        command, _, rest = stage.partition(" ")
        command = command.lower()
        if command == "where":
            expr = _Expr(rest).parse()
            rows = [r for r in rows if _evaluate(expr, r)]
        elif command == "eval":
            for assignment in _split_commas(rest):
                name, _, text = assignment.partition("=")
                expr = _Expr(text).parse()
                for r in rows:
                    r[name.strip().strip("`")] = _evaluate(expr, r)
                if columns is not None:
                    columns.append(name.strip().strip("`"))
        elif command == "stats":
            aggs_text, _, by_text = rest.partition(" by ")
            by = [b.strip().strip("`") for b in _split_commas(by_text)]
            groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for r in rows:
                groups.setdefault(tuple(r.get(b) for b in by), []).append(r)
            out = []
            names = []
            for key, members in groups.items():
                result: dict[str, Any] = {}
                for agg in _split_commas(aggs_text):
                    m = re.match(r"(\w+)\((.*)\)(?:\s+as\s+(\S+))?", agg, re.IGNORECASE)
                    if m is None:
                        raise ValueError(f"PPL: unsupported aggregation {agg}")
                    fn, arg, alias = m.group(1).lower(), m.group(2).strip("` "), m.group(3)
                    alias = (alias or agg).strip("`")
                    values = [r.get(arg) for r in members if arg and r.get(arg) is not None]
                    if fn == "count":
                        result[alias] = len(values) if arg else len(members)
                    elif fn in ("max", "min"):
                        result[alias] = (max if fn == "max" else min)(values) if values else None
                    elif fn == "sum":
                        result[alias] = sum(values)
                    elif fn == "avg":
                        result[alias] = sum(values) / len(values) if values else None
                    elif fn in ("distinct_count", "dc"):
                        result[alias] = len(set(map(str, values)))
                    else:
                        raise ValueError(f"PPL: unsupported aggregation {fn}")
                    if alias not in names:
                        names.append(alias)
                result.update(dict(zip(by, key, strict=True)))
                out.append(result)
            rows = out
            columns = names + by
        elif command == "sort":
            for part in reversed(_split_commas(rest)):
                desc = part.startswith("-")
                name = part.lstrip("-+ ").strip("`")
                known = [r for r in rows if r.get(name) is not None]
                known.sort(key=lambda r, n=name: _sort_key(r.get(n)), reverse=desc)
                rows = known + [r for r in rows if r.get(name) is None]
        elif command == "head":
            rows = rows[: int(rest.split()[0])]
        elif command == "fields":
            columns = [f.strip().strip("`") for f in _split_commas(rest)]
        else:
            raise ValueError(f"PPL: unsupported command {command}")
    if columns is None:  # whole documents, nested as OpenSearch returns them
        nested = [_nest(r) for r in rows]
        columns = sorted({k for r in nested for k in r})
        return {
            "schema": [{"name": c, "type": "string"} for c in columns],
            "datarows": [[r.get(c) for c in columns] for r in nested],
            "total": len(nested),
            "size": len(nested),
        }
    return {
        "schema": [{"name": c, "type": "string"} for c in columns],
        "datarows": [[r.get(c) for c in columns] for r in rows],
        "total": len(rows),
        "size": len(rows),
    }


# --- The scripted model -------------------------------------------------------------------

_CITY = re.compile(r"\b(?:to|in|for)\s+([A-Z][a-zA-Z]+)")
_JUDGE_FIELDS: dict[str, Any] = {
    # One object with the fields the examples' judges and the eval libraries read.
    "score": 5,  # the examples' judges grade 1 to 5
    "pass": True,
    "passed": True,
    "verdict": "yes",
    "result": "yes",
    "label": "pass",
    "reason": "The answer uses the tool data.",
    "reasoning": "The answer uses the tool data.",
    "rationale": "The answer uses the tool data.",
    "explanation": "The answer uses the tool data.",
    "statements": ["The answer uses the tool data."],
    "truths": ["The answer uses the tool data."],
    "claims": ["The answer uses the tool data."],
    "verdicts": [{"verdict": "yes", "reason": "The answer uses the tool data."}],
    "steps": ["Check the answer against the tool data."],
}


def _instance(schema: dict[str, Any], defs: dict[str, Any], name: str = "") -> Any:
    """A value that satisfies a JSON schema (the shapes pydantic writes)."""
    if "$ref" in schema:
        return _instance(defs[schema["$ref"].rsplit("/", 1)[-1]], defs, name)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            options = [s for s in schema[key] if s.get("type") != "null"] or schema[key]
            return _instance(options[0], defs, name)
    if "enum" in schema:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    kind = schema.get("type", "object")
    if kind == "object":
        props = schema.get("properties", {})
        return {k: _instance(v, defs, k) for k, v in props.items()}
    if kind == "array":
        return [_instance(schema.get("items", {"type": "string"}), defs, name)]
    if kind == "integer":
        return 1
    if kind == "number":
        return 1.0
    if kind == "boolean":
        return True
    if name in ("verdict", "result"):
        return "yes"
    return "The answer uses the tool data."


def _schema_in(text: str) -> dict[str, Any] | None:
    """The first JSON schema (an object with "properties") in a prompt."""
    start = text.find("{")
    decoder = json.JSONDecoder()
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(text, start)
        except ValueError:
            value = None
        if isinstance(value, dict) and isinstance(value.get("properties"), dict):
            return value
        start = text.find("{", start + 1)
    return None


def judge_reply(prompt: str) -> str:
    schema = _schema_in(prompt)
    if schema is not None:
        return json.dumps(_instance(schema, schema.get("$defs", schema.get("definitions", {}))))
    return json.dumps(_JUDGE_FIELDS)


def _args_for(schema: dict[str, Any], user_text: str) -> dict[str, Any]:
    match = _CITY.search(user_text)
    city = match.group(1) if match else "Paris"
    props = (schema or {}).get("properties", {})
    required = set((schema or {}).get("required", props))
    args: dict[str, Any] = {}
    for key, prop in props.items():
        if key not in required:
            continue
        if key == "city" or prop.get("type", "string") == "string":
            args[key] = city if key == "city" else prop.get("default", city)
        else:
            args[key] = _instance(prop, schema.get("$defs", {}), key)
    return args


def answer_from(results: list[str], user_text: str) -> str:
    match = _CITY.search(user_text)
    city = match.group(1) if match else "Paris"
    joined = " ".join(results)
    if not results or "no data" in joined.lower() or "error" in joined.lower():
        return f"I have no data for {city}, so I cannot plan this trip."
    return f"Here is a short plan for {city}. " + " ".join(r[:300] for r in results)


class Turn:
    """What the model decided: tool calls (name, args) or a text answer."""

    def __init__(self, calls: list[tuple[str, dict[str, Any]]], text: str) -> None:
        self.calls = calls
        self.text = text


def decide(
    tools: list[tuple[str, dict[str, Any]]],
    user_text: str,
    tool_results: list[str] | None,
    prompt: str,
) -> Turn:
    """``tool_results`` is None when no tool ran since the last user message."""
    if tools and tool_results is None:
        return Turn([(name, _args_for(schema, user_text)) for name, schema in tools], "")
    if tools or tool_results is not None:
        return Turn([], answer_from(tool_results or [], user_text))
    return Turn([], judge_reply(prompt))


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(_text_of(c) for c in content)
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return content["text"]
        if "json" in content:
            return json.dumps(content["json"])
        if "content" in content:
            return _text_of(content["content"])
    return ""


# Bedrock Converse ---------------------------------------------------------------------------


def _converse_turn(body: dict[str, Any]) -> Turn:
    tools = [
        (t["toolSpec"]["name"], t["toolSpec"].get("inputSchema", {}).get("json", {}))
        for t in (body.get("toolConfig") or {}).get("tools", [])
        if "toolSpec" in t
    ]
    user_text, results = "", None
    for message in body.get("messages", []):
        blocks = message.get("content", [])
        if message.get("role") == "user":
            texts = [b["text"] for b in blocks if "text" in b]
            got = [
                _text_of(b["toolResult"].get("content", [])) for b in blocks if "toolResult" in b
            ]
            if got:
                results = (results or []) + got
            elif texts:
                user_text, results = " ".join(texts), None
    prompt = " ".join(_text_of(s) for s in body.get("system", [])) + " " + user_text
    if not tools:
        prompt += " " + " ".join(_text_of(m.get("content")) for m in body.get("messages", []))
    return decide(tools, user_text, results, prompt)


def converse_response(body: dict[str, Any]) -> dict[str, Any]:
    turn = _converse_turn(body)
    if turn.calls:
        content = [
            {"toolUse": {"toolUseId": f"tooluse_{uuid.uuid4().hex[:12]}", "name": n, "input": a}}
            for n, a in turn.calls
        ]
        stop = "tool_use"
    else:
        content, stop = [{"text": turn.text}], "end_turn"
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop,
        "usage": {"inputTokens": 20, "outputTokens": 10, "totalTokens": 30},
        "metrics": {"latencyMs": 1},
    }


def _event(event_type: str, payload: dict[str, Any]) -> bytes:
    """One AWS event-stream message (string headers, JSON payload)."""
    headers = b""
    for name, value in (
        (":event-type", event_type),
        (":content-type", "application/json"),
        (":message-type", "event"),
    ):
        raw = value.encode()
        headers += bytes([len(name)]) + name.encode() + b"\x07" + struct.pack(">H", len(raw)) + raw
    body = json.dumps(payload).encode()
    total = 12 + len(headers) + len(body) + 4
    prelude = struct.pack(">II", total, len(headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + headers + body
    return message + struct.pack(">I", zlib.crc32(message))


def converse_stream(body: dict[str, Any]) -> bytes:
    response = converse_response(body)
    out = [_event("messageStart", {"role": "assistant"})]
    for i, block in enumerate(response["output"]["message"]["content"]):
        if "toolUse" in block:
            use = block["toolUse"]
            start = {"toolUse": {"toolUseId": use["toolUseId"], "name": use["name"]}}
            out.append(_event("contentBlockStart", {"contentBlockIndex": i, "start": start}))
            delta = {"toolUse": {"input": json.dumps(use["input"])}}
        else:
            delta = {"text": block["text"]}
        out.append(_event("contentBlockDelta", {"contentBlockIndex": i, "delta": delta}))
        out.append(_event("contentBlockStop", {"contentBlockIndex": i}))
    out.append(_event("messageStop", {"stopReason": response["stopReason"]}))
    out.append(_event("metadata", {"usage": response["usage"], "metrics": {"latencyMs": 1}}))
    return b"".join(out)


# Anthropic messages (direct and on Bedrock) ------------------------------------------------


def anthropic_response(body: dict[str, Any]) -> dict[str, Any]:
    tools = [(t["name"], t.get("input_schema", {})) for t in body.get("tools", []) or []]
    user_text, results = "", None
    for message in body.get("messages", []):
        content = message.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content}]
        if message.get("role") == "user":
            got = [_text_of(b.get("content")) for b in blocks if b.get("type") == "tool_result"]
            texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
            if got:
                results = (results or []) + got
            elif texts:
                user_text, results = " ".join(texts), None
    system = body.get("system", "")
    prompt = _text_of(system) + " " + " ".join(_text_of(m.get("content")) for m in body["messages"])
    turn = decide(tools, user_text, results, prompt)
    if turn.calls:
        content = [
            {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:12]}", "name": n, "input": a}
            for n, a in turn.calls
        ]
        stop = "tool_use"
    else:
        content, stop = [{"type": "text", "text": turn.text}], "end_turn"
    return {
        "id": f"msg_{uuid.uuid4().hex[:12]}",
        "type": "message",
        "role": "assistant",
        "model": body.get("model", "claude-fake"),
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 10},
    }


# OpenAI chat completions ---------------------------------------------------------------------


def chat_completion(body: dict[str, Any]) -> dict[str, Any]:
    tools = [
        (t["function"]["name"], t["function"].get("parameters", {}))
        for t in body.get("tools", []) or []
        if t.get("type") == "function"
    ]
    user_text, results = "", None
    for message in body.get("messages", []):
        role = message.get("role")
        if role == "tool":
            results = (results or []) + [_text_of(message.get("content"))]
        elif role == "user":
            user_text, results = _text_of(message.get("content")), None
    prompt = " ".join(_text_of(m.get("content")) for m in body.get("messages", []))
    rf = body.get("response_format") or {}
    if not tools and rf.get("type") == "json_schema":
        prompt += " " + json.dumps(rf.get("json_schema", {}).get("schema", {}))
    turn = decide(tools, user_text, results, prompt)
    if turn.calls:
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": n, "arguments": json.dumps(a)},
                }
                for n, a in turn.calls
            ],
        }
        finish = "tool_calls"
    else:
        message, finish = {"role": "assistant", "content": turn.text}, "stop"
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": 1_700_000_000,
        "model": body.get("model", "gpt-fake"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    }


def chat_completion_chunks(body: dict[str, Any]) -> bytes:
    full = chat_completion(body)
    choice = full["choices"][0]
    base = {k: full[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    delta: dict[str, Any] = {"role": "assistant", "content": choice["message"]["content"]}
    if choice["message"].get("tool_calls"):
        delta["tool_calls"] = [
            {"index": i, **call} for i, call in enumerate(choice["message"]["tool_calls"])
        ]
    chunks = [
        base | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        base | {"choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
        base | {"choices": [], "usage": full["usage"]},
    ]
    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


# --- The server -------------------------------------------------------------------------------


def _empty_aggregations(aggs: dict[str, Any]) -> dict[str, Any]:
    """The answer of a search with no hits to the aggregations asked for."""
    out: dict[str, Any] = {}
    for name, spec in aggs.items():
        if not isinstance(spec, dict):
            continue
        result: dict[str, Any] = {"buckets": [], "doc_count": 0, "value": None}
        sub_aggs = spec.get("aggs") or spec.get("aggregations")
        if sub_aggs:
            result.update(_empty_aggregations(sub_aggs))
        out[name] = result
    return out


class FakeServices:
    """Start with ``FakeServices()``; ``env()`` points an example at it; ``close()`` stops it."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self.logs: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str]] = []
        self.model_calls = 0
        self.errors: list[str] = []
        self._lock = threading.Lock()
        services = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:  # quiet
                pass

            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                data = self.rfile.read(length) if length else b""
                if self.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return data

            def _send(self, status: int, payload: Any, content_type: str = "") -> None:
                if isinstance(payload, bytes):
                    data = payload
                else:
                    data = json.dumps(payload).encode()
                    content_type = content_type or "application/json"
                self.send_response(status)
                self.send_header("Content-Type", content_type or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                services.requests.append(("GET", self.path))
                if self.path.split("?")[0] in ("/", ""):
                    self._send(200, {"version": {"number": "3.3.0", "distribution": "opensearch"}})
                elif "/_cat/indices" in self.path:
                    self._send(200, [])
                elif "/_cluster/health" in self.path:
                    self._send(200, {"status": "green", "number_of_nodes": 1})
                else:
                    self._send(200, {})

            def do_HEAD(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_PUT(self) -> None:  # noqa: N802
                self._body()
                services.requests.append(("PUT", self.path))
                self._send(200, {"acknowledged": True})

            def do_POST(self) -> None:  # noqa: N802
                path = unquote(self.path.split("?")[0])
                raw = self._body()
                services.requests.append(("POST", path))
                try:
                    self._post(path, raw)
                except Exception as e:  # report it to the test, answer a 500
                    services.errors.append(f"{path}: {type(e).__name__}: {e}")
                    self._send(500, {"error": {"type": type(e).__name__, "reason": str(e)}})

            def _post(self, path: str, raw: bytes) -> None:
                if path.endswith("/v1/traces"):
                    spans = decode_spans(raw)
                    with services._lock:
                        services.spans.extend(spans)
                    self._send(200, b"", "application/x-protobuf")
                elif path.endswith("/v1/metrics"):  # a library's own metrics: dropped
                    self._send(200, b"", "application/x-protobuf")
                elif path.endswith("/v1/logs"):
                    records = decode_logs(raw)
                    with services._lock:
                        services.logs.extend(records)
                    self._send(200, b"", "application/x-protobuf")
                elif path.startswith("/model/"):
                    self._bedrock(path, json.loads(raw or b"{}"))
                elif path.endswith("/chat/completions"):
                    services.model_calls += 1
                    body = json.loads(raw)
                    if body.get("stream"):
                        self._send(200, chat_completion_chunks(body), "text/event-stream")
                    else:
                        self._send(200, chat_completion(body))
                elif path.endswith("/v1/messages"):
                    services.model_calls += 1
                    self._send(200, anthropic_response(json.loads(raw)))
                elif path.endswith("/embeddings"):
                    body = json.loads(raw)
                    inputs = body.get("input")
                    count = len(inputs) if isinstance(inputs, list) else 1
                    data = [
                        {"object": "embedding", "index": i, "embedding": [0.1] * 8}
                        for i in range(count)
                    ]
                    self._send(200, {"object": "list", "data": data, "model": "fake"})
                elif path == "/_plugins/_ppl":
                    self._send(200, run_ppl(json.loads(raw)["query"], services.docs_for))
                elif path.endswith("/_search") or path.endswith("/_count"):
                    body = json.loads(raw or b"{}")
                    hits = {"total": {"value": 0, "relation": "eq"}, "hits": []}
                    answer = {"took": 1, "timed_out": False, "hits": hits, "count": 0}
                    aggs = body.get("aggs") or body.get("aggregations")
                    if aggs:
                        answer["aggregations"] = _empty_aggregations(aggs)
                    self._send(200, answer)
                else:
                    self._send(404, {"error": f"no fake for POST {path}"})

            def _bedrock(self, path: str, body: dict[str, Any]) -> None:
                services.model_calls += 1
                action = path.rsplit("/", 1)[-1]
                if action == "converse":
                    self._send(200, converse_response(body))
                elif action == "converse-stream":
                    self._send(200, converse_stream(body), "application/vnd.amazon.eventstream")
                elif action == "invoke" and "inputText" in body:  # Titan embeddings
                    self._send(200, {"embedding": [0.1] * 8, "inputTextTokenCount": 3})
                elif action == "invoke" and "messages" in body:  # Anthropic on Bedrock
                    self._send(200, anthropic_response(body))
                else:
                    self._send(400, {"message": f"no fake for Bedrock {action}"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def docs_for(self, index: str) -> list[dict[str, Any]]:
        with self._lock:
            if "evaluation" in index:
                return [
                    _log_doc(r) for r in self.logs if r["event_name"] == "gen_ai.evaluation.result"
                ]
            if "span" in index:
                return [_span_doc(s) for s in self.spans]
        return []

    def env(self) -> dict[str, str]:
        """Environment variables that point an example at the fakes."""
        return {
            "OTEL_EXPORTER_OTLP_ENDPOINT": self.url,
            "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
            "OTEL_BSP_SCHEDULE_DELAY": "200",
            "OTEL_BLRP_SCHEDULE_DELAY": "200",
            "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": self.url,
            "AWS_BEDROCK_RUNTIME_ENDPOINT": self.url,  # LiteLLM's name for it
            "AWS_ACCESS_KEY_ID": "AKIAFAKEFAKEFAKEFAKE",
            "AWS_SECRET_ACCESS_KEY": "fake-secret-key",
            "AWS_SESSION_TOKEN": "fake-session-token",
            "AWS_REGION": "us-west-2",
            "AWS_DEFAULT_REGION": "us-west-2",
            "AWS_EC2_METADATA_DISABLED": "true",
            "OPENAI_API_KEY": "sk-fake",
            "OPENAI_BASE_URL": f"{self.url}/v1",
            "ANTHROPIC_API_KEY": "fake",
            "ANTHROPIC_BASE_URL": self.url,
            "ANTHROPIC_BEDROCK_BASE_URL": self.url,
            "OPENSEARCH_URL": self.url,
            "OPENSEARCH_USER": "admin",
            "OPENSEARCH_PASSWORD": "fake",
            "OPENSEARCH_VERIFY_CERTS": "false",
            # Anything that still tries the network goes to a closed port and fails.
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "http://127.0.0.1:9",
            "NO_PROXY": "127.0.0.1,localhost",
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "DO_NOT_TRACK": "1",
            "DEEPEVAL_TELEMETRY_OPT_OUT": "YES",
            "CREWAI_DISABLE_TELEMETRY": "true",
            "ANONYMIZED_TELEMETRY": "False",
            "HF_HUB_OFFLINE": "1",
        }

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

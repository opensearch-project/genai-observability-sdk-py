# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Mini OTEL Collector: HTTP receiver, prints spans and evaluation events.

No Docker needed. Receives OTLP/HTTP protobuf on port 4318 (MINI_COLLECTOR_PORT) and
pretty-prints every span (/v1/traces) and every log record (/v1/logs),
highlighting gen_ai.evaluation.result events emitted by score().

Requires the collector's own packages (not SDK dependencies):
    pip install fastapi uvicorn

Listens on 127.0.0.1 only; set MINI_COLLECTOR_HOST=0.0.0.0 to accept other hosts (the
receiver has no authentication).

Usage:
    # Terminal 1: start the collector
    python examples/basics/mini_collector_http.py

    # Terminal 2: run the agent
    python examples/basics/multi_agent_planner/run.py
"""

import os

import uvicorn
from fastapi import FastAPI, Request, Response
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

app = FastAPI()

# Colors for terminal output
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
MAGENTA = "\033[95m"
RED = "\033[91m"
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

SPAN_KIND_MAP = {
    "chat": f"{GREEN}chat{RESET}",
    "invoke_agent": f"{CYAN}agent{RESET}",
    "create_agent": f"{CYAN}create_agent{RESET}",
    "execute_tool": f"{YELLOW}tool{RESET}",
    "retrieval": f"{MAGENTA}retrieval{RESET}",
    "embeddings": f"{MAGENTA}embeddings{RESET}",
    "generate_content": f"{GREEN}generate{RESET}",
    "text_completion": f"{GREEN}completion{RESET}",
}


def format_trace_id(tid: bytes) -> str:
    return tid.hex()


def format_span_id(sid: bytes) -> str:
    return sid.hex()


def ns_to_ms(ns: int) -> float:
    return ns / 1_000_000


def attrs_to_dict(kvs) -> dict:
    attrs = {}
    for kv in kvs:
        key = kv.key
        val = kv.value
        if val.HasField("string_value"):
            attrs[key] = val.string_value
        elif val.HasField("int_value"):
            attrs[key] = val.int_value
        elif val.HasField("double_value"):
            attrs[key] = val.double_value
        elif val.HasField("bool_value"):
            attrs[key] = val.bool_value
        else:
            attrs[key] = str(val)
    return attrs


def print_span(span, resource_attrs: dict):
    """Pretty-print a single span."""
    attrs = attrs_to_dict(span.attributes)

    span_kind = attrs.get("gen_ai.operation.name", "")
    is_score = "gen_ai.evaluation.name" in attrs
    kind_label = SPAN_KIND_MAP.get(span_kind, f"{RED}score{RESET}" if is_score else "internal")

    trace_id = format_trace_id(span.trace_id)
    span_id = format_span_id(span.span_id)
    parent_id = format_span_id(span.parent_span_id) if span.parent_span_id else "none (root)"
    duration_ms = ns_to_ms(span.end_time_unix_nano - span.start_time_unix_nano)
    service = resource_attrs.get("service.name", "unknown")

    print(f"\n{BOLD}{'─' * 70}{RESET}")
    print(f"  {BOLD}Span:{RESET} {span.name}  [{kind_label}]  {DIM}{duration_ms:.1f}ms{RESET}")
    print(f"  {DIM}Trace:  {trace_id}{RESET}")
    print(f"  {DIM}Span:   {span_id}{RESET}")
    print(f"  {DIM}Parent: {parent_id}{RESET}")
    print(f"  {DIM}Service: {service}{RESET}")

    # Print interesting attributes
    for key in [
        "gen_ai.provider.name",
        "gen_ai.request.model",
        "gen_ai.agent.name",
        "gen_ai.agent.id",
        "gen_ai.tool.name",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.response.finish_reasons",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.evaluation.name",
        "gen_ai.evaluation.score.value",
        "gen_ai.evaluation.explanation",
        "gen_ai.conversation.id",
    ]:
        if key in attrs:
            val = attrs[key]
            # Truncate long values
            val_str = str(val)
            if len(val_str) > 120:
                val_str = val_str[:120] + "..."
            print(f"  {CYAN}{key}{RESET}: {val_str}")


def print_log_record(record, scope, resource_attrs: dict):
    """Pretty-print a log record (evaluation events in particular)."""
    attrs = attrs_to_dict(record.attributes)
    event_name = record.event_name or "(log)"
    is_eval = event_name == "gen_ai.evaluation.result"
    label = f"{RED}evaluation{RESET}" if is_eval else "log"
    trace_id = record.trace_id.hex() or "none"
    span_id = record.span_id.hex() or "none"

    print(f"\n{BOLD}{'─' * 70}{RESET}")
    print(f"  {BOLD}Event:{RESET} {event_name}  [{label}]  severity={record.severity_number}")
    print(f"  {DIM}Trace:  {trace_id}{RESET}")
    print(f"  {DIM}Span:   {span_id}{RESET}")
    print(f"  {DIM}Scope:  {scope.name} {scope.version}{RESET}")
    print(f"  {DIM}Service: {resource_attrs.get('service.name', 'unknown')}{RESET}")
    for key, val in attrs.items():
        val_str = str(val)
        if len(val_str) > 120:
            val_str = val_str[:120] + "..."
        print(f"  {CYAN}{key}{RESET}: {val_str}")


@app.post("/v1/logs")
@app.post("/opentelemetry/v1/logs")
async def receive_logs(request: Request):
    """OTLP/HTTP logs receiver (evaluation events from score())."""
    body = await request.body()

    req = ExportLogsServiceRequest()
    req.ParseFromString(body)

    count = 0
    for resource_logs in req.resource_logs:
        resource_attrs = attrs_to_dict(resource_logs.resource.attributes)
        for scope_logs in resource_logs.scope_logs:
            for record in scope_logs.log_records:
                print_log_record(record, scope_logs.scope, resource_attrs)
                count += 1

    if count > 0:
        print(f"\n{GREEN}✓ Received {count} log record(s) via HTTP{RESET}\n")

    resp = ExportLogsServiceResponse()
    return Response(
        content=resp.SerializeToString(),
        media_type="application/x-protobuf",
    )


@app.post("/v1/traces")
@app.post("/opentelemetry/v1/traces")
async def receive_traces(request: Request):
    """OTLP/HTTP trace receiver (accepts both OTel Collector and Data Prepper paths)."""
    body = await request.body()

    req = ExportTraceServiceRequest()
    req.ParseFromString(body)

    span_count = 0
    for resource_spans in req.resource_spans:
        # Extract resource attributes
        resource_attrs = {}
        for kv in resource_spans.resource.attributes:
            if kv.value.HasField("string_value"):
                resource_attrs[kv.key] = kv.value.string_value

        for scope_spans in resource_spans.scope_spans:
            for span in scope_spans.spans:
                print_span(span, resource_attrs)
                span_count += 1

    if span_count > 0:
        print(f"\n{GREEN}✓ Received {span_count} span(s) via HTTP{RESET}\n")

    resp = ExportTraceServiceResponse()
    return Response(
        content=resp.SerializeToString(),
        media_type="application/x-protobuf",
    )


if __name__ == "__main__":
    # Loopback by default: this receiver has no authentication. MINI_COLLECTOR_HOST=0.0.0.0
    # listens on every interface (for example for a container), which anyone on the network
    # can then post to.
    host = os.environ.get("MINI_COLLECTOR_HOST", "127.0.0.1")
    port = int(os.environ.get("MINI_COLLECTOR_PORT", "4318"))
    print(f"{BOLD}{'=' * 70}{RESET}")
    print(f"{BOLD}  Mini OTEL Collector — HTTP on port {port}{RESET}")
    print(f"{BOLD}{'=' * 70}{RESET}")
    print("  Listening:")
    print(f"    http://{host}:{port}/v1/traces                    (OTel Collector)")
    print(f"    http://{host}:{port}/opentelemetry/v1/traces      (Data Prepper)")
    print(f"    http://{host}:{port}/v1/logs                      (evaluation events)")
    print(f"    http://{host}:{port}/opentelemetry/v1/logs        (Data Prepper)")
    print("  Protocol:  OTLP/HTTP (protobuf)")
    print()
    print("  Test with:")
    print("    python examples/basics/multi_agent_planner/run.py")
    print(f"{BOLD}{'=' * 70}{RESET}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")

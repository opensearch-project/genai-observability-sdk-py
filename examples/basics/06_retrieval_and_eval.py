# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""06_retrieval_and_eval.py — Retrieve stored traces and evaluate them.

Connects to OpenSearch, retrieves recent agent traces, and shows how to
feed them into an evaluation framework. The eval helper uses strands-agents
as a concrete example but is commented out by default.

Results are written back with score(), which emits a gen_ai.evaluation.result
log event parented to the evaluated span. Data Prepper stores it in the
otel-v1-genai-evaluation index; find_evaluated_trace_ids() checks that index
to skip traces that are already scored.

Prerequisites:
    pip install opensearch-genai-observability-sdk-py[opensearch]
    export OPENSEARCH_PASSWORD=<admin password>
    # optional: OPENSEARCH_URL, OPENSEARCH_USER, OPENSEARCH_VERIFY_CERTS=true

To enable strands evaluation:
    pip install strands-agents-evals
    Then uncomment the evaluate_with_strands() call below.
"""

import os
from datetime import datetime, timedelta, timezone

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever, register, score


def main():
    # Exports the evaluation events (OTLP logs) on the same pipeline as traces.
    provider = register(service_name="trace-evaluator", auto_instrument=False)

    # Reads go through PPL (the SQL plugin); pass query_language="dsl" for _search.
    retriever = OpenSearchTraceRetriever(
        host=os.environ.get("OPENSEARCH_URL", "https://localhost:9200"),
        auth=(os.environ.get("OPENSEARCH_USER", "admin"), os.environ["OPENSEARCH_PASSWORD"]),
        # The local stack has a self-signed certificate; verify it everywhere else.
        verify_certs=os.environ.get("OPENSEARCH_VERIFY_CERTS", "false").lower() == "true",
    )

    # Discover recent traces by their agent root (the span Agent Traces lists:
    # the trace root when it is a GenAI span, or the marked agent span below an
    # HTTP handler). Each carries agent_name and agent_version.
    # Without from_time the read covers the last 15 minutes. evaluate() and
    # Benchmark.case() runs are left out (exclude_test_runs=True by default).
    from_time = datetime.now(timezone.utc) - timedelta(hours=1)
    roots = retriever.list_root_spans(from_time=from_time, max_results=5)
    print(f"Found {len(roots)} recent traces:\n")
    for r in roots:
        agent = f"{r.agent_name} {r.agent_version}".strip() or "no agent"
        print(f"  {r.trace_id[:12]}…  {r.name}  ({r.model or 'no model'}, {agent})")

    if not roots:
        print("No traces found. Send some first with 01_tracing_basics.py")
        return

    # Skip already-evaluated traces. A missing evaluation index means none yet;
    # connection, auth or mapping errors raise, so a failed lookup never makes
    # every trace look unevaluated (which would re-run the judges and write
    # duplicate results).
    # evaluator= counts only this job's results, so traces scored by other
    # evaluators are still judged here.
    trace_ids = [r.trace_id for r in roots]
    already_evaluated = retriever.find_evaluated_trace_ids(trace_ids, evaluator="manual_review")
    to_evaluate = [r for r in roots if r.trace_id not in already_evaluated]
    print(f"\n{len(already_evaluated)} already evaluated, {len(to_evaluate)} to evaluate")

    if not to_evaluate:
        return

    # Retrieve the whole trace (every span, earliest first)
    target = to_evaluate[0]
    trace = retriever.get_trace(target.trace_id)
    if trace is None:  # its spans are gone (index retention)
        return

    print(f"\nTrace {target.trace_id[:12]}… — {len(trace.spans)} spans:")
    for span in trace.spans:
        indent = "  " if span.parent_span_id else ""
        tokens = f" ({span.input_tokens}→{span.output_tokens} tok)" if span.input_tokens else ""
        print(f"  {indent}{span.operation_name}: {span.name}{tokens}")

    # Score the agent root itself (not the HTTP server span above it, if any).
    root = target

    # --- Uncomment to evaluate with strands-agents ---
    # evaluate_with_strands(trace, root, target.trace_id)

    # --- Or write a score manually from any eval framework ---
    # Parent the result to the real root span (never derive a span id).
    score(
        name="helpfulness",
        value=0.85,
        trace_id=target.trace_id,
        span_id=root.span_id,
        label="pass",
        explanation="Agent addressed the user query with relevant info",
        evaluator="manual_review",
        evaluator_type="human",
        agent_name=root.agent_name or None,
        agent_version=root.agent_version or None,
    )
    provider.force_flush()
    print(f"\n✅ Evaluation event written for trace {target.trace_id[:12]}…")


def evaluate_with_strands(trace_record, root_span, trace_id):
    """Evaluate a trace using strands-agents HelpfulnessEvaluator and write score back.

    Requires: pip install strands-agents-evals
    """
    import json

    from strands_evals.evaluators import HelpfulnessEvaluator
    from strands_evals.types.evaluation import EvaluationData
    from strands_evals.types.trace import (
        AgentInvocationSpan,
        InferenceSpan,
        Session,
        SpanInfo,
        ToolCall,
        ToolExecutionSpan,
        ToolResult,
        Trace,
    )

    def parse_time(t):
        if not t:
            return datetime.now(timezone.utc)
        try:
            return datetime.fromisoformat(t.replace("Z", "+00:00"))
        except ValueError:
            return datetime.now(timezone.utc)

    strands_spans = []
    for s in trace_record.spans:
        info = SpanInfo(
            trace_id=s.trace_id,
            span_id=s.span_id,
            session_id=trace_id,
            parent_span_id=s.parent_span_id or None,
            start_time=parse_time(s.start_time),
            end_time=parse_time(s.end_time),
        )
        if s.operation_name == "execute_tool":
            args = {}
            if s.tool_call_arguments:
                try:
                    args = json.loads(s.tool_call_arguments)
                except (json.JSONDecodeError, TypeError):
                    args = {}
            strands_spans.append(
                ToolExecutionSpan(
                    span_info=info,
                    tool_call=ToolCall(name=s.tool_name, tool_call_id=s.span_id, arguments=args),
                    tool_result=ToolResult(
                        tool_call_id=s.span_id, content=s.tool_call_result or ""
                    ),
                )
            )
        elif s.operation_name in ("invoke_agent", ""):
            strands_spans.append(
                AgentInvocationSpan(
                    span_info=info,
                    user_prompt=(s.input_messages[0].content if s.input_messages else ""),
                    agent_response=(s.output_messages[0].content if s.output_messages else ""),
                    available_tools=[],
                )
            )
        else:
            strands_spans.append(InferenceSpan(span_info=info, messages=[]))

    strands_session = Session(
        session_id=trace_id,
        traces=[Trace(trace_id=trace_id, session_id=trace_id, spans=strands_spans)],
    )

    user_input = root_span.input_messages[0].content if root_span.input_messages else ""
    agent_output = root_span.output_messages[0].content if root_span.output_messages else ""

    evaluator = HelpfulnessEvaluator(model="us.anthropic.claude-sonnet-4-20250514-v1:0")
    case = EvaluationData(
        input=user_input,
        actual_output=agent_output,
        actual_trajectory=strands_session,
    )
    results = evaluator.evaluate(case)
    result = results[0]
    print(f"\nHelpfulness: {result.score} — {result.reason[:200]}")

    score(
        name="helpfulness",
        value=result.score,
        trace_id=trace_id,
        span_id=root_span.span_id,
        label="pass" if result.score >= 0.7 else "fail",
        explanation=result.reason or None,  # kept whole (8 KB safety cap)
        evaluator="strands_evals.HelpfulnessEvaluator",
        evaluator_type="llm_judge",
        score_min=0.0,
        score_max=1.0,
        direction="maximize",
        agent_name=root_span.agent_name or None,
        agent_version=root_span.agent_version or None,
    )
    print(f"✅ Evaluation event written for trace {trace_id[:12]}…")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Online evaluation: judge recent agent traces stored in OpenSearch and post the results back.

    python traffic.py      # a few live requests
    python online_eval.py  # judge the last hour of traces that have no judge result yet

For each trace: read the question and answer from the agent's root span, the tool calls
from its execute_tool spans, run the checks, and record each result with
score(trace_id=..., span_id=...) on the root span. Online results have no test.suite.run.id.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from agent import AGENT_NAME
from scorers import (
    JUDGE_DESCRIPTION,
    JUDGE_MODEL_ID,
    JUDGE_PROMPT_NAME,
    JUDGE_PROMPT_VERSION,
    judge_plan,
    uses_tool_data,
)

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever, register, score

SERVICE = "travel-assistant-evals-native-py"
EXPECTED = (
    "A short plan that uses only the tool data: the city's weather and at least one event, "
    "or says there is no data for the city."
)

# Strands and the traced judge emit their own chat spans; auto_instrument=False keeps an
# installed Bedrock (botocore) instrumentor from tracing each model call a second time.
provider = register(auto_instrument=False, service_name=f"{SERVICE}-judge")
retriever = OpenSearchTraceRetriever(
    host=os.environ.get("OPENSEARCH_URL", "https://localhost:9200"),
    auth=(os.environ.get("OPENSEARCH_USER", "admin"), os.environ["OPENSEARCH_PASSWORD"]),
    # Off by default for the local stack's self-signed certificate; set it for a real cluster
    verify_certs=os.environ.get("OPENSEARCH_VERIFY_CERTS", "false").lower() in ("1", "true", "yes"),
)

# This agent's root spans of the last hour, filtered on the server. Offline runs (evaluate()
# cases, which carry test.suite.run.id) are left out by default, and so are the judge's own
# chat spans: a model call is never listed as a root.
roots = retriever.list_root_spans(
    services=[SERVICE],
    agent_name=AGENT_NAME,
    from_time=datetime.now(timezone.utc) - timedelta(hours=1),
    max_results=100,
)
done = retriever.find_evaluated_trace_ids(
    [r.trace_id for r in roots], evaluator="travel_plan_judge"
)
todo = [r for r in roots if r.trace_id not in done and r.input_messages and r.output_messages]
print(f"{len(roots)} recent traces, {len(done)} already judged, {len(todo)} to judge")

for root in todo:
    question = root.input_messages[-1].content
    answer = root.output_messages[-1].content
    whole = retriever.get_trace(root.trace_id)  # every span of the trace, earliest first
    tool_spans = [s for s in (whole.spans if whole else []) if s.operation_name == "execute_tool"]
    tools = sorted({s.tool_name for s in tool_spans})
    tool_results = "; ".join(f"{s.tool_name}: {s.tool_call_result}" for s in tool_spans)
    target = {
        "trace_id": root.trace_id,
        "span_id": root.span_id,  # the agent's root span
        "agent_name": root.agent_name or None,
        "agent_version": root.agent_version or None,
    }

    judge_context = {
        "evaluator": "travel_plan_judge",
        "evaluator_type": "llm_judge",
        "evaluator_description": JUDGE_DESCRIPTION,
        "judge_model": JUDGE_MODEL_ID,
        "judge_prompt_name": JUDGE_PROMPT_NAME,
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
    }
    try:
        value, reason, judge_trace_id = judge_plan(question, EXPECTED, answer, tool_results)
    except Exception as exc:  # the judge failed: record an evaluator error, go on with the rest
        score("plan_quality", **target, error_type=type(exc).__name__, **judge_context)
        print(f"  {root.trace_id}  plan_quality: judge failed ({type(exc).__name__})")
        value, reason = None, None
    else:
        score(
            "plan_quality",
            value,
            **target,
            explanation=reason,
            threshold=4,
            score_min=1,
            score_max=5,
            judge_trace_id=judge_trace_id,
            **judge_context,
        )

    passed, why = uses_tool_data(question, answer)
    score(
        "uses_tool_data",
        float(passed),
        **target,
        label="pass" if passed else "fail",
        explanation=f"{why}; tools called: {tools or 'none'}",
        evaluator="uses_tool_data",
        evaluator_type="code",
    )
    print(f"  {root.trace_id}  plan_quality={value} ({reason})  uses_tool_data={passed}")

provider.force_flush()

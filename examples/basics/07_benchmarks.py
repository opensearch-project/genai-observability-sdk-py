# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Example: Run benchmarks to compare agent versions.

Run the same test cases across different prompt versions, with full traces
and scores stored in OpenSearch for comparison.

Telemetry: no harness spans. Each case's agent run is its own trace, and its
root span gets test.suite.name, test.suite.run.id, test.case.id and
test.case.name. Per case the SDK emits one gen_ai.evaluation.result log event
per score, parented to the agent run's root span, with the test.* ids, the
agent and the run metadata. A case whose task raises gets one error result per
scorer (error.type, no score). Data Prepper routes the events to the
otel-v1-genai-evaluation-* index.

Usage:
    AGENT_VERSION=v1 python examples/basics/07_benchmarks.py
    AGENT_VERSION=v2 python examples/basics/07_benchmarks.py
    # Open agent-health UI → Benchmarks → select runs → Compare

Prerequisites:
    pip install opensearch-genai-observability-sdk-py
"""

from __future__ import annotations

import os

from opensearch_genai_observability_sdk_py import (
    EvalScore,
    Op,
    enrich,
    evaluate,
    observe,
    register,
    scorer,
)

# OTLP endpoint: OTEL_EXPORTER_OTLP_ENDPOINT, else http://localhost:4318.
provider = register(service_name="my-rag-agent")

AGENT_VERSION = os.environ.get("AGENT_VERSION", "v1")

PROMPTS = {
    "v1": "Answer briefly.",
    "v2": "Answer accurately. Include sources when possible.",
}


@observe(op=Op.INVOKE_AGENT)
def my_agent(question: str) -> str:
    """Your agent, instrumented with @observe for tracing.

    op=Op.INVOKE_AGENT names the agent (gen_ai.agent.name = "my_agent") on its
    root span, so every result is grouped under this agent. With another op,
    pass agent_name= to evaluate() instead.
    """
    enrich(model="gpt-4o-mini", system=PROMPTS.get(AGENT_VERSION, PROMPTS["v1"]))
    return _simulate(question, AGENT_VERSION)


def _simulate(question: str, version: str) -> str:
    responses = {
        "What is Python?": {
            "v1": "A programming language.",
            "v2": (
                "Python is a high-level language for web dev, data science, and automation."
                " Source: python.org"
            ),
        },
        "What causes rain?": {
            "v1": "Water falls from clouds.",
            "v2": "Water vapor condenses into droplets that fall as precipitation. Source: NOAA",
        },
    }
    return responses.get(question, {}).get(version, "I don't know.")


TEST_CASES = [
    {"input": "What is Python?", "expected": "programming language", "case_id": "python"},
    {"input": "What causes rain?", "expected": "water vapor condenses", "case_id": "rain"},
]


# A threshold gives each score a pass/fail verdict. A case whose scores have none is
# "scored" (neither passed nor failed) and is not counted in pass_rate.
@scorer(name="correctness", threshold=0.5, score_min=0, score_max=1)
def correctness(input: str, output: str, expected: str) -> float:
    keywords = [k.strip().lower() for k in expected.split(",")]
    matches = sum(1 for k in keywords if k in output.lower())
    return matches / len(keywords) if keywords else 0.0


def has_source(input: str, output: str, expected: str) -> EvalScore:
    has_citation = any(m in output.lower() for m in ["source:", ".org", ".com"])
    return EvalScore(
        name="has_source",
        value=1.0 if has_citation else 0.0,
        label="pass" if has_citation else "fail",
    )


if __name__ == "__main__":
    print(f"\nRunning benchmark: agent {AGENT_VERSION}\n")

    result = evaluate(
        name="rag-agent",
        task=my_agent,
        data=TEST_CASES,
        scores=[correctness, has_source],
        agent_version=AGENT_VERSION,  # results and runs are grouped and compared by version
        run_name=f"rag-agent {AGENT_VERSION}",
        metadata={"app.variant": AGENT_VERSION},
    )

    for case in result.cases:  # status: pass, fail, error, or scored (no verdict)
        print(
            f"  {case.case_id:<10s} {case.status:<6s} trace={case.trace_id} "
            f"correctness={case.scores.get('correctness', 0):.2f} "
            f"has_source={case.scores.get('has_source', 0):.2f}"
        )
    s = result.summary
    rate = "n/a" if s.pass_rate is None else f"{s.pass_rate:.0%}"
    print(
        f"\n  pass {s.pass_count}, fail {s.fail_count}, scored {s.scored_count}; pass rate {rate}"
    )
    provider.force_flush()

# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Example: Upload evaluation results from external frameworks.

Most teams already have eval pipelines (RAGAS, DeepEval, pytest, custom).
This example shows how to upload those results to OpenSearch via the SDK,
so you can visualize and compare them in the agent-health UI.

Each b.log() emits one gen_ai.evaluation.result log event per score, with
the test.* ids, the agent and the run and case metadata. Closing the
Benchmark returns the local summary and sends nothing. The events are
exported to /v1/logs and indexed in otel-v1-genai-evaluation-*. With
trace_id/span_id the score events are parented to that agent span; without
them they carry no trace context. Benchmark creates no spans.

Four patterns:
    A. Upload from a list of dicts (any eval framework)
    B. Upload from RAGAS results
    C. Upload with trace links (connect eval results to agent traces)
    D. Run the agent inside Benchmark.case(): its spans are stamped with the
       test.* ids and the results are parented to its root span

Usage:
    python examples/basics/08_upload_benchmark_results.py

Prerequisites:
    pip install opensearch-genai-observability-sdk-py
"""

from __future__ import annotations

from opensearch_genai_observability_sdk_py import Benchmark, EvalScore, Op, observe, register

# OTLP endpoint: OTEL_EXPORTER_OTLP_ENDPOINT, else http://localhost:4318.
provider = register(service_name="my-rag-agent")


# ---------------------------------------------------------------------------
# Pattern A: Upload from any eval framework (list of dicts)
# ---------------------------------------------------------------------------


def upload_custom_results():
    """Upload results from your own eval pipeline."""

    # Your eval results: could come from pytest, a notebook, CI, etc.
    results = [
        {
            "question": "What is Python?",
            "answer": "A high-level programming language",
            "ground_truth": "programming language",
            "accuracy": 1.0,
            "relevance": 0.95,
        },
        {
            "question": "Capital of France?",
            "answer": "Paris",
            "ground_truth": "Paris",
            "accuracy": 1.0,
            "relevance": 1.0,
        },
        {
            "question": "How does DNA replicate?",
            "answer": "Through cell division",
            "ground_truth": "semiconservative replication with helicase and polymerase",
            "accuracy": 0.3,
            "relevance": 0.5,
        },
    ]

    with Benchmark(
        name="custom-eval",
        metadata={"framework": "custom", "model": "gpt-4o-mini"},
    ) as b:
        for r in results:
            b.log(
                input=r["question"],
                output=r["answer"],
                expected=r["ground_truth"],
                scores={
                    "accuracy": r["accuracy"],
                    "relevance": r["relevance"],
                },
            )


# ---------------------------------------------------------------------------
# Pattern B: Upload from RAGAS (commented out, requires ragas package)
# ---------------------------------------------------------------------------


def upload_ragas_results():
    """Upload results from a RAGAS evaluation run.

    Uncomment and install ragas to use:
        pip install ragas
    """
    # from ragas import evaluate as ragas_evaluate
    # from ragas.metrics import faithfulness, answer_relevancy
    #
    # # Run RAGAS evaluation
    # ragas_result = ragas_evaluate(
    #     dataset,
    #     metrics=[faithfulness, answer_relevancy],
    # )
    # df = ragas_result.to_pandas()
    #
    # # Upload to OpenSearch
    # with Benchmark(
    #     name="ragas-eval",
    #     metadata={"framework": "ragas", "model": "gpt-4o"},
    # ) as b:
    #     for _, row in df.iterrows():
    #         b.log(
    #             input=row["question"],
    #             output=row["answer"],
    #             expected=row.get("ground_truth"),
    #             scores={
    #                 "faithfulness": row["faithfulness"],
    #                 "answer_relevancy": row["answer_relevancy"],
    #             },
    #         )
    pass


# ---------------------------------------------------------------------------
# Pattern C: Upload with trace links
# ---------------------------------------------------------------------------


def upload_with_trace_links():
    """Upload eval results linked to existing agent traces.

    When your eval pipeline captures trace IDs from the agent run,
    you can link eval results back to the original traces. This lets
    you click through from a failed test case to the full agent trace
    waterfall in the UI.
    """

    # Imagine your CI pipeline ran the agent and captured trace IDs
    ci_results = [
        {
            "question": "Why is checkout slow?",
            "answer": "Payment service has high latency due to connection pool exhaustion",
            "accuracy": 1.0,
            "trace_id": "6ebb9835f43af1552f2cebb9f5165e39",
            "span_id": "89829115c2128845",
        },
        {
            "question": "Why are orders failing?",
            "answer": "Database connection timeout in order-service",
            "accuracy": 0.8,
            "trace_id": "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6",
            "span_id": "1234567890abcdef",
        },
    ]

    with Benchmark(
        name="ci-nightly",
        metadata={"framework": "pytest", "commit": "abc123", "branch": "main"},
    ) as b:
        for r in ci_results:
            b.log(
                input=r["question"],
                output=r["answer"],
                scores={"accuracy": r["accuracy"]},
                status="pass" if r["accuracy"] >= 0.9 else "fail",
                trace_id=r["trace_id"],  # The original agent trace
                span_id=r["span_id"],  # Score events are parented to this span
                case_id=r["question"][:20].replace(" ", "_").lower(),
            )


# ---------------------------------------------------------------------------
# Pattern D: Run the agent inside Benchmark.case()
# ---------------------------------------------------------------------------


@observe(name="faq_agent", op=Op.INVOKE_AGENT)
def faq_agent(question: str) -> str:
    """A stand-in agent: its invoke_agent span is the case's root span."""
    return {"What is OpenSearch?": "A search and analytics suite."}.get(question, "I don't know.")


def run_cases_in_benchmark():
    """Run each case inside bench.case(): the agent's root span gets test.suite.name,
    test.suite.run.id, test.case.id and test.case.name, the results are parented to it,
    and list_root_spans() leaves these offline runs out of production traffic."""
    cases = [
        {"id": "opensearch", "question": "What is OpenSearch?", "expected": "search"},
        {"id": "unknown", "question": "What is Atlantis?", "expected": "don't know"},
    ]
    with Benchmark(name="faq-agent", agent_version="v1") as bench:
        for row in cases:
            with bench.case(case_id=row["id"]) as case:
                answer = faq_agent(row["question"])
            case.log(
                input=row["question"],
                output=answer,
                expected=row["expected"],
                scores=[
                    EvalScore(
                        name="contains_expected",
                        value=float(row["expected"].lower() in answer.lower()),
                        threshold=1.0,  # a verdict: pass or fail
                    )
                ],
            )


# ---------------------------------------------------------------------------
# Run all patterns
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Pattern A: Upload custom eval results")
    upload_custom_results()
    print()

    print("Pattern B: Upload RAGAS results (skipped, requires ragas)")
    upload_ragas_results()
    print()

    print("Pattern C: Upload with trace links")
    upload_with_trace_links()
    print()

    print("Pattern D: Run the agent inside Benchmark.case()")
    run_cases_in_benchmark()
    print()

    provider.force_flush()  # send the evaluation events before exit

    print("""
All results uploaded! Open agent-health UI to explore:
  - Benchmarks tab: see "custom-eval", "ci-nightly" and "faq-agent" runs
  - Click a run to see scores per test case
  - For ci-nightly: click "View trace" to see the original agent trace
""")

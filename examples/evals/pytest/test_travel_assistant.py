# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""The shared test suite as pytest tests; each test's checks are sent as evaluation results.

    pytest -v

One test per case of ../../shared/test_suite.jsonl. Each test runs the agent inside a case
of the session's Benchmark run (Benchmark.case() stamps the agent's spans with the test.*
ids and parents the results to its root span), logs its checks, then asserts them, so a
failing check is both a failed test and a `fail` result in OpenSearch.
"""

from __future__ import annotations

import pytest
from agent import CITIES, load_test_suite, run_agent

from opensearch_genai_observability_sdk_py import EvalScore

MAX_CHARS = 800  # the system prompt asks for at most 5 sentences
CASES = load_test_suite()


def uses_tool_data(question: str, answer: str) -> tuple[bool, str]:
    """The plan names the city's weather and one of its events, or says there is no data."""
    text = answer.lower()
    city = next((c for c in CITIES if c in question.lower()), None)
    if city is None:
        refused = any(p in text for p in ("no data", "don't have", "do not have"))
        return refused, "says there is no data" if refused else "does not say there is no data"
    data = CITIES[city]
    weather = data["weather"]["condition"] in text
    events = [e["name"] for e in data["events"] if e["name"].split()[0].lower() in text]
    why = f"weather {'named' if weather else 'missing'}, events named: {events or 'none'}"
    return weather and bool(events), why


@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_travel_assistant(case, eval_run):
    with eval_run.case(case_id=case["case_id"], case_name=case["case_name"]) as bench_case:
        try:
            run = run_agent(case["input"])
        except Exception as e:  # the agent failed: record an error result for each check
            for check in ("uses_tool_data", "answer_length"):  # each under its own evaluator
                bench_case.log(
                    input=case["input"],
                    error_type=type(e).__name__,
                    scores={check: 0.0},
                    evaluator=check,
                    evaluator_type="code",
                )
            raise

    grounded, why = uses_tool_data(case["input"], run.answer)
    # The results are parented to the case's root span (the agent's invoke_agent span).
    bench_case.log(
        input=case["input"],
        output=run.answer,
        expected=case["expected"],
        # Each EvalScore names its own evaluator, so the type goes on each score: a log()-level
        # evaluator_type applies only to scores without an evaluator of their own.
        scores=[
            EvalScore(
                name="uses_tool_data",
                value=float(grounded),
                passed=grounded,
                explanation=why,
                evaluator="uses_tool_data",
                evaluator_type="code",
            ),
            EvalScore(
                name="answer_length",
                value=float(len(run.answer)),
                threshold=MAX_CHARS,
                direction="minimize",
                evaluator="answer_length",
                evaluator_type="code",
            ),
        ],
    )

    assert grounded, why
    assert len(run.answer) <= MAX_CHARS, f"{len(run.answer)} characters"

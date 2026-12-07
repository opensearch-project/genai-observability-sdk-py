# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The examples against the integration stack (IT-EXM-*).

The ``Examples`` workflow installs one example folder on its own (its requirements and the
SDK from this checkout), starts the integration stack and runs this file with
``EXAMPLE=<folder>``; the other cases are skipped. The example runs as a subprocess, as
its README says, with its telemetry going to the stack's OTel Collector and its OpenSearch
reads going to the stack's OpenSearch. Only the model is faked: the scripted model of the
smoke tests (tests/examples_fakes.py) on localhost. Each test then reads what the example
sent back through the SDK's retriever.

Run one locally (the stack of integration/stack, a virtual environment per example):

    docker compose -p sdkpy-it -f integration/stack/docker-compose.yml up -d --wait
    pip install -r examples/tracing/strands/requirements.txt -e ".[opensearch]" pytest requests
    EXAMPLE=tracing/strands python -m pytest integration/test_examples_stack.py
"""

from __future__ import annotations

import os
import subprocess  # noqa: S404 - runs the examples of this repository
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from it_helpers import (
    OPENSEARCH_URL,
    OTLP_HTTP_URL,
    evaluation_events,
    wait_for,
    wait_for_events,
)

from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
WORKFLOW = ROOT / ".github" / "workflows" / "examples.yml"
EXAMPLE = os.environ.get("EXAMPLE", "")
TIMEOUT = 600
TRAVEL_TOOLS = {"get_weather", "find_events"}

# Folder -> its test. IT-EXM-001 checks this against the folders and the CI matrix.
STACK_TESTS: dict[str, str] = {
    "basics": "test_it_exm_002_basics",
    "tracing/strands": "test_it_exm_003_tracing_strands",
    "tracing/langgraph": "test_it_exm_004_tracing_langgraph",
    "tracing/openai-agents": "test_it_exm_005_tracing_openai_agents",
    "tracing/bedrock": "test_it_exm_006_tracing_bedrock",
    "tracing/openai": "test_it_exm_007_tracing_openai",
    "tracing/anthropic": "test_it_exm_008_tracing_anthropic",
    "tracing/crewai": "test_it_exm_009_tracing_crewai",
    "tracing/llamaindex": "test_it_exm_010_tracing_llamaindex",
    "evals/native": "test_it_exm_011_evals_native",
    "evals/deepeval": "test_it_exm_012_evals_deepeval",
    "evals/ragas": "test_it_exm_013_evals_ragas",
    "evals/mlflow": "test_it_exm_014_evals_mlflow",
    "evals/pytest": "test_it_exm_015_evals_pytest",
    "end-to-end/strands-observability-agent": "test_it_exm_016_end_to_end_strands",
    "github-action": "test_it_exm_017_github_action",
}


def example_folders() -> set[str]:
    found = {"basics", "github-action"}
    for req in EXAMPLES.glob("*/*/requirements.txt"):
        found.add(str(req.parent.relative_to(EXAMPLES)))
    return found


def matrix_folders(job: str) -> set[str]:
    """The ``example:`` list of *job*'s matrix in the Examples workflow."""
    lines = WORKFLOW.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == f"{job}:")
    first = next(i for i in range(start, len(lines)) if lines[i].strip() == "example:")
    indent = len(lines[first + 1]) - len(lines[first + 1].lstrip())
    folders = set()
    for line in lines[first + 1 :]:
        if not line.strip().startswith("- ") or len(line) - len(line.lstrip()) != indent:
            break
        folders.add(line.strip()[2:].strip().strip("'\""))
    return folders


def only(folder: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(EXAMPLE != folder, reason=f"runs with EXAMPLE={folder}")


@pytest.fixture
def model() -> Iterator[Any]:
    """The scripted model of the smoke tests (only its model routes are used here)."""
    sys.path.insert(0, str(ROOT))
    from tests.examples_fakes import FakeServices

    services = FakeServices()
    yield services
    services.close()


@pytest.fixture
def since() -> datetime:
    return datetime.now(timezone.utc) - timedelta(seconds=5)


@pytest.fixture
def reader() -> OpenSearchTraceRetriever:
    return OpenSearchTraceRetriever(host=OPENSEARCH_URL)


def run(model: Any, folder: str, *args: str, env: dict[str, str] | None = None) -> str:
    """Run ``python *args`` in the example folder: telemetry and reads to the stack."""
    environ = {k: v for k, v in os.environ.items() if not k.startswith(("OTEL_", "AWS_"))}
    environ.update(model.env())
    environ.update(
        {
            "OTEL_EXPORTER_OTLP_ENDPOINT": OTLP_HTTP_URL,
            "OPENSEARCH_URL": OPENSEARCH_URL,
            "OPENSEARCH_VERIFY_CERTS": "false",
        }
    )
    environ.update(env or {})
    done = subprocess.run(  # noqa: S603 - this repository's example, fixed arguments
        [sys.executable, *args],
        cwd=EXAMPLES / folder,
        env=environ,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )
    output = f"--- stdout\n{done.stdout[-6000:]}\n--- stderr\n{done.stderr[-6000:]}"
    assert done.returncode == 0, f"{folder} {' '.join(args)} exited {done.returncode}\n{output}"
    assert not model.errors, f"the fake model failed: {model.errors}\n{output}"
    return done.stdout


def attr(span: Any, key: str) -> Any:
    """A span attribute from a ``SpanRecord``'s stored document (flat or nested)."""
    attributes = span.raw.get("attributes", {})
    if key in attributes:
        return attributes[key]
    node: Any = attributes
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def roots_of(reader: Any, service: str, since: datetime, count: int = 1, **filters: Any) -> list:
    return wait_for(
        lambda: reader.list_root_spans(
            services=[service], from_time=since, max_results=100, **filters
        ),
        lambda roots: len(roots) >= count,
        f"{count} root spans of {service}",
    )


def whole_trace(reader: Any, trace_id: str, ready=lambda spans: True) -> list:
    """Every span of the trace, once its root span is indexed and *ready* holds."""

    def fetch() -> list:
        found = reader.get_trace(trace_id)
        return found.spans if found else []

    return wait_for(
        fetch,
        lambda spans: any(not s.parent_span_id for s in spans) and ready(spans),
        f"the spans of trace {trace_id}",
    )


def assert_travel_trace(
    reader: Any, service: str, since: datetime, sessions: bool = False, models: bool = True
):
    """IT-EXM-003 to 010: the travel assistant's trace, read back with the retriever."""
    (root, *_) = roots_of(reader, service, since, agent_name="travel_assistant")
    assert root.operation_name == "invoke_agent" and root.agent_name == "travel_assistant"

    def complete(spans: list) -> bool:
        tools = {s.tool_name for s in spans if s.operation_name == "execute_tool"}
        return TRAVEL_TOOLS <= tools and any(s.operation_name == "chat" for s in spans)

    spans = whole_trace(reader, root.trace_id, complete)
    chats = [s for s in spans if s.operation_name == "chat"]
    if models:  # gen_ai.request.model on every chat span
        assert all(s.model for s in chats), [(s.name, s.model) for s in chats]
    tools = [s for s in spans if s.operation_name == "execute_tool"]
    assert {s.tool_name for s in tools} >= TRAVEL_TOOLS
    listed = reader.list_spans(services=service, operation_name="chat", from_time=since)
    assert {s.span_id for s in chats} <= {s.span_id for s in listed}
    if sessions:  # the example sets gen_ai.conversation.id
        found = reader.list_sessions(services=service, from_time=since)
        assert any(root.trace_id in {t.trace_id for t in s.traces} for s in found)


def assert_stamped_results(reader: Any, suite: str, evaluations: set[str], cases: int = 5):
    """Results per case and evaluation, each on an agent trace stamped with its ids."""
    docs = wait_for(
        lambda: evaluation_events({"term": {"attributes.test.suite.name": suite}}),
        lambda found: _per_case(found, evaluations, cases),
        f"results of {suite}",
    )
    by_trace: dict[str, dict[str, Any]] = {}
    for doc in docs:
        if doc.get("traceId"):
            by_trace[doc["traceId"]] = doc["attributes"]
    assert by_trace, "no result is linked to a trace"
    assert reader.find_evaluated_trace_ids(list(by_trace)) == set(by_trace)
    for trace_id, attributes in by_trace.items():
        spans = whole_trace(reader, trace_id)
        (root,) = [s for s in spans if not s.parent_span_id]
        assert attr(root, "test.suite.name") == suite
        assert attr(root, "test.suite.run.id") == attributes["test.suite.run.id"]
        assert attr(root, "test.case.id") == attributes["test.case.id"]
    return docs


def _per_case(docs: list[dict[str, Any]], evaluations: set[str], cases: int) -> bool:
    per_case: dict[str, set[str]] = {}
    for doc in docs:
        attributes = doc["attributes"]
        per_case.setdefault(attributes["test.case.id"], set()).add(
            attributes["gen_ai.evaluation.name"]
        )
    return len(per_case) >= cases and all(evaluations <= found for found in per_case.values())


# --- IT-EXM-001 -------------------------------------------------------------------------------


def test_it_exm_001_every_example_is_in_the_integration_matrix():
    folders = example_folders()
    assert matrix_folders("stack") == folders
    assert set(STACK_TESTS) == folders
    for test in STACK_TESTS.values():
        assert callable(globals().get(test)), test


# --- basics -----------------------------------------------------------------------------------


@only("basics")
def test_it_exm_002_basics(model, reader, since):
    folder = "basics"
    for script in (
        "01_tracing_basics.py",
        "02_scoring.py",
        "04_async_tracing.py",
        "05_openai_auto_instrument.py",
        "multi_agent_planner/run.py",
    ):
        run(model, folder, script)
    run(
        model,
        folder,
        "03_aws_sigv4.py",
        env={
            "TRACES_ENDPOINT": f"{OTLP_HTTP_URL}/v1/traces",
            "LOGS_ENDPOINT": f"{OTLP_HTTP_URL}/v1/logs",
        },
    )
    expected = {
        "tracing-basics": ("qa_pipeline", "invoke_agent"),
        "async-basics": ("async_pipeline", "invoke_agent"),
        "my-chatbot": ("chat", "invoke_agent"),
        "my-llm-app": ("qa_pipeline", "invoke_agent"),
        "travel-planner": ("travel-planner", "invoke_agent"),
    }
    for service, (agent, op) in expected.items():
        (root, *_) = roots_of(reader, service, since)
        assert (root.agent_name, root.operation_name) == (agent, op), service
    tools = reader.list_spans(services="tracing-basics", operation_name="execute_tool")
    assert "web_search" in {s.tool_name or s.name.removeprefix("execute_tool ") for s in tools}
    chats = reader.list_spans(services="my-chatbot", operation_name="chat", from_time=since)
    assert chats and all(s.model for s in chats)
    names = {
        d["attributes"]["gen_ai.evaluation.name"]
        for d in wait_for_events(
            {
                "terms": {
                    "attributes.gen_ai.evaluation.name": [
                        "relevance",
                        "faithfulness",
                        "quality",
                        "user_satisfaction",
                        "toxicity",
                    ]
                }
            },
            5,
        )
    }
    assert {"relevance", "faithfulness", "quality", "user_satisfaction", "toxicity"} <= names

    # 06 reads the traces above back and scores the newest unscored root.
    run(model, folder, "06_retrieval_and_eval.py")
    (scored,) = wait_for_events(
        {"term": {"attributes.opensearch.gen_ai.evaluation.evaluator.name": "manual_review"}}, 1
    )
    assert scored["traceId"] in reader.find_evaluated_trace_ids(
        [scored["traceId"]], evaluator="manual_review"
    )

    run(model, folder, "07_benchmarks.py", env={"AGENT_VERSION": "v2"})
    assert_stamped_results(reader, "rag-agent", {"correctness", "has_source"}, cases=2)
    run(model, folder, "08_upload_benchmark_results.py")
    assert_stamped_results(reader, "faq-agent", {"contains_expected"}, cases=2)
    for suite, cases in (("custom-eval", 3), ("ci-nightly", 2)):
        docs = wait_for_events({"term": {"attributes.test.suite.name": suite}}, cases)
        assert len({d["attributes"]["test.case.id"] for d in docs}) == cases


# --- tracing ----------------------------------------------------------------------------------


@only("tracing/strands")
def test_it_exm_003_tracing_strands(model, reader, since):
    run(model, "tracing/strands", "agent.py")
    assert_travel_trace(reader, "travel-assistant-strands-py", since, sessions=True)


@only("tracing/langgraph")
def test_it_exm_004_tracing_langgraph(model, reader, since):
    run(model, "tracing/langgraph", "agent.py")
    assert_travel_trace(reader, "travel-assistant-langgraph-py", since)


@only("tracing/openai-agents")
def test_it_exm_005_tracing_openai_agents(model, reader, since):
    run(model, "tracing/openai-agents", "agent.py", env={"OPENAI_API_KEY": ""})
    assert_travel_trace(reader, "travel-assistant-openai-agents-py", since)


@only("tracing/bedrock")
def test_it_exm_006_tracing_bedrock(model, reader, since):
    run(model, "tracing/bedrock", "agent.py")
    assert_travel_trace(reader, "travel-assistant-bedrock-py", since, sessions=True)


@only("tracing/openai")
def test_it_exm_007_tracing_openai(model, reader, since):
    run(model, "tracing/openai", "agent.py")
    assert_travel_trace(reader, "travel-assistant-openai-py", since)


@only("tracing/anthropic")
def test_it_exm_008_tracing_anthropic(model, reader, since):
    run(model, "tracing/anthropic", "agent.py")
    assert_travel_trace(reader, "travel-assistant-anthropic-py", since)


@only("tracing/crewai")
def test_it_exm_009_tracing_crewai(model, reader, since):
    run(model, "tracing/crewai", "agent.py")
    assert_travel_trace(reader, "travel-assistant-crewai-py", since)


@only("tracing/llamaindex")
def test_it_exm_010_tracing_llamaindex(model, reader, since):
    run(model, "tracing/llamaindex", "agent.py")
    # Traceloop's LlamaIndex instrumentation records no request model on its chat spans.
    assert_travel_trace(reader, "travel-assistant-llamaindex-py", since, models=False)


# --- evals ------------------------------------------------------------------------------------


@only("evals/native")
def test_it_exm_011_evals_native(model, reader, since):
    folder, service = "evals/native", "travel-assistant-evals-native-py"
    run(model, folder, "offline_eval.py")
    docs = assert_stamped_results(
        reader, "travel-assistant-suite", {"uses_tool_data", "answer_length", "plan_quality"}
    )
    assert len({d["attributes"]["test.suite.run.id"] for d in docs}) == 2  # one per prompt
    run(model, folder, "traffic.py")
    # The offline cases are left out of the roots (exclude_test_runs, the default).
    traffic = roots_of(reader, service, since, count=2, agent_name="travel_assistant")
    assert all(attr(r, "test.suite.run.id") is None for r in traffic)
    run(model, folder, "online_eval.py")
    ids = [r.trace_id for r in traffic]
    wait_for(
        lambda: reader.find_evaluated_trace_ids(ids, evaluator="travel_plan_judge"),
        lambda found: found == set(ids),
        "online results on every traffic trace",
    )
    online = wait_for_events({"terms": {"traceId": ids}}, 4)
    assert all("test.suite.run.id" not in d["attributes"] for d in online)


@only("evals/deepeval")
def test_it_exm_012_evals_deepeval(model, reader):
    run(model, "evals/deepeval", "deepeval_eval.py")
    assert_stamped_results(
        reader,
        "travel-assistant-suite-deepeval",
        {"answer_relevancy", "faithfulness", "correctness"},
    )


@only("evals/ragas")
def test_it_exm_013_evals_ragas(model, reader):
    run(model, "evals/ragas", "ragas_eval.py")
    assert_stamped_results(
        reader,
        "travel-assistant-suite-ragas",
        {"faithfulness", "answer_relevancy", "answer_correctness"},
    )


@only("evals/mlflow")
def test_it_exm_014_evals_mlflow(model, reader, tmp_path):
    run(
        model,
        "evals/mlflow",
        "mlflow_eval.py",
        env={"MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path}/mlflow.db"},
    )
    assert_stamped_results(
        reader, "travel-assistant-suite-mlflow", {"correctness", "relevance_to_query"}
    )


@only("evals/pytest")
def test_it_exm_015_evals_pytest(model, reader):
    out = run(model, "evals/pytest", "-m", "pytest", "-q", "-p", "no:cacheprovider")
    assert "5 passed" in out
    assert_stamped_results(
        reader, "travel-assistant-suite-pytest", {"uses_tool_data", "answer_length"}
    )


# --- end-to-end -------------------------------------------------------------------------------


@only("end-to-end/strands-observability-agent")
def test_it_exm_016_end_to_end_strands(model, reader, since):
    folder, service = "end-to-end/strands-observability-agent", "observability-assistant-py"
    run(model, folder, "agent.py", "Which services had errors in the last hour?")
    (root, *_) = roots_of(reader, service, since, agent_name="observability_assistant")
    spans = whole_trace(
        reader, root.trace_id, lambda s: any(x.operation_name == "execute_tool" for x in s)
    )
    assert any(s.tool_name == "list_indices" for s in spans)
    run(model, folder, "offline_eval.py", "--limit", "2")
    for suite in ("observability-assistant-core", "observability-assistant-safety"):
        assert_stamped_results(reader, suite, {"answer_quality"}, cases=2)
    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    run(model, folder, "traffic.py", "--count", "2")
    traffic = roots_of(reader, service, started, count=2, agent_name="observability_assistant")
    time.sleep(2)
    run(model, folder, "online_eval.py", "--sample-rate", "1")
    ids = [r.trace_id for r in traffic]
    wait_for(
        lambda: reader.find_evaluated_trace_ids(ids, evaluator="answer_quality_judge"),
        lambda found: found == set(ids),
        "online results on the traffic traces",
    )
    assert all(attr(r, "test.suite.run.id") is None for r in traffic)


# --- github-action ----------------------------------------------------------------------------


@only("github-action")
def test_it_exm_017_github_action(model, reader, tmp_path):
    output = tmp_path / "output"
    run(
        model,
        "github-action",
        "run_suite.py",
        "--suite",
        "sample_suite.py:suite",
        "--endpoint",
        OTLP_HTTP_URL,
        env={"GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"), "GITHUB_OUTPUT": str(output)},
    )
    run_id = output.read_text().split("run-id=", 1)[1].split()[0]
    docs = wait_for_events({"term": {"attributes.test.suite.run.id": run_id}}, 8)
    assert {d["attributes"]["test.suite.name"] for d in docs} == {"sample-agent-suite"}
    assert_stamped_results(
        reader, "sample-agent-suite", {"contains_expected", "answer_length"}, cases=4
    )

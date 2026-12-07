# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Smoke tests of the examples: each runs as its README says, against fakes.

The ``Examples`` workflow (.github/workflows/examples.yml) installs one example folder
on its own (its ``requirements.txt`` plus the SDK from this checkout) and runs this file
with ``EXAMPLE=<folder>``; the other cases are skipped. The example runs as a
subprocess with the environment of ``FakeServices.env()``: telemetry goes to a local
OTLP receiver, model calls to a scripted model and OpenSearch reads to a stand-in
(tests/examples_fakes.py), so nothing leaves the machine. Each test checks that the
example exits 0 and sent the spans or evaluation results it is about.

Run one locally (a fresh virtual environment per example, as in CI):

    python -m venv /tmp/ex && . /tmp/ex/bin/activate
    pip install -r examples/tracing/strands/requirements.txt -e . pytest
    EXAMPLE=tracing/strands pytest tests/test_examples_smoke.py
"""

from __future__ import annotations

import os
import re
import socket
import subprocess  # noqa: S404 - runs the examples of this repository
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
WORKFLOW = ROOT / ".github" / "workflows" / "examples.yml"
EXAMPLE = os.environ.get("EXAMPLE", "")
TIMEOUT = 300
TRAVEL_TOOLS = {"get_weather", "find_events"}

# Folder -> the test of it. UT-EXM-001 checks this against the folders and the CI matrix.
SMOKE_TESTS: dict[str, str] = {
    "basics": "test_ut_exm_002_basics",
    "tracing/strands": "test_ut_exm_003_tracing_strands",
    "tracing/langgraph": "test_ut_exm_004_tracing_langgraph",
    "tracing/openai-agents": "test_ut_exm_005_tracing_openai_agents",
    "tracing/bedrock": "test_ut_exm_006_tracing_bedrock",
    "tracing/openai": "test_ut_exm_007_tracing_openai",
    "tracing/anthropic": "test_ut_exm_008_tracing_anthropic",
    "tracing/crewai": "test_ut_exm_009_tracing_crewai",
    "tracing/llamaindex": "test_ut_exm_010_tracing_llamaindex",
    "evals/native": "test_ut_exm_011_evals_native",
    "evals/deepeval": "test_ut_exm_012_evals_deepeval",
    "evals/ragas": "test_ut_exm_013_evals_ragas",
    "evals/mlflow": "test_ut_exm_014_evals_mlflow",
    "evals/pytest": "test_ut_exm_015_evals_pytest",
    "end-to-end/strands-observability-agent": "test_ut_exm_016_end_to_end_strands",
    "github-action": "test_ut_exm_017_github_action",
}


def example_folders() -> set[str]:
    """Every runnable example folder: basics, github-action, and each with requirements."""
    found = {"basics", "github-action"}
    for req in EXAMPLES.glob("*/*/requirements.txt"):
        found.add(str(req.parent.relative_to(EXAMPLES)))
    return found


def matrix_folders() -> set[str]:
    """The ``example:`` list of the smoke job's matrix in the Examples workflow."""
    lines = WORKFLOW.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "example:")
    indent = len(lines[start + 1]) - len(lines[start + 1].lstrip())
    folders = set()
    for line in lines[start + 1 :]:
        if not line.strip().startswith("- ") or len(line) - len(line.lstrip()) != indent:
            break
        folders.add(line.strip()[2:].strip().strip("'\""))
    return folders


def only(folder: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(EXAMPLE != folder, reason=f"runs with EXAMPLE={folder}")


@pytest.fixture
def fakes() -> Iterator[Any]:
    from .examples_fakes import FakeServices

    services = FakeServices()
    yield services
    services.close()


def run(fakes: Any, folder: str, *args: str, env: dict[str, str] | None = None, check=True):
    """Run ``python *args`` in the example folder against the fakes."""
    environ = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OTEL_", "AWS_")) or k.lower().endswith("_proxy")
    }
    environ.update(fakes.env())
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
    if check:
        assert done.returncode == 0, f"{folder} {' '.join(args)} exited {done.returncode}\n{output}"
    assert not fakes.errors, f"the fakes failed: {fakes.errors}\n{output}"
    return done


def by_op(fakes: Any, op: str, **attrs: Any) -> list[dict]:
    return [
        s
        for s in fakes.spans
        if s["attributes"].get("gen_ai.operation.name") == op
        and all(s["attributes"].get(k) == v for k, v in attrs.items())
    ]


def results(fakes: Any) -> list[dict]:
    return [r for r in fakes.logs if r["event_name"] == "gen_ai.evaluation.result"]


def assert_travel_trace(fakes: Any, service: str) -> None:
    """An invoke_agent travel_assistant root with chat and both tool spans in its trace."""
    agents = [
        s
        for s in by_op(fakes, "invoke_agent", **{"gen_ai.agent.name": "travel_assistant"})
        if s["resource"].get("service.name") == service
    ]
    assert agents, f"no invoke_agent travel_assistant span from {service}: {names(fakes)}"
    trace_ids = {s["trace_id"] for s in agents}
    in_trace = [s for s in fakes.spans if s["trace_id"] in trace_ids]
    ops = {s["attributes"].get("gen_ai.operation.name") for s in in_trace}
    assert "chat" in ops, f"no chat span in the agent trace: {names(fakes)}"
    tools = {
        s["attributes"].get("gen_ai.tool.name") or s["name"].removeprefix("execute_tool ")
        for s in in_trace
        if s["attributes"].get("gen_ai.operation.name") == "execute_tool"
    }
    assert TRAVEL_TOOLS <= tools, f"tool spans {tools}: {names(fakes)}"
    assert any(not s["parent_span_id"] for s in in_trace), "the agent trace has no root span"


def names(fakes: Any) -> list[str]:
    return sorted({f"{s['name']} [{s['resource'].get('service.name')}]" for s in fakes.spans})


def assert_suite_results(fakes: Any, suite: str, evaluations: set[str], cases: int = 5) -> None:
    """Every case of the suite has a result per evaluation name, linked to an agent trace."""
    got = [r for r in results(fakes) if r["attributes"].get("test.suite.name") == suite]
    assert got, f"no results for {suite}: {[r['attributes'] for r in results(fakes)][:3]}"
    per_case: dict[str, set[str]] = {}
    for r in got:
        per_case.setdefault(r["attributes"]["test.case.id"], set()).add(
            r["attributes"]["gen_ai.evaluation.name"]
        )
    assert len(per_case) == cases, per_case
    for case, found in per_case.items():
        assert evaluations <= found, f"{case}: {found}"
    span_traces = {s["trace_id"] for s in fakes.spans}
    linked = {r["trace_id"] for r in got if r["trace_id"]}
    assert linked and linked <= span_traces, "results not linked to the agent traces"


# --- UT-EXM-001 -------------------------------------------------------------------------------


@pytest.mark.skipif(not WORKFLOW.exists(), reason="no examples workflow in this checkout")
def test_ut_exm_001_every_example_is_in_the_smoke_matrix():
    folders = example_folders()
    assert matrix_folders() == folders
    assert set(SMOKE_TESTS) == folders
    for test in SMOKE_TESTS.values():
        assert callable(globals().get(test)), test


# --- basics -----------------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@only("basics")
def test_ut_exm_002_basics(fakes):
    run(fakes, "basics", "01_tracing_basics.py")
    assert {s["name"] for s in fakes.spans} >= {
        "invoke_agent qa_pipeline",
        "invoke_agent research_agent",
        "execute_tool web_search",
    }
    run(fakes, "basics", "02_scoring.py")
    assert {r["attributes"]["gen_ai.evaluation.name"] for r in results(fakes)} >= {
        "relevance",
        "faithfulness",
        "quality",
        "user_satisfaction",
        "toxicity",
    }
    # SigV4-signed export to the fake pipelines.
    run(
        fakes,
        "basics",
        "03_aws_sigv4.py",
        env={"TRACES_ENDPOINT": f"{fakes.url}/v1/traces", "LOGS_ENDPOINT": f"{fakes.url}/v1/logs"},
    )
    assert by_op(fakes, "invoke_agent") and any(
        s["resource"].get("service.name") == "my-llm-app" for s in fakes.spans
    )
    run(fakes, "basics", "04_async_tracing.py")
    assert by_op(fakes, "chat") and "execute_tool async_search" in {s["name"] for s in fakes.spans}
    run(fakes, "basics", "05_openai_auto_instrument.py")
    chats = [s for s in fakes.spans if s["resource"].get("service.name") == "my-chatbot"]
    assert any(s["attributes"].get("gen_ai.operation.name") == "chat" for s in chats), names(fakes)
    # 06 reads back the traces sent above and scores the newest one.
    run(fakes, "basics", "06_retrieval_and_eval.py")
    assert any(
        r["attributes"].get("opensearch.gen_ai.evaluation.evaluator.name") == "manual_review"
        for r in results(fakes)
    )
    before = len(results(fakes))
    run(fakes, "basics", "07_benchmarks.py", env={"AGENT_VERSION": "v2"})
    bench = [r for r in results(fakes)[before:] if r["attributes"].get("test.suite.name")]
    assert {r["attributes"]["test.suite.name"] for r in bench} == {"rag-agent"}
    assert all(r["trace_id"] for r in bench)
    run(fakes, "basics", "08_upload_benchmark_results.py")
    suites = {r["attributes"].get("test.suite.name") for r in results(fakes)}
    assert {"custom-eval", "ci-nightly"} <= suites
    run(fakes, "basics", "multi_agent_planner/run.py")
    assert by_op(fakes, "invoke_agent", **{"gen_ai.agent.name": "weather-agent"})
    # The mini collector receives and prints what 01 sends.
    port = _free_port()
    collector = subprocess.Popen(  # noqa: S603 - this repository's example
        [sys.executable, "mini_collector_http.py"],
        cwd=EXAMPLES / "basics",
        env={**os.environ, "MINI_COLLECTOR_PORT": str(port), "PYTHONUNBUFFERED": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        run(
            fakes,
            "basics",
            "01_tracing_basics.py",
            env={"OTEL_EXPORTER_OTLP_ENDPOINT": f"http://127.0.0.1:{port}"},
        )
    finally:
        collector.terminate()
        printed, _ = collector.communicate(timeout=30)
    assert "web_search" in printed and "qa_pipeline" in printed, printed[-3000:]


# --- tracing ----------------------------------------------------------------------------------


@only("tracing/strands")
def test_ut_exm_003_tracing_strands(fakes):
    done = run(fakes, "tracing/strands", "agent.py")
    assert "Paris" in done.stdout
    assert_travel_trace(fakes, "travel-assistant-strands-py")


@only("tracing/langgraph")
def test_ut_exm_004_tracing_langgraph(fakes):
    run(fakes, "tracing/langgraph", "agent.py")
    assert_travel_trace(fakes, "travel-assistant-langgraph-py")


@only("tracing/openai-agents")
def test_ut_exm_005_tracing_openai_agents(fakes):
    # Without OPENAI_API_KEY the example takes its default path: Bedrock through LiteLLM.
    run(fakes, "tracing/openai-agents", "agent.py", env={"OPENAI_API_KEY": ""})
    assert_travel_trace(fakes, "travel-assistant-openai-agents-py")


@only("tracing/bedrock")
def test_ut_exm_006_tracing_bedrock(fakes):
    run(fakes, "tracing/bedrock", "agent.py")
    assert_travel_trace(fakes, "travel-assistant-bedrock-py")


@only("tracing/openai")
def test_ut_exm_007_tracing_openai(fakes):
    run(fakes, "tracing/openai", "agent.py")
    assert_travel_trace(fakes, "travel-assistant-openai-py")


@only("tracing/anthropic")
def test_ut_exm_008_tracing_anthropic(fakes):
    run(fakes, "tracing/anthropic", "agent.py")
    assert_travel_trace(fakes, "travel-assistant-anthropic-py")


@only("tracing/crewai")
def test_ut_exm_009_tracing_crewai(fakes):
    run(fakes, "tracing/crewai", "agent.py")
    assert_travel_trace(fakes, "travel-assistant-crewai-py")


@only("tracing/llamaindex")
def test_ut_exm_010_tracing_llamaindex(fakes):
    run(fakes, "tracing/llamaindex", "agent.py")
    assert_travel_trace(fakes, "travel-assistant-llamaindex-py")


# --- evals ------------------------------------------------------------------------------------


@only("evals/native")
def test_ut_exm_011_evals_native(fakes):
    run(fakes, "evals/native", "offline_eval.py")
    got = [r for r in results(fakes) if r["attributes"].get("test.suite.name")]
    runs = {r["attributes"]["test.suite.run.id"] for r in got}
    assert len(runs) == 2, runs  # one run per prompt version
    assert_suite_results(
        fakes, "travel-assistant-suite", {"uses_tool_data", "answer_length", "plan_quality"}
    )
    run(fakes, "evals/native", "traffic.py")
    traffic = {
        s["trace_id"]
        for s in by_op(fakes, "invoke_agent")
        if "test.suite.run.id" not in s["attributes"]
    }
    assert len(traffic) == 2
    before = len(results(fakes))
    run(fakes, "evals/native", "online_eval.py")
    online = results(fakes)[before:]
    assert {r["trace_id"] for r in online} >= traffic, "every traffic trace is scored"
    # A second pass finds them scored and sends nothing new.
    before = len(results(fakes))
    run(fakes, "evals/native", "online_eval.py")
    assert len(results(fakes)) == before


@only("evals/deepeval")
def test_ut_exm_012_evals_deepeval(fakes):
    run(fakes, "evals/deepeval", "deepeval_eval.py")
    assert_suite_results(
        fakes,
        "travel-assistant-suite-deepeval",
        {"answer_relevancy", "faithfulness", "correctness"},
    )


@only("evals/ragas")
def test_ut_exm_013_evals_ragas(fakes):
    run(fakes, "evals/ragas", "ragas_eval.py")
    assert_suite_results(
        fakes,
        "travel-assistant-suite-ragas",
        {"faithfulness", "answer_relevancy", "answer_correctness"},
    )


@only("evals/mlflow")
def test_ut_exm_014_evals_mlflow(fakes, tmp_path):
    run(
        fakes,
        "evals/mlflow",
        "mlflow_eval.py",
        env={"MLFLOW_TRACKING_URI": f"sqlite:///{tmp_path}/mlflow.db"},
    )
    got = {r["attributes"].get("test.suite.name") for r in results(fakes)}
    assert "travel-assistant-suite-mlflow" in got, got
    suite = [
        r
        for r in results(fakes)
        if r["attributes"].get("test.suite.name") == "travel-assistant-suite-mlflow"
    ]
    assert len({r["attributes"]["test.case.id"] for r in suite}) == 5


@only("evals/pytest")
def test_ut_exm_015_evals_pytest(fakes):
    done = run(fakes, "evals/pytest", "-m", "pytest", "-q", "-p", "no:cacheprovider")
    assert "5 passed" in done.stdout, done.stdout[-2000:]
    assert_suite_results(
        fakes, "travel-assistant-suite-pytest", {"uses_tool_data", "answer_length"}
    )


# --- end-to-end -------------------------------------------------------------------------------


@only("end-to-end/strands-observability-agent")
def test_ut_exm_016_end_to_end_strands(fakes):
    folder = "end-to-end/strands-observability-agent"
    run(fakes, folder, "agent.py", "Which services had errors in the last hour?")
    agents = by_op(fakes, "invoke_agent", **{"gen_ai.agent.name": "observability_assistant"})
    assert agents and by_op(fakes, "execute_tool"), names(fakes)
    # The first two cases of each suite; spans are read back from the stand-in.
    run(fakes, folder, "offline_eval.py", "--limit", "2", env={"SPAN_WAIT_SECONDS": "30"})
    suites = {r["attributes"].get("test.suite.name") for r in results(fakes)}
    assert {"observability-assistant-core", "observability-assistant-safety"} <= suites, suites
    offline = [r for r in results(fakes) if r["attributes"].get("test.suite.name")]
    assert {r["attributes"]["gen_ai.evaluation.name"] for r in offline} >= {"answer_quality"}
    run(fakes, folder, "traffic.py", "--count", "2")
    before = len(results(fakes))
    run(fakes, folder, "online_eval.py", "--sample-rate", "1")
    online = results(fakes)[before:]
    assert online and not any(r["attributes"].get("test.suite.run.id") for r in online)
    assert {r["attributes"]["gen_ai.evaluation.name"] for r in online} >= {"answer_quality"}


# --- github-action ----------------------------------------------------------------------------


@only("github-action")
def test_ut_exm_017_github_action(fakes, tmp_path):
    summary, output = tmp_path / "summary.md", tmp_path / "output"
    args = ["run_suite.py", "--suite", "sample_suite.py:suite", "--endpoint", fakes.url]
    env = {"GITHUB_STEP_SUMMARY": str(summary), "GITHUB_OUTPUT": str(output)}
    done = run(fakes, "github-action", *args, env=env)
    assert "Agent evaluation results" in summary.read_text(), done.stdout
    assert re.match(r"run-id=\S+", output.read_text())
    suite = {r["attributes"].get("test.suite.name") for r in results(fakes)}
    assert suite == {"sample-agent-suite"}
    assert by_op(fakes, "invoke_agent", **{"gen_ai.agent.name": "mock_agent"})
    # The hamlet case fails contains_expected: a gate at 1.0 fails the job.
    gated = run(
        fakes,
        "github-action",
        *args,
        "--fail-on-regression",
        "contains_expected=1.0",
        env=env,
        check=False,
    )
    assert gated.returncode == 1, gated.stdout + gated.stderr

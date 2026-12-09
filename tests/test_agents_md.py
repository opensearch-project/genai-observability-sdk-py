# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""AGENTS.md tells coding agents how to use this SDK. These tests keep its usage section on
the public API: every SDK name and parameter it uses must exist, so a rename fails here
instead of misleading an agent."""

import inspect
import re
from pathlib import Path
from typing import Any

import opensearch_genai_observability_sdk_py as sdk

AGENTS_MD = Path(__file__).resolve().parents[1] / "AGENTS.md"
USAGE_HEADING = "## If you are helping someone use this SDK"

# The SDK names the usage section uses, with the parameters it names for each.
API: dict[str, tuple[str, ...]] = {
    "register": (
        "service_name",
        "agent_name",
        "agent_version",
        "traces_endpoint",
        "logs_endpoint",
        "protocol",
        "sigv4",
        "compression",
    ),
    "observe": ("name", "op"),
    "Op.INVOKE_AGENT": (),
    "Op.EXECUTE_TOOL": (),
    "Op.CHAT": (),
    "enrich": (
        "session_id",
        "input_messages",
        "output_messages",
        "model",
        "input_tokens",
        "output_tokens",
    ),
    "mark_agent_root": (),
    "score": (
        "name",
        "value",
        "trace_id",
        "span_id",
        "conversation_id",
        "evaluator",
        "evaluator_type",
        "evaluator_description",
        "threshold",
        "direction",
        "score_min",
        "score_max",
        "label",
        "judge_model",
        "judge_prompt_name",
        "judge_prompt_version",
        "judge_trace_id",
        "timestamp",
    ),
    "evaluate": (
        "name",
        "task",
        "data",
        "scores",
        "run_name",
        "run_description",
        "agent_name",
        "agent_version",
    ),
    "aevaluate": (),
    "scorer": (
        "name",
        "evaluator_type",
        "description",
        "threshold",
        "score_min",
        "score_max",
        "judge_model",
        "judge_prompt_name",
        "judge_prompt_version",
    ),
    "Benchmark": ("name", "run_name", "agent_name", "agent_version"),
    "Benchmark.case": ("case_id", "case_name"),
    "Benchmark.log": ("case_id", "input", "output", "expected", "scores", "timestamp"),
    "Benchmark.close": (),
    "Benchmark.cases": (),
    "EvalScore": ("name", "value", "error_type"),
    "OpenSearchTraceRetriever": ("host", "auth", "query_language"),
    "OpenSearchTraceRetriever.get_trace": ("trace_id",),
    "OpenSearchTraceRetriever.get_session": (),
    "OpenSearchTraceRetriever.list_spans": ("trace_ids", "from_time", "to_time"),
    "OpenSearchTraceRetriever.list_sessions": ("from_time", "to_time", "exclude_test_runs"),
    "OpenSearchTraceRetriever.list_root_spans": ("agent_name", "exclude_test_runs"),
    "OpenSearchTraceRetriever.find_evaluated_trace_ids": (
        "trace_ids",
        "evaluator",
        "evaluation_name",
    ),
}

# Calls in the usage section that are not this SDK's (OpenTelemetry, Strands, Python).
EXTERNAL_CALLS = {"Context", "attach", "detach", "force_flush", "StrandsTelemetry"}
EXTERNAL_CALLS |= {"setup_otlp_exporter"}

CALL = re.compile(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\(")
KEYWORD = re.compile(r"\b([a-z_]\w*)=(?!=)")


def usage_section(text: str) -> str:
    """The usage section: from its heading to the next second-level heading."""
    start = text.index(USAGE_HEADING) + len(USAGE_HEADING)
    end = text.find("\n## ", start)
    return text[start:] if end == -1 else text[start:end]


def code_spans(section: str) -> list[str]:
    return re.findall(r"`([^`\n]+)`", section)


def resolve(name: str) -> Any:
    """The public SDK object of a dotted name, e.g. ``Benchmark.case``."""
    head, *rest = name.split(".")
    assert head in sdk.__all__, f"{head} is not exported by the SDK"
    obj = getattr(sdk, head)
    for part in rest:
        assert hasattr(obj, part), f"{name}: {part} not found"
        obj = getattr(obj, part)
    return obj


def parameters(obj: Any) -> tuple[set[str], bool]:
    """The parameter names of ``obj``, and whether it also takes any other keyword."""
    signature = inspect.signature(obj)
    names = {
        p.name
        for p in signature.parameters.values()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    takes_any = False
    for p in signature.parameters.values():
        if p.kind is not p.VAR_KEYWORD:
            continue
        # ``**filters: Unpack[SpanFilters]``: the keys of that TypedDict. The SDK modules use
        # ``from __future__ import annotations``, so the annotation is a string.
        unpacked = re.fullmatch(r"Unpack\[(\w+)\]", str(p.annotation))
        if unpacked is None:
            takes_any = True
            continue
        typed = vars(inspect.getmodule(obj))[unpacked.group(1)]
        names |= typed.__required_keys__ | typed.__optional_keys__
    return names, takes_any


def calls(span: str) -> list[tuple[str, set[str]]]:
    """Each call in a code span, with the keyword arguments it passes at its own depth."""
    found = []
    for match in CALL.finditer(span):
        depth, i, args = 1, match.end(), []
        while i < len(span) and depth:
            depth += {"(": 1, ")": -1}.get(span[i], 0)
            args.append(span[i] if depth == 1 else " ")
            i += 1
        found.append((match.group(1).split(".")[-1], set(KEYWORD.findall("".join(args)))))
    return found


def unknown_calls(section: str) -> list[str]:
    """Calls the usage section makes that are neither listed nor external, or that pass a
    keyword argument the SDK callee does not take."""
    by_short: dict[str, list[str]] = {}
    for name in API:
        by_short.setdefault(name.split(".")[-1], []).append(name)
    problems = []
    for span in code_spans(section):
        for short, keywords in calls(span):
            if short in EXTERNAL_CALLS:
                continue
            if short not in by_short:
                problems.append(f"{short}() is not in the API list: `{span}`")
                continue
            accepted: set[str] = set()
            for name in by_short[short]:
                names, takes_any = parameters(resolve(name))
                accepted |= keywords if takes_any else names
            problems += [f"{short}() has no parameter {k}: `{span}`" for k in keywords - accepted]
    return problems


def section() -> str:
    return usage_section(AGENTS_MD.read_text())


def test_ut_doc_002_listed_api_exists_with_its_parameters():
    for name, params in API.items():
        obj = resolve(name)
        if params:
            names, _ = parameters(obj)
            missing = set(params) - names
            assert not missing, f"{name} has no parameter {sorted(missing)}"


def test_ut_doc_002_usage_section_mentions_the_listed_api():
    code = " ".join(code_spans(section()))
    words = set(re.findall(r"[A-Za-z_]\w*", code))
    for name, params in API.items():
        assert name.split(".")[-1] in words, f"AGENTS.md does not mention {name}"
        for param in params:
            assert param in words, f"AGENTS.md does not mention {name}'s {param}"


def test_ut_doc_002_usage_section_calls_only_listed_api():
    assert unknown_calls(section()) == []


def test_ut_doc_002_a_wrong_name_or_parameter_is_caught():
    wrong = "`mark_agent_rooot()` and `score(name, 1.0, trace_ids=)`"
    assert unknown_calls(wrong) == [
        "mark_agent_rooot() is not in the API list: `mark_agent_rooot()`",
        "score() has no parameter trace_ids: `score(name, 1.0, trace_ids=)`",
    ]
    assert usage_section(f"x\n{USAGE_HEADING}\nbody\n") == "\nbody\n"

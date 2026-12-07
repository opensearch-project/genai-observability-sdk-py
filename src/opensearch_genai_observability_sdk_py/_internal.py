# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Shared internal utilities for the SDK.

Not part of the public API — subject to change without notice.
"""

from __future__ import annotations

import json
import logging
import os
import re
import string
import threading
from collections.abc import Callable, Hashable, Iterable, Mapping
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from opensearch_genai_observability_sdk_py._otel_logs import Logger, logs_api

logger = logging.getLogger(__name__)

# Instrumentation scope name for every event the SDK emits (see event_scope()).
# Also the distribution name used to look up SDK_VERSION.
SDK_SCOPE_NAME = "opensearch-genai-observability-sdk-py"

try:
    SDK_VERSION: str = version(SDK_SCOPE_NAME)
except PackageNotFoundError:  # pragma: no cover - only when running from a bare checkout
    SDK_VERSION = "0.0.0+unknown"


# OTel CI/CD attributes (semantic-conventions ``cicd.*`` registry) stamped on
# evaluation results and agent root spans when they run inside a CI system.
CICD_PIPELINE_NAME_KEY = "cicd.pipeline.name"
CICD_PIPELINE_RUN_ID_KEY = "cicd.pipeline.run.id"
CICD_PIPELINE_RUN_URL_KEY = "cicd.pipeline.run.url.full"
CICD_KEYS = (CICD_PIPELINE_NAME_KEY, CICD_PIPELINE_RUN_ID_KEY, CICD_PIPELINE_RUN_URL_KEY)


def ci_pipeline_attributes(
    override: dict[str, str] | None = None, environ: dict[str, str] | None = None
) -> dict[str, str]:
    """``cicd.pipeline.*`` for the CI pipeline run this process runs in.

    Read from the CI environment (GitHub Actions, GitLab CI, Jenkins); empty
    outside CI. ``override`` (keys from ``CICD_KEYS``) sets or replaces values,
    for CI systems not detected here.
    """
    env = os.environ if environ is None else environ
    out: dict[str, str] = {}
    if env.get("GITHUB_ACTIONS") == "true":
        run_id = env.get("GITHUB_RUN_ID", "")
        out[CICD_PIPELINE_NAME_KEY] = env.get("GITHUB_WORKFLOW", "")
        out[CICD_PIPELINE_RUN_ID_KEY] = run_id
        server, repo = env.get("GITHUB_SERVER_URL", ""), env.get("GITHUB_REPOSITORY", "")
        if server and repo and run_id:
            out[CICD_PIPELINE_RUN_URL_KEY] = f"{server}/{repo}/actions/runs/{run_id}"
    elif env.get("GITLAB_CI") == "true":
        out[CICD_PIPELINE_NAME_KEY] = env.get("CI_PIPELINE_NAME") or env.get("CI_PROJECT_PATH", "")
        out[CICD_PIPELINE_RUN_ID_KEY] = env.get("CI_PIPELINE_ID", "")
        out[CICD_PIPELINE_RUN_URL_KEY] = env.get("CI_PIPELINE_URL", "")
    elif env.get("JENKINS_URL") and env.get("BUILD_ID"):
        out[CICD_PIPELINE_NAME_KEY] = env.get("JOB_NAME", "")
        out[CICD_PIPELINE_RUN_ID_KEY] = env.get("BUILD_ID", "")
        out[CICD_PIPELINE_RUN_URL_KEY] = env.get("BUILD_URL", "")
    for key, value in (override or {}).items():
        if key in CICD_KEYS and value:
            out[key] = str(value)
        elif key not in CICD_KEYS:
            logger.warning("ci_pipeline: %r is not one of %s; ignoring it", key, CICD_KEYS)
    return {k: v for k, v in out.items() if v}


# ---------------------------------------------------------------------------
# Agent identity on evaluation result events
# ---------------------------------------------------------------------------

AGENT_NAME_KEY = "gen_ai.agent.name"
# OTel GenAI attribute for the agent version.
AGENT_VERSION_KEY = "gen_ai.agent.version"

_agent_defaults: dict[str, str | None] = {"name": None, "version": None}


def set_agent_defaults(name: str | None = None, version: str | None = None) -> None:
    """Process-wide agent identity, set by ``register(agent_name=, agent_version=)``."""
    _agent_defaults["name"] = name or None
    _agent_defaults["version"] = version or None


def agent_defaults() -> tuple[str | None, str | None]:
    """The process-wide ``(agent name, agent version)``, or ``(None, None)``."""
    return _agent_defaults["name"], _agent_defaults["version"]


def span_agent(span: object) -> tuple[str | None, str | None]:
    """``(gen_ai.agent.name, gen_ai.agent.version)`` read from a recording SDK span.

    Best effort: only spans that expose their attributes (SDK spans) are read;
    nothing is looked up elsewhere.
    """
    attrs = getattr(span, "attributes", None)
    if not attrs:
        return None, None
    try:
        name = attrs.get(AGENT_NAME_KEY)
        ver = attrs.get(AGENT_VERSION_KEY)
    except Exception:  # pragma: no cover - attribute views that are not mappings
        return None, None
    return (str(name) if name else None), (str(ver) if ver else None)


def resolve_agent(
    name: str | None = None,
    version: str | None = None,
    span: object | None = None,
) -> dict[str, str]:
    """Agent identity attributes for an SDK event (only the keys known).

    Precedence per field: the explicit argument, then the evaluated span's own
    attribute (the agent that actually ran), then the ``register()`` default.
    Names are never invented: an unknown agent is left out.
    """
    span_name, span_version = span_agent(span) if span is not None else (None, None)
    default_name, default_version = agent_defaults()
    resolved_name = name or span_name or default_name
    resolved_version = version or span_version or default_version
    out: dict[str, str] = {}
    if resolved_name:
        out[AGENT_NAME_KEY] = resolved_name
    if resolved_version:
        out[AGENT_VERSION_KEY] = resolved_version
    return out


def event_scope() -> tuple[str, str]:
    """Instrumentation scope ``(name, version)`` for an SDK-emitted event.

    Always the SDK (the instrumentation library, as OTel defines the scope).
    The evaluator identity is carried in the event attributes
    (``opensearch.gen_ai.evaluation.evaluator.*``). Data Prepper and OpenSearch
    Dashboards derive the result source from the scope name.
    """
    return SDK_SCOPE_NAME, SDK_VERSION


def get_event_logger() -> Logger:
    """OTel Logger for SDK events, with the SDK as the instrumentation scope."""
    name, scope_version = event_scope()
    event_logger: Logger = logs_api.get_logger(name, scope_version)
    return event_logger


# ---------------------------------------------------------------------------
# Expected output of an offline test case
# ---------------------------------------------------------------------------

# OpenSearch attributes (no OTel name yet) for the expected output of a test
# case, set on every gen_ai.evaluation.result event of that case.
TEST_CASE_EXPECTED_KEY = "opensearch.test.case.expected"
TEST_CASE_EXPECTED_TRUNCATED_KEY = "opensearch.test.case.expected_truncated"
# Every result event of a case carries the value, so a higher cap multiplies
# the request size of an export batch (see docs/agent-evaluations.md).
EXPECTED_MAX_CHARS = 8192

# OpenSearch attributes (no OTel name yet) for a human-readable run name and
# description, set on every gen_ai.evaluation.result event of the run.
TEST_SUITE_RUN_NAME_KEY = "opensearch.test.suite.run.name"
TEST_SUITE_RUN_DESCRIPTION_KEY = "opensearch.test.suite.run.description"
RUN_DESCRIPTION_MAX_CHARS = 1024


def run_label_attributes(run_name: str | None, run_description: str | None) -> dict[str, Any]:
    """``opensearch.test.suite.run.name`` / ``.description`` (only set keys).

    The description is cut to ``RUN_DESCRIPTION_MAX_CHARS`` characters. A
    blank name or description is left out. Same rule as the TypeScript SDK.

    Raises:
        ValueError: Either is given and is not a string.
    """
    for name, value in (("run_name", run_name), ("run_description", run_description)):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{name} must be a string; got {type(value).__name__}")
    attrs: dict[str, Any] = {}
    if run_name and run_name.strip():
        attrs[TEST_SUITE_RUN_NAME_KEY] = run_name
    if run_description and run_description.strip():
        attrs[TEST_SUITE_RUN_DESCRIPTION_KEY] = run_description[:RUN_DESCRIPTION_MAX_CHARS]
    return attrs


def expected_attributes(expected: Any) -> dict[str, Any]:
    """``opensearch.test.case.expected`` (+ ``_truncated``) for an expected value.

    Strings are used as-is; other values are JSON-encoded (compact, non-ASCII
    kept, unknown types via ``str``). Values longer than
    ``EXPECTED_MAX_CHARS`` (8192) characters are cut to that length and
    ``opensearch.test.case.expected_truncated`` is set to ``True``. ``None``
    means no expected value: nothing is set.
    """
    if expected is None:
        return {}
    if isinstance(expected, str):
        text = expected
    else:
        text = json.dumps(expected, default=str, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= EXPECTED_MAX_CHARS:
        return {TEST_CASE_EXPECTED_KEY: text}
    return {
        TEST_CASE_EXPECTED_KEY: text[:EXPECTED_MAX_CHARS],
        TEST_CASE_EXPECTED_TRUNCATED_KEY: True,
    }


# Exact attribute keys written by the SDK — user metadata must not use these.
_RESERVED_KEYS = frozenset(
    {
        "test.suite.name",
        "test.suite.run.id",
        "test.case.id",
        "test.case.name",
        TEST_SUITE_RUN_NAME_KEY,
        TEST_SUITE_RUN_DESCRIPTION_KEY,
        TEST_CASE_EXPECTED_KEY,
        TEST_CASE_EXPECTED_TRUNCATED_KEY,
        "cicd.pipeline.name",
        "cicd.pipeline.run.id",
        "cicd.pipeline.run.url.full",
    }
)


def config_region(session: Any) -> str | None:
    """The region of a botocore session's shared config profile, or ``None``.

    botocore picks the profile (``AWS_DEFAULT_PROFILE``, else ``AWS_PROFILE``,
    else ``default``) and expands a leading ``~/`` in ``AWS_CONFIG_FILE``, but
    keeps a trailing comment in the value. As in the AWS SDKs (and the
    TypeScript SDK), ``#`` or ``;`` starts a comment at the start of a value or
    after whitespace; elsewhere it is part of the value.
    """
    value = session.get_config_variable("region")
    if not isinstance(value, str):
        return None
    return re.split(r"(?:^|\s)[#;]", value, maxsplit=1)[0].strip() or None


#: Hex digits of an OTel trace id and span id.
TRACE_ID_DIGITS = 32
SPAN_ID_DIGITS = 16


def parse_hex(value: Any, max_digits: int = TRACE_ID_DIGITS) -> int | None:
    """An OTel id from hex text: 1 to *max_digits* hex digits, an optional ``0x`` prefix.

    ``None`` for anything else, and for zero (an invalid OTel id).
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text[:2] in ("0x", "0X"):
        text = text[2:]
    if not 1 <= len(text) <= max_digits or any(c not in string.hexdigits for c in text):
        return None
    return int(text, 16) or None


# Evaluation fields the SDK writes on every ``gen_ai.evaluation.result``: user
# attributes and metadata must not set them, even when the SDK leaves one
# unset (for example the label of an error result).
_EVALUATION_FIELD_PREFIXES = ("gen_ai.evaluation.", "opensearch.gen_ai.evaluation.")
# gen_ai.system_instructions is never set on a result event (the judge's
# prompt belongs on the judge's own LLM span), so user attributes cannot add
# it either. The judge context keys (gen_ai.request.model, gen_ai.prompt.name,
# gen_ai.prompt.version) are not reserved: metadata may set them, for example
# for a Benchmark upload of DeepEval or Ragas results, and the explicit judge
# arguments of score() / @scorer win when both are set.
_EVALUATION_FIELD_KEYS = frozenset({"error.type", "gen_ai.system_instructions"})


def is_evaluation_field_key(key: str) -> bool:
    """True for ``gen_ai.evaluation.*``, ``opensearch.gen_ai.evaluation.*``, ``error.type``
    and ``gen_ai.system_instructions``."""
    return key in _EVALUATION_FIELD_KEYS or key.startswith(_EVALUATION_FIELD_PREFIXES)


def is_reserved_metadata_key(key: str) -> bool:
    """Keys user metadata of a benchmark run cannot set: ``test.*`` ids, CI, evaluation fields."""
    return key in _RESERVED_KEYS or is_evaluation_field_key(key)


# (warning, key) pairs already logged: each warning is logged once per key per process.
_warned_keys: set[tuple[str, Hashable]] = set()
_warned_keys_lock = threading.Lock()


def first_warnings(warning: str, keys: Iterable[Hashable]) -> list[Hashable]:
    """The ``keys`` not yet warned about with ``warning``, now marked as warned.

    One registry for every warn-once warning of the SDK (reserved metadata
    keys, replaced labels, unused scorer declarations ...). Each ``warning``
    (for example ``"reserved"``) has its own keys, so one warning never
    silences another. Thread-safe. Same helper as the TypeScript SDK's
    ``firstWarnings``.
    """
    fresh: list[Hashable] = []
    with _warned_keys_lock:
        for key in keys:
            if (warning, key) not in _warned_keys:
                _warned_keys.add((warning, key))
                fresh.append(key)
    return fresh


def reset_warnings() -> None:
    """For tests: log every warn-once warning again."""
    with _warned_keys_lock:
        _warned_keys.clear()


def drop_reserved_keys(
    attributes: dict[str, Any],
    *,
    reserved: Callable[[str], bool] = is_reserved_metadata_key,
    context: str = "",
    warning: str = "reserved",
) -> dict[str, Any]:
    """``attributes`` without the keys ``reserved`` matches.

    The first time a key is dropped in this process one warning names it;
    later drops of that key are silent, so a run over many cases or scores
    logs it once. ``warning`` keeps the counts of different sources apart:
    a key dropped from metadata and from score attributes warns once each.
    """
    dropped = [key for key in attributes if reserved(key)]
    if not dropped:
        return dict(attributes)
    first_time = first_warnings(warning, dropped)
    if first_time:
        logger.warning(
            "%sKeys %s are reserved by the SDK and will be ignored (each key is logged once)",
            f"{context}: " if context else "",
            ", ".join(repr(k) for k in first_time),
        )
    return {k: v for k, v in attributes.items() if k not in dropped}


def merged_otlp_headers(signal: str, headers: Mapping[str, str] | None) -> dict[str, str] | None:
    """Headers for one OTLP signal: the general env var, then the per-signal one, then code.

    Merged per key (later wins); a blank key is skipped. ``None`` when there
    are none. The same on every supported OTel version (OTel Python before
    1.45 let code headers replace the env ones).
    """

    from opentelemetry.util.re import parse_env_headers

    # Header names are case-insensitive: one entry per name, the later source wins
    # (and its spelling). Two spellings of one header would both be sent, and a
    # SigV4 signature over them does not match what the server reads.
    merged: dict[str, tuple[str, str]] = {}

    def add(items: Mapping[str, str]) -> None:
        for key, value in items.items():
            name = str(key)
            if name.strip():
                merged[name.lower()] = (name, value)

    for var in ("OTEL_EXPORTER_OTLP_HEADERS", f"OTEL_EXPORTER_OTLP_{signal.upper()}_HEADERS"):
        raw = os.environ.get(var)
        if raw:
            add(parse_env_headers(raw, liberal=True))
    add(headers or {})
    return {name: value for name, value in merged.values()} or None

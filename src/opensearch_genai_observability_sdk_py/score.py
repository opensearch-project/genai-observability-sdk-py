# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Evaluation results for OpenSearch AI observability.

``score()`` records one evaluation result as an OTel **log-based event**
named ``gen_ai.evaluation.result``, following the `OTel GenAI semantic
conventions <https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-events/>`_.
The event is a LogRecord exported over OTLP logs (``/v1/logs``) and carries
the trace context of the **evaluated** span, so it joins the trace without
creating a new span. Data Prepper routes these events to the
``otel-v1-genai-evaluation`` index.

Scoring levels:

- **Span-level:** ``trace_id`` + ``span_id``, or call ``score()`` while the
  evaluated span is active. The event carries that span's ids.
- **Trace-level:** ``trace_id`` only. The event's own trace id is that trace
  and it has no span id (none is derived).
- **Session-level:** ``conversation_id`` (``gen_ai.conversation.id``) with
  ``level="session"``.

The instrumentation scope of every event is the SDK
(``opensearch-genai-observability-sdk-py`` and the SDK version), the
instrumentation library as OTel defines it. The evaluator identity is in the
``opensearch.gen_ai.evaluation.evaluator.*`` attributes. Data Prepper and OpenSearch
Dashboards derive the result source from the scope name.

Verdicts: readers show pass/fail only for a declared rule, otherwise the
result is neutral ("Scored"). Declare it with ``label="pass"`` / ``"fail"``
(``gen_ai.evaluation.score.label``, OTel's own examples) or with
``threshold`` (+ ``direction``). See ``resolve_verdict`` for the rule: the
verdict always takes ``gen_ai.evaluation.score.label`` (lowercase ``pass`` /
``fail``), and a non-verdict label moves to
``opensearch.gen_ai.evaluation.judge_label``.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.trace import INVALID_SPAN_ID, NonRecordingSpan, SpanContext, TraceFlags

from opensearch_genai_observability_sdk_py._internal import (
    AGENT_NAME_KEY,
    AGENT_VERSION_KEY,
    SPAN_ID_DIGITS,
    TRACE_ID_DIGITS,
    drop_reserved_keys,
    first_warnings,
    get_event_logger,
    is_evaluation_field_key,
    parse_hex,
    resolve_agent,
)
from opensearch_genai_observability_sdk_py._otel_logs import SeverityNumber

logger = logging.getLogger(__name__)

EVALUATION_EVENT_NAME = "gen_ai.evaluation.result"

# Safety cap for ``gen_ai.evaluation.explanation``. Judge rationales are kept
# whole up to this many characters; longer values are cut and end with
# ``_TRUNCATION_MARKER``.
EXPLANATION_MAX_CHARS = 8192
# The evaluator description, from score() and from a scorer declaration.
EVALUATOR_DESCRIPTION_MAX_CHARS = 1024
_TRUNCATION_MARKER = "...[truncated]"

# OpenSearch attributes for evaluation fields OTel does not define yet. They
# mirror the OTel ``gen_ai.evaluation.*`` names under ``opensearch.``.
EVAL_LEVEL_KEY = "opensearch.gen_ai.evaluation.level"
EVAL_EVALUATOR_NAME_KEY = "opensearch.gen_ai.evaluation.evaluator.name"
EVAL_EVALUATOR_VERSION_KEY = "opensearch.gen_ai.evaluation.evaluator.version"
EVAL_EVALUATOR_TYPE_KEY = "opensearch.gen_ai.evaluation.evaluator.type"
EVAL_SCORE_DIRECTION_KEY = "opensearch.gen_ai.evaluation.score.direction"
EVAL_SCORE_MIN_KEY = "opensearch.gen_ai.evaluation.score.min"
EVAL_SCORE_MAX_KEY = "opensearch.gen_ai.evaluation.score.max"
EVAL_SCORE_THRESHOLD_KEY = "opensearch.gen_ai.evaluation.score.threshold"
EVAL_JUDGE_TRACE_ID_KEY = "opensearch.gen_ai.evaluation.judge.trace_id"
# A non-verdict label (for example "relevant") when the result also has a
# verdict: the verdict takes gen_ai.evaluation.score.label.
EVAL_JUDGE_LABEL_KEY = "opensearch.gen_ai.evaluation.judge_label"
# What the evaluator checks (its criteria or rubric summary).
EVAL_EVALUATOR_DESCRIPTION_KEY = "opensearch.gen_ai.evaluation.evaluator.description"

# Judge context: standard GenAI semconv names (the judge is the model call).
JUDGE_MODEL_KEY = "gen_ai.request.model"
JUDGE_PROMPT_NAME_KEY = "gen_ai.prompt.name"
JUDGE_PROMPT_VERSION_KEY = "gen_ai.prompt.version"
# The judge's full system prompt is never put on a result event: it belongs on
# the judge's own LLM span as gen_ai.system_instructions (OTel location),
# recorded by the judge's instrumentation or enrich(system_instructions=...).

_VALID_LEVELS = ("span", "trace", "session", "tool_call")
_VALID_EVALUATOR_TYPES = ("llm_judge", "code", "human", "external")
_VALID_DIRECTIONS = ("maximize", "minimize")
VALID_VERDICTS = ("pass", "fail")


# Keys score() writes from its own arguments: attributes= cannot set them.
_SCORE_OWNED_KEYS = frozenset({"gen_ai.response.id", "gen_ai.conversation.id"})
_SCORE_OWNED_PREFIXES = ("gen_ai.agent.",)


def _is_score_reserved_key(key: str) -> bool:
    """Evaluation fields, plus the response, conversation and agent keys score() sets."""
    return (
        is_evaluation_field_key(key)
        or key in _SCORE_OWNED_KEYS
        or key.startswith(_SCORE_OWNED_PREFIXES)
    )


def _no_span_context() -> Context:
    """A context that explicitly holds no valid span.

    An empty ``Context()`` is falsy, and the Logs SDK then falls back to the
    current context (the active span), so set ``INVALID_SPAN`` explicitly.
    """
    return trace.set_span_in_context(trace.INVALID_SPAN, Context())


def score(
    name: str,
    value: float | None = None,
    *,
    trace_id: str | None = None,
    span_id: str | None = None,
    label: str | None = None,
    explanation: str | None = None,
    response_id: str | None = None,
    attributes: dict[str, Any] | None = None,
    level: str | None = None,
    evaluator: str | None = None,
    evaluator_version: str | None = None,
    evaluator_type: str | None = None,
    direction: str | None = None,
    score_min: float | None = None,
    score_max: float | None = None,
    conversation_id: str | None = None,
    agent_name: str | None = None,
    agent_version: str | None = None,
    error_type: str | None = None,
    judge_trace_id: str | None = None,
    threshold: float | None = None,
    evaluator_description: str | None = None,
    judge_model: str | None = None,
    judge_prompt_name: str | None = None,
    judge_prompt_version: str | None = None,
    timestamp: datetime | None = None,
) -> None:
    """Record an evaluation result as a ``gen_ai.evaluation.result`` event.

    Emits one OTel LogRecord through the Logs API with ``event_name`` set to
    ``gen_ai.evaluation.result``, ``timestamp`` set to ``timestamp`` (when the
    result was produced, for example for results imported from another tool;
    default now), severity INFO and all data in attributes. The record is
    parented to the evaluated span:

    - ``trace_id`` + ``span_id`` given: that span (works for spans that have
      already ended, for example offline or async evaluation).
    - nothing given: the currently active span, if any (inline evaluation).
    - ``trace_id`` only: the record's own trace id is that trace, with no
      span id, and the level defaults to ``trace``.

    The instrumentation scope is always the SDK
    (``opensearch-genai-observability-sdk-py`` with the SDK version); the
    evaluator is named in ``opensearch.gen_ai.evaluation.evaluator.*``. Data Prepper
    and OpenSearch Dashboards derive the result source from the scope.

    ``register()`` configures the OTLP logs pipeline. With your own OTel
    setup, configure a global ``LoggerProvider`` or the events are dropped.

    Attributes written (only when the value is given):

    - Standard: ``gen_ai.evaluation.name``, ``gen_ai.evaluation.score.value``,
      ``gen_ai.evaluation.score.label``, ``gen_ai.evaluation.explanation``,
      ``gen_ai.response.id``, ``error.type``, ``gen_ai.conversation.id``,
      ``gen_ai.agent.name``.
    - Extensions (until the upstream proposals merge):
      ``opensearch.gen_ai.evaluation.level``, ``.evaluator.name``,
      ``.evaluator.version``, ``.evaluator.type``, ``.score.direction``,
      ``.score.min``, ``.score.max``, ``.score.threshold``,
      ``.judge.trace_id``, ``.evaluator.description``.
    - Judge context: ``gen_ai.request.model``, ``gen_ai.prompt.name``,
      ``gen_ai.prompt.version``. The judge's full system prompt is not put on
      the event: record it on the judge's own LLM span as
      ``gen_ai.system_instructions`` (the judge's instrumentation, or
      ``enrich(system_instructions=...)`` inside an ``@observe`` judge call).

    Verdict: ``gen_ai.evaluation.score.label`` = ``pass`` / ``fail``. Pass it
    as ``label`` (any case; stored lowercase). Otherwise, when both ``value``
    and ``threshold`` are given, the SDK computes it: ``pass`` if
    ``value >= threshold`` (``direction="maximize"``, the default with a
    threshold) or ``value <= threshold`` (``direction="minimize"``), else
    ``fail``. A ``pass`` / ``fail`` label wins over the threshold. When
    there is a verdict, a non-verdict ``label`` (for example ``"relevant"``)
    is kept in ``opensearch.gen_ai.evaluation.judge_label``. A replaced label
    or a disagreement logs one warning per evaluation name. With no verdict,
    the label is stored as-is and readers show the result as neutral.

    Args:
        name: Evaluation metric name (e.g., ``"relevance"``, ``"factuality"``).
        value: Numeric score value.
        trace_id: Hex trace ID of the evaluated trace.
        span_id: Hex span ID of the evaluated span. Without it the result is
            trace-level (no span id is ever derived from the trace id).
        label: Low-cardinality label (e.g., ``"relevant"``). ``"pass"`` /
            ``"fail"`` (any case) is the verdict. A non-verdict label moves to
            ``opensearch.gen_ai.evaluation.judge_label`` when ``threshold``
            gives a verdict.
        explanation: Evaluator rationale. Kept whole up to
            ``EXPLANATION_MAX_CHARS`` (8192) characters.
        response_id: Completion ID of the evaluated LLM response.
        attributes: Extra attributes (e.g., ``test.*`` grouping keys from
            semantic-conventions-genai#79). The SDK fields win over them, and
            keys the SDK owns (``gen_ai.evaluation.*``,
            ``opensearch.gen_ai.evaluation.*``, ``error.type``,
            ``gen_ai.response.id``, ``gen_ai.conversation.id``,
            ``gen_ai.agent.*`` and ``gen_ai.system_instructions``) are
            dropped with one warning per key per process: set those through
            the matching arguments. ``test.*`` keys and the judge context
            keys (``gen_ai.request.model``, ``gen_ai.prompt.*``) pass
            through; ``judge_model`` / ``judge_prompt_*`` win over them.
        level: ``"span"``, ``"trace"``, ``"session"`` or ``"tool_call"``.
            Defaults to ``"span"`` with a span context, ``"trace"`` with only
            ``trace_id``, ``"session"`` with only ``conversation_id``.
        evaluator: Evaluator name (``opensearch.gen_ai.evaluation.evaluator.name``).
        evaluator_version: Evaluator version
            (``opensearch.gen_ai.evaluation.evaluator.version``).
        evaluator_type: ``"llm_judge"``, ``"code"``, ``"human"`` or ``"external"``.
        direction: ``"maximize"`` or ``"minimize"``: which way is better.
        score_min: Lower bound of the score scale.
        score_max: Upper bound of the score scale.
        conversation_id: ``gen_ai.conversation.id`` of the evaluated session.
        agent_name: ``gen_ai.agent.name`` of the evaluated agent. When omitted:
            the evaluated span's own ``gen_ai.agent.name`` (inline scoring of
            the active span), else the ``register(agent_name=)`` default,
            else left out.
        agent_version: ``gen_ai.agent.version`` of the evaluated agent, resolved the
            same way.
        error_type: ``error.type`` when the evaluator itself failed.
        judge_trace_id: Trace id of the judge's own run, if traced.
        threshold: Pass threshold (``opensearch.gen_ai.evaluation.score.threshold``).
            ``direction`` defaults to ``"maximize"`` and is recorded.
        evaluator_description: What the evaluator checks, for example a rubric
            summary (``opensearch.gen_ai.evaluation.evaluator.description``).
        judge_model: Model the LLM judge used (``gen_ai.request.model``).
        judge_prompt_name: Name of the judge prompt template (``gen_ai.prompt.name``).
        judge_prompt_version: Version of the judge prompt (``gen_ai.prompt.version``).
            Together with ``judge_prompt_name`` it identifies the prompt
            (``name@version``); the full prompt text stays on the judge span.
        timestamp: When the result was produced, as a ``datetime`` (a naive one is
            UTC): the event's time, for results imported from another tool. The
            observed time stays the export time. Default: now. Another type raises
            ``TypeError`` before anything is sent.

    Examples:
        # Inline: score the active span
        with tracer.start_as_current_span("chat gpt-4o"):
            ...
            score("relevance", 0.92, label="relevant", evaluator="relevance_judge")

        # Offline: score a stored span
        score(
            name="accuracy",
            value=0.95,
            trace_id="6ebb9835f43af1552f2cebb9f5165e39",
            span_id="89829115c2128845",
            explanation="Weather data is correct",
            evaluator="accuracy_judge",
            evaluator_type="llm_judge",
            score_min=0.0,
            score_max=1.0,
            direction="maximize",
        )

        # Declared rule: 1-5 judge, pass at 4 or more (the SDK writes the label)
        score("answer_quality", 4.0, threshold=4, score_min=1, score_max=5)

        # LLM judge with its context
        score(
            "answer_quality",
            4.0,
            trace_id="6ebb9835f43af1552f2cebb9f5165e39",
            threshold=4,
            evaluator_type="llm_judge",
            evaluator_description="Answer is correct and grounded in tool output",
            judge_model="claude-haiku-4-5",
            judge_prompt_name="answer-quality",
            judge_prompt_version="v2",
        )

        # Explicit verdict from a code check
        score("tool_selection", 1.0, label="pass", evaluator="tool_check")

        # Trace-level with benchmark grouping
        score(
            name="helpfulness",
            value=0.83,
            trace_id="6ebb9835f43af1552f2cebb9f5165e39",
            label="helpful",
            attributes={"test.suite.run.id": "run_001", "test.case.id": "case_001"},
        )
    """
    timestamp_ns = result_timestamp_ns(timestamp)
    ctx, has_span, target_trace_id = _resolve_target(trace_id, span_id)
    # Inline scoring reads the agent from the active span itself; a stored
    # span (trace_id + span_id) is not looked up.
    active_span = trace.get_current_span() if ctx is None and has_span else None
    agent = resolve_agent(agent_name, agent_version, span=active_span)

    resolved_level = level
    if resolved_level is None:
        if has_span:
            resolved_level = "span"
        elif target_trace_id:
            resolved_level = "trace"
        elif conversation_id:
            resolved_level = "session"

    event_attrs = build_evaluation_attributes(
        name=name,
        value=value,
        label=label,
        explanation=explanation,
        response_id=response_id,
        level=resolved_level,
        evaluator=evaluator,
        evaluator_version=evaluator_version,
        evaluator_type=evaluator_type,
        direction=direction,
        score_min=score_min,
        score_max=score_max,
        conversation_id=conversation_id,
        agent_name=agent.get(AGENT_NAME_KEY),
        agent_version=agent.get(AGENT_VERSION_KEY),
        error_type=error_type,
        judge_trace_id=judge_trace_id,
        target_trace_id=target_trace_id,
        threshold=threshold,
        evaluator_description=evaluator_description,
        judge_model=judge_model,
        judge_prompt_name=judge_prompt_name,
        judge_prompt_version=judge_prompt_version,
        extra=_primitive_attributes(
            drop_reserved_keys(
                attributes, reserved=_is_score_reserved_key, context=f"score({name!r})"
            )
            if attributes
            else {},
            context=f"score({name!r})",
        ),
    )
    emit_evaluation_event(event_attrs, context=ctx, timestamp=timestamp_ns)
    logger.debug("Score emitted: %s=%s (trace=%s)", name, value, trace_id)


def _primitive_attributes(attributes: dict[str, Any], *, context: str) -> dict[str, Any] | None:
    """Extra attributes with a string, number or boolean value; others are dropped.

    Each dropped key warns once per process.
    """
    dropped = [k for k, v in attributes.items() if not isinstance(v, str | int | float | bool)]
    if dropped:
        first_time = first_warnings("non-scalar-attribute", dropped)
        if first_time:
            logger.warning(
                "%s: attribute values must be a string, number or boolean; dropping %s",
                context,
                ", ".join(repr(k) for k in first_time),
            )
    kept = {k: v for k, v in attributes.items() if k not in dropped}
    return kept or None


# ---------------------------------------------------------------------------
# Shared helpers (also used by benchmark.py)
# ---------------------------------------------------------------------------


def build_evaluation_attributes(
    *,
    name: str,
    value: float | None = None,
    label: str | None = None,
    explanation: str | None = None,
    response_id: str | None = None,
    level: str | None = None,
    evaluator: str | None = None,
    evaluator_version: str | None = None,
    evaluator_type: str | None = None,
    direction: str | None = None,
    score_min: float | None = None,
    score_max: float | None = None,
    conversation_id: str | None = None,
    agent_name: str | None = None,
    agent_version: str | None = None,
    error_type: str | None = None,
    judge_trace_id: str | None = None,
    target_trace_id: str | None = None,
    threshold: float | None = None,
    passed: bool | None = None,
    evaluator_description: str | None = None,
    judge_model: str | None = None,
    judge_prompt_name: str | None = None,
    judge_prompt_version: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``gen_ai.evaluation.result`` attribute map (only set keys).

    ``extra`` is the base: the SDK fields are applied over it and win. Callers
    filter reserved keys out of ``extra`` first.
    """
    _check_enum("level", level, _VALID_LEVELS)
    _check_enum("evaluator_type", evaluator_type, _VALID_EVALUATOR_TYPES)
    _check_enum("direction", direction, _VALID_DIRECTIONS)
    if threshold is not None and direction is None:
        direction = "maximize"
    verdict, conflicts = resolve_verdict(
        label=label, passed=passed, value=value, threshold=threshold, direction=direction
    )
    judge_label = label if verdict and label and label_verdict(label) is None else None
    if conflicts or judge_label:
        _warn_label_once(name, verdict, judge_label, conflicts)

    attrs: dict[str, Any] = {"gen_ai.evaluation.name": name}
    if value is not None:
        attrs["gen_ai.evaluation.score.value"] = float(value)
    # The verdict takes the label (OTel examples "pass" / "fail"); a judge's
    # non-verdict label is kept next to it instead of being lost.
    if verdict:
        attrs["gen_ai.evaluation.score.label"] = verdict
        if judge_label:
            attrs[EVAL_JUDGE_LABEL_KEY] = judge_label
    elif label:
        attrs["gen_ai.evaluation.score.label"] = label
    if explanation:
        attrs["gen_ai.evaluation.explanation"] = _truncate(explanation, EXPLANATION_MAX_CHARS)
    if response_id:
        attrs["gen_ai.response.id"] = response_id
    if error_type:
        attrs["error.type"] = error_type
    if conversation_id:
        attrs["gen_ai.conversation.id"] = conversation_id
    if agent_name:
        attrs[AGENT_NAME_KEY] = agent_name
    if agent_version:
        attrs[AGENT_VERSION_KEY] = agent_version
    if level:
        attrs[EVAL_LEVEL_KEY] = level
    if evaluator:
        attrs[EVAL_EVALUATOR_NAME_KEY] = evaluator
    if evaluator_version:
        attrs[EVAL_EVALUATOR_VERSION_KEY] = evaluator_version
    if evaluator_type:
        attrs[EVAL_EVALUATOR_TYPE_KEY] = evaluator_type
    if direction:
        attrs[EVAL_SCORE_DIRECTION_KEY] = direction
    if score_min is not None:
        attrs[EVAL_SCORE_MIN_KEY] = float(score_min)
    if score_max is not None:
        attrs[EVAL_SCORE_MAX_KEY] = float(score_max)
    if threshold is not None:
        attrs[EVAL_SCORE_THRESHOLD_KEY] = float(threshold)
    if judge_trace_id:
        attrs[EVAL_JUDGE_TRACE_ID_KEY] = judge_trace_id
    attrs.update(
        judge_context_attributes(
            evaluator_description=evaluator_description,
            judge_model=judge_model,
            judge_prompt_name=judge_prompt_name,
            judge_prompt_version=judge_prompt_version,
        )
    )
    return {**(extra or {}), **attrs}


def judge_context_attributes(
    *,
    evaluator_description: str | None = None,
    judge_model: str | None = None,
    judge_prompt_name: str | None = None,
    judge_prompt_version: str | None = None,
) -> dict[str, Any]:
    """The evaluator description and judge context attributes (only set keys).

    The judge's system prompt is not among them: it goes on the judge's own
    LLM span as ``gen_ai.system_instructions``, never on a result event.
    """
    attrs: dict[str, Any] = {}
    if evaluator_description:
        attrs[EVAL_EVALUATOR_DESCRIPTION_KEY] = _truncate(
            str(evaluator_description), EVALUATOR_DESCRIPTION_MAX_CHARS
        )
    if judge_model:
        attrs[JUDGE_MODEL_KEY] = judge_model
    if judge_prompt_name:
        attrs[JUDGE_PROMPT_NAME_KEY] = judge_prompt_name
    if judge_prompt_version:
        attrs[JUDGE_PROMPT_VERSION_KEY] = judge_prompt_version
    return attrs


def label_verdict(label: str | None) -> str | None:
    """``"pass"`` / ``"fail"`` when the label is a verdict (any case), else ``None``."""
    if not label:
        return None
    normalized = label.strip().lower()
    return normalized if normalized in VALID_VERDICTS else None


def _warn_label_once(
    name: str,
    verdict: str | None,
    judge_label: str | None,
    conflicts: list[tuple[str, str]],
) -> None:
    # One warning per evaluation name per process, not one per result.
    if not first_warnings("label", [name]):
        return
    reasons = []
    if judge_label:
        reasons.append(
            f"label {judge_label!r} is not a verdict and is kept as {EVAL_JUDGE_LABEL_KEY}"
        )
    if conflicts:
        reasons.append("conflicts with " + ", ".join(f"{source} ({v})" for source, v in conflicts))
    logger.warning(
        "evaluation %r: recording verdict %r as gen_ai.evaluation.score.label; %s. "
        "A pass/fail label wins over passed=, which wins over the threshold. "
        "Warned once per evaluation name.",
        name,
        verdict,
        "; ".join(reasons),
    )


def resolve_verdict(
    *,
    label: str | None = None,
    passed: bool | None = None,
    value: float | None = None,
    threshold: float | None = None,
    direction: str | None = None,
) -> tuple[str | None, list[tuple[str, str]]]:
    """The verdict of a result and the verdict sources that disagree with it.

    Sources, highest precedence first: a ``pass`` / ``fail`` ``label`` (any
    case), ``passed``, then the ``threshold`` rule (see ``threshold_verdict``).
    The first source that gives a verdict wins; the others that give a
    different one are returned as ``(source, verdict)`` so callers can warn.
    ``(None, [])`` when no source gives a verdict.

    The same function decides the stored label and the local case status, so
    the event and ``TestCaseResult.status`` always agree.
    """
    sources = (
        ("label", label_verdict(label)),
        ("passed", None if passed is None else ("pass" if passed else "fail")),
        ("threshold", threshold_verdict(value, threshold=threshold, direction=direction)),
    )
    declared = [(source, v) for source, v in sources if v is not None]
    if not declared:
        return None, []
    verdict = declared[0][1]
    return verdict, [(source, v) for source, v in declared[1:] if v != verdict]


def threshold_verdict(
    value: float | None,
    *,
    threshold: float | None = None,
    direction: str | None = None,
) -> str | None:
    """The verdict a pass rule gives: ``"pass"``, ``"fail"`` or ``None``.

    With both ``value`` and ``threshold``: ``pass`` when ``value >= threshold``
    (``direction`` ``"maximize"``, the default) or ``value <= threshold``
    (``"minimize"``), else ``fail``. Else ``None``: no declared rule.
    """
    if value is None or threshold is None:
        return None
    if direction == "minimize":
        return "pass" if float(value) <= float(threshold) else "fail"
    return "pass" if float(value) >= float(threshold) else "fail"


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def result_timestamp_ns(timestamp: Any) -> int | None:
    """``timestamp`` (a ``datetime``; naive is UTC) in nanoseconds since the epoch.

    ``None`` stays ``None`` (the event time is then the emit time).

    Raises:
        TypeError: ``timestamp`` is not a ``datetime``.
    """
    if timestamp is None:
        return None
    if not isinstance(timestamp, datetime):
        raise TypeError(f"timestamp must be a datetime; got {type(timestamp).__name__}")
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    delta = timestamp - _EPOCH
    return int((delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000)


def emit_evaluation_event(
    attributes: dict[str, Any],
    *,
    context: Context | None = None,
    timestamp: int | None = None,
) -> None:
    """Emit one ``gen_ai.evaluation.result`` LogRecord via the global LoggerProvider.

    ``context`` carries the evaluated span (``None`` means the current
    context, i.e. the active span). ``timestamp`` is the event time in
    nanoseconds (default now); the observed time is always now. The scope is
    always the SDK.
    """
    otel_logger = get_event_logger()
    now = time.time_ns()
    otel_logger.emit(
        event_name=EVALUATION_EVENT_NAME,
        timestamp=now if timestamp is None else timestamp,
        observed_timestamp=now,
        severity_number=SeverityNumber.INFO,
        attributes=attributes,
        context=context,
    )


def _trace_only_context(trace_id_int: int) -> Context:
    """A Context whose span carries ``trace_id`` and no span id (invalid span id).

    The OTel log record takes the trace id from it and leaves the span id empty,
    so a trace-level result sits on its trace without inventing a span.
    """
    sc = SpanContext(
        trace_id=trace_id_int,
        span_id=INVALID_SPAN_ID,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return trace.set_span_in_context(NonRecordingSpan(sc))


def span_context_for(trace_id: str, span_id: str) -> Context | None:
    """Return a Context whose current span is the (remote) span ``trace_id/span_id``.

    Returns ``None`` if either id fails to parse.
    """
    trace_id_int = parse_hex(trace_id, TRACE_ID_DIGITS)
    span_id_int = parse_hex(span_id, SPAN_ID_DIGITS)
    if not trace_id_int or not span_id_int:
        return None
    sc = SpanContext(
        trace_id=trace_id_int,
        span_id=span_id_int,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.SAMPLED),
    )
    return trace.set_span_in_context(NonRecordingSpan(sc))


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _resolve_target(
    trace_id: str | None,
    span_id: str | None,
) -> tuple[Context | None, bool, str | None]:
    """Work out which span/trace is evaluated.

    Returns ``(context, has_span, target_trace_id)``:

    - ``context`` is passed to ``Logger.emit``.
      ``None`` means "use the current context" (the active span).
      ``_no_span_context()`` means "no span context at all".
    - ``has_span`` is ``True`` when the context carries a valid span.
    - ``target_trace_id`` is the normalized trace id for trace-level results
      (no span id known), else ``None``.
    """
    if not trace_id:
        if span_id:
            if first_warnings("score-span-id-without-trace-id", ["score"]):
                logger.warning(
                    "score(): span_id given without trace_id; ignoring both ids "
                    "(logged once per process)"
                )
            return _no_span_context(), False, None
        active = trace.get_current_span().get_span_context()
        return None, active.is_valid, None

    trace_id_int = parse_hex(trace_id)
    if not trace_id_int:
        if first_warnings("score-invalid-id", ["trace_id"]):
            logger.warning(
                "score(): invalid trace_id '%s' (1 to 32 hex digits), emitting without trace "
                "context (logged once per process)",
                trace_id,
            )
        return _no_span_context(), False, None
    normalized_trace_id = format(trace_id_int, "032x")

    if span_id:
        ctx = span_context_for(trace_id, span_id)
        if ctx is not None:
            return ctx, True, None
        if first_warnings("score-invalid-id", ["span_id"]):
            logger.warning(
                "score(): invalid span_id '%s' (1 to 16 hex digits), recording a trace-level "
                "result instead (logged once per process)",
                span_id,
            )

    # Trace-level: never invent a span id. The record's own trace id is the
    # target trace and its span id stays empty.
    return _trace_only_context(trace_id_int), False, normalized_trace_id


def _truncate(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    if limit <= len(_TRUNCATION_MARKER):
        return value[:limit]
    return value[: limit - len(_TRUNCATION_MARKER)] + _TRUNCATION_MARKER


def _check_enum(arg: str, value: str | None, allowed: tuple[str, ...]) -> None:
    if value is not None and value not in allowed:
        logger.warning("score(): %s=%r is not one of %s; recording as-is", arg, value, allowed)

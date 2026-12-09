# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Benchmark tracking for GenAI evaluation results.

Run offline evaluations, or upload results from any harness (RAGAS, DeepEval,
pytest, custom), as OTel **log events**. Results flow via OTLP logs to
OpenSearch, where Data Prepper routes them to ``otel-v1-genai-evaluation-*``.

Two modes of use:

**Direct upload**: you already have results::

    with Benchmark(name="rag-v2", metadata={"model": "gpt-4.1"}) as b:
        b.log(input="What is Python?", output="A language",
              scores={"accuracy": 1.0})

**Full eval runner**: the SDK runs your task and scorers::

    result = evaluate(
        name="rag-v2",
        task=my_agent,
        data=[{"input": "What is Python?", "expected": "programming language"}],
        scores=[accuracy_scorer],
    )

Telemetry shape::

    trace: the agent run of each case, exactly like production. No harness span.
      root span (first span the task starts)
          test.suite.name, test.suite.run.id, test.case.id, test.case.name
      ... normal GenAI spans

    LogRecord gen_ai.evaluation.result       one per score, parented to the
                                             agent run's root span, test.* copied,
                                             opensearch.test.case.expected when
                                             the case has an expected value

If the task starts no span, the score events carry no trace context (the
``test.*`` attributes are still set). If the task raises, one
``gen_ai.evaluation.result`` per scorer is emitted with ``error.type`` and no
score.

- ``test.*`` follows the proposed test conventions
  (semantic-conventions-genai#79, semantic-conventions#1262).
- ``gen_ai.evaluation.result`` follows the GenAI events spec
  (https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-events/).

Scope: every event uses the SDK scope ``opensearch-genai-observability-sdk-py``
with the SDK version (the instrumentation library); the scorer is named in
``opensearch.gen_ai.evaluation.evaluator.*``.

CI/CD: inside a CI system (GitHub Actions, GitLab CI, Jenkins) the evaluation
events and the agent root spans also carry the OTel
``cicd.pipeline.name``, ``cicd.pipeline.run.id`` and
``cicd.pipeline.run.url.full``; ``ci_pipeline`` overrides them. Never set
outside CI.

``test.suite.run.id`` and ``test.case.id`` are proposed OTel names
(semantic-conventions#1262, semantic-conventions-genai#79), not yet in the
registry.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import enum
import functools
import hashlib
import inspect
import itertools
import json
import logging
import numbers
import threading
import time
import uuid
import weakref
from collections import defaultdict
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator
from contextvars import ContextVar
from datetime import datetime
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import Span as SdkSpan
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import NonRecordingSpan, SpanContext

from opensearch_genai_observability_sdk_py._internal import (
    AGENT_NAME_KEY,
    AGENT_VERSION_KEY,
    ci_pipeline_attributes,
    drop_reserved_keys,
    expected_attributes,
    first_warnings,
    parse_hex,
    resolve_agent,
    run_label_attributes,
)
from opensearch_genai_observability_sdk_py.score import (
    _VALID_DIRECTIONS,
    _VALID_EVALUATOR_TYPES,
    EVALUATOR_DESCRIPTION_MAX_CHARS,
    _no_span_context,
    _trace_only_context,
    _truncate,
    build_evaluation_attributes,
    emit_evaluation_event,
    judge_context_attributes,
    resolve_verdict,
    result_timestamp_ns,
    span_context_for,
)

logger = logging.getLogger(__name__)

# Local case statuses, as OpenSearch Dashboards derives them from the results:
# error > fail > pass > scored (results without a pass / fail verdict only).
_CASE_STATUSES = ("pass", "fail", "error", "scored")


# ---------------------------------------------------------------------------
# EvalScore dataclass: return type for scorer functions used with evaluate()
# ---------------------------------------------------------------------------


def _evaluator_name(value: Any) -> str | None:
    """An evaluator name as set on a score, a scorer or ``Benchmark.log()``, normalized.

    Never raises. A ``str`` enum member gives its value; any other non-string
    (an ``int``, a plain ``Enum`` member) is converted with ``str()``, as the
    OTel attribute would be. Surrounding whitespace is stripped, and an empty
    or whitespace-only name is ``None`` (unset).
    """
    if value is None:
        return None
    if isinstance(value, enum.Enum) and isinstance(value, str):
        value = value.value
    if not isinstance(value, str):
        try:
            value = str(value)
        except Exception:  # a broken __str__ must not abort a run
            logger.warning("evaluator %s could not be converted to text; unset", type(value))
            return None
    return value.strip() or None


@dataclasses.dataclass
class EvalScore:
    """Result from a scorer function.

    Returned by scorer callables passed to ``evaluate()`` (or passed to
    ``Benchmark.log(scores=[...])``).

    Verdict fields (all optional; on the scorer's own scores, unset fields
    fall back to its ``@scorer(...)`` declaration). The first that gives a
    verdict wins:

    - ``label="pass"`` / ``"fail"`` (any case): the verdict.
    - ``passed`` (bool): the verdict.
    - ``threshold`` + ``direction``: rule the SDK applies to ``value``.

    The verdict is stored as ``gen_ai.evaluation.score.label`` (lowercase
    ``pass`` / ``fail``) and decides ``TestCaseResult.status``. A non-verdict
    ``label`` (for example ``"relevant"``) is then stored as
    ``opensearch.gen_ai.evaluation.judge_label``; without a verdict it stays
    the label. A replaced label or disagreeing sources log one warning per
    evaluation name.

    Other fields:

    - ``score_min`` / ``score_max``: scale bounds.
    - ``judge_trace_id``: trace id of the judge's own run, if traced
      (``opensearch.gen_ai.evaluation.judge.trace_id``).
    - ``evaluator`` / ``evaluator_type``: the evaluator that produced this
      score (``opensearch.gen_ai.evaluation.evaluator.name`` / ``.type``),
      for example ``"deepeval.answer_relevancy"`` and ``"llm_judge"``. They
      win over the ``@scorer(...)`` declaration (``evaluate()``) and over the
      ``Benchmark.log(evaluator=, evaluator_type=)`` defaults. An
      ``evaluator`` that differs from the scorer's (or the ``log()``
      default) makes the score another evaluator's: it then gets none of
      the declared or default type, rule or judge fields. ``evaluator`` is
      normalized when the score is created: surrounding whitespace is
      stripped, ``""`` and whitespace-only become ``None`` (unset), a ``str``
      enum member becomes its value and any other non-string is converted
      with ``str()``. Unset: the result is recorded as before.
    - ``error_type``: the evaluator failed for this score (for example
      ``"TimeoutError"``): it is sent as an evaluator error result
      (``error.type`` set; no value or label; the explanation and the
      evaluator fields kept) while the case's other scores keep their
      values, and the case status is ``error``. A blank or non-string
      ``error_type`` is rejected like any malformed score.
    """

    name: str
    value: float | None
    label: str | None = None
    explanation: str | None = None
    metadata: dict[str, Any] | None = None
    passed: bool | None = None
    threshold: float | None = None
    direction: str | None = None
    score_min: float | None = None
    score_max: float | None = None
    judge_trace_id: str | None = None
    evaluator: str | None = None
    evaluator_type: str | None = None
    error_type: str | None = None

    def __post_init__(self) -> None:
        self.evaluator = _evaluator_name(self.evaluator)


# ---------------------------------------------------------------------------
# @scorer: declare a scorer's evaluation name and pass rule up front
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ScorerSpec:
    """What a scorer declares about the evaluation it produces.

    Attached to the function by ``@scorer(...)`` as ``fn.scorer_spec``.
    """

    name: str | None = None
    direction: str | None = None
    threshold: float | None = None
    score_min: float | None = None
    score_max: float | None = None
    evaluator: str | None = None
    evaluator_type: str | None = None
    description: str | None = None
    judge_model: str | None = None
    judge_prompt_name: str | None = None
    judge_prompt_version: str | None = None
    # Identity of this declaration (one per ``@scorer(...)`` call), for the
    # once-per-scorer warning: equal declarations of different scorers differ.
    _key: int = dataclasses.field(
        default_factory=itertools.count().__next__, init=False, repr=False, compare=False
    )
    # Fields the SDK filled in rather than the user (``direction`` defaults to
    # ``"maximize"`` with a threshold): the unused-declaration warning lists
    # only the fields the user declared.
    _implied: frozenset[str] = dataclasses.field(
        default=frozenset(), init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # Normalized like EvalScore.evaluator (see _evaluator_name).
        object.__setattr__(self, "evaluator", _evaluator_name(self.evaluator))

    def judge_attributes(self) -> dict[str, Any]:
        """The evaluator description and judge context attributes it declares."""
        return judge_context_attributes(
            evaluator_description=self.description,
            judge_model=self.judge_model,
            judge_prompt_name=self.judge_prompt_name,
            judge_prompt_version=self.judge_prompt_version,
        )


"""Longest ``@scorer(description=...)`` kept: it repeats on each of the scorer's own results."""


def _scorer_description(description: Any) -> str | None:
    """The scorer description as text, cut to ``EVALUATOR_DESCRIPTION_MAX_CHARS``.

    A non-string is converted with ``str()``. A longer description is cut
    with the ``...[truncated]`` marker that explanations use.
    """
    if description is None:
        return None
    text = description if isinstance(description, str) else str(description)
    return _truncate(text, EVALUATOR_DESCRIPTION_MAX_CHARS)


def scorer(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    direction: str | None = None,
    threshold: float | None = None,
    score_min: float | None = None,
    score_max: float | None = None,
    evaluator: str | None = None,
    evaluator_type: str | None = None,
    description: str | None = None,
    judge_model: str | None = None,
    judge_prompt_name: str | None = None,
    judge_prompt_version: str | None = None,
) -> Any:
    """Declare a scorer's evaluation name and pass rule for ``evaluate()``.

    Usable bare (``@scorer``) or with arguments::

        @scorer(name="answer_quality", threshold=4, score_min=1, score_max=5,
                evaluator_type="llm_judge")
        def quality(input, output, expected):
            return judge(...)  # float or EvalScore

        @scorer(name="latency_budget", direction="minimize", threshold=12)
        def latency(input, output, expected):
            return seconds

    - ``name``: ``gen_ai.evaluation.name`` of float results and of the error
      grade emitted when the scorer raises (default: the function name).
    - ``threshold`` / ``direction`` (default ``"maximize"`` with a threshold)
      / ``score_min`` / ``score_max``: defaults for the scorer's own scores
      (see below); fields set on a returned ``EvalScore`` take precedence.
    - ``evaluator``: evaluator name
      (``opensearch.gen_ai.evaluation.evaluator.name``; default: the function
      name). Normalized like ``EvalScore.evaluator``: stripped, blank is unset.
    - ``evaluator_type``: ``llm_judge``, ``code``, ``human`` or ``external``.
    - ``description``: what the evaluator checks
      (``opensearch.gen_ai.evaluation.evaluator.description``).
    - ``judge_model`` / ``judge_prompt_name`` / ``judge_prompt_version``: the
      LLM judge's model and prompt (``gen_ai.request.model``,
      ``gen_ai.prompt.name``, ``gen_ai.prompt.version``).
    - The judge's full system prompt is not a scorer argument: it is never
      put on result events. Record it on the judge's own LLM span as
      ``gen_ai.system_instructions`` (the judge's instrumentation, or
      ``enrich(system_instructions=...)`` inside an ``@observe`` judge call).

    Everything the scorer declares (the rule fields, ``evaluator_type``,
    ``description`` and the judge fields) goes only on its own results,
    error results included: a returned ``EvalScore`` whose ``evaluator`` is
    unset (``""`` counts as unset) or equals ``evaluator`` (default: the
    function name). A score that names a different evaluator (for example
    ``EvalScore(name="faith", evaluator="deepeval.faithfulness")``) is never
    the scorer's own, whatever its ``name``: it gets none of the declared
    rule, type, description or judge fields, so its evaluator name, type and
    judge always describe the same evaluator. Run and case ``metadata`` is
    not part of the declaration and goes on every result, including judge
    keys set there. An error result names the scorer's own evaluator: a
    wrapper of another evaluator's metric should declare that evaluator
    (``evaluator="deepeval.faithfulness"``) so its error results and its
    results name the same evaluator and its rule applies to both. When a
    scorer declares any of these (a rule field, ``evaluator_type``,
    ``description`` or a judge field) and returns results in an
    ``evaluate()`` run but every one of them, in every case, names another
    evaluator, they apply to no result and the SDK logs one warning per
    scorer per process at the end of the run, naming the scorer's
    evaluator, the fields it declared (a ``direction`` defaulted from
    ``threshold`` is not listed) and the evaluators its results named. A
    scorer with an own result in any case of the run does not warn.
    ``description`` is converted to text and cut to 1024 characters.

    Raises:
        ValueError: ``direction`` or ``evaluator_type`` is not a known value.
        TypeError: ``threshold`` / ``score_min`` / ``score_max`` is not a number.
    """
    if direction is not None and direction not in _VALID_DIRECTIONS:
        raise ValueError(f"direction must be one of {_VALID_DIRECTIONS}; got {direction!r}")
    if evaluator_type is not None and evaluator_type not in _VALID_EVALUATOR_TYPES:
        raise ValueError(
            f"evaluator_type must be one of {_VALID_EVALUATOR_TYPES}; got {evaluator_type!r}"
        )
    for arg, val in (("threshold", threshold), ("score_min", score_min), ("score_max", score_max)):
        if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
            raise TypeError(f"{arg} must be a number; got {val!r}")
    for arg, text in (
        ("evaluator", evaluator),
        ("judge_model", judge_model),
        ("judge_prompt_name", judge_prompt_name),
        ("judge_prompt_version", judge_prompt_version),
    ):
        if text is not None and not isinstance(text, str):
            raise TypeError(f"{arg} must be a string; got {type(text).__name__}")
    spec = ScorerSpec(
        name=name,
        direction=direction or ("maximize" if threshold is not None else None),
        threshold=threshold,
        score_min=score_min,
        score_max=score_max,
        evaluator=evaluator,
        evaluator_type=evaluator_type,
        description=_scorer_description(description),
        judge_model=judge_model,
        judge_prompt_name=judge_prompt_name,
        judge_prompt_version=judge_prompt_version,
    )
    if direction is None and threshold is not None:
        object.__setattr__(spec, "_implied", frozenset({"direction"}))

    def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return func(*args, **kwargs)

        wrapper.scorer_spec = spec  # type: ignore[attr-defined]
        return wrapper

    if fn is not None:
        return decorate(fn)
    return decorate


def _verdict(s: EvalScore) -> str | None:
    """Verdict of a resolved score (see ``score.resolve_verdict``): same rule as the event."""
    verdict, _ = resolve_verdict(
        label=s.label,
        passed=s.passed,
        value=s.value,
        threshold=s.threshold,
        direction=s.direction,
    )
    return verdict


def _score_evaluator(s: EvalScore) -> str | None:
    """A score's ``evaluator``, normalized (see ``_evaluator_name``).

    ``EvalScore`` normalizes it when created; this also covers a field set
    afterwards.
    """
    return _evaluator_name(s.evaluator)


def _owns(s: EvalScore, evaluator: str | None) -> bool:
    """Whether a score belongs to ``evaluator`` (a scorer's, or ``Benchmark.log``'s).

    It does when its ``evaluator`` is unset (``""`` counts as unset) or equals
    ``evaluator``. A score that names a different evaluator (for example
    ``EvalScore(name="faith", evaluator="deepeval.faithfulness")``) never
    does, whatever its ``name``.
    """
    ev = _score_evaluator(s)
    return ev is None or ev == evaluator


_DECLARED_FIELDS = (
    "threshold",
    "direction",
    "score_min",
    "score_max",
    "evaluator_type",
    "description",
    "judge_model",
    "judge_prompt_name",
    "judge_prompt_version",
)


def _declared_fields(spec: ScorerSpec | None) -> list[str]:
    """The fields a scorer declares for its own results (rule, type, description, judge).

    Only fields the user set: a ``direction`` defaulted from ``threshold`` is
    not listed.
    """
    if spec is None:
        return []
    return [f for f in _DECLARED_FIELDS if getattr(spec, f) is not None and f not in spec._implied]


@dataclasses.dataclass
class _DeclarationUse:
    """Whether a scorer's declaration reached any of its results in one ``evaluate()`` run."""

    spec: ScorerSpec
    scorer_name: str
    eval_name: str
    evaluator: str | None
    # Some returned result of the run was the scorer's own.
    reached: bool = False
    # Evaluators named by the results it returned (none of them its own so far).
    named: set[str] = dataclasses.field(default_factory=set)


def _warn_declaration_reaches_no_result(use: _DeclarationUse) -> None:
    """Warn, once per scorer per process, that its declaration applied to no result of a run.

    Called at the end of an ``evaluate()`` run for a scorer that returned
    results in the run, none of them its own. Keyed by the declaration
    itself, so scorers built by one factory, lambdas and ``@scorer``-wrapped
    callables each warn.
    """
    spec = use.spec
    if not first_warnings("scorer-declaration-unused", [spec._key]):
        return
    source = "declared" if spec.evaluator else "the function name"
    logger.warning(
        "scorer %r (evaluation %r, evaluator %r (%s)) declares %s, which applied to no "
        "result of the run, because every result it returned names another evaluator: %s. "
        "A result is the scorer's own when its evaluator is unset or equals %r. Declare "
        "evaluator= to match the results, or set these fields on the returned EvalScore. "
        "Warned once per scorer.",
        use.scorer_name,
        use.eval_name,
        use.evaluator,
        source,
        ", ".join(_declared_fields(spec)),
        sorted(use.named),
        use.evaluator,
    )


def _evaluators_named(scores: list[EvalScore]) -> set[str]:
    """The evaluator names a set of scores names (unset ones left out)."""
    return {ev for ev in (_score_evaluator(s) for s in scores) if ev is not None}


def _warn_log_type_reaches_no_score(
    evaluator: str | None, evaluator_type: str, named: set[str]
) -> None:
    """Warn that a ``log()`` type default reached no score of a ``Benchmark`` run.

    Called from ``close()``. Once per (evaluator, evaluator_type) per process.
    """
    if not first_warnings("log-type-unused", [(evaluator, evaluator_type)]):
        return
    logger.warning(
        "Benchmark.log(evaluator=%r, evaluator_type=%r) applied to no score of the run, "
        "because every score logged with it names another evaluator: %s. The defaults go "
        "only on scores whose evaluator is unset or equals evaluator=. Set evaluator_type on "
        "the EvalScore. Warned once per evaluator and type.",
        evaluator,
        evaluator_type,
        sorted(named),
    )


def _apply_spec(s: EvalScore, spec: ScorerSpec | None, own: bool) -> EvalScore:
    """Fill an own score's unset rule fields from its scorer's declaration.

    ``own`` is ``_owns(s, <the scorer's evaluator>)``: other evaluators'
    results keep their own rule. The evaluator type, description and judge
    fields are set on own scores when the events are built (``_emit_scores``).
    """
    if spec is None or not own:
        return s
    return dataclasses.replace(
        s,
        threshold=s.threshold if s.threshold is not None else spec.threshold,
        direction=s.direction or spec.direction,
        score_min=s.score_min if s.score_min is not None else spec.score_min,
        score_max=s.score_max if s.score_max is not None else spec.score_max,
    )


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ScoreSummary:
    name: str
    avg: float
    min: float
    max: float
    count: int


@dataclasses.dataclass
class BenchmarkSummary:
    """Local summary of a run (not sent).

    ``pass_count``, ``fail_count``, ``error_count`` and ``scored_count`` count
    the cases by status (see ``TestCaseResult``). A ``scored`` case has
    results but no pass / fail verdict: it is neither passed nor failed, as
    in OpenSearch Dashboards. ``pass_rate`` is ``pass / (pass + fail)``.
    """

    benchmark_name: str
    run_id: str
    total_cases: int
    pass_count: int
    fail_count: int
    error_count: int
    duration_ms: float
    scores: dict[str, ScoreSummary]
    # Last, so positional construction of the earlier fields keeps working.
    scored_count: int = 0

    @property
    def pass_rate(self) -> float | None:
        """Passed cases over cases with a verdict (pass + fail); ``None`` when none has one."""
        judged = self.pass_count + self.fail_count
        return self.pass_count / judged if judged else None

    def __str__(self) -> str:
        width = 60
        lines = [
            "=" * width,
            f"  BENCHMARK: {self.benchmark_name}",
            f"  Run: {self.run_id} | Cases: {self.total_cases}"
            f" | Pass: {self.pass_count} | Fail: {self.fail_count}"
            f" | Errors: {self.error_count} | Scored: {self.scored_count}"
            f" | Duration: {self.duration_ms / 1000:.1f}s",
            "",
        ]
        for s in self.scores.values():
            lines.append(
                f"  {s.name:<20s} avg={s.avg:.2f}  min={s.min:.2f}  max={s.max:.2f}  (n={s.count})"
            )
        lines.append("=" * width)
        return "\n".join(lines)


@dataclasses.dataclass
class TestCaseResult:
    """Per-case result, returned to the caller (not telemetry).

    ``status`` is ``"error"`` if the task raised or any result errored, else
    ``"fail"`` if any result has a ``fail`` verdict, else ``"pass"`` if any
    result has a ``pass`` verdict, else ``"scored"`` (no result has a
    verdict: neither passed nor failed), the same rule OpenSearch Dashboards
    uses.
    ``error_type`` holds the exception class name when the task or a scorer
    raised. ``trace_id`` / ``span_id`` (hex) identify the span the score
    events are parented to (the agent run's root span), or are ``None`` when
    the task started no span. ``scores`` maps each result's key to its value
    and ``verdicts`` maps it to the declared verdict (``pass`` / ``fail``),
    for results that have one. The key is the evaluation name; when results
    of different evaluators share a name in a run, the first evaluator to
    report it keeps the plain name and the others are keyed
    ``"<name> (<evaluator>)"``, so none overwrites another. The summary
    aggregates by the same keys.
    """

    case_id: str
    case_name: str | None
    input: Any
    output: Any
    expected: Any
    scores: dict[str, float]
    error: str | None
    status: str
    scorer_errors: list[str] | None = None
    error_type: str | None = None
    duration_ms: float | None = None
    trace_id: str | None = None
    span_id: str | None = None
    verdicts: dict[str, str] | None = None


@dataclasses.dataclass
class BenchmarkResult:
    summary: BenchmarkSummary
    cases: list[TestCaseResult]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_case_id(input_val: Any) -> str:
    """Derive a stable case ID from the input value."""
    content = json.dumps(input_val, sort_keys=True, default=str)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _make_run_id() -> str:
    """Generate a unique run ID with timestamp prefix."""
    ts = time.strftime("%Y%m%d_%H%M%S")
    short_uuid = uuid.uuid4().hex[:8]
    return f"run_{ts}_{short_uuid}"


def _resolve_run_id(run_id: str | None) -> str:
    """The caller's run id, else a generated one. Empty strings are rejected."""
    if run_id is None:
        return _make_run_id()
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"run_id must be a non-empty string; got {run_id!r}")
    return run_id


_GROUPING_KEYS = ("test.suite.name", "test.suite.run.id", "test.case.id", "test.case.name")
_AGENT_KEYS = (AGENT_NAME_KEY, AGENT_VERSION_KEY)


def _grouping(suite: str, run_id: str, case_id: str, case_name: str | None) -> dict[str, Any]:
    """The ``test.*`` ids stamped on the agent root span and copied onto events."""
    attrs: dict[str, Any] = {
        "test.suite.name": suite,
        "test.suite.run.id": run_id,
        "test.case.id": case_id,
    }
    if case_name:
        attrs["test.case.name"] = case_name
    return attrs


def _span_ids(ctx: Context) -> tuple[str | None, str | None]:
    sc = trace.get_current_span(ctx).get_span_context()
    if not sc.is_valid:
        return None, None
    return format(sc.trace_id, "032x"), format(sc.span_id, "016x")


# ---------------------------------------------------------------------------
# Agent run scope: stamp test.* on the root span(s) a case's task starts
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _CaseScope:
    """State for the test case whose task is currently running."""

    attributes: dict[str, Any]
    root: SpanContext | None = None
    # The root span itself: its final attributes name the agent that ran.
    root_span: Any = None
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)


_current_case: ContextVar[_CaseScope | None] = ContextVar(
    "opensearch_genai_current_test_case", default=None
)


class _CaseRootStamper(SpanProcessor):
    """Stamps ``test.*`` ids on root spans started while a test case runs.

    A root span here is a span without a local parent (no parent, or a remote
    one). The first such span is captured as the agent run's root: the score
    events are parented to it. Spans outside ``evaluate()`` are not
    touched.
    """

    def on_start(self, span: SdkSpan, parent_context: Context | None = None) -> None:
        scope = _current_case.get()
        if scope is None:
            return
        parent = span.parent
        if parent is not None and parent.is_valid and not parent.is_remote:
            return
        existing = span.attributes or {}
        for key, val in scope.attributes.items():
            # The agent's own identity on its span wins over the declared one.
            if key in _AGENT_KEYS and key in existing:
                continue
            span.set_attribute(key, val)
        with scope.lock:
            if scope.root is None:
                scope.root = span.get_span_context()
                scope.root_span = span

    def on_end(self, span: Any) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


_stamped_providers: weakref.WeakSet[Any] = weakref.WeakSet()
_stamper_lock = threading.Lock()


#: Logged once per process when evaluate(), aevaluate() or Benchmark.case() runs
#: on a global TracerProvider that cannot take the test-case span processor.
NO_SPAN_PROCESSOR_MESSAGE = (
    "evaluate(): the global TracerProvider has no add_span_processor; "
    "agent spans will not be stamped with test.* attributes"
)


def _ensure_root_stamper() -> None:
    """Install ``_CaseRootStamper`` once on the global SDK TracerProvider."""
    provider = trace.get_tracer_provider()
    add = getattr(provider, "add_span_processor", None)
    if add is None:
        if first_warnings("no-add-span-processor", ["evaluate"]):
            logger.warning(NO_SPAN_PROCESSOR_MESSAGE)
        return
    with _stamper_lock:
        if provider in _stamped_providers:
            return
        add(_CaseRootStamper())
        _stamped_providers.add(provider)


@contextlib.contextmanager
def _agent_run_scope(grouping: dict[str, Any]) -> Iterator[_CaseScope]:
    """Run a case's task as its own trace and capture that trace's root span.

    The active span is cleared (so the agent run starts a new trace even if
    ``evaluate()`` is called inside a span); other context values such as
    baggage are kept.
    """
    scope = _CaseScope(attributes=dict(grouping))
    var_token = _current_case.set(scope)
    ctx_token = trace.context_api.attach(trace.set_span_in_context(trace.INVALID_SPAN))
    try:
        yield scope
    finally:
        trace.context_api.detach(ctx_token)
        _current_case.reset(var_token)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def _emit_scores(
    grouping: dict[str, Any],
    scores: Iterable[EvalScore],
    *,
    context: Context,
    evaluator: str | None = None,
    evaluator_type: str | None = None,
    error_type: str | None = None,
    metadata: dict[str, Any] | None = None,
    spec: ScorerSpec | None = None,
    owned: list[bool] | None = None,
    timestamp: int | None = None,
) -> None:
    """Emit one ``gen_ai.evaluation.result`` event per score.

    Each event is parented to ``context`` (the evaluated span, or no span).
    Attribute precedence, lowest first: ``metadata`` (run, then case), the
    score's own metadata, the ``test.*`` / agent / CI ``grouping``, then the
    evaluation fields. With ``error_type`` every score is an evaluator error
    result: ``error.type`` set, no value and no label; so is a score with its own
    ``error_type``. Either way the score's explanation is kept. ``timestamp`` is the
    event time in nanoseconds (default now). ``evaluator`` and
    ``evaluator_type`` are defaults for the scores that belong to
    ``evaluator`` (see ``_owns``): a score naming a different evaluator keeps
    its own and gets no default type. The ``spec`` judge attributes
    (description, judge model and prompt) are set only on those scores too.
    ``owned`` (one flag per score) is that ownership when the caller already
    computed it.
    """
    span_context = trace.get_current_span(context).get_span_context()
    has_span = span_context.is_valid
    trace_only = not has_span and bool(span_context.trace_id)
    scores = list(scores)
    if owned is None:
        owned = [_owns(s, evaluator) for s in scores]
    for s, own in zip(scores, owned, strict=True):
        extra = dict(metadata or {})
        if s.metadata:
            extra.update(
                _safe_metadata(
                    s.metadata, context=f"EvalScore({s.name!r})", warning="reserved-score"
                )
            )
        extra.update(grouping)
        failed = error_type or s.error_type
        attrs = build_evaluation_attributes(
            name=s.name,
            value=None if failed else s.value,
            label=None if failed else s.label,
            passed=None if failed else s.passed,
            explanation=s.explanation,
            level="span" if has_span else ("trace" if trace_only else None),
            evaluator=_score_evaluator(s) or evaluator,
            evaluator_type=s.evaluator_type or (evaluator_type if own else None),
            direction=s.direction,
            score_min=s.score_min,
            score_max=s.score_max,
            threshold=s.threshold,
            error_type=failed,
            judge_trace_id=s.judge_trace_id,
        )
        if spec is not None and own:
            attrs.update(spec.judge_attributes())
        emit_evaluation_event({**extra, **attrs}, context=context, timestamp=timestamp)


class _LocalResultKeys:
    """Keys of the local results of one run (``TestCaseResult.scores`` / ``.verdicts``).

    The first evaluator to report an evaluation name in the run keeps the
    plain name as its key. A result of another evaluator with the same name is
    keyed ``"<name> (<evaluator>)"`` (``"<name> (no evaluator)"`` when it names
    none), so results of different evaluators never overwrite each other in
    the case result or the summary. Results of one evaluator with the same name
    share a key: the last value is kept, but a ``fail`` (verdict and value) is
    never replaced by a later result that is not a fail, so the case fails
    when any of them fails.
    """

    def __init__(self) -> None:
        self._first: dict[str, str | None] = {}

    def key(self, name: str, evaluator: str | None) -> str:
        first = self._first.setdefault(name, evaluator)
        if first == evaluator:
            return name
        return f"{name} ({evaluator if evaluator is not None else 'no evaluator'})"

    def record(
        self,
        scores: Iterable[EvalScore],
        evaluator: str | None,
        values: dict[str, float],
        verdicts: dict[str, str],
    ) -> None:
        """Add ``scores`` (of a scorer, or of a ``log()`` call) to a case's values and verdicts.

        ``evaluator`` is the scorer's (or the ``log()`` default): the evaluator
        of the scores that name none, as on their events.
        """
        for s in scores:
            if s.error_type:  # an evaluator error result: no value, no verdict
                continue
            key = self.key(s.name, _score_evaluator(s) or evaluator)
            verdict = _verdict(s)
            # A fail is never replaced by a later result that is not a fail:
            # its verdict and its value are kept.
            kept_fail = verdicts.get(key) == "fail" and verdict != "fail"
            if s.value is not None and not kept_fail:
                values[key] = s.value
            if verdict is not None and not kept_fail:
                verdicts[key] = verdict


def _case_status(*, errored: bool, verdicts: dict[str, str]) -> str:
    """Local case status, as OpenSearch Dashboards derives it: error > fail > pass > scored.

    ``scored``: no result of the case has a pass / fail verdict.
    """
    if errored:
        return "error"
    if "fail" in verdicts.values():
        return "fail"
    return "pass" if "pass" in verdicts.values() else "scored"


def _error_score(name: str, spec: ScorerSpec | None) -> EvalScore:
    """An evaluator-error result (no score value, no explanation) under the declared rule.

    It names no evaluator, so it is always the scorer's own.
    """
    return _apply_spec(EvalScore(name=name, value=None), spec, own=True)


def _safe_metadata(
    metadata: dict[str, Any], *, context: str = "", warning: str = "reserved"
) -> dict[str, Any]:
    """Run, case or score metadata as attributes.

    SDK-reserved keys (``test.*`` ids, CI, evaluation fields) are dropped, and
    so are values that are not a string, number or boolean; each warns once
    per key per process.
    """
    kept = drop_reserved_keys(metadata, context=context, warning=warning)
    dropped = [k for k, v in kept.items() if not isinstance(v, str | int | float | bool)]
    if dropped:
        first_time = first_warnings("non-scalar-metadata", dropped)
        if first_time:
            logger.warning(
                "%sMetadata values must be a string, number or boolean; dropping %s",
                f"{context}: " if context else "",
                ", ".join(repr(k) for k in first_time),
            )
    return {k: v for k, v in kept.items() if k not in dropped}


def _compute_summary(
    benchmark_name: str,
    run_id: str,
    cases: list[TestCaseResult],
    start_time: float,
) -> BenchmarkSummary:
    """Compute aggregate score statistics from case records."""
    score_values: dict[str, list[float]] = defaultdict(list)

    for case in cases:
        for name, value in case.scores.items():
            score_values[name].append(value)

    score_summaries: dict[str, ScoreSummary] = {}
    for name, values in score_values.items():
        score_summaries[name] = ScoreSummary(
            name=name,
            avg=sum(values) / len(values),
            min=min(values),
            max=max(values),
            count=len(values),
        )

    return BenchmarkSummary(
        benchmark_name=benchmark_name,
        run_id=run_id,
        total_cases=len(cases),
        pass_count=sum(c.status == "pass" for c in cases),
        fail_count=sum(c.status == "fail" for c in cases),
        error_count=sum(c.status == "error" for c in cases),
        scored_count=sum(c.status == "scored" for c in cases),
        duration_ms=(time.monotonic() - start_time) * 1000,
        scores=score_summaries,
    )


# ---------------------------------------------------------------------------
# Benchmark class: direct upload (Mode B)
# ---------------------------------------------------------------------------


class BenchmarkCase:
    """A test case started with ``Benchmark.case()``.

    ``trace_id`` / ``span_id`` (hex) identify the agent run's root span: the
    first span without a local parent started in the case, or ``None``
    before one started. ``log()`` logs this case's result, with the case id
    and name set.
    """

    def __init__(
        self, benchmark: Benchmark, case_id: str, case_name: str | None, scope: _CaseScope
    ) -> None:
        self._benchmark = benchmark
        self._case_id = case_id
        self._case_name = case_name
        self._scope = scope

    @property
    def case_id(self) -> str:
        return self._case_id

    @property
    def case_name(self) -> str | None:
        return self._case_name

    @property
    def trace_id(self) -> str | None:
        root = self._scope.root
        return format(root.trace_id, "032x") if root is not None else None

    @property
    def span_id(self) -> str | None:
        root = self._scope.root
        return format(root.span_id, "016x") if root is not None else None

    def log(self, **kwargs: Any) -> None:
        """``Benchmark.log()`` for this case (all its arguments but ``case_id`` / ``case_name``)."""
        self._benchmark.log(case_id=self._case_id, case_name=self._case_name, **kwargs)


# The Benchmark.case() running in this context, if any.
_current_benchmark_case: ContextVar[BenchmarkCase | None] = ContextVar(
    "opensearch_genai_current_benchmark_case", default=None
)


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _logged_scores(scores: Any) -> list[EvalScore]:
    """The scores of a ``Benchmark.log()`` call, checked before anything is sent.

    Raises:
        ValueError: A score is malformed; the message names the score and
            the field.
    """
    if scores is None:
        return []
    if isinstance(scores, dict):
        for name, value in scores.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"scores: a score name must be a non-empty string; got {name!r}")
            if not _is_number(value):
                raise ValueError(f"scores[{name!r}] must be a number; got {value!r}")
        return [EvalScore(name=n, value=float(v)) for n, v in scores.items()]
    if not isinstance(scores, list | tuple):
        raise ValueError(
            f"scores must be a dict or a list of EvalScore; got {type(scores).__name__}"
        )
    for i, item in enumerate(scores):
        if not isinstance(item, EvalScore):
            raise ValueError(f"scores[{i}] must be an EvalScore; got {type(item).__name__}")
        if not isinstance(item.name, str) or not item.name.strip():
            raise ValueError(f"scores[{i}]: name must be a non-empty string; got {item.name!r}")
        problem = _score_problem(item)
        if problem:
            raise ValueError(f"scores[{i}] ({item.name!r}): {problem}")
    return list(scores)


def _score_problem(item: EvalScore) -> str | None:
    """Why the fields of a named ``EvalScore`` are invalid, or ``None`` when they are valid.

    The check of a logged score (``Benchmark.log()``) and of a score an
    ``evaluate()`` scorer returns.
    """
    for field in ("value", "threshold", "score_min", "score_max"):
        value = getattr(item, field)
        if value is not None and not _is_number(value):
            return f"{field} must be a number; got {value!r}"
    if item.passed is not None and not isinstance(item.passed, bool):
        return f"passed must be a boolean; got {item.passed!r}"
    if item.direction is not None and item.direction not in _VALID_DIRECTIONS:
        return f"direction must be one of {_VALID_DIRECTIONS}; got {item.direction!r}"
    if item.evaluator_type is not None and item.evaluator_type not in _VALID_EVALUATOR_TYPES:
        return (
            f"evaluator_type must be one of {_VALID_EVALUATOR_TYPES}; got {item.evaluator_type!r}"
        )
    return _error_type_problem(item.error_type)


def _error_type_problem(error_type: Any) -> str | None:
    """Why ``error_type`` (of a score or a ``log()`` call) is invalid; ``None`` when valid."""
    if error_type is not None and (not isinstance(error_type, str) or not error_type.strip()):
        return f"error_type must be a non-empty string; got {error_type!r}"
    return None


class Benchmark:
    """Upload evaluation results as OTel log events.

    Each ``log()`` call emits one ``gen_ai.evaluation.result`` event per
    score. When ``trace_id`` / ``span_id`` of the agent run are given, the
    events are parented to that span; otherwise they carry no trace context.
    No spans are created. ``close()`` returns the local summary and ``cases``
    the per-case results.

    Use as a context manager::

        with Benchmark(name="rag-v2") as b:
            b.log(input="q1", output="a1", scores={"accuracy": 1.0})

    Or manually::

        b = Benchmark(name="rag-v2")
        b.log(input="q1", output="a1", scores={"accuracy": 1.0})
        summary = b.close()

    Run the agent inside ``case()`` to stamp its spans with the case's
    ``test.*`` (and ``cicd.*``) ids, as ``evaluate()`` does, and parent the
    case's results to its root span::

        with Benchmark(name="rag-v2") as b:
            for row in rows:
                with b.case(case_id=row["id"], case_name=row["name"]) as case:
                    answer = agent(row["question"])
                case.log(input=row["question"], output=answer, scores={"accuracy": 1.0})

    Args:
        name: Benchmark name (``test.suite.name``). Stable across runs.
        metadata: Run metadata, added to every ``gen_ai.evaluation.result``
            event of the run (case and score metadata and the SDK attributes
            win). Keys reserved by the SDK (``test.suite.name`` etc.) are
            filtered out, with one warning per key per process. Judge context
            keys (``gen_ai.request.model``, ``gen_ai.prompt.name``,
            ``gen_ai.prompt.version``) are allowed: ``Benchmark`` has no
            judge arguments.
        run_id: ``test.suite.run.id`` of the run, used exactly as given.
            Default: a generated id. Pass the same id from every CI shard so
            they report into one run, or the id of an existing run to re-score
            it.
        agent_name: ``gen_ai.agent.name`` of the agent under test, stamped on
            every evaluation event. Defaults to ``register(agent_name=)``.
        agent_version: ``gen_ai.agent.version`` of the agent under test, stamped the
            same way. Defaults to ``register(agent_version=)``.
        ci_pipeline: OTel ``cicd.pipeline.name`` / ``cicd.pipeline.run.id`` /
            ``cicd.pipeline.run.url.full`` overrides, for CI systems the SDK does
            not detect. Detected automatically on GitHub Actions, GitLab CI and
            Jenkins; never set outside CI.
        record_expected: Export each case's expected output as
            ``opensearch.test.case.expected`` (default ``True``). Pass
            ``False`` if the test set holds sensitive data: then neither
            ``opensearch.test.case.expected`` nor
            ``opensearch.test.case.expected_truncated`` is written. The
            expected value is still passed to the scorers and kept on the
            local result. Inputs and outputs are never exported.
        run_name: Human-readable run name, for example ``"v5 shorter prompt"``
            (``opensearch.test.suite.run.name``), on every evaluation event of
            the run. Optional: readers fall back to the short run id.
        run_description: Free-text run description
            (``opensearch.test.suite.run.description``), cut to 1024
            characters. Optional.

    Raises:
        ValueError: ``run_id`` is empty or whitespace.
    """

    def __init__(
        self,
        name: str,
        *,
        metadata: dict[str, Any] | None = None,
        run_id: str | None = None,
        agent_name: str | None = None,
        agent_version: str | None = None,
        ci_pipeline: dict[str, str] | None = None,
        record_expected: bool = True,
        run_name: str | None = None,
        run_description: str | None = None,
    ) -> None:
        self._name = name
        self._run_labels = run_label_attributes(run_name, run_description)
        self._run_id = _resolve_run_id(run_id)
        # OTel cicd.pipeline.* of the CI run this runs in (empty outside CI).
        self._ci = ci_pipeline_attributes(ci_pipeline)
        # Declared agent, else the register() default (never invented).
        self._agent_name = agent_name
        self._agent_version = agent_version
        self._agent = resolve_agent(agent_name, agent_version)
        self._metadata = _safe_metadata(metadata or {}, context=f"Benchmark({name!r})")
        self._record_expected = record_expected
        self._start_time = time.monotonic()
        self._cases: list[TestCaseResult] = []
        # Root span capture of each case started with case(), by case id.
        self._case_runs: dict[str, BenchmarkCase] = {}
        self._result_keys = _LocalResultKeys()
        # Per (evaluator, evaluator_type) log() default: did it reach any
        # score of the run, and the evaluators named while it reached none.
        # Decided, and warned about, in close().
        self._type_defaults: dict[tuple[str | None, str], tuple[bool, set[str]]] = {}
        self._closed = False
        self._summary: BenchmarkSummary | None = None

        logger.info("Benchmark started: name=%s run_id=%s", name, self._run_id)

    @property
    def name(self) -> str:
        return self._name

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def cases(self) -> list[TestCaseResult]:
        """The local per-case results logged so far, in log order.

        The same ``TestCaseResult`` objects ``evaluate()`` returns in
        ``BenchmarkResult.cases``, one per ``log()`` call. A new list on each
        read: changing it does not change the run. Readable before and after
        ``close()``, which returns the summary only.
        """
        return list(self._cases)

    @contextlib.contextmanager
    def case(self, *, case_id: str, case_name: str | None = None) -> Iterator[BenchmarkCase]:
        """Run an agent call as a test case of this run, like ``evaluate()`` runs a task.

        Inside the ``with`` block the agent run starts a new trace (an active
        span is set aside), and its root spans (spans without a local parent)
        get ``test.suite.name``, ``test.suite.run.id``, ``test.case.id``,
        ``test.case.name`` and, in CI, the ``cicd.pipeline.*`` attributes,
        plus the declared agent where a span names none. The first root span
        is the case's root: the results of the case are parented to it.

        Log the case's result with the yielded ``BenchmarkCase.log()``, with
        ``log()`` inside the block (the case id and name default to the
        case's), or with ``log(case_id=...)`` after it. Without ``trace_id``
        / ``span_id`` the score events are parented to the case's root span,
        and the agent named on that span is the evaluated agent, unless the
        Benchmark declares one. When the same ``case_id`` runs twice, its
        latest run is used.

        The scope follows the context: spans started in another thread that
        does not copy the context (for example a plain
        ``ThreadPoolExecutor``) are not stamped.

        Args:
            case_id: ``test.case.id`` of the case. Required.
            case_name: Human-readable ``test.case.name``.

        Raises:
            RuntimeError: The Benchmark is already closed.
            ValueError: ``case_id`` is empty or not a string.
        """
        if self._closed:
            raise RuntimeError("Benchmark is already closed")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"case_id must be a non-empty string; got {case_id!r}")
        _ensure_root_stamper()
        span_stamp = {
            **_grouping(self._name, self._run_id, case_id, case_name),
            **self._ci,
            **self._agent,
        }
        with _agent_run_scope(span_stamp) as scope:
            run = BenchmarkCase(self, case_id, case_name, scope)
            self._case_runs[case_id] = run
            token = _current_benchmark_case.set(run)
            try:
                yield run
            finally:
                _current_benchmark_case.reset(token)

    def log(
        self,
        *,
        input: Any = None,
        output: Any = None,
        expected: Any = None,
        scores: dict[str, float] | list[EvalScore] | None = None,
        metadata: dict[str, Any] | None = None,
        error: str | None = None,
        case_id: str | None = None,
        case_name: str | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
        status: str | None = None,
        error_type: str | None = None,
        evaluator: str | None = None,
        evaluator_type: str | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Log a single test case result.

        Emits one ``gen_ai.evaluation.result`` event per score, with the
        ``test.*`` ids, the agent, the CI pipeline and the run and case
        metadata set.

        Args:
            input: Test case input data (kept on the local result only).
            output: Actual output from the agent/system (local result only).
            expected: Expected/ground-truth output. By default set on every
                evaluation event of the case as ``opensearch.test.case.expected``
                (non-strings JSON-encoded, cut to 8192 characters with
                ``opensearch.test.case.expected_truncated`` set); not exported
                when the Benchmark has ``record_expected=False``.
            scores: Pre-computed scores: ``{name: value}``, or a list of
                ``EvalScore`` to declare verdicts (``label`` / ``passed``
                or ``threshold`` + ``direction``) and scale bounds.
            metadata: Case metadata, added to the case's evaluation events
                over the run metadata. Keys reserved by the SDK are filtered
                out, with one warning per key per process.
            error: Error message, kept on the local result. The local status
                becomes ``"error"``.
            case_id: Explicit ``test.case.id``. If omitted: the id of the
                ``case()`` this runs in, else a hash of ``input``.
            case_name: Human-readable ``test.case.name``. Defaults to the
                name given to ``case()`` for this case id.
            trace_id: Hex trace ID of the agent run that produced ``output``.
                Alone, it gives a trace-level result: the events carry the
                trace id and no span id.
            span_id: Hex span ID of the agent run's root span; needs
                ``trace_id`` (``ValueError`` without it). The score events are
                parented to it.
                Without them, the events of a case run with ``case()`` are
                parented to that case's root span.
            status: Explicit local case status, ``"pass"``, ``"fail"``,
                ``"error"`` or ``"scored"``. Defaults to ``"error"`` when
                ``error`` or ``error_type`` is given, else ``"fail"`` when any
                score has a ``fail`` verdict, else ``"pass"`` when any has a
                ``pass`` verdict, else ``"scored"``.
            error_type: ``error.type`` for an errored case (exception class
                name or other low-cardinality error identifier). Every score
                in ``scores`` is then emitted as an evaluator error result:
                ``error.type`` set, no score value and no label (explanations
                are kept). A blank or non-string value raises ``ValueError``.
            evaluator: Default evaluator name
                (``opensearch.gen_ai.evaluation.evaluator.name``) for the scores
                of this call that set none (``""`` counts as unset), for example
                ``"deepeval"``. An ``EvalScore`` that sets its own ``evaluator``
                wins. Normalized like ``EvalScore.evaluator``: stripped, blank
                is unset, a non-string is converted to text.
            evaluator_type: Default ``opensearch.gen_ai.evaluation.evaluator.type``
                (``llm_judge``, ``code``, ``human`` or ``external``) for the
                scores of this call whose ``evaluator`` is unset or equals
                ``evaluator``. A score that names a different evaluator gets no
                default type. An ``EvalScore`` that sets its own wins. When
                every score logged with this ``evaluator`` and
                ``evaluator_type`` during the run names another evaluator,
                the default applies to none, and ``close()`` logs one warning
                per evaluator and type per process.
            timestamp: When the results were produced, as a ``datetime`` (a
                naive one is UTC): the time of every event of this call, for
                results imported from another tool. Default: now. Another type
                raises ``TypeError`` before anything is sent.
        """
        if self._closed:
            raise RuntimeError("Benchmark is already closed")
        timestamp_ns = result_timestamp_ns(timestamp)
        if span_id and not trace_id:
            raise ValueError(
                "span_id needs a trace_id: pass both, or trace_id alone for a trace-level result."
            )
        if status is not None and status not in _CASE_STATUSES:
            raise ValueError(f"status must be one of {', '.join(_CASE_STATUSES)}; got {status!r}")
        error_type_problem = _error_type_problem(error_type)
        if error_type_problem:
            raise ValueError(error_type_problem)
        evaluator = _evaluator_name(evaluator)

        eval_scores = _logged_scores(scores)
        if evaluator_type is not None and evaluator_type not in _VALID_EVALUATOR_TYPES:
            raise ValueError(
                f"evaluator_type must be one of {_VALID_EVALUATOR_TYPES}; got {evaluator_type!r}"
            )
        owned = [_owns(s, evaluator) for s in eval_scores]
        if evaluator_type and eval_scores:
            reached, named = self._type_defaults.get((evaluator, evaluator_type), (False, set()))
            if any(owned):
                reached = True
            elif not reached:
                named |= _evaluators_named(eval_scores)
            self._type_defaults[(evaluator, evaluator_type)] = (reached, named)
        score_values: dict[str, float] = {}
        verdicts: dict[str, str] = {}
        if not error_type:
            self._result_keys.record(eval_scores, evaluator, score_values, verdicts)
        active = _current_benchmark_case.get()
        if not case_id and active is not None and active._benchmark is self:
            case_id = active.case_id
        resolved_case_id = case_id or _make_case_id(input)
        run = self._case_runs.get(resolved_case_id)
        if run is not None and case_name is None:
            case_name = run.case_name
        run_root = run._scope.root if run is not None else None
        # The agent that ran: declared, else named on the case's root span,
        # else the register() default.
        agent = (
            resolve_agent(self._agent_name, self._agent_version, span=run._scope.root_span)
            if run is not None and run_root is not None
            else self._agent
        )

        score_error = next((s.error_type for s in eval_scores if s.error_type), None)
        case_status = status or _case_status(
            errored=bool(error or error_type or score_error), verdicts=verdicts
        )

        grouping = {
            **_grouping(self._name, self._run_id, resolved_case_id, case_name),
            **self._run_labels,
            **(expected_attributes(expected) if self._record_expected else {}),
            **agent,
            **self._ci,
        }

        safe_case_meta = (
            _safe_metadata(metadata, context=f"Benchmark.log(case_id={resolved_case_id!r})")
            if metadata
            else {}
        )

        event_ctx: Context = _no_span_context()
        if not (trace_id and span_id) and run_root is not None:
            event_ctx = trace.set_span_in_context(NonRecordingSpan(run_root))
        trace_level_id: str | None = None
        if trace_id and span_id:
            evaluated_ctx = span_context_for(trace_id, span_id)
            if evaluated_ctx is not None:
                event_ctx = evaluated_ctx
            elif first_warnings("benchmark-invalid-ids", ["log"]):
                logger.warning(
                    "Benchmark.log(): invalid trace_id/span_id %r/%r; emitting events "
                    "without trace context (logged once per process)",
                    trace_id,
                    span_id,
                )
        elif trace_id:
            trace_int = parse_hex(trace_id)
            if trace_int:
                # A trace-level result: on the trace, without a span.
                event_ctx = _trace_only_context(trace_int)
                trace_level_id = format(trace_int, "032x")
            elif first_warnings("benchmark-invalid-ids", ["log"]):
                logger.warning(
                    "Benchmark.log(): invalid trace_id %r; emitting events without trace "
                    "context (logged once per process)",
                    trace_id,
                )

        _emit_scores(
            grouping,
            eval_scores,
            context=event_ctx,
            evaluator=evaluator,
            evaluator_type=evaluator_type,
            error_type=error_type,
            metadata={**self._metadata, **safe_case_meta},
            owned=owned,
            timestamp=timestamp_ns,
        )

        ev_trace_id, ev_span_id = _span_ids(event_ctx)
        if trace_level_id is not None:
            ev_trace_id = trace_level_id
        self._cases.append(
            TestCaseResult(
                case_id=resolved_case_id,
                case_name=case_name,
                input=input,
                output=output,
                expected=expected,
                scores=score_values,
                error=error,
                status=case_status,
                error_type=error_type or score_error,
                trace_id=ev_trace_id,
                span_id=ev_span_id,
                verdicts=verdicts or None,
            )
        )

    def close(self) -> BenchmarkSummary:
        """Finalize the benchmark and return the local summary.

        Computes aggregate statistics and prints a formatted summary. Emits
        no telemetry. Idempotent: a later call (for example ``close()``
        inside ``with Benchmark(...)``, then the ``with`` exit) returns the
        same summary without printing it again.

        Returns:
            ``BenchmarkSummary`` with aggregate score statistics.
        """
        if self._summary is not None:
            return self._summary

        self._closed = True

        # A log() type default that reached no score of the run warns, once
        # per evaluator and type.
        for (evaluator, evaluator_type), (reached, named) in self._type_defaults.items():
            if not reached:
                _warn_log_type_reaches_no_score(evaluator, evaluator_type, named)

        summary = _compute_summary(self._name, self._run_id, self._cases, self._start_time)
        self._summary = summary

        print(str(summary))
        logger.info("Benchmark completed: %s", self._run_id)

        return summary

    def __enter__(self) -> Benchmark:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


_ASYNC_IN_A_RUNNING_LOOP = (
    "evaluate() cannot run an async task or scorer inside a running event loop; "
    "use await aevaluate(...) instead"
)
_AWAITABLE_IN_A_RUNNING_LOOP = (
    "returned an awaitable inside a running event loop; use await aevaluate(...) instead"
)

# Turns what a task or scorer returned into its value (awaiting an awaitable).
_Resolve = Callable[[Any], Awaitable[Any]]


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


async def _await(value: Awaitable[Any]) -> Any:
    return await value


async def _resolve_awaiting(value: Any) -> Any:
    """An async run (one event loop for the whole run): await an awaitable result."""
    if inspect.isawaitable(value):
        return await value
    return value


async def _resolve_blocking(value: Any) -> Any:
    """A synchronous run: an awaitable a sync task or scorer returned runs on its own loop.

    Never suspends, so the run needs no event loop. Inside a running event loop
    the awaitable cannot be run: it is closed and the call fails.
    """
    if not inspect.isawaitable(value):
        return value
    if _loop_running():
        if inspect.iscoroutine(value):
            value.close()
        raise TypeError(_AWAITABLE_IN_A_RUNNING_LOOP)
    return asyncio.run(_await(value))


def _run_without_loop(run: Coroutine[Any, Any, BenchmarkResult]) -> BenchmarkResult:
    """Drive a synchronous run, whose coroutine never suspends, without an event loop."""
    try:
        run.send(None)
    except StopIteration as done:
        result: BenchmarkResult = done.value
        return result
    run.close()
    raise RuntimeError("evaluate(): a synchronous run was suspended")


async def _call_detached(fn: Callable[..., Any], args: tuple[Any, ...], resolve: _Resolve) -> Any:
    """Call a scorer with no active span, so a traced judge is its own trace."""
    token = trace.context_api.attach(trace.set_span_in_context(trace.INVALID_SPAN))
    try:
        return await resolve(fn(*args))
    finally:
        trace.context_api.detach(token)


def _is_async_callable(fn: Callable[..., Any]) -> bool:
    """``True`` for ``async def`` functions, also behind ``functools.wraps`` (``@scorer``),
    and for objects with an ``async def __call__``."""
    fn = inspect.unwrap(fn)
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(type(fn).__call__)


def _scorer_results(result: Any, eval_name: str) -> tuple[list[EvalScore] | None, str]:
    """The scores a scorer returned, or ``(None, problem)`` for an unsupported return.

    Supported: an ``EvalScore``, a list of ``EvalScore``, a ``bool`` (a verdict:
    value 1.0/0.0 with ``passed``) or any ``numbers.Real`` (``int``, ``float``,
    ``numpy.float32``...). ``EvalScore.value`` must be ``None`` or a
    ``numbers.Real``; values are converted to ``float``. Anything else
    (``numpy.bool_``, ``Decimal``, ``None``, a dict, an awaitable that
    resolved to another awaitable...) is unsupported. A returned coroutine is
    closed so it is never left un-awaited.
    """
    if inspect.isawaitable(result):
        if inspect.iscoroutine(result):
            result.close()
        return None, f"an awaitable ({type(result).__name__})"
    if isinstance(result, bool):
        return [EvalScore(name=eval_name, value=float(result), passed=result)], ""
    if isinstance(result, numbers.Real):
        return [EvalScore(name=eval_name, value=float(result))], ""
    if isinstance(result, EvalScore):
        items: list[Any] = [result]
    elif isinstance(result, list):
        items = result
    else:
        return None, (
            f"unsupported type {type(result).__name__}; expected a number, bool, "
            "EvalScore or list of EvalScore"
        )
    scores: list[EvalScore] = []
    for item in items:
        if not isinstance(item, EvalScore):
            return None, f"a list item of unsupported type {type(item).__name__}"
        if not isinstance(item.name, str) or not item.name.strip():
            return None, f"an EvalScore whose name must be a non-empty string; got {item.name!r}"
        if item.value is not None:
            if not isinstance(item.value, numbers.Real):
                return None, (
                    f"EvalScore({item.name!r}) with a value of unsupported type "
                    f"{type(item.value).__name__}"
                )
            item = dataclasses.replace(item, value=float(item.value))
        # Checked like a logged score (Benchmark.log()), so a blank error_type is not an error.
        problem = _score_problem(item)
        if problem:
            return None, f"EvalScore({item.name!r}) whose {problem}"
        scores.append(item)
    return scores, ""


# ---------------------------------------------------------------------------
# evaluate(): full eval runner (Mode A)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _RunPlan:
    """A checked ``evaluate()`` run, ready to execute."""

    name: str
    task: Callable[[Any], Any]
    data: list[dict[str, Any]]
    scores: list[Callable[..., Any]]
    metadata: dict[str, Any]
    run_id: str
    agent_name: str | None
    agent_version: str | None
    declared_agent: dict[str, Any]
    ci: dict[str, str]
    record_expected: bool
    run_labels: dict[str, Any]
    start_time: float

    @property
    def is_async(self) -> bool:
        return _is_async_callable(self.task) or any(_is_async_callable(s) for s in self.scores)


def _plan_run(
    name: str,
    *,
    task: Callable[[Any], Any],
    data: list[dict[str, Any]] | Iterable[dict[str, Any]],
    scores: list[Callable[..., EvalScore | list[EvalScore] | float]],
    metadata: dict[str, Any] | None = None,
    run_id: str | None = None,
    agent_name: str | None = None,
    agent_version: str | None = None,
    ci_pipeline: dict[str, str] | None = None,
    record_expected: bool = True,
    run_name: str | None = None,
    run_description: str | None = None,
) -> _RunPlan:
    """Check the options (raising at the call, also for an async run) and set the run up."""
    # Every option is checked before anything happens (no span processor, no warning).
    resolved_run_id = _resolve_run_id(run_id)
    run_labels = run_label_attributes(run_name, run_description)
    # Materialize iterable upfront so generators work
    data_list = list(data)
    score_list = list(scores)
    start_time = time.monotonic()
    safe_meta = _safe_metadata(metadata or {}, context=f"evaluate({name!r})")
    plan = _RunPlan(
        name=name,
        task=task,
        data=data_list,
        scores=score_list,
        metadata=safe_meta,
        run_id=resolved_run_id,
        agent_name=agent_name,
        agent_version=agent_version,
        declared_agent=resolve_agent(agent_name, agent_version),
        # OTel cicd.pipeline.* of the CI run this runs in (empty outside CI).
        ci=ci_pipeline_attributes(ci_pipeline),
        record_expected=record_expected,
        run_labels=run_labels,
        start_time=start_time,
    )
    _ensure_root_stamper()
    return plan


def evaluate(
    name: str,
    *,
    task: Callable[[Any], Any],
    data: list[dict[str, Any]] | Iterable[dict[str, Any]],
    scores: list[Callable[..., EvalScore | list[EvalScore] | float]],
    metadata: dict[str, Any] | None = None,
    run_id: str | None = None,
    agent_name: str | None = None,
    agent_version: str | None = None,
    ci_pipeline: dict[str, str] | None = None,
    record_expected: bool = True,
    run_name: str | None = None,
    run_description: str | None = None,
) -> BenchmarkResult:
    """Run a task against a dataset, score outputs, and record the results.

    The task and the scorers may be plain functions or ``async def``
    functions. With only plain functions the run is synchronous. With an
    ``async def`` task or scorer the whole run uses one event loop
    (``asyncio.run``), and ``evaluate()`` still returns the result; inside a
    running event loop (async code, a notebook) it raises ``RuntimeError``:
    use ``await aevaluate(...)`` there. An awaitable that a plain task or
    scorer returns is awaited too (in a synchronous run, on its own event
    loop). Cases, and the scorers of a case, run one after another in order,
    and the trace context follows every await.

    Each case's task call is its own trace, exactly like production: the
    SDK adds no span around it. The root span(s) the task starts get
    ``test.suite.name``, ``test.suite.run.id``, ``test.case.id`` and
    ``test.case.name`` (stamped by a span processor installed on the global
    SDK ``TracerProvider``). Per case the SDK then emits one
    ``gen_ai.evaluation.result`` event per score, parented to that root span
    (or without trace context when the task started no span).

    A task that raises does not stop the run: its scorers are not called,
    and each scorer emits one ``gen_ai.evaluation.result`` with
    ``error.type`` = the exception class and no value, label or
    explanation. A scorer that raises emits the same kind of error result
    (the exception message stays in ``TestCaseResult.scorer_errors``, it is
    never exported). Either way the result is named after the scorer's
    declared ``@scorer(name=...)`` (else the function name).

    Local case status (``TestCaseResult.status``): ``error`` if the task or
    a scorer raised; else ``fail`` if any score has a ``fail`` verdict
    (a ``pass`` / ``fail`` ``label`` or ``passed``, or ``threshold`` + ``direction``
    from the score or its ``@scorer`` declaration); else ``pass``. Scores
    without a declared rule never fail a case.

    Args:
        name: Benchmark name (``test.suite.name``).
        task: Callable that takes the input and returns output. Should
            be decorated with ``@observe()`` (or otherwise instrumented) so
            each case produces a trace.
        data: Iterable of dicts with ``"input"`` and optionally
            ``"expected"``, ``"case_id"`` and ``"case_name"`` keys. Consumed
            once (single-pass); generators are materialized into a list.
            ``"expected"`` is passed to the scorers and, by default, set on
            every evaluation event of the case as
            ``opensearch.test.case.expected`` (non-strings JSON-encoded, cut
            to 8192 characters with ``opensearch.test.case.expected_truncated``
            set). See ``record_expected``.
        scores: List of scorer callables, plain or ``async def``. Each
            receives ``(input, output, expected)`` and returns (an async
            scorer: resolves to) an ``EvalScore``, list of ``EvalScore``, a
            number (any ``numbers.Real``), or a bool (a verdict: value 1.0/0.0
            with ``pass``/``fail``). Any other result (``numpy.bool_``,
            ``Decimal``, ``None``, a dict) logs a warning and emits an error
            result with ``error.type`` = ``TypeError``; the case status is
            then ``error``. Results keep the order of ``scores``. Decorate
            with ``@scorer(...)`` to declare the evaluation name and pass
            rule.
            Scorers run outside the agent trace, so a traced LLM judge gets
            its own trace.
        metadata: Run metadata, added to every ``gen_ai.evaluation.result``
            event of the run (score metadata and the SDK attributes win).
            Keys reserved by the SDK are filtered out, with one warning per
            key per process. Judge context keys (``gen_ai.request.model``,
            ``gen_ai.prompt.*``) are allowed and, like all run metadata, go
            on every result of the run, other evaluators' results included;
            ``@scorer`` judge arguments win over them on the scorer's own
            results.
        run_id: ``test.suite.run.id`` of the run, used exactly as given.
            Default: a generated id. Pass the same id from every CI shard so
            they report into one run, or the id of an existing run to re-score
            it.
        agent_name: ``gen_ai.agent.name`` of the agent under test. Stamped on
            the agent root spans (unless the span names its own agent) and on
            every evaluation event. When omitted, each case uses the agent its
            root span names, else ``register(agent_name=)``.
        agent_version: ``gen_ai.agent.version`` of the agent under test, resolved the
            same way. Lets runs be compared version to version.
        ci_pipeline: OTel ``cicd.pipeline.name`` / ``cicd.pipeline.run.id`` /
            ``cicd.pipeline.run.url.full`` overrides, for CI systems the SDK does
            not detect. Detected automatically on GitHub Actions, GitLab CI and
            Jenkins; never set outside CI.
        record_expected: Export each case's expected output as
            ``opensearch.test.case.expected`` (default ``True``). Pass
            ``False`` if the test set holds sensitive data: then neither
            ``opensearch.test.case.expected`` nor
            ``opensearch.test.case.expected_truncated`` is written. The
            expected value is still passed to the scorers and kept on the
            local result. Inputs and outputs are never exported.
        run_name: Human-readable run name, for example ``"v5 shorter prompt"``
            (``opensearch.test.suite.run.name``), on every evaluation event of
            the run. Optional: readers fall back to the short run id.
        run_description: Free-text run description
            (``opensearch.test.suite.run.description``), cut to 1024
            characters. Optional.

    Returns:
        ``BenchmarkResult`` with summary and per-case results.

    Raises:
        ValueError: ``run_id`` is empty or whitespace.
        RuntimeError: an ``async def`` task or scorer, and a case to run,
            inside a running event loop. Use ``aevaluate()`` there.
    """
    plan = _plan_run(
        name,
        task=task,
        data=data,
        scores=scores,
        metadata=metadata,
        run_id=run_id,
        agent_name=agent_name,
        agent_version=agent_version,
        ci_pipeline=ci_pipeline,
        record_expected=record_expected,
        run_name=run_name,
        run_description=run_description,
    )
    if plan.data and plan.is_async:
        if _loop_running():
            raise RuntimeError(_ASYNC_IN_A_RUNNING_LOOP)
        return asyncio.run(_execute(plan, _resolve_awaiting))
    return _run_without_loop(_execute(plan, _resolve_blocking))


def aevaluate(
    name: str,
    *,
    task: Callable[[Any], Any],
    data: list[dict[str, Any]] | Iterable[dict[str, Any]],
    scores: list[Callable[..., EvalScore | list[EvalScore] | float]],
    metadata: dict[str, Any] | None = None,
    run_id: str | None = None,
    agent_name: str | None = None,
    agent_version: str | None = None,
    ci_pipeline: dict[str, str] | None = None,
    record_expected: bool = True,
    run_name: str | None = None,
    run_description: str | None = None,
) -> Coroutine[Any, Any, BenchmarkResult]:
    """``evaluate()`` for async code: ``result = await aevaluate(...)``.

    Takes the same arguments and records the same results as ``evaluate()``,
    on the running event loop. Tasks and scorers may be plain or ``async def``;
    every awaitable they return is awaited. Cases, and the scorers of a case,
    run one after another in order. Invalid options raise when
    ``aevaluate()`` is called, before anything is awaited.

    Returns:
        An awaitable of the ``BenchmarkResult``.

    Raises:
        ValueError: ``run_id`` is empty or whitespace.
    """
    plan = _plan_run(
        name,
        task=task,
        data=data,
        scores=scores,
        metadata=metadata,
        run_id=run_id,
        agent_name=agent_name,
        agent_version=agent_version,
        ci_pipeline=ci_pipeline,
        record_expected=record_expected,
        run_name=run_name,
        run_description=run_description,
    )
    return _execute(plan, _resolve_awaiting)


async def _execute(plan: _RunPlan, resolve: _Resolve) -> BenchmarkResult:
    """Run every case of ``plan``: the task, then each scorer, awaiting through ``resolve``."""
    name, task, scores, safe_meta = plan.name, plan.task, plan.scores, plan.metadata
    resolved_run_id, start_time = plan.run_id, plan.start_time
    agent_name, agent_version, record_expected = (
        plan.agent_name,
        plan.agent_version,
        plan.record_expected,
    )
    declared_agent, ci, run_labels = plan.declared_agent, plan.ci, plan.run_labels

    case_results: list[TestCaseResult] = []
    result_keys = _LocalResultKeys()
    # Per declaration (ScorerSpec._key): did it reach any result it returned
    # in this run? Decided, and warned about, at the end of the run.
    declaration_uses: dict[int, _DeclarationUse] = {}

    for item in plan.data:
        case_start = time.monotonic()
        input_val = item.get("input")
        expected_val = item.get("expected")
        case_id = item.get("case_id") or _make_case_id(input_val)
        case_name_val = item.get("case_name")

        grouping = {
            **_grouping(name, resolved_run_id, case_id, case_name_val),
            **ci,
        }
        # Root spans get the declared agent (where they name none themselves).
        span_stamp = {**grouping, **declared_agent}
        # The run name and description go on the events only, not on spans.
        grouping = {**grouping, **run_labels}

        # Run the task as its own trace and capture its root span.
        output_val = None
        error_msg: str | None = None
        error_type: str | None = None
        scope: _CaseScope | None = None
        try:
            with _agent_run_scope(span_stamp) as scope:
                output_val = await resolve(task(input_val))
        except Exception as exc:
            error_msg = str(exc)
            error_type = type(exc).__qualname__
            logger.warning("Task failed for case %s: %s", case_id, exc)

        # The agent that ran: declared, else named on its root span, else the
        # register() default.
        case_agent = resolve_agent(
            agent_name, agent_version, span=scope.root_span if scope is not None else None
        )
        # The expected output goes on the events only, not on the root span.
        if record_expected:
            grouping = {**grouping, **expected_attributes(expected_val)}
        grouping = {**grouping, **case_agent}

        # Score events are parented to the agent run's root span.
        event_ctx: Context
        if scope is not None and scope.root is not None:
            event_ctx = trace.set_span_in_context(NonRecordingSpan(scope.root))
        else:
            event_ctx = _no_span_context()

        # Run scorers; each scorer's results become gen_ai.evaluation.result
        # events (evaluator = scorer function name).
        case_scores: dict[str, float] = {}
        case_verdicts: dict[str, str] = {}
        scorer_errors: list[str] = []
        scored_errors = False  # a score carried its own error_type
        for scorer_fn in scores:
            spec: ScorerSpec | None = getattr(scorer_fn, "scorer_spec", None)
            scorer_name = getattr(scorer_fn, "__name__", str(scorer_fn))
            # Evaluation name of float results and of the error result; an
            # anonymous scorer (a lambda) names its results "score".
            eval_name = (spec.name if spec else None) or (
                scorer_name if scorer_name.isidentifier() else "score"
            )
            # Named scorers identify the evaluator; lambdas etc. do not.
            evaluator = (spec.evaluator if spec else None) or (
                scorer_name if scorer_name.isidentifier() else None
            )
            evaluator_type = spec.evaluator_type if spec else None

            if error_msg is not None:
                # The task raised: one error result per scorer, without the
                # exception message.
                _emit_scores(
                    grouping,
                    [_error_score(eval_name, spec)],
                    context=event_ctx,
                    evaluator=evaluator,
                    evaluator_type=evaluator_type,
                    error_type=error_type,
                    metadata=safe_meta,
                    spec=spec,
                )
                continue

            # (error.type, local message) when the scorer gives no usable result.
            failure: tuple[str, str] | None = None
            produced: list[EvalScore] | None = None
            try:
                result = await _call_detached(
                    scorer_fn, (input_val, output_val, expected_val), resolve
                )
            except Exception as exc:
                # The message stays local (scorer_errors): exception text from
                # a judge call can carry URLs, keys or request bodies.
                failure = (type(exc).__qualname__, f"Scorer {scorer_name} failed: {exc}")
            else:
                produced, problem = _scorer_results(result, eval_name)
                if produced is None:
                    failure = ("TypeError", f"Scorer {scorer_name} returned {problem}")

            if produced is None:
                assert failure is not None  # every path without scores sets a failure
                err_type, msg = failure
                scorer_errors.append(msg)
                error_type = error_type or err_type
                logger.warning("%s (case %s)", msg, case_id)
                # Record the evaluator failure (error.type, no score value, no
                # explanation), under the evaluation name the scorer would have
                # produced.
                _emit_scores(
                    grouping,
                    [_error_score(eval_name, spec)],
                    context=event_ctx,
                    evaluator=evaluator,
                    evaluator_type=evaluator_type,
                    error_type=err_type,
                    metadata=safe_meta,
                    spec=spec,
                )
                continue

            # Ownership once per score: it decides the rule here and the type,
            # description and judge fields on the events.
            owned = [_owns(s, evaluator) for s in produced]
            if spec is not None and produced:
                use = declaration_uses.get(spec._key)
                if use is None:
                    use = declaration_uses[spec._key] = _DeclarationUse(
                        spec, scorer_name, eval_name, evaluator
                    )
                if any(owned):
                    use.reached = True
                elif not use.reached:
                    use.named |= _evaluators_named(produced)
            produced = [_apply_spec(s, spec, own) for s, own in zip(produced, owned, strict=True)]
            score_error = next((s.error_type for s in produced if s.error_type), None)
            if score_error:  # a score the evaluator could not produce
                error_type = error_type or score_error
                scored_errors = True
            result_keys.record(produced, evaluator, case_scores, case_verdicts)
            _emit_scores(
                grouping,
                produced,
                context=event_ctx,
                evaluator=evaluator,
                evaluator_type=evaluator_type,
                metadata=safe_meta,
                spec=spec,
                owned=owned,
            )

        ev_trace_id, ev_span_id = _span_ids(event_ctx)
        case_results.append(
            TestCaseResult(
                case_id=case_id,
                case_name=case_name_val,
                input=input_val,
                output=output_val,
                expected=expected_val,
                scores=case_scores,
                error=error_msg,
                status=_case_status(
                    errored=error_msg is not None or bool(scorer_errors) or scored_errors,
                    verdicts=case_verdicts,
                ),
                scorer_errors=scorer_errors or None,
                error_type=error_type,
                duration_ms=(time.monotonic() - case_start) * 1000,
                trace_id=ev_trace_id,
                span_id=ev_span_id,
                verdicts=case_verdicts or None,
            )
        )

    # A declaration that reached none of the results its scorer returned in
    # the run (each named another evaluator) warns, once per scorer.
    for use in declaration_uses.values():
        if not use.reached and _declared_fields(use.spec):
            _warn_declaration_reaches_no_result(use)

    summary = _compute_summary(name, resolved_run_id, case_results, start_time)

    print(str(summary))
    logger.info("evaluate() completed: %s", resolved_run_id)

    return BenchmarkResult(summary=summary, cases=case_results)

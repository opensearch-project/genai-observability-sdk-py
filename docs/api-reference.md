# API reference

One section per public API of `opensearch-genai-observability-sdk-py`, in this order:

- [`register()`](#register)
- [`observe()`](#observe)
- [`Op`](#op)
- [`enrich()`](#enrich)
- [`mark_agent_root()`](#mark_agent_root)
- [`propagate_attributes()`](#propagate_attributes)
- [`score()`](#score)
- [`evaluate()`](#evaluate)
- [`Benchmark`](#benchmark)
- [`AWSSigV4OTLPExporter` and `AWSSigV4OTLPLogExporter`](#awssigv4otlpexporter-and-awssigv4otlplogexporter)
- [`OpenSearchTraceRetriever`](#opensearchtraceretriever)

Endpoints, protocols, compression, SigV4 and environment variables are in [configuration.md](configuration.md). Concepts and the full evaluation data model are in [agent-evaluations.md](agent-evaluations.md).


## `register()`

Configures the OTel tracing pipeline, plus an OTLP logs pipeline for the evaluation events emitted by `score()`. Call once at startup.

```python
register(
    endpoint="http://my-collector:4318",  # base URL for traces and logs, or use env vars
    service_name="my-app",
    batch=True,  # BatchSpanProcessor (True) or Simple (False)
    auto_instrument=True,  # discover installed instrumentor packages
    agent_name="travel_planner",  # optional: the agent this process evaluates
    agent_version="v3",  # optional: its version
)
```

### Agent identity

`agent_name` / `agent_version` are stamped as `gen_ai.agent.name` and `gen_ai.agent.version` on every `gen_ai.evaluation.result` event the SDK emits. OpenSearch Dashboards uses them to scope the Evaluations page to one agent and to compare runs version to version. Both are OpenTelemetry GenAI attributes (`gen_ai.agent.name`, `gen_ai.agent.version`).

Per field, the SDK uses the first of:

1. the explicit argument (`score(agent_name=, agent_version=)`, `evaluate(...)`, `Benchmark(...)`);
2. the evaluated span's own attribute: the active span for inline `score()`, the agent root span for `evaluate()`;
3. the `register()` default.

An unknown agent is left out, never invented. `evaluate()` also stamps the agent on the agent root spans where the span names none itself, so traces can be filtered by agent version.

### Parameters

All parameters are keyword-only. How the endpoint parameters resolve against each other and against the environment is in [Endpoints](configuration.md#endpoints-traces-and-evaluation-logs).

| Parameter | Default | Description |
|---|---|---|
| `service_name` | `OTEL_SERVICE_NAME`, else `OPENSEARCH_PROJECT`, else `"unknown_service"` (the OTel default) | `service.name` resource attribute. `project_name` is an alias |
| `service_version` | `OTEL_SERVICE_VERSION` | `service.version` resource attribute |
| `batch` | `True` | Batch span and log processors (`True`) or simple ones (`False`) |
| `auto_instrument` | `True` | Activate the installed instrumentor packages (see [Auto-instrumentation](configuration.md#auto-instrumentation)) |
| `set_global` | `True` | Set the provider as the global `TracerProvider`. With `False` no logs pipeline is created |
| `agent_name` / `agent_version` | `None` | Default agent for evaluation results (see [Agent identity](#agent-identity)) |
| `endpoint` | resolved | OTLP base URL for all signals (no `/v1/<signal>` suffix) |
| `traces_endpoint` | resolved | Full OTLP traces URL; pass with `logs_endpoint` |
| `logs_endpoint` | resolved | Full OTLP logs URL, for example the OSIS logs pipeline; pass with `traces_endpoint` |
| `protocol` | resolved | `"http"` or `"grpc"` for both signals; `"http/json"` or an unknown value raises `ValueError` (in an env var it is ignored with one warning, see [`http/json`](configuration.md#httpjson-otlpjson)) |
| `compression` | resolved | `"none"` or `"gzip"` for both signals; must match the pipeline |
| `headers` | `None` | Extra headers for both exporters (lowercased gRPC metadata over gRPC), merged per key over `OTEL_EXPORTER_OTLP_HEADERS` and the per-signal variable |
| `timeout` | `None` | Seconds per export for both exporters; else `OTEL_EXPORTER_OTLP_<SIGNAL>_TIMEOUT`, then `OTEL_EXPORTER_OTLP_TIMEOUT`, else 10. Must be greater than 0 |
| `sigv4` | `None` | `True` or `{"service": ..., "region": ...}`: sign both exporters with AWS SigV4 |
| `enable_logs` | `True` | Set up the logs pipeline for evaluation events (only with `set_global=True` and no global `LoggerProvider` yet) |
| `exporter` | `None` | Custom traces `SpanExporter`, used as-is |
| `log_exporter` | `None` | Custom `LogRecordExporter`, used as-is |
| `baggage_key_predicate` | `None` | Copy incoming W3C baggage entries onto every span, for the keys this accepts (OTel's `BaggageSpanProcessor` predicate, Strands Agents' `baggage_key_predicate`). Off by default: any caller can set baggage, so trust only keys you expect from your own services, for example those a caller's `propagate_attributes(..., as_baggage=True)` writes: `lambda key: key in (SESSION_ID_KEY, USER_ID_KEY, "gen_ai.agent.version")`. A key a span already has keeps its value |

Call `register()` once per process. A second global call builds nothing: no exporters, processors or instrumentation. It logs one warning per process, "register() was already called; the first setup stays active. Python cannot replace the global provider; use set_global=False for a new pipeline or restart the process.", and returns the first `TracerProvider` unchanged. This holds also after the first provider's `shutdown()`: OpenTelemetry Python sets each global provider once per process and has no public way to replace it, so a global `register()` cannot set up a new global pipeline. Then every such call logs a warning, "register() was already called and its provider was shut down: the returned provider exports nothing. ...", because the provider it returns exports nothing. A second call's options are checked first, as a first call's are: invalid ones raise. To get a new pipeline, call `register(set_global=False)` (it builds its own provider and exporters; evaluation results still go to the global logs pipeline), or restart the process. Existing setups are left alone: if a global `LoggerProvider` is already configured, `register()` does not replace it and `score()` uses yours. With `set_global=False` no logs pipeline is created. The returned `TracerProvider`'s `force_flush()` and `shutdown()` also flush and shut down the logs pipeline, so `provider.force_flush()` before exit covers both signals.

## `observe()`

Single tracing primitive: works as both a **decorator** and a **context manager**. Creates an OTel span with GenAI semantic convention attributes.

**As a decorator:**

```python
@observe(name="planner", op=Op.INVOKE_AGENT)
def plan(query: str) -> str:
    enrich(model="gpt-4.1")
    return call_llm(query)


# Without parentheses (uses function name, no op)
@observe
def my_function(): ...
```

**As a context manager:**

```python
with observe("thinking", op=Op.CHAT) as span:
    enrich(model="gpt-4.1", input_tokens=1500)
    result = call_llm(prompt)
```

**Parameters:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `name` | `str` | Function `__qualname__` (decorator; a lambda or a callable without a name is `"anonymous"`, a `functools.partial` takes its function's) or `"anonymous"` (context manager, or an empty `name`) | Span name |
| `op` | `str` | `None` | `gen_ai.operation.name` value. Use `Op` constants or any custom string |
| `kind` | `SpanKind` | `INTERNAL` | OTel span kind. Use `SpanKind.CLIENT` for external service calls |
| `name_from` | `str` | `None` | Decorator only: name of a function parameter whose value, at call time, replaces `name` (for example `@observe(op=Op.EXECUTE_TOOL, name_from="tool_name")`). Falls back to `name` when the argument is `None` or missing |

**Span naming:** When `op` is a well-known value, the span name is `"{op} {name}"` (e.g. `"invoke_agent planner"`). The well-known values are the `Op` constants below. A custom op keeps the plain name: `op="guardrail"` with `name="check"` gives a span named `check`.

**Attributes set automatically:**

| Attribute | When set |
|---|---|
| `gen_ai.operation.name` | When `op` is provided |
| `gen_ai.agent.name` | `op` is `invoke_agent` or `create_agent` only (a `chat` span, such as a traced LLM judge call, is not an agent) |
| `gen_ai.tool.name` | When `op=Op.EXECUTE_TOOL` |
| `gen_ai.tool.type` = `"function"` | When `op=Op.EXECUTE_TOOL` |
| `gen_ai.input.messages` / `gen_ai.output.messages` | All ops except `execute_tool` (decorator only) |
| `gen_ai.tool.call.arguments` / `gen_ai.tool.call.result` | When `op=Op.EXECUTE_TOOL` (decorator only) |

**Supported function types:** sync, async, generators, async generators. Errors are captured as span status + exception events.

## `Op`

Constants for well-known `gen_ai.operation.name` values. Any custom string is also accepted.

| Constant | Value | Use for |
|---|---|---|
| `Op.CHAT` | `"chat"` | LLM chat completions |
| `Op.INVOKE_AGENT` | `"invoke_agent"` | Agent invocations |
| `Op.CREATE_AGENT` | `"create_agent"` | Agent creation/setup |
| `Op.EXECUTE_TOOL` | `"execute_tool"` | Tool/function calls |
| `Op.RETRIEVAL` | `"retrieval"` | RAG retrieval steps |
| `Op.EMBEDDINGS` | `"embeddings"` | Embedding generation |
| `Op.GENERATE_CONTENT` | `"generate_content"` | Content generation |
| `Op.TEXT_COMPLETION` | `"text_completion"` | Text completions |

Custom strings work too: `@observe(name="check", op="guardrail")`.

## `enrich()`

Add GenAI semantic convention attributes to the currently active span. Call from inside an `@observe`-decorated function or a `with observe(...)` block.

```python
@observe(name="chat", op=Op.CHAT)
def chat(prompt: str) -> str:
    result = call_llm(prompt)
    enrich(
        model="gpt-4.1",
        provider="openai",
        input_tokens=150,
        output_tokens=50,
        temperature=0.7,
    )
    return result
```

**Parameters:**

| Parameter | Attribute | Description |
|---|---|---|
| `model` | `gen_ai.request.model` | Model name |
| `provider` | `gen_ai.provider.name` | Provider name (openai, anthropic, etc.) |
| `input_tokens` | `gen_ai.usage.input_tokens` | Input token count |
| `output_tokens` | `gen_ai.usage.output_tokens` | Output token count |
| `total_tokens` | `gen_ai.usage.total_tokens` | Total token count |
| `response_id` | `gen_ai.response.id` | Response/completion ID |
| `finish_reason` | `gen_ai.response.finish_reasons` | Finish reason(s) |
| `temperature` | `gen_ai.request.temperature` | Temperature setting |
| `max_tokens` | `gen_ai.request.max_tokens` | Max tokens setting |
| `session_id` | `gen_ai.conversation.id` | Session/conversation ID |
| `agent_id` | `gen_ai.agent.id` | Agent instance ID |
| `agent_description` | `gen_ai.agent.description` | Agent description |
| `tool_definitions` | `gen_ai.tool.definitions` | Tools available to the agent (list of dicts, JSON-encoded) |
| `system_instructions` | `gen_ai.system_instructions` | System prompt |
| `input_messages` / `output_messages` | `gen_ai.input.messages` / `gen_ai.output.messages` | Structured messages (JSON-encoded), for example `[{"role": "user", "parts": [{"type": "text", "content": "..."}]}]` |
| `**extra` | As provided | Any additional key-value attributes (for example `**{"gen_ai.agent.version": "v3"}`) |

All parameters are keyword-only and `None` values are skipped. `finish_reason` is stored as a one-element list. Without a recording span, `enrich()` does nothing.

## `mark_agent_root()`

Mark the current span as its trace's agent root. OpenSearch Agent Traces lists a trace by the span marked with `derived.gen_ai.is_root`. Data Prepper marks the outermost GenAI span of each trace for you (the root when it is a GenAI span, or the agent span below an HTTP handler), so you only need this to choose the span yourself. A span marked at the source wins.

```python
@observe(name="planner", op=Op.INVOKE_AGENT)
def plan(query: str) -> str:
    mark_agent_root()
    ...
```

Without the SDK, set the span attribute `derived.gen_ai.is_root` to `true` on the agent's span.

## `propagate_attributes()`

A context manager, and a decorator, with attributes that every span started inside it gets: the agent span, its tool and LLM spans, spans of third-party instrumentations, nested and across `await`. A decorated function returns what it returns.

```python
from opensearch_genai_observability_sdk_py import propagate_attributes

with propagate_attributes(
    session_id=conversation_id, user_id="u-42", version="v3", metadata={"app.channel": "web"}
):
    answer = agent(question)


@propagate_attributes(user_id="u-42")
async def handle(request): ...
```

| Option | Span attribute | Notes |
|---|---|---|
| `session_id` | `gen_ai.conversation.id` (`SESSION_ID_KEY`) | Groups the traces into a session: `retriever.get_session(session_id)` reads them |
| `user_id` | `user.id` (`USER_ID_KEY`) | |
| `version` | `gen_ai.agent.version` | The version of the independently versioned part of the application, such as an agent (Langfuse's `version`) |
| `metadata` | the keys as given | Values are strings, numbers or booleans, stamped as strings (`True` as `"true"`). The three keys above cannot be set here: use the options |
| `as_baggage` | | `False` (default): the attributes stay in this process. `True`: they are also written to W3C baggage, for downstream services that opt in |

- **Validation.** A value must be 1 to 200 US-ASCII characters (a number or boolean is converted first), a metadata key a non-empty US-ASCII string. An invalid value or key is dropped with a warning once per key and reason, and the call goes on; only decorating something that is not a function raises `TypeError`.
- **Scope.** An inner scope overrides the keys it sets and keeps the others. Spans started before the scope, or after it ends, do not get the attributes. The scope is a `contextvars` context, so it follows `await` and `asyncio` tasks, but not a plain `threading.Thread` or `ThreadPoolExecutor` worker.
- **Mechanism.** In-process the attributes ride on an OpenTelemetry context value, never on the wire; the span processor `register()` adds copies them onto each span when it starts. A key the span already has when it starts (set by its own code or instrumentation) keeps its value. A decorated generator or async generator is still a generator of the same kind (`inspect.isgenerator()` / `inspect.isasyncgen()`; `send()`, `throw()` and `close()` work); each step of its body runs in the scope. The body keeps its context across yields: the first step layers the scope on the context active then, so the consumer's active span at the first step is the parent of the body's spans at every step, whatever the consumer has active later, and a span the body keeps open across a `yield` (`with tracer.start_as_current_span(...)`) stays the parent of the body's spans after it. The consumer's code between items is outside the scope. On a decorated function, `as_baggage=True` writes the baggage too.
- **Across services (opt-in).** With `as_baggage=True` the attributes are also written to W3C baggage, which OTel's default propagator sends to every service the application calls (do not put secrets in it). A downstream service stamps them only when it opts in with `register(baggage_key_predicate=...)` for those keys. Incoming baggage is not copied by default, because any caller can set it: it would let a client forge `user.id` or `gen_ai.conversation.id`. Langfuse (`as_baggage=False` by default) and Strands Agents (an explicit baggage processor) take the same approach.

## `score()`

Records one evaluation result as an OTel **log-based event** named `gen_ai.evaluation.result`, per the [OTel GenAI event spec](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-events/#event-gen_aievaluationresult). Use any evaluation framework you prefer (autoevals, RAGAS, custom) and submit the results through `score()`.

The event is a LogRecord with `event_name="gen_ai.evaluation.result"`, a timestamp, severity INFO, and the trace context of the **evaluated** span, so it joins that trace without adding a span. It is exported over OTLP logs (`/v1/logs`). Data Prepper routes these events to the **`otel-v1-genai-evaluation`** index (instead of `logs-otel-v1-*`), where they join spans on `traceId` / `spanId`.

```python
from opensearch_genai_observability_sdk_py import Op, observe, score

# Inline: score the active span (the event is parented to it)
with observe("chat", op=Op.CHAT):
    answer = call_llm(question)
    score("relevance", 0.92, label="relevant", evaluator="relevance_judge")

# Offline: score a stored span by id (works after the span has ended)
score(
    name="accuracy",
    value=0.95,
    trace_id="6ebb9835f43af1552f2cebb9f5165e39",
    span_id="89829115c2128845",
    explanation="Weather data matches ground truth",
    evaluator="accuracy_judge",
    evaluator_version="2.1.0",
    evaluator_type="llm_judge",
    score_min=0.0,
    score_max=1.0,
    direction="maximize",
)

# Trace-level: only the trace id is known. No span id is derived; the event
# carries the trace id as its own traceId, with no spanId.
score(
    name="relevance",
    value=0.92,
    trace_id="6ebb9835f43af1552f2cebb9f5165e39",
    attributes={"test.suite.name": "nightly_eval", "test.case.id": "case_001"},
)

# Session-level and human feedback
score(
    "user_satisfaction",
    1.0,
    label="thumbs_up",
    conversation_id="session-456",
    evaluator_type="human",
)
```

**Parameters** (all keyword-only except `name` and `value`):

| Parameter | Type | Attribute | Description |
|---|---|---|---|
| `name` | `str` | `gen_ai.evaluation.name` | Metric name (e.g., `"relevance"`) |
| `value` | `float \| None` | `gen_ai.evaluation.score.value` | Numeric score. Omit it for an error result (`error_type=`) |
| `trace_id` | `str` | event `traceId` | Hex trace ID of the evaluated trace |
| `span_id` | `str` | event `spanId` | Hex span ID of the evaluated span. Without it the result is trace-level |
| `label` | `str` | `gen_ai.evaluation.score.label` | Low-cardinality label (`"relevant"`). `"pass"` / `"fail"` (any case) is the verdict, stored lowercase. A non-verdict label moves to `opensearch.gen_ai.evaluation.judge_label` when `threshold` gives a verdict |
| `explanation` | `str` | `gen_ai.evaluation.explanation` | Evaluator rationale. Kept whole up to 8192 characters (safety cap, ends with `...[truncated]` beyond) |
| `response_id` | `str` | `gen_ai.response.id` | Completion ID of the evaluated response |
| `level` | `str` | `opensearch.gen_ai.evaluation.level` | `span`, `trace`, `session`, or `tool_call`. Default: `span` with a span context, `trace` with only `trace_id`, `session` with only `conversation_id` |
| `evaluator` | `str` | `opensearch.gen_ai.evaluation.evaluator.name` | Evaluator name |
| `evaluator_version` | `str` | `opensearch.gen_ai.evaluation.evaluator.version` | Evaluator version |
| `evaluator_type` | `str` | `opensearch.gen_ai.evaluation.evaluator.type` | `llm_judge`, `code`, `human`, or `external`. Another value (here and for `level` / `direction`) logs a warning and is recorded as-is |
| `direction` | `str` | `opensearch.gen_ai.evaluation.score.direction` | `maximize` or `minimize` |
| `score_min` / `score_max` | `float` | `opensearch.gen_ai.evaluation.score.min` / `.max` | Scale bounds |
| `threshold` | `float` | `opensearch.gen_ai.evaluation.score.threshold` | Pass threshold. `direction` defaults to `maximize` (recorded) |
| `conversation_id` | `str` | `gen_ai.conversation.id` | Evaluated session |
| `agent_name` | `str` | `gen_ai.agent.name` | Evaluated agent. Default: the active span's, else `register(agent_name=)` |
| `agent_version` | `str` | `gen_ai.agent.version` | Its version. Default: the active span's, else `register(agent_version=)` |
| `error_type` | `str` | `error.type` | Set when the evaluator itself failed |
| `judge_trace_id` | `str` | `opensearch.gen_ai.evaluation.judge.trace_id` | Trace of the judge's own run |
| `evaluator_description` | `str` | `opensearch.gen_ai.evaluation.evaluator.description` | What the evaluator checks (criteria or rubric summary). Sent as given: only a `@scorer(description=...)` is cut to 1024 characters |
| `judge_model` | `str` | `gen_ai.request.model` | Model the LLM judge used |
| `judge_prompt_name` | `str` | `gen_ai.prompt.name` | Name of the judge prompt template |
| `judge_prompt_version` | `str` | `gen_ai.prompt.version` | Version of the judge prompt |
| `timestamp` | `datetime` | event `timestamp` | When the result was produced, for results imported from another tool. A naive datetime is UTC. Default: now. The event's observed time stays the export time. Another type raises `TypeError` |
| `attributes` | `dict` | | Extra attributes, e.g. `test.*` grouping keys from [semantic-conventions-genai#79](https://github.com/open-telemetry/semantic-conventions-genai/issues/79). The SDK fields win over them; keys the SDK owns (`gen_ai.evaluation.*`, `opensearch.gen_ai.evaluation.*`, `error.type`, `gen_ai.response.id`, `gen_ai.conversation.id`, `gen_ai.agent.*`, `gen_ai.system_instructions`) are dropped with one warning per key per process (use the matching arguments). The judge keys `gen_ai.request.model` and `gen_ai.prompt.*` pass through; `judge_model` / `judge_prompt_*` win over them. `test.*` keys pass through |

**Judge prompt.** Results identify the judge prompt by `gen_ai.prompt.name` + `gen_ai.prompt.version` and link the judge's run by `judge_trace_id`. The full prompt text goes on the judge's own LLM span, never on a result: see [Judge prompt](agent-evaluations.md#judge-prompt).

`opensearch.gen_ai.evaluation.*` names are OpenSearch extensions that mirror the OTel `gen_ai.evaluation.*` names for fields OTel does not define yet. `score()` never sets `opensearch.test.case.expected`; pass it in `attributes` if you want it on an online result.

**Verdicts.** The verdict is `gen_ai.evaluation.score.label` = `pass` / `fail`, as in OTel's own examples. Declare a rule with `label="pass"` / `"fail"` or `threshold` (+ `direction`); without one the result is neutral ("Scored" in OpenSearch Dashboards). With `value` and `threshold`, the SDK computes it: `pass` if `value >= threshold` (`maximize`) or `value <= threshold` (`minimize`), else `fail`. Label precedence, `opensearch.gen_ai.evaluation.judge_label` and the warnings are in [Pass rules and who decides](agent-evaluations.md#pass-rules-and-who-decides).

```python
score("answer_quality", 3.0, threshold=4, score_min=1, score_max=5)  # label=fail
score("latency_s", 9.2, threshold=12, direction="minimize")  # label=pass
score("tool_selection", 1.0, label="pass")
score("relevance", 2.0, label="partially_relevant", threshold=4)  # label=fail + judge_label
```

If you configure OTel yourself instead of calling `register()`, install a global `LoggerProvider` with an OTLP log exporter, otherwise the events are dropped (see [Custom exporters](configuration.md#custom-exporters)).

**Instrumentation scope.** The instrumentation scope is the library that emitted the event, so every SDK event has scope `opensearch-genai-observability-sdk-py` with the SDK version, and no scope attributes. The evaluator is data about the result and goes in `opensearch.gen_ai.evaluation.evaluator.*`.

Trace-level scores never derive a span id from the trace id.

## `evaluate()`

New to evaluations? Start with [Getting started with agent evaluations](getting-started-evaluations.md): the agent, test suite, test case and eval run hierarchy, the online and offline paths, Dashboards deep links and copyable LLM prompts. The full reference is [agent-evaluations.md](agent-evaluations.md).

Run a task against a dataset, score outputs, and record each score as an OTel `gen_ai.evaluation.result` log event. The SDK creates no spans of its own: each case's agent run is its own trace, exactly like production.

The task and the scorers may be plain functions or `async def` functions. With only plain functions the run is synchronous and needs no event loop, so a plain task can still call `asyncio.run` itself. With an `async def` task or scorer, `evaluate()` runs the whole run on one event loop (`asyncio.run`) and still returns the `BenchmarkResult`. Inside a running event loop (async code, a notebook) it raises `RuntimeError`; use `await aevaluate(...)` there. An awaitable that a plain task or scorer returns is awaited too (in a synchronous run, on its own event loop; inside a running event loop it is closed and the case gets a `TypeError` error). Cases, and the scorers of a case, run one after another in order, and the trace context follows every await, so an async agent's spans stay in the case's trace.

`aevaluate()` takes the same arguments and records the same results, on the running event loop: `result = await aevaluate(...)`. Invalid options (an empty `run_id`) raise when `evaluate()` or `aevaluate()` is called, before anything runs.

```python
from opensearch_genai_observability_sdk_py import evaluate, EvalScore, observe, Op


@observe(op=Op.INVOKE_AGENT)
def my_agent(question: str) -> str:
    return call_llm(question)


def accuracy(input, output, expected) -> EvalScore:
    return EvalScore(name="accuracy", value=1.0 if expected in output else 0.0)


result = evaluate(
    name="rag-agent",
    task=my_agent,
    data=[
        {"input": "What is Python?", "expected": "programming language"},
        {"input": "What causes rain?", "expected": "water vapor"},
    ],
    scores=[accuracy],
    metadata={"app.variant": "v2"},
    run_name="v2 shorter prompt",  # optional, shown in place of the run id
    run_description="Shorter system prompt, same tools",
)
```

Produces, per case:
```
trace (the agent run)
 └── span invoke_agent my_agent        root span, stamped with test.suite.name, test.suite.run.id,
      └── ... normal GenAI spans        test.case.id, test.case.name

event gen_ai.evaluation.result          one per score, parented to the agent root span,
                                        with the test.* ids copied
```

Each `gen_ai.evaluation.result` carries `test.suite.name`, `test.suite.run.id`, `test.case.id`, `test.case.name`, `opensearch.test.case.expected` when the case has an `"expected"` value, `gen_ai.agent.name` / `gen_ai.agent.version` when known, and the run `metadata` (reserved keys are dropped; the score's own `metadata` and the SDK attributes win). Pass/fail/error counts are not sent: readers derive them from the results of a run. The summary `evaluate()` returns is computed locally. Data Prepper routes the events (`eventName == "gen_ai.evaluation.result"`) to the `otel-v1-genai-evaluation` write alias; see [Ingestion](agent-evaluations.md#ingestion).

**Case identity.** Across runs a case is `test.suite.name` + `test.case.id`; within a run, `test.suite.run.id` + `test.case.id`. The default case id is the first 16 hex characters of the SHA-256 of the JSON-encoded input, so editing the input makes a new case: pass `"case_id"` for a stable identity. The full suite, run, case and evaluator tree is in [Data model](agent-evaluations.md#data-model).

- The `test.*` ids are stamped on every root span the task starts (a span with no local parent) by a span processor that `evaluate()` installs once on the global SDK `TracerProvider`. Spans started outside `evaluate()` are not touched. Instrument the agent with the global provider (for example `@observe(op=Op.INVOKE_AGENT)` after `register()`).
- The stamping is a span processor on the global SDK `TracerProvider`. When the global provider has no `add_span_processor` (not an SDK provider), `evaluate()`, `aevaluate()` and `Benchmark.case()` still run and send their results, and log one warning per process: "evaluate(): the global TracerProvider has no add_span_processor; agent spans will not be stamped with test.* attributes".
- The case is carried in a `contextvars` context variable, so asyncio tasks and `asyncio.to_thread()` see it, but a plain `threading.Thread` or a `ThreadPoolExecutor` worker does not: a root span started there is not stamped. Start the agent's root span in the task's own thread.
- `test.suite.run.id` and `test.case.id` are proposed OTel attributes ([semantic-conventions#1262](https://github.com/open-telemetry/semantic-conventions/issues/1262), [semantic-conventions-genai#79](https://github.com/open-telemetry/semantic-conventions-genai/issues/79)); the other `test.*` names are OTel's.
- **CI/CD.** Inside CI, every evaluation result (and, with `evaluate()`, the agent root spans it starts) carries the OTel `cicd.pipeline.name`, `cicd.pipeline.run.id` and `cicd.pipeline.run.url.full`, read from GitHub Actions, GitLab CI or Jenkins. Pass `ci_pipeline={"cicd.pipeline.run.id": ...}` to `evaluate()` / `Benchmark()` to set or override them. Outside CI nothing is added. The variables read per CI system are in [CI pipeline attributes](agent-evaluations.md#ci-pipeline-attributes).
- `agent_name=` / `agent_version=` name the agent under test (see [Agent identity](#agent-identity)). They go on the root spans that don't name an agent, and on every evaluation result.
- If the task starts no span, the score events carry no trace context (the `test.*` attributes are still set).
- A case whose task raises is not scored: each declared scorer emits one error result instead, named after the scorer (its `@scorer(name=...)`, else the function name), with `error.type` set to the exception class name, no score value, no label and no explanation (the exception message is not sent), and the scorer's evaluator attributes. The run continues. A scorer that raises emits an error result the same way: `error.type`, no score value, no label and no explanation. The exception message stays local in `TestCaseResult.scorer_errors` (judge errors can carry URLs, keys or request bodies).
- Scorers run after the task, outside the agent trace and in the caller's context: a traced LLM judge gets its own trace, unless `evaluate()` itself is called inside an active span, in which case the judge span is a child of that span.
- Each `TestCaseResult` has `status` (see below), `error_type`, `duration_ms`, `scores` and `verdicts` (evaluation name to value and to verdict), and `trace_id` / `span_id` of the agent root span when the task created one. When results of different evaluators share an evaluation name in a run, the first evaluator to report it keeps the plain name and the others are keyed `"<name> (<evaluator>)"` (for example `"faithfulness (deepeval.faithfulness)"`), so no result hides another; the summary uses the same keys.

Each scorer is the evaluator: a named scorer function sets the grade event's `opensearch.gen_ai.evaluation.evaluator.name` (default the function name; a lambda names no evaluator). The TypeScript SDK has no default evaluator name. All events use the SDK instrumentation scope. `EvalScore.label`, `.explanation`, `.metadata` and `.judge_trace_id` (`opensearch.gen_ai.evaluation.judge.trace_id`) go on the event, in `evaluate()` and in `Benchmark.log()`. `EvalScore.evaluator` / `.evaluator_type` name that score's evaluator and win over the scorer's; a score that names a different evaluator gets nothing from the scorer's declaration (see **Declaring rules**). Evaluator names (`EvalScore.evaluator`, `@scorer(evaluator=)`, `Benchmark.log(evaluator=)`) are normalized when set: surrounding whitespace is stripped, a blank name is unset, a `str` enum member gives its value and any other non-string is converted with `str()`.

**Expected output.** A case's `"expected"` value is set on every `gen_ai.evaluation.result` of the case as `opensearch.test.case.expected` (JSON-encoded unless a string, cut at 8192 characters with `opensearch.test.case.expected_truncated`). It is exported by default; pass `record_expected=False` if your test sets hold sensitive data. Inputs and outputs are never exported. Encoding, request size and privacy details are in [Expected output](agent-evaluations.md#expected-output).

**Declaring rules.** Decorate a scorer with `@scorer(...)` to declare its evaluation name and pass rule up front. A scorer may also return a `bool` (a verdict) or an `EvalScore` with `label` (`"pass"` / `"fail"`), `passed`, `threshold`, `direction`, `score_min`, `score_max`; fields set on the `EvalScore` win over the declaration.

```python
from opensearch_genai_observability_sdk_py import scorer


@scorer(
    name="answer_quality",
    threshold=4,
    score_min=1,
    score_max=5,
    evaluator_type="llm_judge",
    description="Answer is correct and grounded in the tool output",
    judge_model="claude-haiku-4-5",
    judge_prompt_name="answer-quality",
    judge_prompt_version="v2",
)
def quality(input, output, expected):
    return judge(input, output)  # float: named "answer_quality", verdict from threshold


@scorer(name="latency_budget", direction="minimize", threshold=12)
def latency(input, output, expected):
    return seconds_taken  # pass when <= 12


@scorer(name="tool_selection")
def tools(input, output, expected):
    return EvalScore(name="tool_selection", value=hit_rate, passed=hit_rate == 1)
```

`@scorer` arguments: `name` (evaluation name of float/bool results and of the error grade; default the function name), `threshold`, `direction` (default `maximize` with a threshold), `score_min` / `score_max`, `evaluator` (`evaluator.name`; default the function name), `evaluator_type`, `description` (`opensearch.gen_ai.evaluation.evaluator.description`), `judge_model` (`gen_ai.request.model`), `judge_prompt_name` / `judge_prompt_version` (`gen_ai.prompt.name` / `.version`). The judge's full system prompt is not a scorer argument (it goes on the judge span, not the results). Everything the scorer declares (rule, `evaluator_type`, description and judge context) goes only on its own results, error results included: an `EvalScore` whose `evaluator` is unset (`""` counts as unset) or equals the scorer's evaluator (`evaluator=` or the function name). A result that names a different evaluator (for example `deepeval.faithfulness`) is never the scorer's own, whatever its `name`, and gets none of them, so its evaluator name, type and judge fields describe the same evaluator. Run and case `metadata` is not part of the declaration: it goes on every result of the run as given, other evaluators' results included, so a judge key set there (`gen_ai.request.model`, `gen_ai.prompt.*`) describes the run, not one evaluator; use the `@scorer` judge arguments to scope it to the scorer's own results. If a scorer declares any of these (a rule field, `evaluator_type`, `description` or a judge field) and returns results in an `evaluate()` run but every one of them, in every case, names another evaluator, they apply to no result and the SDK logs one warning per scorer per process at the end of the run, naming the scorer, its evaluator (declared, or the function name), the fields it declared (a `direction` defaulted from `threshold` is not listed) and the evaluators its results named. A scorer with an own result in any case of the run does not warn. The description is converted with `str()` and cut to 1024 characters, ending with the `...[truncated]` marker when cut (`score(evaluator_description=...)` is cut to 1024 characters the same way). An unknown `direction` or `evaluator_type` raises `ValueError`, and a non-numeric `threshold` / `score_min` / `score_max` or a non-string `evaluator` / `judge_model` / `judge_prompt_name` / `judge_prompt_version` raises `TypeError`. A scorer runs with no active span, so a traced judge is its own trace. An anonymous scorer (a lambda) names its results `score`. A scorer that raises emits its error grade under the declared `name` (the same evaluation name as its successful results) with the scorer's own evaluator and declaration. For a wrapper whose results name another evaluator, declare that evaluator, for example `@scorer(name="faithfulness", evaluator="deepeval.faithfulness", threshold=0.7)`: its results are then the scorer's own and get the rule, and the error grade names the same evaluator. Without it, the error grade and the successful results share the evaluation name but name different evaluators, and the declared rule reaches only the error grade (with the warning above).

**Case status** (local `TestCaseResult.status`, not sent): `error` if the task or any scorer raised; else `fail` if any score of the case has a `fail` verdict; else `pass` if any has a `pass` verdict; else `scored` (the case has results, none with a verdict: neither passed nor failed). This is the rule OpenSearch Dashboards uses for the same results (error > fail > pass > scored), so the local summary and the Evaluations UI agree. A score's verdict comes from the first of a `pass` / `fail` `label`, `passed`, then `threshold` + `direction`; the same verdict is stored as the event's label, so the event and the local status always agree. Scores with no declared rule never fail or pass a case. The summary keeps `pass_count`, `fail_count`, `error_count` and `scored_count`, and `pass_rate` = `pass_count / (pass_count + fail_count)` (`None` when no case has a verdict); score averages count every result with a value, scored cases included. A CI gate on `pass_count` or `pass_rate` does not count unjudged cases as passed.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `name` | `str` | Benchmark name (`test.suite.name`). Stable across runs |
| `task` | `Callable` | Function, plain or `async def`, that takes input and returns output. Decorate with `@observe(op=Op.INVOKE_AGENT)` for tracing: only agent operations name the agent on the span, so with another op (or none) pass `agent_name=` |
| `data` | `list[dict]` | Dicts with `"input"` and optionally `"expected"` (passed to scorers and sent as `opensearch.test.case.expected`), `"case_id"`, `"case_name"` |
| `scores` | `list[Callable]` | Scorer functions, plain or `async def`. Each receives `(input, output, expected)` and returns (an async scorer: resolves to) `EvalScore`, `list[EvalScore]`, a number (any `numbers.Real`, for example `numpy.float32`), or `bool`. Any other result (`numpy.bool_`, `Decimal`, `None`, a dict) logs a warning and emits an error result with `error.type` = `TypeError`, and the case status is `error`. Results keep the order of `scores`. Optionally decorated with `@scorer(...)` |
| `metadata` | `dict` | Copied to every `gen_ai.evaluation.result` of the run. Values must be a string, number or boolean; others are dropped with one warning per key. SDK-reserved keys (`test.*` ids, `cicd.pipeline.*`, `opensearch.test.case.*`, evaluation fields) are filtered, with one warning per key per process. Judge context keys (`gen_ai.request.model`, `gen_ai.prompt.name`, `gen_ai.prompt.version`) are allowed; `@scorer` judge arguments win over them |
| `run_id` | `str` | `test.suite.run.id`, used as given (default: generated). Use the same id from every CI shard so they report into one run, or an existing run's id to re-score it (send new results with the same run id). Empty or whitespace-only raises `ValueError` |
| `agent_name` / `agent_version` | `str` | Agent under test (see [Agent identity](#agent-identity)) |
| `ci_pipeline` | `dict` | `cicd.pipeline.*` overrides |
| `record_expected` | `bool` | Export `"expected"` as `opensearch.test.case.expected` (default `True`). Pass `False` if test sets hold sensitive data |
| `run_name` | `str` | Human-readable run name (`opensearch.test.suite.run.name`), for example `"v5 shorter prompt"`. Optional; OpenSearch Dashboards falls back to the short run id |
| `run_description` | `str` | Free-text run description (`opensearch.test.suite.run.description`), cut to 1024 characters. Optional |

Returns `BenchmarkResult` with `.summary` (aggregate stats) and `.cases` (per-case results); `aevaluate()` returns an awaitable of it.

## `Benchmark`

Upload pre-computed evaluation results from any framework (RAGAS, DeepEval, pytest, custom). Each `log()` emits one `gen_ai.evaluation.result` event per score, parented to the evaluated agent span when `trace_id` and `span_id` are given, on the trace without a span (a trace-level result) when only `trace_id` is given, else to the case's root span inside `case()`, else without trace context. Each result carries the `test.*` ids, `opensearch.test.case.expected` when `expected` is given (unless `Benchmark(record_expected=False)`), the agent, `cicd.pipeline.*` in CI, and the run `metadata` plus the case `metadata` passed to `log()` (reserved keys are dropped; the score's own `metadata` and the SDK attributes win). `scores` is `{name: value}` or a list of `EvalScore` (to declare `label` / `threshold` / bounds, and `evaluator` / `evaluator_type`). `log(evaluator=, evaluator_type=)` sets the default evaluator (`opensearch.gen_ai.evaluation.evaluator.name` / `.type`) for the scores of the call whose `evaluator` is unset (`""` counts as unset) or equals `evaluator=`; an `EvalScore` that sets its own wins, and a score that names a different evaluator gets no default type. If `evaluator_type=` is given and every score logged with that `evaluator=` and `evaluator_type=` during the `Benchmark` run names another evaluator, it applies to no score and `close()` logs one warning per evaluator and type per process. `log()` alone stamps `test.*` and `cicd.pipeline.*` on the results only; run the agent inside [`case()`](#benchmarkcase) to stamp its spans too. Use when you already have results, or run the agent in your own loop, and want to visualize them in agent-health or OpenSearch Dashboards.

`log()` takes keyword arguments only. It raises `ValueError`, before anything is sent, for a malformed score (a blank name, a value, `threshold`, `score_min` or `score_max` that is not a number, a `passed` that is not a boolean, an unknown `direction` or `evaluator_type`, or an item that is not an `EvalScore`; the message names the score and field), an unknown `evaluator_type=` default, when `span_id` is given without `trace_id`, or `status` is not `pass`, `fail`, `error` or `scored`, and `RuntimeError` after `close()`. `Benchmark` has no evaluator description: metadata cannot set `opensearch.gen_ai.evaluation.evaluator.description` (see [Judge context](agent-evaluations.md#judge-context)).

`log(timestamp=)` (a `datetime`, naive is UTC) sets the time of every result of the call, for results computed earlier or elsewhere; the default is now, and another type raises `TypeError` before anything is sent.

An `EvalScore` with `error_type` (for example `EvalScore(name="faithfulness", value=None, error_type="TimeoutError")`) is one evaluator error result: `error.type` set, no value or label, its explanation and evaluator fields kept. The case's other scores keep their values, and the case status is `error`. It works the same when an `evaluate()` scorer returns it. A blank or non-string `error_type`, of a score or of `log()`, raises `ValueError`; an `evaluate()` scorer's returned scores are checked like logged ones, so an invalid one gives that scorer a `TypeError` error result.

`error`, `error_type` and `status` set the local result: `error` or `error_type` marks the case `error`; otherwise a `fail` verdict marks it `fail`, a `pass` verdict `pass`, and results without a verdict `scored`; `status` sets `pass`, `fail`, `error` or `scored` explicitly. With `error_type`, every score in `scores` is emitted as an evaluator error result: `error.type` = `error_type`, no score value and no label (explanations are kept). `close()` returns the local summary and sends nothing. `bench.cases` returns the per-case results logged so far (a new list of `TestCaseResult`, the shape of `evaluate()`'s `result.cases`), before and after `close()`. No spans are created.

`Benchmark(...)` also takes `run_name` and `run_description` (`opensearch.test.suite.run.name` / `.description`, the description cut to 1024 characters), set on every result of the run.

Pass `run_id` to set `test.suite.run.id` (default: generated), for example to report CI shards into one run or to re-score an existing run. An empty or whitespace-only `run_id` raises `ValueError`. See [Run ids](agent-evaluations.md#run-ids).

```python
from opensearch_genai_observability_sdk_py import Benchmark, EvalScore

# Upload results from your eval pipeline
with Benchmark(
    name="nightly-eval",
    metadata={"model": "gpt-4o"},
    agent_name="travel_planner",
    agent_version="v3",
) as b:
    b.log(input="What is Python?", output="A language", scores={"accuracy": 1.0})
    b.log(input="Capital of France?", output="Paris", scores={"accuracy": 1.0}, status="pass")

# Link to existing agent traces (click through from a failed case to the agent trace)
with Benchmark(name="ci-eval") as b:
    b.log(
        input="query",
        output="answer",
        scores={"accuracy": 0.9},
        trace_id="6ebb9835f43af1552f2cebb9f5165e39",
        span_id="89829115c2128845",
    )

# Declare verdicts: the case fails because answer_quality is below its threshold
with Benchmark(name="judged-eval") as b:
    b.log(
        input="query",
        output="answer",
        scores=[
            EvalScore(name="answer_quality", value=3.0, threshold=4, score_min=1, score_max=5),
            EvalScore(name="tool_selection", value=1.0, label="pass"),
        ],
    )

# The evaluator failed: each score is sent as an error result (error.type, no value)
with Benchmark(name="judged-eval", run_id="nightly-2026-11-01") as b:
    b.log(
        input="query",
        scores=[EvalScore(name="answer_quality", value=None)],
        error_type="TimeoutError",
    )
```

### `Benchmark.case()`

`with bench.case(case_id=..., case_name=None) as case:` runs an agent call as a test case of the run, in the same scope `evaluate()` runs a task in. Inside the block the agent starts a new trace (an active span is set aside), and its root spans (spans without a local parent) get `test.suite.name`, `test.suite.run.id`, `test.case.id`, `test.case.name` and, in CI, `cicd.pipeline.*`, plus the `Benchmark`'s agent where a span names none. The first root span is the case's root. The results of the case are parented to it when `log()` gets no `trace_id` / `span_id`, and name the agent on that span unless the `Benchmark` declares one. So the agent's traces can be filtered by suite, run, case and CI run, and `list_root_spans()` leaves them out by default (`exclude_test_runs=True`).

Log the case's result with the yielded `BenchmarkCase.log()` (the arguments of `Benchmark.log()` except `case_id` / `case_name`), with `bench.log()` inside the block (the case id and name default to the case's), or with `bench.log(case_id=...)` after it. When the same `case_id` runs twice, the latest run is used. `BenchmarkCase` also has `case_id`, `case_name`, and `trace_id` / `span_id` (hex) of the root span, `None` until one started. `case_id` is required: an empty or non-string id raises `ValueError`, and `case()` after `close()` raises `RuntimeError`. The scope follows the context, so `async` agents work (`with bench.case(...): await agent(q)`); spans started in a thread that does not copy the context, such as a plain `ThreadPoolExecutor` worker, are not stamped.

```python
from opensearch_genai_observability_sdk_py import Benchmark, EvalScore

with Benchmark(name="travel-suite", agent_name="travel_planner") as bench:
    for row in rows:
        with bench.case(case_id=row["id"], case_name=row["name"]) as case:
            answer = agent(row["question"])  # spans stamped with test.* / cicd.*
        case.log(
            input=row["question"],
            output=answer,
            expected=row["expected"],
            scores=[EvalScore(name="accuracy", value=judge(answer), threshold=0.7)],
        )
```

## `AWSSigV4OTLPExporter` and `AWSSigV4OTLPLogExporter`

OTLP/HTTP span and log exporters that sign every request with AWS SigV4, using botocore's credential chain (environment variables, `~/.aws/credentials`, IAM role, IMDS). `register(sigv4=...)` builds both for you; build them yourself and pass them as `register(exporter=..., log_exporter=...)` for full control.

```python
from opensearch_genai_observability_sdk_py import (
    AWSSigV4OTLPExporter,
    AWSSigV4OTLPLogExporter,
    register,
)

register(
    exporter=AWSSigV4OTLPExporter(
        endpoint="https://<traces-pipeline>.us-east-1.osis.amazonaws.com/v1/traces",
        service="osis",
        region="us-east-1",
    ),
    log_exporter=AWSSigV4OTLPLogExporter(
        endpoint="https://<logs-pipeline>.us-east-1.osis.amazonaws.com/v1/logs",
        service="osis",
        region="us-east-1",
    ),
)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `endpoint` | `str` | | Full URL of the signal (`.../v1/traces` or `.../v1/logs`); `exporter=` and `log_exporter=` are used as-is |
| `service` | `str` | `"osis"` | SigV4 signing service: `"osis"` for OpenSearch Ingestion, `"es"` for OpenSearch Service direct |
| `region` | `str` | botocore region | AWS region; when omitted, the botocore region (`AWS_DEFAULT_REGION` or `~/.aws/config`) |
| other keyword arguments | | | Passed to the OTel `OTLPSpanExporter` / `OTLPLogExporter` (for example `headers=`, `timeout=`) |

The constructor raises `RuntimeError` if botocore finds no credentials, or if no region is given and botocore has none configured. Both exporters are HTTP only; there is no gRPC variant.

**Signing.** Every header sent is signed: `Content-Type` (always `application/x-protobuf`), `Content-Encoding` with compression, `Host`, and your headers (`headers=`, over `OTEL_EXPORTER_OTLP_HEADERS` / `OTEL_EXPORTER_OTLP_<SIGNAL>_HEADERS`). Your `Content-Type`, `Host`, `Content-Length`, `Authorization` and `X-Amz-*` headers are ignored: the exporter and the signature set them. The signature covers the exact bytes sent, gzip bytes included.

**Retries** (the same policy as the TypeScript SDK). A 408, 429 or 5xx, a network error (refused or dropped connection) and a timed-out attempt are retried with exponential backoff (1 s, then 2 s, +/-20% jitter), up to 3 attempts, each signed again. A valid `Retry-After` in seconds is waited for instead, capped at 5 s; any other `Retry-After` (an HTTP date, a negative number) is ignored. Every other status (400, 401, 403, 413, 415...) fails the export at once; a 413 also logs a warning to raise the pipeline source's `max_request_length` or lower the batch size (`OTEL_BSP_MAX_EXPORT_BATCH_SIZE` for spans, `OTEL_BLRP_MAX_EXPORT_BATCH_SIZE` for evaluation events). `timeout=` (seconds; default `OTEL_EXPORTER_OTLP_<SIGNAL>_TIMEOUT`, then `OTEL_EXPORTER_OTLP_TIMEOUT`, else 10) applies to each attempt. When the attempts are used up the export fails with an error log, `Export failed: 503 Service Unavailable` for example, and the OTel exporter does not retry it again. The plain OTLP exporters (without `sigv4=`) keep the OTel Python retry policy: 429, 502, 503 and 504 and connection errors, within one overall timeout.

## `OpenSearchTraceRetriever`

Retrieves GenAI trace spans from OpenSearch. Works with any agent library that emits OTel GenAI semantic convention spans indexed by Data Prepper into `otel-v1-apm-span-*`.

```python
from opensearch_genai_observability_sdk_py import OpenSearchTraceRetriever

# Option 1: Basic auth (local / docker-compose)
retriever = OpenSearchTraceRetriever(
    host="https://localhost:9200",
    auth=("admin", "admin"),
    verify_certs=False,
)

# Option 2: AWS OpenSearch Service or Serverless (SigV4): use this OR Option 1, not both.
# Region from AWS_DEFAULT_REGION / AWS_REGION, service from the host (aoss for
# *.aoss.amazonaws.com, else es), credentials from botocore's default chain.
retriever = OpenSearchTraceRetriever(
    host="https://search-my-domain.us-west-2.es.amazonaws.com",
    auth="aws_sigv4",
)
# ... or set them yourself
from opensearch_genai_observability_sdk_py import AwsSigV4Auth

retriever = OpenSearchTraceRetriever(
    host="https://abc123.us-west-2.aoss.amazonaws.com",
    auth=AwsSigV4Auth(region="us-west-2", service="aoss", credentials=my_botocore_credentials),
)

# One session (conversation) or one trace, whole
session = retriever.get_session("my-conversation-id")
trace = retriever.get_trace("4bf92f3577b34da6a3ce929d0e0e4736")
for span in trace.spans:
    print(f"{span.operation_name}: {span.name} ({span.model})")

# Recent spans, traces and sessions (the last 15 minutes by default)
from datetime import datetime, timedelta, timezone

spans = retriever.list_spans(services="my-agent", operation_name="chat", has_error=True)
traces = retriever.list_traces(agent_name="travel_planner", user_id="u-42", max_traces=20)

# Page through every matching trace: pass each page's next_cursor (None on the last).
cursor = None
while True:
    page = retriever.page_traces(agent_name="travel_planner", page_size=100, cursor=cursor)
    for trace in page.traces:
        print(trace.trace_id, len(trace.spans))
    cursor = page.next_cursor
    if cursor is None:
        break
sessions = retriever.list_sessions(
    from_time=datetime.now(timezone.utc) - timedelta(hours=1), environment="prod"
)

# List the agent roots of recent traces (for discovering traces to evaluate).
# Only one agent's production traffic: evaluate() and Benchmark.case() runs are
# left out by default (exclude_test_runs=True), and so is a traced judge's chat span
roots = retriever.list_root_spans(
    services=["my-agent"],
    agent_name="travel_planner",
    from_time=datetime.now(timezone.utc) - timedelta(hours=1),
    max_results=50,
)

# Check which traces already have evaluation results (gen_ai.evaluation.result events)
evaluated = retriever.find_evaluated_trace_ids(["trace-id-1", "trace-id-2"])
# ... only results of one evaluator (and/or one evaluation name)
mine = retriever.find_evaluated_trace_ids(["trace-id-1"], evaluator="answer_quality_judge")

# Reads go through PPL by default; on a cluster without the SQL plugin, use the
# _search API instead (same methods, same records)
dsl_retriever = OpenSearchTraceRetriever(host="https://localhost:9200", query_language="dsl")

# A cold-starting OpenSearch Serverless collection: a longer timeout and more
# retries (see Timeouts and retries); or bring your own opensearch-py client
patient = OpenSearchTraceRetriever(host=host, auth="aws_sigv4", timeout=60, max_retries=5)
custom = OpenSearchTraceRetriever(client=my_opensearch_client)
```

**Constructor:**

| Parameter | Type | Default | Description |
|---|---|---|---|
| `host` | `str` | `"https://localhost:9200"` | OpenSearch endpoint |
| `index` | `str` | `"otel-v1-apm-span-*"` | Index pattern for span data |
| `evaluation_index` | `str` | `"otel-v1-genai-evaluation*"` | Index pattern for evaluation events |
| `auth` | `tuple \| "aws_sigv4" \| AwsSigV4Auth \| RequestsAWSV4SignerAuth` | `None` | Basic auth `(username, password)`; or SigV4: `"aws_sigv4"` (region from `AWS_DEFAULT_REGION`, else `AWS_REGION`; service `aoss` for a `*.aoss.amazonaws.com` host, else `es`; credentials from botocore's default chain), `AwsSigV4Auth(region=, service=, credentials=)` to set any of them, or an `opensearchpy.RequestsAWSV4SignerAuth`. Without a region it raises `RuntimeError` "No AWS region found. Set the region via the 'region' parameter, AWS_DEFAULT_REGION or AWS_REGION environment variable."; without credentials "No AWS credentials found. ..." |
| `verify_certs` | `bool` | `True` | Verify TLS certificates |
| `timeout` | `float` | `None` | Keyword-only. Seconds to wait for each request (opensearch-py `timeout`). `None` keeps the opensearch-py default, 10 seconds. Raise it for a backend that can be slow to answer, such as an OpenSearch Serverless collection that is scaling up. Must be greater than 0 |
| `max_retries` | `int` | `None` | Keyword-only. Retries per request on a connection error, and on a timeout when `retry_on_timeout` is `True`. `None` keeps the opensearch-py default, 3. Must be 0 or more |
| `retry_on_timeout` | `bool` | `None` (means `True`) | Keyword-only. Whether a timed-out request is retried, up to `max_retries` times, so a cold-starting OpenSearch Serverless collection does not fail the first read. With `False` a timeout fails at once; other connection errors (a dropped connection) are still retried. Setting it together with `client=` raises `ValueError` |
| `headers` | `dict[str, str] \| Callable[[], dict[str, str]]` | `None` | Keyword-only. Headers sent with every request (bearer token, OIDC, API key). A function is called for every request, so a token can refresh. An `Authorization` header cannot be combined with `auth`; with SigV4 the other headers are signed. See [Authentication](configuration.md#authentication) |
| `ca_certs` | `str` | `None` | Keyword-only. PEM file of CA certificates that verify the server (a private CA). Not with `verify_certs=False` |
| `client_cert` / `client_key` | `str` | `None` | Keyword-only. PEM client certificate and key for TLS client authentication (mTLS), given together. All three files are read at construction |
| `page_size` | `int` | `1000` | Keyword-only. Rows per request, 1 to 10000. Every read pages; see [Paging](#paging) |
| `client_options` | `dict` | `None` | Keyword-only. Other keyword arguments for `opensearchpy.OpenSearch`, for example `{"pool_maxsize": 20}`. `hosts`, `use_ssl`, `verify_certs`, `http_auth`, `connection_class`, `timeout`, `max_retries`, `retry_on_timeout`, `headers`, `ca_certs`, `client_cert` and `client_key` are set by the arguments above and raise `ValueError` here |
| `client` | `opensearchpy.OpenSearch` | `None` | Keyword-only. A client to use as is, for full control. Combined with `host`, `auth`, `verify_certs` or any other client argument it raises `ValueError`: configure them on the client |
| `query_language` | `"ppl" \| "dsl"` | `"ppl"` | Keyword-only. How every method reads: `"ppl"` uses PPL (`POST /_plugins/_ppl`, served by the SQL plugin), `"dsl"` uses the `_search` API. Both return the same records. See [PPL and DSL](#ppl-and-dsl) |

**Methods:**

| Method | Returns | Description |
|---|---|---|
| `get_trace(trace_id, *, from_time=None, to_time=None, time_field="startTime", max_spans=10000)` | `TraceRecord \| None` | One whole trace, every span earliest first, or `None` when it has no span. With a time range the trace is returned only when its start (or end) is in it; its spans are never cut |
| `get_session(session_id, *, from_time=None, to_time=None, time_field="startTime", max_spans=10000, max_traces=1000)` | `SessionRecord \| None` | The whole traces with a span carrying the session id (`gen_ai.conversation.id`, or the `conversation_id` / `gen_ai.conversation_id` attributes older SDK versions wrote), earliest first, or `None`. No fallback to a trace id. Its traces are counted and fit `max_spans` by start time (earliest first, to the millisecond, ties by trace id): the first that does not fit gets what is left of the budget, `truncated=True`, and the traces after it are left out. When spans that arrived after the count cut the read, the traces are kept up to the first one (by start) left unread, and no more is read. `None` when none of the session's traces has spans. `truncated` is `True` when a limit was reached |
| `list_spans(*, from_time=None, to_time=None, time_field="startTime", max_results=1000, sort=None, **filters)` | `list[SpanRecord]` | Spans matching every filter, each span's own time in the range (default: the last 15 minutes). Every [filter](#filters) but `session_id`. `exclude_test_runs` defaults to `False`. Default order `("startTime", "asc")` |
| `page_traces(*, cursor=None, page_size=50, from_time=None, to_time=None, time_field="startTime", sort=None, max_spans=10000, **filters)` | `TracePage` | One page of traces. A trace is selected by its matching spans: the spans whose `time_field` is in the range (default: the last 15 minutes, resolved on the first page and kept by the cursor) and that pass every filter, all on the same span. Traces are ordered by the earliest `startTime` of their matching spans, or the latest `endTime` with `sort=("endTime", ...)`, to the millisecond; default `("startTime", "desc")`, newest first; ties by trace id in the same direction. With filters, traces are ordered and selected by their matching spans only. Each trace is returned whole (every span, earliest first) within `max_spans` for the page: the page's spans are counted per trace first, and the page holds the traces that fit `max_spans` by their counts, in result order; the first that does not fit ends the page, and the next page reads it with a fresh budget. A first trace over the budget is returned with its first `max_spans` spans (by start time) and `truncated=True`, and the next page moves past it; gone by then, it is skipped and the page goes on. The fitted traces are read in one read sorted by trace id (then start time and span id), at most `max_spans + 1` spans: when spans arrived after the count overflow it, only the trace read last by id is cut (returned `truncated=True`), and the page ends before the first trace the overflow left unread (first on the page, it is read alone; gone, it is skipped). A trace gone since it was found is skipped. Trace ids are sent 1000 per request. The default window is `[now - 15 minutes, now)` of the first page, kept for the later pages. Paging over a window that is still receiving spans can repeat or skip a trace whose spans arrive late (its key moves): page over a window that ended a few minutes ago for stable results. `exclude_test_runs` (default `True`) leaves out the traces of offline runs, and the page stays full. `page_size` is 1 to 10000. `TracePage.next_cursor` reads the next page (`None` on the last); the cursor keeps the window of the first page. A cursor used with another query raises `ValueError("cursor does not match this query; start without a cursor")`, a malformed one `ValueError("cursor is not a valid page cursor: pass the next_cursor of a previous page")`. With `query_language="dsl"`, a window with more than 10000 matching traces raises `ValueError` (narrow the time range, add filters, or read with PPL); PPL pages any number |
| `list_traces(*, from_time=None, to_time=None, time_field="startTime", max_traces=50, max_spans=10000, sort=None, **filters)` | `list[TraceRecord]` | The first page of `page_traces(page_size=max_traces)`. `exclude_test_runs` defaults to `True` |
| `page_sessions(*, cursor=None, page_size=50, session_ids=None, from_time=None, to_time=None, time_field="startTime", sort=None, max_traces=1000, max_spans=10000, **filters)` | `SessionPage` | One page of the sessions of the traces `page_traces()` selects (with `session_ids`, only those). A trace belongs to the session of its earliest span that carries one (`gen_ai.conversation.id`, else an older SDK's attribute; ties by the smaller value), in both query languages. Sessions are ordered by the earliest start (or, sorting on `endTime`, the latest end) of their selected traces, ties by session id; each holds its selected traces (the earliest keys first when `max_traces` cuts them), whole, ordered by start time, earliest first, whatever the sort. `max_spans` is shared by the page. The page's sessions fit the same way, by their traces' span counts in result order, and are read in one read: the first session that does not fit ends the page (the next page reads it with a fresh budget); a first session over the budget fits its traces as `get_session()` does (by start time, the next one with what is left of the budget, marked `truncated`), and the session is `truncated`. A trace cut by spans that arrived after the count is `truncated`, with its session, and the page ends before the first session with a trace the overflow left unread; when that is the first session, it is read again as a first session over the budget. A session whose traces are all gone is skipped and the page goes on with the next. With PPL as with DSL, a window with more than 10000 selected traces raises `ValueError`. Paging over a window still receiving spans can repeat or skip a session whose spans arrive late. Every selected trace of the window is read (by aggregation, at most 10000) to place each session exactly. Paged as `page_traces()` |
| `list_sessions(*, from_time=None, to_time=None, time_field="startTime", max_sessions=50, max_traces=1000, max_spans=10000, sort=None, **filters)` | `list[SessionRecord]` | The first page of `page_sessions(page_size=max_sessions)` |
| `list_root_spans(*, services=None, since=None, max_results=50, agent_name=None, exclude_test_runs=True, from_time=None, to_time=None, time_field="startTime", **filters)` | `list[SpanRecord]` | List the agent roots of up to `max_results` (cut to 10000; 0 or less returns `[]` without a query) recent traces, newest first (ties by trace id), one per trace. A root is a span without a parent whose `gen_ai.operation.name` is `invoke_agent`, `invoke_workflow` or `create_agent`, or a span marked `derived.gen_ai.is_root` (for example the agent span below an HTTP server span) whose operation is one of those or unset. A model or tool call is never a root, also when Data Prepper marks it: a traced LLM judge's own parentless `chat` span is not listed. A trace is listed by its parentless agent root when it has one, else by its earliest marked span. The filters apply to the roots, on the server, before `max_results`: `services`, `agent_name` (one name or a list, `gen_ai.agent.name` of the root), `exclude_test_runs` (default `True`: roots that carry `test.suite.run.id`, the agent runs of `evaluate()` cases and `Benchmark.case()`, are left out; pass `False` to list them) and every other [filter](#filters). The time range bounds the root's `time_field` (default: the last 15 minutes). `since` is the deprecated alias of `from_time`. When nothing matches, one INFO log line names this rule |
| `find_evaluated_trace_ids(trace_ids, *, evaluator=None, evaluation_name=None, from_time=None, to_time=None)` | `set[str]` | Return subset of trace IDs that already have evaluation results (`gen_ai.evaluation.result` events in the evaluation index). Without a filter, a result from any evaluator counts; `evaluator=` / `evaluation_name=` count only that evaluator's (`opensearch.gen_ai.evaluation.evaluator.name`) or that evaluation's (`gen_ai.evaluation.name`) results. `from_time` / `to_time` count only results emitted in that range (the result's `@timestamp`; no default range). The ids are looked up `page_size` at a time. A missing index returns an empty set; other search errors raise |
| `get_traces(identifier, max_spans=10000, *, max_traces=1000)` | `SessionRecord` | Deprecated (`DeprecationWarning`, once per process): use `get_session()` or `get_trace()`. Returns what it always did: by conversation ID every span of each trace in the conversation, otherwise every span of the trace with that ID; never `None` |

Every limit is a positive integer (else `ValueError`), cut to 10000. Invalid options (limits, time ranges, sorts, filters) raise before any request is sent. A misspelled filter raises `TypeError` like any unexpected keyword argument.

### Filters

The list reads take the same keyword filters (`SpanFilters`). Each is a plain match on one span field, and they are combined with AND, so a span matches only when it matches every filter given. Span reads return the matching spans. Trace and session reads select a trace when one of its spans matches every filter, and return it whole. A string filter takes one value or a list (duplicates and blank values are dropped; an empty list is no filter). A filter on a field the index does not map matches nothing, in both query languages.

| Filter | Span field |
|---|---|
| `trace_ids` | `traceId` |
| `span_ids` | `spanId` |
| `session_id` | `gen_ai.conversation.id`, or the attributes older SDK versions wrote. Not on `list_spans()` |
| `parent_span_id` | `parentSpanId` |
| `is_root` | `True`: no parent (`parentSpanId` is empty); `False`: a parent |
| `name` | `name` |
| `operation_name` | `gen_ai.operation.name` |
| `has_error` | `True`: `status.code` is 2 (error); `False`: any other status |
| `min_duration_ms` / `max_duration_ms` | `durationInNanos`, given in milliseconds (a number, 0 or more), both inclusive |
| `services` | `serviceName` |
| `agent_name` / `agent_version` | `gen_ai.agent.name` / `gen_ai.agent.version` |
| `model` | `gen_ai.request.model` |
| `environment` | `deployment.environment.name` (a resource attribute) |
| `user_id` | `user.id` |
| `attributes` | A dict of span attribute names (dotted keys) to values (string, number or boolean), each equal. A blank name raises `ValueError` |
| `exclude_test_runs` | Leave out offline runs (`test.suite.run.id`): for span reads the spans that carry it, for trace and session reads the traces with such a span |
| `ppl_filter` | A PPL boolean expression, ANDed with the other filters, for example `` "`attributes.gen_ai.usage.input_tokens` > 1000" ``. A leading `where` or `\| where` is dropped; another `\|` outside quotes, or parentheses that do not balance outside quotes, raise `ValueError`. PPL only: with `query_language="dsl"` it raises `ValueError` |

### Time ranges

`from_time` is inclusive and `to_time` exclusive, exact to the nanosecond in both query languages. A naive `datetime` is UTC; an aware one is converted to UTC. `from_time` must be before `to_time` (else `ValueError`). `time_field` is the span field the range applies to, `"startTime"` (default) or `"endTime"`, the span document's field names. Span reads (`list_spans()`, `list_root_spans()`) bound each span's own field. Trace and session reads bound the whole trace: its start (the earliest span `startTime`) or its end (the latest span `endTime`), and return the trace whole. The list reads default to the last 15 minutes when neither bound is given; `get_trace()`, `get_session()` and `find_evaluated_trace_ids()` have no default range. `since` (on `list_root_spans()`) is the deprecated alias of `from_time` (`DeprecationWarning`, once per process); passing both raises `ValueError`.

### Order and limits

`sort` is `(field, order)`: field `"startTime"` or `"endTime"`, order `"asc"` or `"desc"`, for example `sort=("endTime", "desc")`. Spans sort by their own field, ties by trace and span id; traces and sessions by their trace's start or end, ties by trace id. Defaults: spans earliest first, traces and sessions newest first. A trace's spans are always earliest first.

### Timeouts and retries

The read side uses opensearch-py's defaults; the SDK picks no timeout of its own. Each option overrides one default.

| Option | Unit | Default (source) | Validation |
|---|---|---|---|
| `timeout` | seconds per request | 10 (opensearch-py) | A number greater than 0 |
| `max_retries` | retries per request | 3 (opensearch-py) | An integer, 0 or more |
| `retry_on_timeout` | | `True` (this SDK; opensearch-py's is `False`) | A boolean. `False` fails a timed-out request at once; a dropped connection is still retried |

Retries cover connection errors, and timeouts while `retry_on_timeout` is `True`. With `client=`, none of the three can be set: configure them on the client. An OpenSearch Serverless collection that is scaling up can take longer than 10 seconds to answer its first read:

```python
retriever = OpenSearchTraceRetriever(host=aoss_host, auth="aws_sigv4", timeout=60, max_retries=5)
```

The export side is separate. `register(timeout=)` (seconds) sets the export timeout of the trace and log exporters; without it the exporters read `OTEL_EXPORTER_OTLP_TRACES_TIMEOUT` / `OTEL_EXPORTER_OTLP_LOGS_TIMEOUT`, then `OTEL_EXPORTER_OTLP_TIMEOUT` (seconds), else 10 seconds. The plain OTLP exporters retry with the OTel Python policy (429, 502, 503, 504 and connection errors, within the timeout). The SigV4 exporters retry 408, 429 and 5xx, network errors and timeouts, at most 3 attempts with the timeout applied to each; see [`AWSSigV4OTLPExporter` and `AWSSigV4OTLPLogExporter`](#awssigv4otlpexporter-and-awssigv4otlplogexporter).

Each `SpanRecord` carries the span's `agent_name` and `agent_version` (`gen_ai.agent.name`, `gen_ai.agent.version`). Pass both to `score()` when you post a result for a retrieved trace, or the result is grouped under "(no version)" on the agent page.

`exclude_test_runs=True` is the default because an online evaluation job should judge real traffic: offline runs write agent roots into the same service, and a page of `max_results` filled with them leaves production traces unjudged. Other tools separate experiment traffic the same way: Langfuse tags experiment traces with the environment `sdk-experiment`, Phoenix records experiments in their own project, and LangSmith lists projects with `reference_free=True` to leave out experiment projects.

### Paging

Every read pages, `page_size` rows per request, on the keyset `(startTime, traceId, spanId)`: `search_after` with DSL (so reads are not bounded by the index's `max_result_window`), `where` conditions with PPL. A PPL answer is also cut, without an error, at the cluster setting `plugins.query.size_limit`, so a short page does not end a read: pages are read until one is empty or the call's limit is reached, and no page asks for rows past the limit. With PPL the start time is compared as `cast(startTime as string)`, to the nanosecond (a timestamp literal compares only to the millisecond), and `list_root_spans()` reads every trace tied at the millisecond with the last one of a full page, then orders them to the nanosecond, ties by trace id (descending), as DSL does. Spans read twice are returned once.

Ceilings per call: `max_spans`, `max_traces` and `max_results` are cut to 10000; `page_size` is 1 to 10000.

### PPL and DSL

By default the retriever reads spans of a trace (`traceId`), spans of a session (`gen_ai.conversation.id`), recent agent roots and evaluated trace ids through PPL (`POST /_plugins/_ppl`), the query language OpenSearch Dashboards' Evaluations pages use. PPL also works on backends that read trace data through PPL only, such as domains on the optimized engine. PPL is served by the SQL plugin, which the OpenSearch distribution and Amazon OpenSearch Service include. On a cluster without it, a read raises `RuntimeError`: "OpenSearch has no PPL endpoint (/_plugins/_ppl). Install the SQL plugin, or pass query_language="dsl"" (the same text as the TypeScript SDK, which names `queryLanguage: 'dsl'`). Every method returns the same records as with DSL: PPL rows are mapped back to the stored document shape (dotted attribute names under `attributes`, ISO 8601 timestamps with 3, 6 or 9 fraction digits as Data Prepper writes them, `events` and `links` lists), and the limits are kept across pages (see [Paging](#paging)). Span ids and times are read from Data Prepper's camelCase fields (`traceId`, `spanId`, `parentSpanId`, `startTime`, `endTime`), the ones every read queries; snake_case fields are not read. Values are quoted, so ids and names with quotes cannot change the query.

A field that no document has yet is not mapped, and PPL rejects a query that names it. The retriever then builds the query again without that field, with the meaning DSL gives an unmapped field: an index without `derived.gen_ai.is_root` lists parentless agent operations only, one without `test.suite.run.id` has no test runs to leave out, and a filter on an unmapped field (`agent_name=` on an index without agent names, `evaluator=` on results without evaluator names) matches nothing. A missing evaluation index means nothing is evaluated yet; a missing span index, and any other error, raises.

Requires the `[opensearch]` extra: `pip install "opensearch-genai-observability-sdk-py[opensearch]"`

# Agent Instructions

## If you are helping someone use this SDK

Follow this section when you instrument someone's agent app with this SDK, so every run shows up in OpenSearch Agent Traces and its quality scores in Agent Evaluations. Use the OpenTelemetry GenAI semantic conventions. Before you write code, read [README.md](README.md), [docs/api-reference.md](docs/api-reference.md) and [docs/agent-evaluations.md](docs/agent-evaluations.md), and copy patterns from [examples/](examples/README.md). Use only APIs that exist in the installed version.

Values to get from the user or the app's config: OTLP endpoint `<OTLP_ENDPOINT>` (a base URL, for example `http://localhost:4318`), service `<SERVICE_NAME>`, agent `<AGENT_NAME>`, version `<AGENT_VERSION>`, test suite `<SUITE_NAME>`.

### 1. Install and register

- Install the latest release: `pip install -U opensearch-genai-observability-sdk-py`. This guide follows the code in this repository. If a name below is missing from the installed release, it is newer: check the [release notes](https://github.com/opensearch-project/genai-observability-sdk-py/releases), or install from this repository.
- Call `register()` once at startup, before the agent is built: `provider = register(service_name="<SERVICE_NAME>", agent_name="<AGENT_NAME>", agent_version="<AGENT_VERSION>")`.
- Take the endpoint from the environment, never hardcode it: `OTEL_EXPORTER_OTLP_ENDPOINT=<OTLP_ENDPOINT>` (the SDK appends `/v1/traces` and `/v1/logs`). For separate pipelines set both URLs: `traces_endpoint=` and `logs_endpoint=`, or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` (Data Prepper defaults: ports 21890 and 21892).
- Protocol: `http/protobuf` (the default) or `grpc`, set with `OTEL_EXPORTER_OTLP_PROTOCOL` or `protocol="http"` / `protocol="grpc"`. Do not use `http/json`: Data Prepper and OpenSearch Ingestion decode OTLP/JSON trace and span ids as base64, so the ids break. An unsupported value in an env var is ignored with one warning; passed in code it raises `ValueError`. Details: [docs/configuration.md](docs/configuration.md).
- Amazon OpenSearch Ingestion (OSIS): HTTPS only (no gRPC), `sigv4={"service": "osis", "region": ...}` behind a config switch, and `compression` equal to the pipeline's.
- Evaluation results travel as OTLP logs, so the logs path must work too.
- Do not call the framework's own exporter setup (Strands `StrandsTelemetry().setup_otlp_exporter()`): `register()` owns the global tracer provider.
- Flush before a script exits: `provider.force_flush()`.

### 2. Traces, spans and sessions

- One trace per agent turn (one user request). Its root span is the agent span: `gen_ai.operation.name=invoke_agent`, `gen_ai.agent.name`, `gen_ai.agent.version`, `gen_ai.conversation.id` (stable for the whole conversation; it builds Sessions), `gen_ai.input.messages` (this turn's user message), `gen_ai.output.messages` and the token usage of this turn only.
- Messages use the GenAI parts format; pass objects and the SDK serializes them: `[{"role": "user", "parts": [{"type": "text", "content": "..."}]}]`.
- Wrap each turn: `@observe(name="<AGENT_NAME>", op=Op.INVOKE_AGENT)` on the function or method that takes the user input. Inside it call `mark_agent_root()` and `enrich(session_id=<conversation id>, input_messages=..., output_messages=..., **{"gen_ai.agent.version": "<AGENT_VERSION>"})`. The `enrich()` messages replace the decorator's automatic argument capture.
- Return the agent span's hex trace id and span id with the answer, for evaluations.
- Let framework auto-instrumentation produce the inner spans: Strands, LangChain, OpenAI and others emit `invoke_agent`, `chat` (with `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.request.model`) and `execute_tool` spans through the global provider. Give the framework agent the same name `<AGENT_NAME>` and pass it the conversation id.
- Wrap with `observe(op=Op.EXECUTE_TOOL)` or `observe(op=Op.CHAT)` plus `enrich(model=, input_tokens=, output_tokens=)` only what is not traced already.
- Strands: pass the conversation id in `trace_attributes={"gen_ai.conversation.id": ...}`. Set `OTEL_SEMCONV_STABILITY_OPT_IN=gen_ai_latest_experimental,gen_ai_span_attributes_only,gen_ai_use_latest_invocation_tokens` before the first agent is built (set it in code at import, so every entry point, including the CI runner, gets it). Also set this turn's usage on your agent span: `enrich(input_tokens=, output_tokens=)` from `result.metrics.latest_agent_invocation.usage`.
- Root rules: if the agent runs inside an HTTP handler or job span, `mark_agent_root()` marks the agent span (`derived.gen_ai.is_root=true`). Never continue an incoming `traceparent` whose parent span is not exported to the same OpenSearch: start a new root instead (`token = context.attach(Context())` before the turn, `context.detach(token)` after), or the trace has no root.
- Never put secrets or credentials in attributes.

### 3. Evaluations

Each score is one `gen_ai.evaluation.result` OTLP log event. Guide: [docs/getting-started-evaluations.md](docs/getting-started-evaluations.md).

- Online (live traffic, after each turn or in a sampled job): `score(name, value, trace_id=, span_id=, conversation_id=, evaluator=, evaluator_type="code" | "llm_judge" | "human", evaluator_description=, threshold=, direction=, score_min=, score_max=)`, with the ids of the agent span. Give a verdict with `threshold=` and `direction=`, or `label="pass"` / `"fail"`.
- LLM judges: add `judge_model=`, `judge_prompt_name=` and `judge_prompt_version=`. Never put the judge's system prompt on results. Tracing the judge is optional; if you trace it, never as your agent (no `invoke_agent`, not `<AGENT_NAME>`), and pass its trace id as `judge_trace_id=`.
- Imported results: pass `timestamp=` (a `datetime`, naive means UTC) to `score()` or `Benchmark.log()` so the result keeps the time it was produced.
- Offline suite: a dataset file of cases with a stable case id, case name, input and expected output. Run it with `evaluate(name="<SUITE_NAME>", task=, data=[{"case_id", "case_name", "input", "expected"}], scores=[...], run_name=, run_description=, agent_name=, agent_version=)`. Declare scorers with `@scorer(name=, evaluator_type=, description=, threshold=, score_min=, score_max=, judge_model=, judge_prompt_name=, judge_prompt_version=)`. The task and scorers may be `async def`; inside a running event loop use `await aevaluate(...)`.
- Your own loop (custom runners, concurrency, results from another tool): `Benchmark(name="<SUITE_NAME>", run_name=, agent_name=, agent_version=)`. Run each case's agent call inside `with bench.case(case_id=, case_name=) as case:`. It stamps the agent spans with the case ids and parents the results to the case's root span, so you pass no trace or span ids. Then `case.log(input=, output=, expected=, scores=[EvalScore(...)])`, or `bench.log(case_id=, ...)` after the block. Finish with `bench.close()`, or use `with Benchmark(...) as bench:`.
- Evaluator failures: return or log `EvalScore(name=, value=None, error_type="TimeoutError")` for that score. It is sent as an error result while the case's other scores keep their values, and the case status is `error`.
- Offline results get `test.suite.name`, `test.suite.run.id`, `test.case.id`, `test.case.name` and `opensearch.test.case.expected`.
- CI: expose the suite as one command that exits non-zero when an evaluation's mean is below its bar or a case errors. For GitHub Actions, adapt [examples/github-action](examples/github-action/README.md) (`action.yml`, `example-workflow.yml`). Its `run_suite.py` calls `register()` itself, so the suite module must not register on import. The suite returns the result of `evaluate()` or the `Benchmark` it logged to (the runner reads `bench.cases`). The SDK adds `cicd.pipeline.*` in CI itself.

### 4. Verify, then report

Run a two-turn conversation (score each turn online) and one offline suite run, flush, then poll for up to 2 minutes: spans and evaluation events are indexed separately and either can lag.

- Read back with the SDK: `retriever = OpenSearchTraceRetriever(host=, auth=)`. Reads use PPL by default; pass `query_language="dsl"` for a cluster without the SQL plugin.
- List reads cover the last 15 minutes unless you pass `from_time=` and `to_time=`. Trace and session reads and `list_root_spans()` leave out offline runs by default; pass `exclude_test_runs=False` to see them.
- Spans (`otel-v1-apm-span-*`): `get_trace(trace_id)` or `list_spans(trace_ids=...)`. Each trace has one root, your `invoke_agent` span with agent name, version, conversation id, input and output messages, `gen_ai.usage.*` and `derived.gen_ai.is_root`. The `chat` spans (with `gen_ai.usage.*`) and `execute_tool` spans are in the same trace.
- Sessions: `list_sessions()` or `get_session(conversation_id)`. Both turns share one conversation id, and turn 2's root tokens are not turn 1 plus turn 2.
- Agent roots: `list_root_spans(agent_name="<AGENT_NAME>")` lists the turns online evaluation would pick.
- Evaluation results (`otel-v1-genai-evaluation*`): `find_evaluated_trace_ids(trace_ids, evaluator=, evaluation_name=)` returns the traces that have results. To inspect the results, query the index with `_plugins/_ppl` or `_search`: `eventName = gen_ai.evaluation.result`, online results without `test.suite.run.id`, offline results with `test.suite.name`, `test.suite.run.id` and `test.case.id`, `traceId` and `spanId` of agent root spans, and no `gen_ai.system_instructions`. Results in `logs-otel-v1-*` mean the pipeline lacks the `eventName` route.
- If OpenSearch Dashboards is reachable: Agent Traces (Traces, Spans and Sessions tabs) and Agent Traces > Evaluations.

Checklist (confirm each with evidence):

- [ ] SDK installed; `register()` called once before the agent is built; endpoint from env; flush on exit.
- [ ] Each turn is one trace whose root is the `invoke_agent` agent span, marked as agent root, with agent name, version, conversation id, input and output messages and per-turn tokens.
- [ ] Framework `chat` and `execute_tool` spans nest under it, with token usage and model.
- [ ] Online `score()` results attached to the agent span, with evaluator name, type, description and rule.
- [ ] Offline run with suite name, run id, stable case ids and names and expected output; judge model and prompt name and version, no judge system prompt.
- [ ] A CI command or workflow that runs the suite and fails on regression.
- [ ] Spans and evaluation events confirmed in OpenSearch; app behavior unchanged.

## Before committing

- Run `ruff format .` to auto-format all files
- Run `ruff check .` to lint
- Run `mypy src/opensearch_genai_observability_sdk_py --ignore-missing-imports` for type checking
- Run `pytest tests/ --cov=opensearch_genai_observability_sdk_py --cov-branch` to verify tests pass at 100% line and branch coverage
- For changes to export, ingestion or retrieval, also run the integration tests against the local stack (see "Integration tests" in CONTRIBUTING.md)

## Code style

- Line length: 100 (configured in pyproject.toml)
- Formatter: ruff
- Linter: ruff (rules: E, F, W, I, N, UP, S, B)

## Git

- Always sign off commits: `git commit --signoff`
- Never push to `upstream` remote (opensearch-project). Only push to `origin` (fork).
- Keep PRs small and incremental. One logical change per PR.

## Documentation

- When changing public API (function signatures, parameters, exports), cross-check the examples in README.md and docs/api-reference.md still work.
- Verify any code snippets in README.md and docs/ reflect current API before submitting PR.
- When adding new APIs or functionality, include a concise usage example in docs/api-reference.md (and in the README quick start only if it is a core path). No boilerplate or filler.

# Behavior changes

Release-notes list for the next release, relative to the previous one. Only one change is breaking: it adds a value to an output field. The others change defaults or behavior and keep every signature.

## Breaking change

- **New `scored` case status.** `TestCaseResult.status` (the status of a case in `evaluate()` and `Benchmark` results) has a new value, `"scored"`. A case whose scores carry no pass/fail verdict now has the status `"scored"`, where it was `"pass"`. Code that switches on the status needs a branch for it.

## Behavior changes

### Trace retrieval (`OpenSearchTraceRetriever`)

- **PPL by default.** Reads go through PPL (`POST /_plugins/_ppl`). Pass `query_language="dsl"` to read through `_search` as before. A cluster without the SQL/PPL plugin fails the first read with `OpenSearch has no PPL endpoint (/_plugins/_ppl). Install the SQL plugin, or pass query_language="dsl"`.
- **15-minute default window.** List reads (`list_root_spans()`, as before, and the new `list_spans()`, `list_traces()`, `list_sessions()`) without `from_time` / `to_time` (or `since`) read the last 15 minutes. Reads by id (`get_trace()`, `get_session()`, `find_evaluated_trace_ids()`) have no default window.
- **Offline runs left out by default.** `list_root_spans()`, `list_traces()` and `list_sessions()` leave out traces of offline runs (spans that carry `test.suite.run.id`, from `evaluate()` and `Benchmark.case()`): `exclude_test_runs` defaults to `True`. Pass `exclude_test_runs=False` to list them.
- **Agent roots only.** `list_root_spans()` no longer lists marked model or tool spans as roots, such as a traced judge's `chat` span: a marked span is a root only when it is an agent operation or has no operation.
- **Paged trace and session lists.** `list_traces()` and `list_sessions()` are the first page of the new `page_traces()` / `page_sessions()`, which return a `next_cursor` for the next page. A trace is selected by its matching spans: a span whose `time_field` is in the range and that passes every filter; traces are ordered by the earliest start (or latest end) of those spans, to the millisecond, ties by trace id, in both query languages. Before, the range bounded the whole trace's start or end. Each trace is still returned whole; a trace over the remaining `max_spans` budget now moves to the next page instead of being returned cut (only a first trace over the whole budget is returned, `truncated=True`). Sessions are ordered by the earliest start (or latest end) of their selected traces, ties by session id, and hold their selected traces, ordered by start time (before: their traces in the range, as `get_session()` returns them). The default window of a paged read is `[now - 15 minutes, now)` of its first page.
- **Times in UTC.** A timezone-aware `since` / `from_time` / `to_time` is converted to UTC (its timezone was ignored before); a naive datetime is read as UTC.
- **Ordering and paging.** `list_root_spans()` orders traces by their newest matching span, to the nanosecond, ties by trace id, in both query languages. Reads page through all rows (PPL with a keyset, DSL with `search_after`, `page_size` rows per request), so they are no longer capped by `plugins.query.size_limit` or `index.max_result_window`.
- **Timed-out reads are retried.** `retry_on_timeout` defaults to `True` (opensearch-py's default is `False`), so a cold-starting OpenSearch Serverless collection does not fail the first read. The timeout (10 s) and retries (3) stay opensearch-py's defaults.
- **Limits are checked.** `max_spans`, `max_traces` and the new limits must be positive integers (0 raised no error before), cut to 10000; `max_results` must be a number.
- **`client_options` rejects what the retriever sets.** `headers`, `ca_certs`, `client_cert` and `client_key` are retriever options now, and `client_options` rejects them (with `hosts`, `use_ssl`, `verify_certs`, `http_auth`, `connection_class`, `timeout`, `max_retries` and `retry_on_timeout`). `client=` cannot be combined with any of them.
- **More stored shapes are read.** Sessions also by the `conversation_id` / `gen_ai.conversation_id` attributes older SDK versions wrote; the response model wins over the request model; documents without a trace id are skipped.
- **`get_traces()` is deprecated.** It still works and returns what it did, with a `DeprecationWarning` once per process; use `get_session()` or `get_trace()`. `since` is a deprecated alias of `from_time` (passing both raises `ValueError`).

### Setup (`register()`)

- **One global setup ("first wins").** While the provider of the first global `register()` is the global tracer provider, another `register()` with `set_global=True` (the default) builds nothing: it logs `register() was already called; the first setup stays active. Python cannot replace the global provider; use set_global=False for a new pipeline or restart the process.` once and returns the first provider, also after its `shutdown()` (OpenTelemetry Python cannot replace a global provider). Before, a second call built a pipeline that never became the global one.
- **Instrumentations stay with the first pipeline.** The first `register()` that turns auto-instrumentation on keeps the instrumentations, a `set_global=False` one included; a later one does not repoint them.
- **Service identity from the environment.** `service.name` is `service_name`, else `project_name`, else `OTEL_SERVICE_NAME`, else `OPENSEARCH_PROJECT`, else `"unknown_service"` (was `"default"`); an empty variable counts as unset. `service.version` is `service_version`, else `OTEL_SERVICE_VERSION`.
- **Environment values.** An unsupported protocol or compression in an OTel environment variable is ignored with one warning (the same value in code raises `ValueError`). Headers merge per key: `OTEL_EXPORTER_OTLP_HEADERS`, then the per-signal variable, then `headers=`. OTLP/gRPC without an endpoint goes to `localhost:4317`. A `set_global=False` pipeline leaves the process agent defaults alone.
- **Auto-instrumentation logs at OpenTelemetry's levels.** A library that is not installed is DEBUG. A version conflict is an ERROR naming the instrumentor, the required and the installed version (was a WARNING). An instrumentor that fails to import or to instrument is an ERROR with its traceback (was DEBUG), once per process; `register()` never raises for it.
- **Propagated attributes on spans.** `register()` adds a span processor that copies the attributes of a `propagate_attributes()` scope onto every span (a key the span already has keeps its value). Incoming W3C baggage is copied only for the keys `register(baggage_key_predicate=...)` accepts, none by default.

### Export (`AWSSigV4OTLPExporter`, `AWSSigV4OTLPLogExporter`)

- **Retries owned by the SDK.** The SigV4 exporters retry 408, 429 and 5xx, network errors and timeouts, at most 3 attempts (1 s, 2 s backoff, a `Retry-After` in seconds capped at 5 s), the timeout applied to each attempt. Before they used the OTel Python policy (429, 502, 503, 504, up to 6 attempts within one timeout). Other statuses fail at once; a 413 warns about the batch size.
- **Every header signed.** `Content-Encoding` and the caller's headers are part of the signature; a caller's `Content-Type`, `Host`, `Content-Length`, `Authorization` and `X-Amz-*` headers are ignored.
- **Region from the environment.** The region is the option, else `AWS_DEFAULT_REGION`, else `AWS_REGION`, else the botocore config.

### Evaluation and telemetry calls

- **`scored` not counted as passed.** A case with no pass/fail verdict is no longer counted in `pass_count`; `BenchmarkSummary` adds `scored_count` and `pass_rate` (pass / (pass + fail)).
- **Async tasks and scorers.** `evaluate()` accepts `async def` tasks and scorers and runs them on one event loop; `aevaluate()` is its awaitable form. An async scorer is awaited (it gave a `TypeError` error result before). Inside a running event loop, `evaluate()` with an async task or scorer raises `RuntimeError` pointing to `aevaluate()`.
- **Bad telemetry input.** `Benchmark.log()` raises `ValueError` for a malformed score it used to drop silently; `scorer()` raises `TypeError` for a non-string evaluator or judge field it used to convert to text. Metadata and `score()` attributes keep string, number and boolean values only (others are dropped with a warning). A blank run name or description is left out; a non-string one raises `ValueError`.
- **Trace-level results from `Benchmark.log()`.** `trace_id` alone gives a trace-level result (it raised before); a `span_id` without a `trace_id` still raises. Ids that are not hex are warned about once per process and the results are sent without trace context.
- **Warnings once per process.** `score()` with a `span_id` and no `trace_id` warns once and ignores both ids. `evaluate()`, `aevaluate()` and `Benchmark.case()` on a global tracer provider without `add_span_processor` warn once: `evaluate(): the global TracerProvider has no add_span_processor; agent spans will not be stamped with test.* attributes` (was a DEBUG line).
- **Smaller changes.** An anonymous scorer (a lambda) names its results `score`; a scorer runs with no active span, so a traced judge is its own trace; a fail of a result keeps its value against a later pass; the evaluator description is cut to 1024 characters; a traced generator closed early records what it yielded.

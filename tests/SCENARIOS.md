# Unit test scenarios

Public-API behaviors covered by the unit tests. Every scenario exists in both SDKs (TypeScript
and Python), with its id in the test name. `scripts/check-scenarios.mjs` fails CI when an id
listed here has no test, or a test names an id that is not listed.

## Retriever (`OpenSearchTraceRetriever`)

| ID | Scenario |
|---|---|
| UT-RET-001 | SigV4 signs every request with the region, service and credentials given |
| UT-RET-002 | SigV4 shorthand signs with the default credential chain, in AWS_DEFAULT_REGION, else AWS_REGION |
| UT-RET-003 | the SigV4 service is aoss for a *.aoss.amazonaws.com or *.aoss-fips.amazonaws.com host, else es |
| UT-RET-004 | SigV4 without a region fails at construction with the shared message |
| UT-RET-005 | SigV4 when the default chain finds no credentials fails with the shared message |
| UT-RET-006 | requestTimeout, maxRetries and clientOptions reach the client |
| UT-RET-007 | clientOptions keys the retriever sets itself are rejected |
| UT-RET-008 | a given client is used as is and cannot be combined with connection options |
| UT-RET-009 | pageSize is an integer from 1 to 10000 |
| UT-RET-010 | retryOnTimeout false fails at the first timeout and still retries connection errors |
| UT-RET-011 | retryOnTimeout true (the default) retries a timeout |
| UT-RET-012 | PPL is the default query language |
| UT-RET-013 | a missing PPL endpoint fails with the shared message naming queryLanguage dsl |
| UT-RET-014 | PPL reads page with a keyset on startTime, traceId, spanId until a page is empty |
| UT-RET-015 | a short page (the cluster row cap) does not end a read |
| UT-RET-016 | paging stops at the caller limit, mid-page, without fetching past it |
| UT-RET-017 | a span read twice across pages is returned once |
| UT-RET-018 | DSL reads page with search_after on startTime, traceId, spanId |
| UT-RET-019 | listRootSpans lists agent operations and marked non-model spans, not a judge chat span |
| UT-RET-020 | listRootSpans filters services, since, agentName and test runs on the server, before maxResults |
| UT-RET-021 | listRootSpans picks the parentless root of a trace, else its earliest marked span |
| UT-RET-022 | listRootSpans orders traces by their newest matching span, ties by trace id |
| UT-RET-023 | listRootSpans logs the root rule once when nothing matches |
| UT-RET-024 | getTraces groups a conversation by trace, earliest first, else reads a trace id |
| UT-RET-025 | getTraces reports truncation by maxTraces and validates its limits |
| UT-RET-026 | findEvaluatedTraceIds counts an evaluator or evaluation name only when asked, pageSize ids at a time |
| UT-RET-027 | a missing evaluation index means nothing is evaluated |
| UT-RET-028 | PPL names only fields the index maps |
| UT-RET-029 | a PPL row maps back to the span document shape |
| UT-RET-030 | maxResults of 0 or less returns nothing without a query; above 10000 it is capped |
| UT-RET-031 | errors other than a missing index are thrown, so a job does not judge twice |

## Offline evaluation (`evaluate()`, `Benchmark`)

| ID | Scenario |
|---|---|
| UT-BEN-001 | case status is error > fail > pass > scored; passRate is pass / (pass + fail) |
| UT-BEN-002 | a case with scores but no verdict is scored, and passRate is undefined without verdicts |
| UT-BEN-003 | log() accepts pass, fail, error and scored as an explicit status, and rejects others |
| UT-BEN-004 | Benchmark.case stamps the agent root span and parents the case results to it |
| UT-BEN-005 | the case handle has the case id, name, and the hex ids of the root once it started |
| UT-BEN-006 | log() inside the case callback, or the handle's log(), defaults to that case |
| UT-BEN-007 | log({ caseId }) after the callback finds the case again |
| UT-BEN-008 | the latest run of a case id wins |
| UT-BEN-009 | a throw in case() is passed on, and the case can still be logged |
| UT-BEN-010 | case() checks its arguments and the run state |
| UT-BEN-011 | overlapping cases are kept apart |

<!-- Added by the Python SDK, round 3 (2026-12-02): for the TypeScript SDK to implement. -->

## Added in round 3 (to implement in TypeScript)

Public-API unit behaviors the Python SDK tested without an id. Same rules as above.

### UT-AGT

| ID | Scenario |
|---|---|
| UT-AGT-001 | the agent: the given one, else the evaluated span's, else the register default |
| UT-AGT-002 | each case reports the agent that ran |

### UT-AUTO

| ID | Scenario |
|---|---|
| UT-AUTO-001 | an instrumentor whose library is installed is activated |
| UT-AUTO-002 | an instrumentor whose library is not installed is skipped with a debug message only |
| UT-AUTO-003 | an instrumentor that is installed but cannot be used logs an error with the error, naming the library and the supported versions |
| UT-AUTO-004 | an instrumentation that is already active is not enabled again |
| UT-AUTO-005 | with no instrumentor installed one warning is logged |
| UT-AUTO-006 | an instrumentor that fails to load or to instrument is skipped with an error log, and register still completes |

### UT-BEN

| ID | Scenario |
|---|---|
| UT-BEN-012 | an empty run id is rejected |
| UT-BEN-013 | a span id needs a trace id; a trace id alone gives a trace-level result |
| UT-BEN-014 | log after close throws |
| UT-BEN-015 | close is idempotent |
| UT-BEN-016 | an error type sends every score as an error result |
| UT-BEN-017 | given ids parent the results to that span |
| UT-BEN-018 | reserved metadata keys are dropped with a warning |
| UT-BEN-019 | the expected output is capped at 8192 characters |
| UT-BEN-020 | recording the expected output can be turned off |
| UT-BEN-021 | the run description is capped at 1024 characters |
| UT-BEN-022 | a blank run name or description is left out |
| UT-BEN-023 | a run name or description that is not a string is rejected |
| UT-BEN-024 | a case stamps an async agent |

### UT-CI

| ID | Scenario |
|---|---|
| UT-CI-001 | GitHub Actions sets cicd.pipeline.* |
| UT-CI-002 | GitLab CI sets cicd.pipeline.* |
| UT-CI-003 | Jenkins sets cicd.pipeline.* |
| UT-CI-004 | outside CI nothing is set |
| UT-CI-005 | overrides apply; an unknown key warns |

### UT-EVL

| ID | Scenario |
|---|---|
| UT-EVL-001 | an offline run runs the task and the scorers per case |
| UT-EVL-002 | a failing task gives an error case |
| UT-EVL-003 | only the agent root span is stamped |
| UT-EVL-004 | results are parented to the agent root span |
| UT-EVL-005 | a case is its own trace, also inside an active span |
| UT-EVL-006 | a declared scorer names its results and applies its rule |
| UT-EVL-007 | a boolean result is a verdict |
| UT-EVL-008 | an unusable scorer result is an error result |
| UT-EVL-009 | local results are keyed by evaluator, so a fail is never hidden |
| UT-EVL-010 | a declaration that reaches no result warns once |

### UT-EXP

| ID | Scenario |
|---|---|
| UT-EXP-001 | SigV4 export signs with the session token of temporary credentials |
| UT-EXP-002 | the signed body is the body sent |

### UT-REG

| ID | Scenario |
|---|---|
| UT-REG-001 | a signal URL in code wins over the base URL and the OTel environment variables |
| UT-REG-002 | the base URL gets /v1/traces and /v1/logs appended |
| UT-REG-003 | a base URL that ends in a signal path is rejected |
| UT-REG-004 | the traces and logs URLs are given together |
| UT-REG-005 | http/json passed in code is rejected |
| UT-REG-006 | a protocol that contradicts the URL scheme is rejected |
| UT-REG-007 | compression: the option, then the per-signal env var, then the general one |
| UT-REG-008 | only none and gzip compression are accepted |
| UT-REG-009 | with logs off no logs pipeline is set up |
| UT-REG-010 | a LoggerProvider the application set globally is kept |
| UT-REG-011 | a custom span exporter without a logs destination warns |
| UT-REG-012 | flushing the tracer provider also flushes evaluation results |
| UT-REG-013 | SigV4 with gRPC is rejected |
| UT-REG-014 | SigV4 options are checked |
| UT-REG-015 | headers are sent as lowercase gRPC metadata |
| UT-REG-016 | the service version sets service.version |
| UT-REG-017 | headers reach the exporters |

### UT-RET

| ID | Scenario |
|---|---|
| UT-RET-032 | span ids and times are read from the Data Prepper (camelCase) fields only; snake_case fields are not read |
| UT-RET-033 | GenAI messages are parsed from their text parts |
| UT-RET-034 | messages in span events win over span attributes |
| UT-RET-035 | the request timeout must be greater than 0 |
| UT-RET-036 | retries cannot be negative |
| UT-RET-037 | retry on timeout must be a boolean |
| UT-RET-038 | a conversation is found by the attribute older SDK versions wrote |
| UT-RET-039 | PPL values are quoted so ids and names cannot change the query |
| UT-RET-040 | an unknown auth value or SigV4 service is rejected |
| UT-RET-041 | an index without start times has no spans |

### UT-SCO

| ID | Scenario |
|---|---|
| UT-SCO-001 | score emits one gen_ai.evaluation.result log event and no span |
| UT-SCO-002 | without ids the result is parented to the active span |
| UT-SCO-003 | explicit ids accept 0x and upper case |
| UT-SCO-004 | a trace id alone gives a trace-level result |
| UT-SCO-005 | an invalid span id falls back to the trace |
| UT-SCO-006 | a span id without a trace id is ignored, with a warning |
| UT-SCO-007 | a conversation id gives a session-level result |
| UT-SCO-008 | extra attributes cannot set SDK-owned keys |
| UT-SCO-009 | the explanation is capped |
| UT-SCO-010 | a threshold gives the verdict; minimize fails above it |
| UT-SCO-011 | a non-verdict label with a rule is kept as the judge label |
| UT-SCO-012 | a pass or fail label wins over the threshold, with a warning |
| UT-SCO-013 | the judge model and prompt name and version are recorded |

### UT-TRC

| ID | Scenario |
|---|---|
| UT-TRC-001 | an agent operation names the span and the agent |
| UT-TRC-002 | observe without arguments names the span after the function |
| UT-TRC-003 | inputs by parameter name and the output are recorded |
| UT-TRC-004 | an exception sets the error status and is thrown again |
| UT-TRC-005 | a generator's yielded values are its output |
| UT-TRC-006 | the block form records an error of its body |
| UT-TRC-007 | long values are truncated |
| UT-TRC-008 | a value that cannot be serialized never fails the call |
| UT-TRC-009 | the span can be named from an argument |
| UT-TRC-010 | a dynamic name falls back to the static name |
| UT-TRC-011 | only agent operations name the agent |
| UT-TRC-012 | enrich sets token usage |
| UT-TRC-013 | enrich skips empty values |
| UT-TRC-014 | enrich outside a span does nothing |
| UT-TRC-015 | mark agent root marks the current span |

## Added in round 4 (to implement in Python)

TypeScript unit behaviors without an id until now. Same rules as above.

### UT-RET

| ID | Scenario |
|---|---|
| UT-RET-042 | messages that are missing, empty, malformed or without content parse to no message |
| UT-RET-043 | messages are read from a JSON string, a list or a single object |
| UT-RET-044 | a message without a role has the role unknown |
| UT-RET-045 | messages are read from span events, else from span attributes |
| UT-RET-046 | a span without messages has empty input and output messages |
| UT-RET-047 | a span document maps to a span record with ids, name, operation, agent, model, tool, token usage and the raw document |
| UT-RET-048 | a span document with missing fields maps to empty values and zero tokens |
| UT-RET-049 | the response model wins over the request model |
| UT-RET-050 | a span record carries the agent name and version |
| UT-RET-051 | find evaluated trace ids looks up evaluation result events of the given traces in the evaluation index, a missing index allowed |
| UT-RET-052 | the evaluation index can be set |
| UT-RET-053 | find evaluated trace ids with no trace ids returns nothing without a query |
| UT-RET-054 | SigV4 credentials can be a function, called again when they expire |
| UT-RET-055 | basic auth and turning off certificate checks reach the client |
| UT-RET-056 | without options the client keeps its default timeout (30 s) and retries (3) |
| UT-RET-057 | the query language is dsl or ppl; any other is rejected |
| UT-RET-058 | DSL responses with or without a body wrapper, hits without _source, and no aggregations are read |
| UT-RET-059 | spans, lookup rows and root candidates without a trace id are skipped |
| UT-RET-060 | a missing OpenSearch client library fails at retriever construction with an install hint, not at the first query |
| UT-RET-061 | SigV4 without credentials and without the AWS credential provider library fails with an install hint |
| UT-RET-062 | a PPL response without a schema or rows reads as no rows |
| UT-RET-063 | PPL field checks are cached: a mapped field is not checked again, an unmapped one again after a minute |

### UT-BEN

| ID | Scenario |
|---|---|
| UT-BEN-025 | a trace id alone gives a trace-level result |
| UT-BEN-026 | a malformed score is rejected, naming what is wrong |
| UT-BEN-027 | trace and span ids that are not 1 to 32 and 1 to 16 hex digits (an optional 0x prefix) are not used, with a warning once |
| UT-BEN-028 | only string, number and boolean metadata values become attributes |
| UT-BEN-029 | a case's local result has the trace and span ids of its root |
| UT-BEN-030 | a case returns the agent's value and ends when the agent returns or rejects |
| UT-BEN-031 | ids given to log win over the case's root |
| UT-BEN-032 | a result with no ids and no case root has no trace context |
| UT-BEN-033 | a benchmark creates no spans of its own |
| UT-BEN-034 | the run id is the given one, else generated with a run_ prefix |
| UT-BEN-035 | log sends one result per score, with the suite, run and case identity |
| UT-BEN-036 | evaluation results use the SDK instrumentation scope, without scope attributes |
| UT-BEN-037 | close returns a summary with the average, min, max and count of each score |
| UT-BEN-038 | a second close returns the same summary without printing it again |
| UT-BEN-039 | the case id is the given one, else a 16-character hash of the input |
| UT-BEN-040 | offline runs emit only evaluation result events |
| UT-BEN-041 | score metadata wins over case metadata, which wins over run metadata |
| UT-BEN-042 | a case logged without scores sends nothing and still counts in the summary |
| UT-BEN-043 | an error, an error type alone, or the error status makes the case an error |
| UT-BEN-044 | log takes results with rules and verdicts, like a scorer |
| UT-BEN-045 | a name-to-value score map has no verdict, and an explicit status wins |
| UT-BEN-046 | the expected output is on every result of the case, error results too, as JSON when not a string, and absent without one |
| UT-BEN-047 | the expected output is never on agent spans |
| UT-BEN-048 | the run name and description go on every result, error results included, and are left out when not given |
| UT-BEN-049 | run metadata cannot override the run name |
| UT-BEN-050 | a logged score carries its evaluator, evaluator type and judge context, error results included |
| UT-BEN-051 | evaluator defaults of a log call apply only to scores of that evaluator; a score's own fields win |
| UT-BEN-052 | run, case and score metadata can set the judge context keys without a warning; explicit judge fields win |
| UT-BEN-053 | a reserved metadata key and the same key in score attributes each get their own warning |
| UT-BEN-054 | a logged score with an invalid field or no name throws and emits nothing |
| UT-BEN-055 | null optional score fields are treated as unset |
| UT-BEN-056 | a score object is read through its getters |

### UT-AGT

| ID | Scenario |
|---|---|
| UT-AGT-003 | an unknown agent is left out |
| UT-AGT-004 | a declared agent is stamped on each case's root span and on every result |
| UT-AGT-005 | the declared agent version wins over a version in run metadata |

### UT-AUTO

| ID | Scenario |
|---|---|
| UT-AUTO-007 | the AWS SDK instrumentation is off by default |
| UT-AUTO-008 | the first register that turns auto-instrumentation on wins, a non-global one included: a later register does not instrument twice or repoint (a debug message), until that provider is shut down and the globals are reset |
| UT-AUTO-009 | a failing instrumentor logs one error per process, with the error, also across concurrent or repeated calls |
| UT-AUTO-010 | an instrumentation the application registered first keeps its patch, with one warning naming the option that turns the SDK's off |
| UT-AUTO-011 | an instrumentation the application sets up after register is not doubled: each call is traced once |
| UT-AUTO-012 | the auto-instrument option: unset or true is the default set, other falsy values turn all off, an object picks per library |
| UT-AUTO-013 | a module that is not found, the instrumentation package or a module it imports, means not installed (a debug message); other load errors are errors |

### UT-CI

| ID | Scenario |
|---|---|
| UT-CI-006 | in CI an evaluation run stamps cicd.pipeline.* on its results and the agent root span |
| UT-CI-007 | a benchmark takes explicit CI pipeline attributes |

### UT-EVL

| ID | Scenario |
|---|---|
| UT-EVL-011 | an offline run installs an async context manager only when none is set, so a case keeps its span tree |
| UT-EVL-012 | the declared result type says when an offline run may be asynchronous |
| UT-EVL-013 | internal: the test-case span processor stamps only a case's root span and is installed once per tracer provider |
| UT-EVL-014 | the error type of a thrown value is its class name, else its type name, and its text is kept |
| UT-EVL-015 | an offline run creates no spans of its own, one trace per case |
| UT-EVL-016 | results carry the label, explanation, metadata and the suite, run and case identity |
| UT-EVL-017 | run metadata is on every result |
| UT-EVL-018 | an async task is awaited and the run returns a promise |
| UT-EVL-019 | the run returns its result directly when the task and scorers are synchronous, or there is no case |
| UT-EVL-020 | invalid options are thrown synchronously, also for an async task |
| UT-EVL-021 | a scorer may return a number, a boolean, a result or a list of results; a number is named after the scorer |
| UT-EVL-022 | a scorer that throws or rejects gives an error result with its error type, and the case is an error |
| UT-EVL-023 | a failing task gives one error result per scorer, keeping each declaration, without calling the scorers, and the run continues |
| UT-EVL-024 | a task that starts no span gives results without trace context |
| UT-EVL-025 | spans and online results outside an offline run carry no test attributes |
| UT-EVL-026 | a declared scorer keeps the function, defaults the direction to maximize, and checks its declaration |
| UT-EVL-027 | a pass or fail label, else the passed flag, on a returned result is its verdict |
| UT-EVL-028 | a scorer's error result is named after its declaration, else the function, and keeps the declaration |
| UT-EVL-029 | a verdict label in any case is stored lowercase |
| UT-EVL-030 | a label that is not a verdict, with no rule, is stored as the label |
| UT-EVL-031 | a scorer's exception message stays local and is never sent |
| UT-EVL-032 | a result's judge trace id is sent |
| UT-EVL-033 | a scorer's spans are their own trace and not stamped, also inside an active span |
| UT-EVL-034 | sync and async scorers mix, and results keep the scorer order |
| UT-EVL-035 | a root started in a fresh context or under a remote parent is linked to the only running case; a root started in the task's context wins |
| UT-EVL-036 | with overlapping cases, a span that cannot be tied to one case is not stamped |
| UT-EVL-037 | a scorer's declared evaluator and judge context go on every result it returns, error results included |
| UT-EVL-038 | a returned result overrides the scorer declaration field by field |
| UT-EVL-039 | a scorer declaration applies only to its own results: no evaluator, its declared evaluator, else its function name |
| UT-EVL-040 | the run name and description go on results, not on the agent root span |
| UT-EVL-041 | evaluator names are trimmed; a blank one is unset |
| UT-EVL-042 | a scorer declaration rejects a non-string evaluator or judge field |

### UT-EXP

| ID | Scenario |
|---|---|
| UT-EXP-003 | the SigV4 exporters take the region from the option, else AWS_DEFAULT_REGION, else AWS_REGION, and fail without one |
| UT-EXP-004 | the SigV4 service is osis by default and can be set; the endpoint, service and region are exposed |
| UT-EXP-005 | the SigV4 exporters support shutdown and force flush |
| UT-EXP-006 | SigV4 export posts signed protobuf with the event name and hex ids intact |
| UT-EXP-007 | whole-number score fields are sent as doubles over protobuf and gRPC; other attributes and JSON exporters are left as is |
| UT-EXP-008 | the double re-encoding fails open: input it cannot parse is sent as serialized |
| UT-EXP-009 | gzip compresses the body, sets Content-Encoding and signs the compressed bytes |
| UT-EXP-010 | headers from the option, merged over the OTel headers env var, are sent and signed; reserved ones are ignored |
| UT-EXP-011 | an attempt is aborted after the timeout, by default the OTel timeout env var |
| UT-EXP-012 | retryable statuses and network errors are retried with backoff up to 3 attempts; other statuses are not |
| UT-EXP-013 | a valid Retry-After is waited for, capped at the maximum backoff; an invalid one is ignored |
| UT-EXP-014 | a failure that is not an Error, or a batch that serializes to nothing, is a failed export with an Error and nothing sent |
| UT-EXP-015 | signing works with either module form of the signing library |

### UT-REG

| ID | Scenario |
|---|---|
| UT-REG-018 | register returns a tracer provider that exports through the span exporter given |
| UT-REG-019 | a custom span or log exporter is used as given, with no endpoint, protocol or SigV4 derivation |
| UT-REG-020 | the service name is the option, else the project name, else OTEL_SERVICE_NAME, else OPENSEARCH_PROJECT, else unknown_service |
| UT-REG-021 | spans are batched by default and exported at once with batching off |
| UT-REG-022 | the default endpoint is localhost:4318 over HTTP and localhost:4317 over gRPC |
| UT-REG-023 | the base URL in code beats every OTel endpoint env var; a per-signal env var beats the general one |
| UT-REG-024 | over gRPC one URL is used as-is for both signals |
| UT-REG-025 | a grpc:// or grpcs:// scheme selects gRPC and is sent as http:// or https:// |
| UT-REG-026 | protocol: the option, then the per-signal env var, then the general one, then a gRPC scheme given in code |
| UT-REG-027 | an unknown protocol option is rejected; an unknown protocol env value warns and is ignored |
| UT-REG-028 | OTLP/HTTP is the default and sends protobuf; http/protobuf selects it |
| UT-REG-029 | SigV4 signs both signals, at their own URLs or at the base URL plus /v1/traces and /v1/logs |
| UT-REG-030 | compression and timeout reach the HTTP, gRPC and SigV4 exporters |
| UT-REG-031 | the logs pipeline is set up by default, over gRPC too, and with a custom span exporter when a logs destination is given |
| UT-REG-032 | a pipeline that is not set globally keeps the main logs pipeline and agent defaults |
| UT-REG-033 | without an SDK logs pipeline, evaluation results go to the global LoggerProvider |
| UT-REG-034 | evaluation results are exported through the log exporter with the service resource |
| UT-REG-035 | shutting down the tracer provider also shuts down the logs pipeline |
| UT-REG-036 | the logs pipeline becomes the global LoggerProvider when set globally, until shutdown |
| UT-REG-037 | register installs a context manager when none is set, so context follows awaits, and keeps one already set |
| UT-REG-038 | timeout: the option, then the per-signal env var, then the general one, then 10 seconds |
| UT-REG-039 | headers: the general env var, then the per-signal one, then code, merged per key; a blank key is skipped |

### UT-SCO

| ID | Scenario |
|---|---|
| UT-SCO-014 | an online result has no expected output unless it is passed in attributes |
| UT-SCO-015 | results use the SDK instrumentation scope; the evaluator name and version are attributes |
| UT-SCO-016 | every option maps to its standard or opensearch.* attribute |
| UT-SCO-017 | primitive extra attributes pass through and other values are dropped |
| UT-SCO-018 | a result can have a label without a value |
| UT-SCO-019 | without ids or an active span the result has no span context |
| UT-SCO-020 | a trace id and a span id parent the result to that stored span |
| UT-SCO-021 | an explicit level wins over the trace-level default |
| UT-SCO-022 | an invalid trace id is ignored, and the active span is not used instead |
| UT-SCO-023 | each call emits its own result |
| UT-SCO-024 | without a rule no verdict is recorded |
| UT-SCO-025 | an explicit pass or fail label is the verdict |
| UT-SCO-026 | a non-verdict label without a rule stays the label |
| UT-SCO-027 | a verdict label is stored trimmed and lower case |
| UT-SCO-028 | a threshold without a value records no verdict |
| UT-SCO-029 | the evaluator description is capped at 1024 characters |
| UT-SCO-030 | without the trace-only context processor, a trace-level result warns once that it loses its trace id |
| UT-SCO-031 | the judge system prompt stays on the judge span and never goes on a result |
| UT-SCO-032 | extra attributes can set the judge model and prompt keys; the explicit options win |

### UT-TRC

| ID | Scenario |
|---|---|
| UT-TRC-016 | the operation names are the GenAI semantic convention values |
| UT-TRC-017 | the traced function keeps its name and its this |
| UT-TRC-018 | a name option names the span; options alone give a wrapper to apply later |
| UT-TRC-019 | an operation prefixes the span name and sets the operation name; without one neither is set |
| UT-TRC-020 | a tool operation names the tool and records its arguments and result under the tool keys |
| UT-TRC-021 | the span kind can be set |
| UT-TRC-022 | an async function is traced with its resolved output |
| UT-TRC-023 | an error inside a generator, or one passed to its throw, sets the error status |
| UT-TRC-024 | a generator closed early ends the span with the values yielded so far |
| UT-TRC-025 | nested traced calls give parent and child spans |
| UT-TRC-026 | a function with no arguments or a null or undefined result is traced, with no output recorded |
| UT-TRC-027 | the block form traces a sync or async body and returns its result |
| UT-TRC-028 | output set inside the function wins over the return value; the block form records no return value |
| UT-TRC-029 | argument names are read from the function source, else keyed by position |
| UT-TRC-030 | enrich sets the model, provider, response id, finish reasons and request parameters |
| UT-TRC-031 | enrich sets the conversation and agent attributes |
| UT-TRC-032 | enrich records tool definitions, system instructions and messages |
| UT-TRC-033 | enrich passes extra attributes through |
| UT-TRC-034 | mark agent root without an active span does nothing |
| UT-TRC-035 | a context manager is installed when none is set, and tracing carries on when that is not possible |

### UT-PKG

| ID | Scenario |
|---|---|
| UT-PKG-001 | the SDK version is the package version and the instrumentation scope is the SDK's |
| UT-PKG-002 | the package entry point exports the public API |
| UT-PKG-003 | the examples' copies of a shared helper stay identical |

### UT-INT

| ID | Scenario |
|---|---|
| UT-INT-001 | internal helpers: reserved keys, hex ids, metadata key checks, truncation by code point, value serialization and span attribute reads |

### Added at the end of round 4

| ID | Scenario |
|---|---|
| UT-REG-040 | the service version is the option, else OTEL_SERVICE_VERSION |
| UT-SCO-033 | the level defaults to span with an evaluated span, else trace with a trace id alone, else session with a conversation id alone; an explicit level wins |

## Added in round 5 (retriever authentication, both SDKs)

| ID | Scenario |
|---|---|
| UT-RET-064 | static headers are sent on every request, in both query languages |
| UT-RET-065 | a headers function is called for every request, so a token can refresh |
| UT-RET-066 | an Authorization header cannot be combined with basic auth or SigV4 |
| UT-RET-067 | SigV4 signs the final headers, the custom ones included |
| UT-RET-068 | headers must be an object of strings, or a function returning one; client options cannot set headers |
| UT-RET-069 | the CA, client certificate and client key files are read at construction and reach the client |
| UT-RET-070 | an unreadable certificate file fails at construction, naming the option and path |
| UT-RET-071 | TLS options are checked: paths, certificate and key together, no custom CA with certificate checks off |
| UT-RET-072 | headers and certificate options cannot be combined with a given client |

## Added in round 6 (reads, filters and time ranges, both SDKs)

| ID | Scenario |
|---|---|
| UT-RET-073 | get trace returns the whole trace, earliest first, or nothing for an unknown trace |
| UT-RET-074 | get session returns the whole traces of a session, by the current and the older attribute, or nothing; no fallback to a trace id |
| UT-RET-075 | list spans returns the matching spans earliest first, up to the limit; a filter on an unmapped field matches nothing |
| UT-RET-076 | span reads bound each span by its own time field (start or end), the from time inclusive and the to time exclusive, at nanosecond edges |
| UT-RET-077 | the from time must be before the to time, both valid times, and the time field start time or end time |
| UT-RET-078 | list reads default to the last 15 minutes; reads by id have no default window |
| UT-RET-079 | find evaluated trace ids bounds the result time (@timestamp) |
| UT-RET-080 | the deprecated get traces still returns what it did, with a warning once |
| UT-RET-081 | since is a deprecated alias of the from time, warned once, cannot be combined with it, and like it must be before the to time |
| UT-RET-082 | with a time range, trace and session reads match a trace by its start (or end) and return it whole |
| UT-RET-083 | span filters: trace, span, parent and root, name and operation; span reads have no session filter |
| UT-RET-084 | span filters: error status, minimum and maximum duration, service, agent, agent version, model, environment and user |
| UT-RET-085 | span filters: attribute equality on strings, numbers and booleans, and leaving out test runs |
| UT-RET-086 | list spans sorts by start or end time, ascending or descending, ties by trace and span id |
| UT-RET-087 | filters are checked: strings, booleans, durations, attributes, sort, and a PPL filter outside PPL |
| UT-RET-088 | list traces returns whole traces with a span matching every filter in the window, newest first by default, without offline runs, up to the limits |
| UT-RET-089 | a trace with a matching span in the window is returned whole, also when other spans lie outside it |
| UT-RET-090 | list sessions returns the sessions of the candidate traces, each with its traces, up to the limits |
| UT-RET-091 | a PPL filter drops a leading where and rejects another command |

## Added in round 7 (propagated attributes, both SDKs)

| ID | Scenario |
|---|---|
| UT-PRP-001 | every span started inside propagate attributes gets the session, user, version and metadata, also spans of other tracers |
| UT-PRP-002 | nested scopes: the inner call overrides the keys it sets; spans outside get nothing |
| UT-PRP-003 | the scope follows across await, and the call returns what the function returns |
| UT-PRP-004 | invalid values and SDK keys in metadata are dropped with a warning once per key and reason; the call never throws for them |
| UT-PRP-005 | baggage set directly is stamped only for the keys the opted-in baggage key predicate accepts |
| UT-PRP-006 | with as-baggage on, the attributes cross services in the W3C baggage header, to a service that accepts the keys |

## Added in round 8 (instrumentation logs, setup errors and repeated register, both SDKs)

| ID | Scenario |
|---|---|
| UT-EVL-043 | evaluate on a tracer provider that cannot take span processors warns once per process, with the shared text, that agent spans are not stamped |
| UT-REG-041 | a second global register keeps the logs pipeline of the first; a register after the globals are reset replaces it |
| UT-REG-042 | a second global register replaces nothing, warns once with the shared text and returns the first provider; a non-global register still builds its own pipeline; a register that did not become the global is not a first setup |

## Added in round 9 (fixes of earlier findings, both SDKs)

| ID | Scenario |
|---|---|
| UT-TRC-036 | a function without a name, or an empty name option, gives the entity name "anonymous" |
| UT-REG-043 | a non-global pipeline next to another builds no logs pipeline of its own and warns once when given its own log destination; results stay on the main pipeline |
| UT-EVL-044 | evaluate with invalid options throws at the call, before any task runs, for a sync and an async task alike |
| UT-AUTO-014 | concurrent first register calls load one instrumentation instance: the first wins, with no warning |

## Added in round 10 (standard instrumentation env vars, both SDKs)

| ID | Scenario |
|---|---|
| UT-AUTO-015 | the standard disabled/enabled instrumentation env vars are honored: names without the package prefix, comma-separated; disabled wins over enabled, the enabled list is an allowlist, an explicit option wins over both |

## Added in round 11 (review fixes, both SDKs)

| ID | Scenario |
|---|---|
| UT-REG-044 | a second global register with invalid options throws, as a first one does |
| UT-REG-045 | after the first setup is shut down, the next register is a first one: a new provider that becomes the global, without a warning |
| UT-RET-092 | a credential chain failure other than finding no credentials (an expired SSO token, AccessDenied, an IMDS timeout) keeps its own message |
| UT-RET-093 | a PPL filter honors escaped and doubled quotes, so a pipe after an escaped quote is still rejected; an unterminated quote is rejected |
| UT-PRP-007 | by default propagated attributes stay in-process (no baggage header), and incoming baggage cannot set user, session or version attributes |
| UT-PRP-008 | a key a span already has when it starts keeps its value, against propagated attributes and accepted baggage |
| UT-RET-097 | with a to time, roots are ordered by their newest span in the range in both languages |
| UT-RET-098 | retriever SigV4 takes the region of the profile in the AWS shared config file when no option or env var sets one |
| UT-EXP-016 | export headers that differ only in case are one header: the later source wins, sent and signed once |
| UT-EXP-017 | the SigV4 exporters fall back to the region of the profile in the AWS shared config file, after the env vars (profile AWS_DEFAULT_PROFILE, else AWS_PROFILE; a leading ~/ in AWS_CONFIG_FILE; comments at line start or after whitespace), with the same error otherwise |
| UT-SCO-034 | score trace ids are 1 to 32 hex digits and span ids 1 to 16, an optional 0x prefix stripped; invalid ids warn once each |

## Added in round 12 (both SDKs)

| ID | Scenario |
|---|---|
| UT-PRP-009 | propagate attributes on a generator function stamps the spans its body starts at every step; the consumer between items is outside the scope |

## Added in round 13 (re-review fixes, both SDKs)

| ID | Scenario |
|---|---|
| UT-DOC-001 | each documented helper carries its own doc comment |
| UT-PRP-010 | a generator scoped by propagate attributes is a real generator of the same kind, and each step keeps the consumer's active span as the parent |
| UT-PRP-011 | a scoped generator's body keeps its context across yields: the consumer's active span at the first step stays the parent at later steps, and as-baggage holds at every step |
| UT-RET-106 | a trace that comes back on another page of a paged aggregate is read once |

## Added in round 14 (cursor-paged list reads, both SDKs)

Removed in round 14 (the span walk they tested is gone): UT-RET-094, UT-RET-095, UT-RET-096, UT-RET-099, UT-RET-100, UT-RET-101, UT-RET-102, UT-RET-103, UT-RET-104, UT-RET-105, UT-RET-107.

| ID | Scenario |
|---|---|
| UT-RET-108 | paging through more traces than a page returns each trace once, in order, PPL as DSL, in all four sort orders, ties at the same millisecond by trace id (also many traces in one millisecond), also when PPL caps rows per query; PPL keys at the millisecond also when the engine aggregates below it |
| UT-RET-109 | a cursor works only with the query it came from; a malformed cursor or invalid dates are clear errors; the cursor format; the default window [now - 15 minutes, now) of the first page is frozen into the cursor |
| UT-RET-110 | with filters, traces are selected and ordered by their matching spans in the window, and returned whole |
| UT-RET-111 | page traces counts the spans of the page's traces and fits them in result order within max spans; the first that does not fit ends the page and the next page reads it with a fresh budget; a first trace over the budget is read alone, truncated, and the next page moves past it |
| UT-RET-112 | list traces is the first page with max traces as its size; list sessions is the first page of sessions |
| UT-RET-113 | page sessions pages over sessions by their key, ties by session id, each with its traces ordered by their normalized start time; a trace with several session values belongs to its earliest span's session; sessions fit in result order by their traces' span counts (full pages), and the first that does not fit ends the page; a first one over the budget keeps its traces in start order while they fit, then the next one with what is left of the budget, truncated |
| UT-RET-114 | offline runs are left out at the trace level and the page is still full |
| UT-RET-115 | DSL fails clearly when the window holds more matching traces than one aggregation reads; PPL pages any number |
| UT-RET-116 | a DSL page over an index pattern that matches nothing is empty |
| UT-RET-117 | a session page over more matching traces than it places throws, in both languages, with the session message (no PPL hint) |
| UT-RET-118 | a trace without a value of the sort field has no key and is left out, in both languages |
| UT-RET-119 | the query hash of a cursor does not depend on the order of filter values or attribute names |
| UT-RET-120 | pages are full when the budget allows; the page is one read sorted by trace id, so spans arriving after the count cut only the trace read last by id (returned truncated), and the page ends before the first trace or session the overflow left unread (a first one is read alone); get trace is truncated only when the trace itself is over its budget |
| UT-RET-121 | traces and sessions gone since they were found (before or after the count) are skipped and the walk goes on, also a first trace over the budget and a trace the overflow left unread; a count answered without aggregations finds no spans |
| UT-RET-122 | more than 1000 trace ids are read in requests of 1000, one at a time, and a read whose budget is filled reads no more (also list root spans, within one budget); PPL with an unmapped startTime reads and counts nothing |
| UT-RET-123 | get session, and a first session over the budget, fit their traces by start time (to the millisecond in both languages, ties by trace id) by span count: the first that does not fit gets what is left of the budget, truncated; the read of the fitted traces is limited to their count, and when spans arriving after it cut that read, the traces are kept up to the first unread one by start (the cut one truncated) and no more is read; an overflow inside the first fitted session re-reads it that way; a session over max traces is truncated; get session is undefined when none of its traces has spans |

## Added in round 15 (review fixes, both SDKs)

| ID | Scenario |
|---|---|
| UT-RET-124 | a PPL filter whose parentheses do not balance outside quotes is rejected, so it cannot close the SDK's wrapper; a parenthesis inside quotes is allowed |
| UT-RET-125 | a backtick in an attribute name is dropped from the PPL field name, so it cannot end the name; a blank attribute name is rejected |
| UT-RET-126 | PPL reads name each index or pattern of the configured index list in backticks |
| UT-RET-127 | a trace page whose candidates are all gone before the read is empty but still has a cursor past them when there are more candidates, so paging goes on; a session page skips gone sessions and walks on to the next one |
| UT-RET-128 | a DSL session lookup answered without aggregations finds no session ids |
| UT-RET-129 | a float filter value is a plain decimal PPL literal with a point (no exponent, which PPL does not parse); an integer stays an integer |

## Added in round 16 (example smoke tests, both SDKs)

Each example runs as its users run it, in its own install, against fake services on localhost:
an OTLP receiver, a scripted model (Amazon Bedrock, OpenAI and Anthropic APIs) and an
OpenSearch stand-in. Nothing leaves the machine and no model is called. The tests run in the
`Examples` CI workflow, one example folder per job; elsewhere they are skipped.

| ID | Scenario |
|---|---|
| UT-EXM-001 | every example folder is in the example smoke matrix, and the smoke test has a case for each |
| UT-EXM-002 | basics: each SDK basics script runs to completion and sends its spans and evaluation results |
| UT-EXM-003 | tracing/strands: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-004 | tracing/langgraph: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-005 | tracing/openai-agents: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-006 | tracing/bedrock: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-007 | tracing/openai: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-008 | tracing/anthropic: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-009 | tracing/crewai: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-010 | tracing/llamaindex: the travel assistant answers from the fake model and sends an invoke_agent root span with chat and execute_tool spans for get_weather and find_events |
| UT-EXM-011 | evals/native: the offline runs send a result per case and scorer, linked to the agent traces; online scoring reads the traffic traces back and scores each once |
| UT-EXM-012 | evals/deepeval: the DeepEval judges score every case of the shared suite and the results are sent, linked to the agent traces |
| UT-EXM-013 | evals/ragas: the Ragas metrics score every case of the shared suite and the results are sent, linked to the agent traces |
| UT-EXM-014 | evals/mlflow: the MLflow judges score every case of the shared suite and the results are sent, linked to the agent traces |
| UT-EXM-015 | evals/pytest: the test session passes and sends one benchmark run with a result per case and check |
| UT-EXM-016 | end-to-end/strands-observability-agent: the agent answers with its tools, the offline suites send their results and the online evaluation scores the sampled traces |
| UT-EXM-017 | github-action: the action script runs the sample suite, writes its summary and run id, and exits 1 when a regression gate fails |

## Added in round 17 (result timestamps and per-score errors, both SDKs)

| ID | Scenario |
|---|---|
| UT-SCO-035 | score() takes an optional result timestamp (a datetime or Date; a naive datetime is UTC) as the event's time, the observed time staying the export time; without it the time is now; a value of another type raises |
| UT-BEN-057 | Benchmark.log() and the case handle's log() take an optional result timestamp, set on every result of the call (default now); a value of another type raises before anything is sent |
| UT-BEN-058 | an EvalScore with an error type is sent as an evaluator error result (error.type, no value or label, the explanation kept) while the other scores of the case keep their values, and the case status is error, in evaluate() and in Benchmark.log() |

## Added in round 18 (unsupported OTLP protocol env values, both SDKs)

An unsupported protocol passed in code is rejected (UT-REG-005, UT-REG-027). The same value in
an env var is ignored with one warning, as the OpenTelemetry spec asks of an invalid enum value.

| ID | Scenario |
|---|---|
| UT-REG-046 | http/json in OTEL_EXPORTER_OTLP_PROTOCOL is ignored with one warning and both signals export over http/protobuf |
| UT-REG-047 | an unknown value in a protocol env var is ignored with one warning and the signal falls back to http/protobuf |
| UT-REG-048 | the per-signal protocol env var overrides the general one; an unsupported per-signal value is ignored with one warning and the general one applies |

## Added in round 19 (AGENTS.md usage guide, both SDKs)

| ID | Scenario |
|---|---|
| UT-DOC-002 | the AGENTS.md usage guide uses only the public API: each function, class, method and option on the test's list is exported with that parameter and named in the guide, and every SDK call in the guide is on the list and passes only parameters the SDK takes |

## Added in round 20 (review fixes of the examples refresh, both SDKs)

| ID | Scenario |
|---|---|
| UT-BEN-059 | an evaluator error result keeps the score's explanation: a score's own error type, the log call's error type (which wins over the score's) and a score an evaluate() scorer returns |
| UT-BEN-060 | a blank, whitespace-only or non-string error type, of a score or of the log call, is rejected: Benchmark.log() throws before anything is sent; a score an evaluate() scorer returns is checked like a logged one, so the scorer gets an invalid-result error result (TypeError) |
| UT-BEN-061 | Benchmark cases returns the per-case results logged so far, in log order, as a new list (the TestCaseResult shape of evaluate()), before and after close(), which still returns the summary only |
| UT-EXM-018 | github-action: the runner accepts a suite that returns a Benchmark (closing it), or a list mixing one with evaluate() results; counts its cases by their status, explicit statuses included; exits 1 when a case errored, and 2 for a Benchmark without cases |

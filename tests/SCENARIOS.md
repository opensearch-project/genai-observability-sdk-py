# Unit test scenarios

Public-API behaviors covered by the unit tests. Every scenario exists in both SDKs (TypeScript
and Python), with its id in the test name. `scripts/check-scenarios.mjs` fails CI when an id
listed here has no test, or a test names an id that is not listed.

## Retriever (`OpenSearchTraceRetriever`)

| ID | Scenario |
|---|---|
| UT-RET-001 | SigV4 signs every request with the region, service and credentials given |
| UT-RET-002 | SigV4 shorthand signs with the default credential chain, in AWS_DEFAULT_REGION, else AWS_REGION |
| UT-RET-003 | the SigV4 service is aoss for a *.aoss.amazonaws.com host, else es |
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
| UT-AUTO-002 | an instrumentor whose library is not installed is skipped quietly |
| UT-AUTO-003 | a library at an unsupported version warns, naming the library and version |
| UT-AUTO-004 | an instrumentation that is already active is not enabled again |
| UT-AUTO-005 | with no instrumentor installed one warning is logged |
| UT-AUTO-006 | an instrumentor that fails is skipped |

### UT-BEN

| ID | Scenario |
|---|---|
| UT-BEN-012 | an empty run id is rejected |
| UT-BEN-013 | a trace id and a span id are given together |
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
| UT-REG-005 | http/json is rejected |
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
| UT-RET-032 | span ids and times are also read from snake_case fields |
| UT-RET-033 | GenAI messages are parsed from their text parts |
| UT-RET-034 | messages in span events win over span attributes |
| UT-RET-035 | the request timeout must be greater than 0 |
| UT-RET-036 | retries cannot be negative |
| UT-RET-037 | retry on timeout must be a boolean |
| UT-RET-038 | a conversation is found by the attribute older SDK versions wrote |
| UT-RET-039 | PPL values are quoted so ids and names cannot change the query |
| UT-RET-040 | an unknown auth value or SigV4 service is rejected |
| UT-RET-041 | an index without span ids or start times has no spans |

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

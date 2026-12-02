# Integration test scenarios

End-to-end flows against the docker compose stack (OTel Collector, Data Prepper, OpenSearch).
Every scenario exists in both SDKs (TypeScript and Python), with its id in the test name.
`scripts/check-scenarios.mjs` fails CI when an id listed here has no test, or a test names an
id that is not listed.

## Retrieval

| ID | Scenario |
|---|---|
| IT-RET-001 | dsl and ppl read the same records |
| IT-RET-002 | listRootSpans lists the agent roots newest first, with messages, agent and tokens, not a judge's chat span |
| IT-RET-003 | a marked agent span behind an HTTP root is the trace's root |
| IT-RET-005 | agentName filters on the server, one name or several |
| IT-RET-006 | offline runs are left out by default and listed with excludeTestRuns false |
| IT-RET-007 | maxResults applies after the filters |
| IT-RET-008 | since filters by start time |
| IT-RET-009 | getTraces returns every span of a conversation, grouped by trace in order |
| IT-RET-010 | getTraces reports truncation by maxSpans and maxTraces |
| IT-RET-011 | findEvaluatedTraceIds finds the traces a job already scored |
| IT-RET-012 | a missing evaluation index means nothing was evaluated |
| IT-RET-013 | with plugins.query.size_limit lowered, PPL pages past the cap and reads what DSL reads, spans in one millisecond included |
| IT-RET-014 | the caller limits cap paged reads in both languages, and are validated |
| IT-RET-015 | a cluster without PPL fails with the shared message, and DSL still works there |
| IT-RET-016 | retryOnTimeout false fails at the first timeout and retries a dropped connection; true retries the timeout |
| IT-RET-017 | a client passed as is reads with DSL and PPL |
| IT-RET-018 | messages are read from span events |
| IT-RET-019 | a trace is listed by its parentless agent root, also when a marked span started earlier |

## SigV4

| ID | Scenario |
|---|---|
| IT-SIG-001 | register({ sigv4 }) signs every trace and log export, and they reach OpenSearch |
| IT-SIG-002 | the retriever's SigV4 shorthand signs DSL and PPL reads for es with the default chain |
| IT-SIG-003 | the retriever signs for aoss with an explicit region, service and credentials |
| IT-SIG-004 | a read signed with other credentials is rejected |

## Evaluations

| ID | Scenario |
|---|---|
| IT-EVL-001 | evaluate() stamps test.* and cicd.* on the agent root span of each case |
| IT-EVL-002 | evaluate() sends one result per scorer, parented to the root span, with the verdict as label |
| IT-EVL-003 | a no-verdict score is stored without a label; a judge's context goes along |
| IT-EVL-004 | Benchmark.case stamps the root span and log() parents its results to it |
| IT-EVL-005 | the case handle's log() parents the result to the root span the handle names |
| IT-EVL-006 | score() sends a trace-level online result without test.* attributes |
| IT-EVL-007 | the local summary of a run is error > fail > pass > scored |

## Export and tracing

| ID | Scenario |
|---|---|
| IT-OTLP-001 | OTLP/gRPC export of spans and evaluation results lands in OpenSearch |
| IT-TRC-001 | an agent with nested tool and LLM spans is one trace with parent links and a marked root |
| IT-EXP-001 | the SigV4 OTLP exporter retries a 503, then a 429 after its Retry-After, and succeeds |
| IT-AUTO-001 | auto-instrumentation turns an OpenAI call into a chat span under the agent span |
| IT-CI-001 | CI pipeline attributes (GitHub, GitLab, Jenkins) are on the agent root spans and on the results |

<!-- Added by the Python SDK, round 3 (2026-12-02): for the TypeScript SDK to implement. -->

## Added in round 3 (to implement in TypeScript)

Integration scenarios the Python SDK tested without an id. Same rules as above.

### IT-AUTO

| ID | Scenario |
|---|---|
| IT-AUTO-002 | a second register() does not enable an instrumentation that is already active |
| IT-AUTO-003 | discovery activates a working instrumentor and skips a missing library, an unsupported version, a failing load, constructor or instrument call, and one that does not activate |
| IT-AUTO-004 | auto-instrumentation with nothing to instrument still traces |

### IT-CFG

| ID | Scenario |
|---|---|
| IT-CFG-001 | register rejects a base URL with a signal path, a lone signal URL, invalid SigV4 options, an unknown compression or protocol, a protocol that contradicts the URL scheme, and SigV4 over gRPC |
| IT-CFG-002 | an OTLP base URL environment variable that ends in a signal path is rejected |
| IT-CFG-003 | SigV4 export without a region or without credentials fails at setup |
| IT-CFG-004 | a custom span exporter without a logs destination warns |
| IT-CFG-005 | a LoggerProvider the application set globally is kept |
| IT-CFG-006 | the retriever rejects an unknown query language, a timeout of 0, negative retries and client options it sets itself |
| IT-CFG-007 | client options, timeout, retries, basic auth and TLS verification reach the client the retriever builds, and reads work |
| IT-CFG-008 | a missing optional OpenSearch client package is explained |
| IT-CFG-009 | an invalid scorer declaration (direction, evaluator type, non-numeric threshold) is rejected |
| IT-CFG-010 | Benchmark rejects an empty run id, a trace id without a span id, an unknown status, an empty case id, and use after close |

### IT-EDGE

| ID | Scenario |
|---|---|
| IT-EDGE-001 | failing sync, async and streaming agents store an error status; dynamic span names, truncated long values, skipped unserializable values; enrich and mark root outside a span do nothing |
| IT-EDGE-002 | online scores at span, trace and session level, with every judge field, a non-verdict label, a conflicting rule, invalid ids and an error result, are stored as documented |
| IT-EDGE-003 | an offline run with every scorer return type: unusable results become error results, results of other evaluators with a shared name are kept apart, an unused declaration warns |
| IT-EDGE-004 | Benchmark log evaluator defaults that reach no score and invalid trace ids warn; results are still stored |
| IT-EDGE-005 | an offline run without a tracer provider still returns local results |

### IT-EVL

| ID | Scenario |
|---|---|
| IT-EVL-008 | results carry the suite, run name, CI and run metadata, and go to the evaluation index only, never the logs index |
| IT-EVL-009 | a Benchmark log inside a case is parented to its root; an error result outside a case has no trace context |
| IT-EVL-010 | an inline online score is parented to the evaluated span with its judge fields; a conversation-level score carries the conversation id |
| IT-EVL-011 | a minimize rule fails a value above its threshold |

### IT-EXP

| ID | Scenario |
|---|---|
| IT-EXP-002 | the plain OTLP exporter retries a 503 or a 429, and the span lands |
| IT-EXP-003 | an export answered with a 400 is not retried |

### IT-RET

| ID | Scenario |
|---|---|
| IT-RET-020 | a span index without the root marker or test run ids lists its parentless agent operations |
| IT-RET-021 | an agent name filter on an index without agent names matches nothing |
| IT-RET-022 | a service filter on a custom span index |
| IT-RET-023 | a conversation lookup on a custom span index |
| IT-RET-024 | an evaluator or evaluation name filter on results without those fields matches nothing |
| IT-RET-025 | an index without GenAI fields has no roots and no traces, in both languages |
| IT-RET-026 | offline runs in a service are not listed as its traffic, and are listed on request |
| IT-RET-027 | the logs index has no agent roots, traces or evaluated spans, in both languages |
| IT-RET-028 | a tiny request timeout times out |
| IT-RET-029 | snake_case span ids and times are read, in both languages |
| IT-RET-030 | a conversation is found by the attribute older SDK versions wrote, in both languages |
| IT-RET-031 | getting traces by a trace id returns that trace |
| IT-RET-032 | an unknown conversation or trace id returns nothing |
| IT-RET-033 | a service filter that matches nothing returns no roots |

### IT-RUN

| ID | Scenario |
|---|---|
| IT-RUN-001 | two runs with the same run id report into one run |
| IT-RUN-002 | a server span with a remote parent inside a case is the case root and parents its results |
| IT-RUN-003 | a run description is capped at 1024 characters and a blank run name is left out |
| IT-RUN-004 | a tracer provider the application built gets the case stamping |

### IT-SIG

| ID | Scenario |
|---|---|
| IT-SIG-005 | signed span and log exporters passed to register sign every export |
| IT-SIG-006 | an export signed with another secret is rejected |
| IT-SIG-007 | an unsigned export is rejected by the signing endpoint |
| IT-SIG-008 | the retriever signs DSL and PPL reads with the client library's own SigV4 signer |
| IT-SIG-009 | an unsigned read is rejected by the signing endpoint |

### IT-TRC

| ID | Scenario |
|---|---|
| IT-TRC-002 | enrich fields, service version and a failed tool's error status are stored on the spans |

### IT-TRN

| ID | Scenario |
|---|---|
| IT-TRN-001 | OTLP/HTTP export from code and from environment variables (base URL, per-signal URLs, headers, gzip, batched or not, custom exporters) delivers spans and results |
| IT-TRN-002 | the service name comes from OTEL_SERVICE_NAME |
| IT-TRN-003 | the project name is an alias of the service name |
| IT-TRN-004 | a provider that is not set globally exports its own spans |
| IT-TRN-005 | with logs turned off only spans are exported |

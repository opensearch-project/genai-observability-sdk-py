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
| IT-AUTO-002 | a second setup does not enable an instrumentation that is already active |
| IT-AUTO-003 | auto-instrumentation skips a missing library with a debug message, and logs an error for one that fails to load |
| IT-AUTO-004 | auto-instrumentation with nothing to instrument still traces |

### IT-CFG

| ID | Scenario |
|---|---|
| IT-CFG-001 | register rejects a base URL with a signal path, a lone signal URL, invalid SigV4 options, an unknown compression or protocol, a protocol that contradicts the URL scheme, and SigV4 over gRPC |
| IT-CFG-002 | an OTLP base URL environment variable that ends in a signal path is rejected |
| IT-CFG-003 | SigV4 export without a region fails at setup; without credentials it fails before anything is sent, with a clear error |
| IT-CFG-004 | a custom span exporter without a logs destination warns |
| IT-CFG-005 | a LoggerProvider the application set globally is kept |
| IT-CFG-006 | the retriever rejects an unknown query language, a timeout of 0, negative retries and client options it sets itself |
| IT-CFG-007 | client options, timeout, retries, basic auth and TLS verification reach the client the retriever builds, and reads work |
| IT-CFG-008 | a missing optional OpenSearch client package is explained |
| IT-CFG-009 | an invalid scorer declaration (direction, evaluator type, non-numeric threshold) is rejected |
| IT-CFG-010 | Benchmark rejects an empty run id, a span id without a trace id, an unknown status, a blank error type (of the log call or of a score), an empty case id, and use after close |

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
| IT-RET-029 | a document's snake_case span ids and times are not read, in both languages |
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

## Added in round 4 (to implement in Python)

TypeScript integration scenarios without an id until now. Same rules as above.

### IT-AUTO

| ID | Scenario |
|---|---|
| IT-AUTO-005 | an instrumentation the application set up first keeps its patch: each LLM call is traced once, by the application's pipeline, and the SDK never unwraps it |
| IT-AUTO-006 | an LLM client already patched by the application warns once, naming the option that turns the SDK's instrumentation off |
| IT-AUTO-007 | after the first provider is shut down and the globals are reset, a new register takes over the instrumentations, and turning on the AWS SDK instrumentation traces Bedrock calls under the agent |
| IT-AUTO-008 | a non-global pipeline with auto-instrumentation that registers first instruments with its own provider; a later one leaves the instrumentations on the live pipeline |
| IT-AUTO-009 | each auto-instrumentation setting turns on the documented instrumentations: OpenAI by default, the AWS SDK on request, none when off |
| IT-AUTO-010 | an instrumentation that failed to load logs one error per process, also when loaded again or by two setups at once |
| IT-AUTO-011 | an installed instrumentation with a missing dependency is skipped with a debug message, like one that is not installed |

### IT-CFG

| ID | Scenario |
|---|---|
| IT-CFG-011 | a Benchmark log rejects invalid scores and evaluator defaults before anything is sent |
| IT-CFG-012 | an online score with a span id but no trace id is stored without trace context, with a warning |
| IT-CFG-013 | a run name that is not a string is rejected before the run starts |
| IT-CFG-014 | the SigV4 exporter takes its region from the option, else AWS_DEFAULT_REGION, else AWS_REGION, and fails without one |

### IT-CI

| ID | Scenario |
|---|---|
| IT-CI-002 | an unknown CI pipeline override key is ignored with a warning |

### IT-EDGE

| ID | Scenario |
|---|---|
| IT-EDGE-006 | a hex id is read with or without a 0x prefix |

### IT-EVL

| ID | Scenario |
|---|---|
| IT-EVL-012 | a Benchmark case stamps a synchronous agent and a failing one; the failing case's error result is parented to its root |
| IT-EVL-013 | within a case, a fail of a score name is not replaced by a later pass, and the failing value is kept |
| IT-EVL-014 | the results of an anonymous scorer are named score |
| IT-EVL-015 | an unused declaration warning names the evaluator it belongs to, and each one is given once per process |
| IT-EVL-016 | a task that throws a value that is not an error records its type; Benchmark log ids that are not hex give no trace context |
| IT-EVL-017 | a FAIL label, a boolean and a minimize rule are verdicts in an offline run |
| IT-EVL-018 | run and case metadata keep scalar values only; a reserved key warns once and does not replace the SDK attribute |
| IT-EVL-019 | a task that throws gets an error result for every scorer, without a value |
| IT-EVL-020 | expected outputs of any type are recorded as JSON or text, capped at 8192 characters with a truncation flag |
| IT-EVL-021 | an offline result carries the agent name and version of the evaluated span |
| IT-EVL-022 | an inline score under a remote parent span, or in a span that names no agent, is parented to that span and carries the configured default agent |
| IT-EVL-023 | a trace-level result sent through a logger provider without the trace-only context processor warns once that it lost its trace id |

### IT-EXP

| ID | Scenario |
|---|---|
| IT-EXP-004 | the SigV4 exporter gives up after three attempts on a retryable status |
| IT-EXP-005 | the SigV4 exporter does not retry a 4xx; a 413 warns about the batch size |
| IT-EXP-006 | the SigV4 exporter retries network errors and timeouts, then fails |
| IT-EXP-007 | an OTLP protobuf log exporter is made to send whole-number scores as doubles, once; other exporters are left alone |
| IT-EXP-008 | the whole-number-as-double rewrite rejects malformed protobuf, and a batch it cannot rewrite is sent as is |
| IT-EXP-009 | the SigV4 log exporter retries a 503 and the result lands, a whole-number score stored as a number |

### IT-RET

| ID | Scenario |
|---|---|
| IT-RET-034 | a service filter on an index that maps no service name matches nothing; blank service names are no filter |
| IT-RET-035 | a request for no results or for no trace ids is answered without a query |
| IT-RET-036 | messages are read from the shapes instrumentations write: one object, plain content, parts without text, null items |
| IT-RET-037 | PPL remembers the fields an index maps and checks unmapped ones again after a minute |

### IT-RUN

| ID | Scenario |
|---|---|
| IT-RUN-005 | overlapping runs stamp their own cases apart |
| IT-RUN-006 | a tracer provider the application built with the case stamping processor is used as is |
| IT-RUN-007 | a root span started in the case's own context replaces one attached from outside it as the only running case |
| IT-RUN-008 | the agent's own name on the case root wins over the declared one; the declared version fills in |

### IT-SIG

| ID | Scenario |
|---|---|
| IT-SIG-010 | the SigV4 span exporter signs gzipped bodies with headers from the environment and from code, and the span lands |
| IT-SIG-011 | the SigV4 service is inferred from the host: aoss or es |
| IT-SIG-012 | register with sigv4 true signs in the region of the selected profile in the AWS shared config file; a second register checks its sigv4 options |

### IT-TRC

| ID | Scenario |
|---|---|
| IT-TRC-003 | a traced plain function records its name, its input by parameter name and its output, without GenAI attributes |
| IT-TRC-004 | a traced generator, sync or async, records what it yielded, also when it is closed early |
| IT-TRC-005 | a span opened around a block records its name, operation and kind, and the block gets the span |
| IT-TRC-006 | argument names are read from the function source; a value whose source cannot be read has none |

### IT-TRN

| ID | Scenario |
|---|---|
| IT-TRN-006 | per-signal environment variables send traces over gRPC and logs over HTTP; invalid values warn and are ignored |
| IT-TRN-007 | a gRPC endpoint in code wins over an HTTP protocol from the environment |
| IT-TRN-008 | the results resource carries the service name and version |
| IT-TRN-009 | with nothing configured, export goes to the OTel default endpoints |

## Added in round 5 (retriever authentication, both SDKs)

Against the security-enabled OpenSearch (`opensearch-secure`), over real TLS, in both query languages.

| ID | Scenario |
|---|---|
| IT-AUTH-001 | basic auth with a private CA reads |
| IT-AUTH-002 | a JWT in static headers reads |
| IT-AUTH-003 | a headers function refreshes the JWT for every request |
| IT-AUTH-004 | a client certificate (mTLS) reads with no other credentials |
| IT-AUTH-005 | a missing or expired JWT is rejected with 401 |
| IT-AUTH-006 | a server certificate from another CA fails TLS verification |

## Added in round 6 (reads, filters and time ranges, both SDKs)

| ID | Scenario |
|---|---|
| IT-RET-038 | get session, get trace, list spans, list traces and list sessions read the agent runs, in both languages; unknown ids return nothing |
| IT-RET-039 | with plugins.query.size_limit lowered, get trace, list spans and list traces read the same in both languages; span bounds cut at the millisecond, list reads return traces whole |
| IT-RET-040 | DSL and PPL agree on get session, list spans, list traces and list sessions |
| IT-RET-041 | find evaluated trace ids counts only results in the time range, in both languages |
| IT-RET-042 | time ranges, ids and limits of the reads are checked before any request; the deprecated since still works |
| IT-RET-043 | id, root, name and operation filters on real span documents, in both languages |
| IT-RET-044 | error, duration, agent, version, model, environment, user and attribute filters on real span documents, in both languages |
| IT-RET-045 | sort, and trace reads: a trace with one span matching every filter is returned whole |
| IT-RET-046 | a PPL filter is ANDed with the other filters in PPL, and rejected in DSL |

## Added in round 7 (propagated attributes, both SDKs)

| ID | Scenario |
|---|---|
| IT-PRP-001 | after propagate attributes, every span of a session (agent, tool and LLM) carries the session, user, version and metadata in OpenSearch, and get session returns its traces |
| IT-PRP-002 | with as-baggage on, a downstream service that opts in to the keys stamps its spans from the W3C baggage header, and list traces finds them by service and session |

## Added in round 8 (instrumentation logs, setup errors and repeated register, both SDKs)

| ID | Scenario |
|---|---|
| IT-EVL-024 | evaluate and Benchmark.case on a global tracer provider without a way to add span processors warn once per process, with the shared text |
| IT-CFG-015 | a second global register keeps the first setup (no new exporters, instrumentations or defaults), warns once and returns the first provider; after the globals are reset, register starts over |

## Added in round 9 (fixes of earlier findings, both SDKs)

| ID | Scenario |
|---|---|
| IT-CFG-016 | a non-global pipeline next to the main one sends its evaluation results to the main logs pipeline and warns once that its own log destination is not used |
| IT-TRC-007 | a function without a name is traced as "anonymous" in OpenSearch |
| IT-EVL-025 | evaluate with invalid options throws at the call, before any task runs, also for an async task |

## Added in round 10 (standard instrumentation env vars, both SDKs)

| ID | Scenario |
|---|---|
| IT-AUTO-012 | the standard disabled/enabled instrumentation env vars are honored, and an explicit option wins over them |

## Added in round 11 (review fixes, both SDKs)

| ID | Scenario |
|---|---|
| IT-RET-047 | a window with more matching traces than DSL aggregates in one request: PPL pages it newest first, DSL throws a clear error |
| IT-RET-048 | a trace over the remaining span budget moves to the next page; a first trace over the whole budget is returned truncated |
| IT-RET-049 | list sessions finds the newest session when every span carries the session id |
| IT-RET-050 | with a to time, roots are ordered by their newest span in the range, in both languages |


## Added in round 13 (re-review fixes, both SDKs)

| ID | Scenario |
|---|---|
| IT-PRP-003 | a streaming agent (sync and async generators) under propagate attributes stamps the spans of every step, and they reach OpenSearch |
| IT-PRP-004 | invalid propagated values are dropped with a warning and the call goes on |

## Added in round 14 (cursor-paged list reads, both SDKs)

Removed in round 14 (the span walk it tested is gone): IT-RET-051.

| ID | Scenario |
|---|---|
| IT-RET-052 | paging through more traces than the cluster size_limit returns each trace once, PPL as DSL, in all four sort orders |
| IT-RET-053 | cursor pages of traces and sessions on the real cluster in both languages; a cursor of another query or a malformed one is a clear error |
| IT-RET-054 | session pages on the real cluster: a session id filter, a trace with two session values, the span budget across pages, in both languages |
| IT-RET-055 | trace pages on the real cluster: a first trace over the budget is returned truncated, offline runs are left out across pages, filters on the matching spans |
| IT-RET-056 | an index pattern that matches nothing gives empty pages; an invalid PPL filter is a clear error |
| IT-RET-057 | the span budget on the real cluster, in both languages: get session (also bounded) and a first session over the budget fit traces by start (the cut one truncated); get trace is truncated only over its budget; a trace page ends before the trace that does not fit |

## Added in round 15 (server behaviour the reads rely on, both SDKs)

| ID | Scenario |
|---|---|
| IT-RET-058 | a session id, trace id, agent name and attribute value with quotes and backslashes are read back exactly by get session, get trace and list spans, in both languages |
| IT-RET-059 | starts whose fractions end in zeros, within one millisecond: time bounds at each edge (to the microsecond where the SDK's time type has it) and pages keyed by those starts, in both languages |
| IT-RET-060 | float attribute filters (1.5, 1e-7, 1e16, 1e21) match their span and no other, in both languages |
| IT-RET-061 | traces that start and end within one millisecond, paged by 1 and by 4 in every sort: each trace once, DSL in the PPL order |

## Python only (integrations with other Python libraries)

| ID | Scenario |
|---|---|
| IT-EXT-001 | Strands Evals' OpenSearchProvider maps a session read through this SDK, with basic auth and with the default PPL |

## Added in round 17 (result timestamps and per-score errors, both SDKs)

| ID | Scenario |
|---|---|
| IT-EVL-026 | a result sent with a past timestamp is indexed at that time: find evaluated trace ids finds it in a window around the timestamp and not in a window of the last minutes |
| IT-EVL-027 | a per-score error result, logged or returned by an evaluate() scorer, is indexed with error.type, its explanation and no score value, next to the case's results with values |

## Added in round 17 (the examples against the stack, both SDKs)

Each example runs as its users run it, in its own install, against the integration stack
(OpenSearch, Data Prepper and the OTel Collector of the integration job) with the scripted
model of the example smoke tests; no model is called. The test reads what the example sent
back through the SDK's retriever. The tests run in the `Examples` workflow, one example
folder per job; elsewhere they are skipped.

| ID | Scenario |
|---|---|
| IT-EXM-001 | every example folder is in the example integration matrix, and the integration test has a case for each |
| IT-EXM-002 | basics: the spans of the tracing basics are indexed with their operation and agent names, the results of the scoring and benchmark basics are indexed, and the retrieval basic scores a trace it read back |
| IT-EXM-003 | tracing/strands: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans with gen_ai.request.model, and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-004 | tracing/langgraph: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans with gen_ai.request.model, and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-005 | tracing/openai-agents: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans with gen_ai.request.model, and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-006 | tracing/bedrock: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans with gen_ai.request.model, and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-007 | tracing/openai: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans with gen_ai.request.model, and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-008 | tracing/anthropic: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans with gen_ai.request.model, and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-009 | tracing/crewai: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans with gen_ai.request.model, and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-010 | tracing/llamaindex: the travel assistant's trace is indexed: an invoke_agent root with gen_ai.agent.name travel_assistant, chat spans (the LlamaIndex instrumentation records no request model on them), and execute_tool spans with gen_ai.tool.name get_weather and find_events |
| IT-EXM-011 | evals/native: the offline results are indexed per case and scorer with test.suite.name, test.suite.run.id and test.case.id, the agent root spans of the cases carry the same ids, and the online results are on traffic traces without them |
| IT-EXM-012 | evals/deepeval: the results are indexed per case and metric, on agent traces whose root spans carry the run's test.suite and test.case ids |
| IT-EXM-013 | evals/ragas: the results are indexed per case and metric, on agent traces whose root spans carry the run's test.suite and test.case ids |
| IT-EXM-014 | evals/mlflow: the results are indexed per case and judge, on agent traces whose root spans carry the run's test.suite and test.case ids |
| IT-EXM-015 | evals/pytest: the results are indexed per case and check, on agent traces whose root spans carry the run's test.suite and test.case ids |
| IT-EXM-016 | end-to-end/strands-observability-agent: the agent's trace is indexed with its tool spans, the offline suites' results are indexed on stamped case traces, and the online results are on traffic traces without test ids |
| IT-EXM-017 | github-action: the sample suite's results are indexed under the run id the action writes, on agent traces with the same run id |

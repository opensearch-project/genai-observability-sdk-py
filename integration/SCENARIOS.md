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

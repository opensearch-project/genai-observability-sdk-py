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

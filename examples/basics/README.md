# SDK basics

Small, self-contained scripts that show one SDK feature each. None needs an agent framework or
a model, except `05_openai_auto_instrument.py`.

| Example | What it shows |
|---|---|
| [`01_tracing_basics.py`](01_tracing_basics.py) | `@observe` decorator, context manager, `enrich()` |
| [`02_scoring.py`](02_scoring.py) | `score()` on a span, a trace and a session, and evaluator failures |
| [`03_aws_sigv4.py`](03_aws_sigv4.py) | `register(sigv4=...)` for OpenSearch Ingestion pipelines |
| [`04_async_tracing.py`](04_async_tracing.py) | `@observe` on async functions |
| [`05_openai_auto_instrument.py`](05_openai_auto_instrument.py) | `register()` auto-instrumentation of an installed instrumentor (OpenAI) |
| [`06_retrieval_and_eval.py`](06_retrieval_and_eval.py) | `OpenSearchTraceRetriever` reads recent traces back, then `score()` writes results |
| [`07_benchmarks.py`](07_benchmarks.py) | `evaluate()` with scorers, for two agent versions |
| [`08_upload_benchmark_results.py`](08_upload_benchmark_results.py) | `Benchmark.log()` for results computed elsewhere, with trace links, and `Benchmark.case()` |
| [`multi_agent_planner/run.py`](multi_agent_planner/run.py) | A simulated multi-agent trace (`invoke_agent`, `chat`, `execute_tool`) |
| [`mini_collector_http.py`](mini_collector_http.py) | A tiny OTLP/HTTP receiver on port 4318 that prints spans and evaluation events, with no Docker |

## Run

From the repository root, in a fresh virtual environment:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r examples/basics/requirements.txt
# start a local stack first (see ../runbooks/tracing.md), or run the mini collector:
python examples/basics/mini_collector_http.py &
python examples/basics/01_tracing_basics.py
```

To run against the SDK in this checkout instead of the PyPI release, also run
`pip install -e ".[openai,opensearch]"`.

## Configuration

- `register()` sends to `http://localhost:4318` by default. Set `OTEL_EXPORTER_OTLP_ENDPOINT` to
  send somewhere else. The mini collector listens on `MINI_COLLECTOR_HOST` /
  `MINI_COLLECTOR_PORT` (default `127.0.0.1:4318`; it has no authentication, so keep it on
  loopback).
- `03_aws_sigv4.py` needs AWS credentials and two OpenSearch Ingestion pipeline URLs:
  `TRACES_ENDPOINT` and `LOGS_ENDPOINT`. The region is taken from botocore unless you set it.
- `05_openai_auto_instrument.py` needs `OPENAI_API_KEY` (and `OPENAI_BASE_URL` for a compatible
  endpoint).
- `06_retrieval_and_eval.py` reads OpenSearch: `OPENSEARCH_PASSWORD`, and optionally
  `OPENSEARCH_URL` (default `https://localhost:9200`), `OPENSEARCH_USER` (default `admin`) and
  `OPENSEARCH_VERIFY_CERTS`.
- `07_benchmarks.py` reads `AGENT_VERSION` (`v1` or `v2`, default `v1`) to pick the agent version
  it evaluates.

Every script here runs in CI against fake services: see "Smoke tests" in
[`../README.md`](../README.md).

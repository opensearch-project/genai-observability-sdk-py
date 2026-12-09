# GitHub Action: agent evaluations in CI

> **SDK version.** These examples install the published SDK (see `requirements.txt`). The newer reads (`get_trace()`, `get_session()`, `list_spans()`, `list_traces()`, `list_sessions()`, `from_time` / `to_time` / `time_field`) and `propagate_attributes()` need `opensearch-genai-observability-sdk-py>=0.4.0`.
>
> **Python.** 3.11 or later: the security fixes of some dependencies need it (the SDK itself supports 3.10; on 3.10 the examples install releases without those fixes).

A reusable composite action that runs your `evaluate()` or `Benchmark` suite on every pull request, sends the agent traces and evaluation events to OpenSearch, and reports the result in the job summary:

- a link to the run in OpenSearch Dashboards: `<dashboards_url>/app/agentTraces/evaluations#/runs/<test.suite.run.id>`
- a markdown table of per-evaluation means, pass/fail counts and errored cases
- an optional regression gate that fails the job when an evaluation's mean drops below a minimum

| File | Purpose |
|---|---|
| [`action.yml`](action.yml) | The composite action |
| [`run_suite.py`](run_suite.py) | Script the action runs. Also works locally |
| [`example-workflow.yml`](example-workflow.yml) | Sample workflow to copy to `.github/workflows/` |
| [`sample_suite.py`](sample_suite.py) | Sample suite with a mock agent |

## 1. Write a suite

A suite is a function with no arguments that returns the `BenchmarkResult` of `evaluate()`, or the `Benchmark` it logged its cases to, or a list of them. The action calls `register()` before importing it, so `@observe` spans and evaluation events go to the configured endpoints.

```python
# evals/suite.py
from opensearch_genai_observability_sdk_py import EvalScore, evaluate

from my_agent import agent  # decorated with @observe(op=Op.INVOKE_AGENT)


def contains_expected(input, output, expected) -> EvalScore:
    return EvalScore(name="contains_expected", value=float(expected in output))


def suite():
    return evaluate(
        name="my-agent-suite",
        task=agent,
        data=[{"case_id": "paris", "input": "Capital of France?", "expected": "Paris"}],
        scores=[contains_expected],
    )
```

Running the cases in your own loop, or uploading results from another tool? Return the `Benchmark` instead. The runner closes it (`close()` is idempotent, so `with Benchmark(...)` is fine) and reads its per-case results from `bench.cases`, which needs `opensearch-genai-observability-sdk-py>=0.4.0`. Its cases count by their status, an explicit `log(status=)` included, as in the TypeScript runner:

```python
from opensearch_genai_observability_sdk_py import Benchmark, EvalScore


def benchmark_suite():
    with Benchmark(name="my-agent-suite") as bench:
        for item in [{"case_id": "paris", "input": "Capital of France?", "expected": "Paris"}]:
            with bench.case(case_id=item["case_id"]) as case:
                output = agent(item["input"])
            hit = item["expected"] in output
            case.log(
                input=item["input"],
                output=output,
                expected=item["expected"],
                scores=[
                    EvalScore(
                        name="contains_expected",
                        value=float(hit),
                        label="pass" if hit else "fail",
                    )
                ],
            )
    return bench
```

Each score is recorded under its evaluation name (`gen_ai.evaluation.name`: the `EvalScore.name`, or `@scorer(name=...)`, else the scorer function name). That is the name the summary table and `fail-on-regression` use, and the name OpenSearch Dashboards groups results by. Each named scorer is also recorded as the evaluator (`opensearch.gen_ai.evaluation.evaluator.name`); one evaluator can produce several evaluations, so gates do not key on it. The run produces the agent's own traces plus one `gen_ai.evaluation.result` log event per score.

## 2. Endpoints

Traces and evaluation logs share one base URL (`endpoint`) or use one full URL each (`traces-endpoint`, `logs-endpoint`); see [Endpoints: traces and evaluation logs](../../docs/configuration.md#endpoints-traces-and-evaluation-logs) in the SDK docs.

- **OpenSearch Ingestion (OSIS):** one pipeline per signal. Create a traces pipeline and a logs pipeline (OTLP logs source; Data Prepper routes the evaluation events to `otel-v1-genai-evaluation-*`), then pass both URLs as `traces-endpoint` and `logs-endpoint` (always together; one alone is a configuration error) and set `aws-region` to sign both with SigV4. Give the workflow AWS credentials with `osis:Ingest` on both pipelines, for example with `aws-actions/configure-aws-credentials` and an OIDC role.
- **OTel Collector / Data Prepper `otlp` source / a single OSIS `otlp` pipeline:** pass the OTLP base URL as `endpoint` (for example `http://collector:4318` or `https://<host>/<pipeline>`; the SDK appends `/v1/traces` and `/v1/logs`, and a value ending in `/v1/traces` is a configuration error) and leave `aws-region` empty. Extra headers (for example auth) can be set with the standard `OTEL_EXPORTER_OTLP_HEADERS` env var on the step.

Store the URLs as secrets or variables.

## 3. Add the workflow

Copy [`example-workflow.yml`](example-workflow.yml) to `.github/workflows/agent-evals.yml` and adjust `suite`, the endpoints and the thresholds. Reference the action by path and a pinned commit SHA of this repository, or copy this directory into your repository and use `uses: ./.github/actions/agent-evals`.

### Inputs

| Input | Required | Default | Description |
|---|---|---|---|
| `suite` | yes | | `module:function` or `path/to/file.py:function` |
| `endpoint` | | | OTLP base URL for traces and logs |
| `traces-endpoint` | | | Full OTLP traces URL (overrides `endpoint`) |
| `logs-endpoint` | | | Full OTLP logs URL for evaluation events (overrides `endpoint`) |
| `aws-region` | | | Enables SigV4 signing when set |
| `aws-service` | | `osis` | SigV4 service: `osis` or `es` |
| `service-name` | | `agent-evals-ci` | `service.name` resource attribute |
| `dashboards-url` | | | OpenSearch Dashboards base URL for the run link |
| `fail-on-regression` | | | Gates on evaluation means, by evaluation name (`gen_ai.evaluation.name`): `name=0.8` or `name>=0.8` (at least), `name<=12` (at most, for `direction="minimize"` scorers), comma or newline separated |
| `pass-threshold` | | `0.5` | Fallback for scores without a verdict: counts as pass in the table when `value >= threshold`. Scores with a verdict use their verdict |
| `working-directory` | | `.` | Directory to run the suite from (added to `sys.path`) |
| `install` | | `opensearch-genai-observability-sdk-py>=0.3.0` | pip requirement(s) installed first. See [SDK version](#sdk-version) |

### SDK version

The action needs `opensearch-genai-observability-sdk-py>=0.3.0`, the first release with `endpoint=` as a base URL, `traces_endpoint=` / `logs_endpoint=`, and `sigv4=` for traces and evaluation events. If you set `install` (for example to add your suite's own packages), keep the SDK requirement in it. SigV4 needs no extra (`botocore` is a core dependency).

### Outputs

| Output | Description |
|---|---|
| `run-id` | `test.suite.run.id` of the (first) run |
| `run-url` | Link to the run in OpenSearch Dashboards |

The table counts pass / fail from each score's verdict (`case.verdicts`: a `pass` / `fail` label, `passed`, or the `@scorer` threshold and direction), the same verdict stored as `gen_ai.evaluation.score.label`, so it matches OpenSearch Dashboards. The `Errors` column counts errored cases (the task or a scorer raised) with no value for that evaluation.

Exit codes:

- `0`: no case errored and every gate passed.
- `1`: any case errored, with or without a gate (so an all-errored run fails); or a `fail-on-regression` gate failed: the evaluation mean is outside the gate, the evaluation produced no scores, or an errored case has no value for it.
- `2`: configuration error: a malformed `suite` (not `module:function` / `file.py:function`, missing file, target not callable), a malformed `fail-on-regression`, endpoints `register()` rejects (a base URL ending in `/v1/traces` or `/v1/logs`, or only one of `traces-endpoint` / `logs-endpoint`), or a suite that returns neither a `BenchmarkResult` nor a `Benchmark` (a `Benchmark` of an SDK without `cases` included).

### CI/CD attributes

Inside GitHub Actions the SDK stamps the OTel `cicd.pipeline.*` attributes on every evaluation result and, for suites run with `evaluate()`, on the agent root spans it starts (`Benchmark` stamps results only), from the job's environment:

| Attribute | From |
|---|---|
| `cicd.pipeline.name` | `GITHUB_WORKFLOW` |
| `cicd.pipeline.run.id` | `GITHUB_RUN_ID` |
| `cicd.pipeline.run.url.full` | `$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID` |

So every evaluation run links back to the workflow run that produced it. Nothing is added when you run the suite locally.

## Run locally

The script reads the same settings from flags (or `EVAL_*` env vars), so you can try a suite against a local collector before wiring CI:

```bash
python examples/github-action/run_suite.py \
  --suite examples/github-action/sample_suite.py:suite \
  --endpoint http://localhost:4318 \
  --service-name my-agent-local \
  --dashboards-url http://localhost:5601 \
  --fail-on-regression "contains_expected=0.75"
```

Set `GITHUB_STEP_SUMMARY` / `GITHUB_OUTPUT` to file paths to see what the action writes.

# Known issues in the example dependencies

The examples bound every dependency in their `requirements.txt` to the newest releases that work
together, and set floors on transitive dependencies where a fixed release exists. The advisories
below remain because the fix is held back by a framework's version cap, needs a newer Python than
the examples support (3.10 and later), or has not been released. None of these packages is a
dependency of the SDK itself; they come only with the examples.

Re-check with `pip-audit` (see "Checking" below) when a framework or package releases.

## Held back by a framework cap

| Package | Version | Advisories | Fixed in | Example | Why it is blocked | What unblocks it |
|---|---|---|---|---|---|---|
| gunicorn | 26.2.0 | CVE-2026-134821 (high), CVE-2026-134820 (medium) | 27.0.0 | evals/mlflow | mlflow 3.18.0, the newest, requires `gunicorn<27`. The example does not start an MLflow server (it uses a local tracking store), so gunicorn is installed but not run | an mlflow release that allows gunicorn 27 |
| pydantic | 2.12.5 | CVE-2026-133276, CVE-2026-133421, CVE-2026-133422, CVE-2026-133424, CVE-2026-133426, CVE-2026-133428 (medium) | 2.14.0, 2.14.2 | tracing/crewai | crewai 1.15.50, the newest, requires `pydantic<2.13`. Every other example has the floor `pydantic>=2.14.2` | a crewai release that allows pydantic 2.14 |

## Fixed only for Python 3.11 and later

The requirements files set these floors with a `python_version >= "3.11"` marker, so Python 3.11+
installs the fixed release. On Python 3.10 the older release stays.

| Package | Version on 3.10 | Advisories | Fixed in (Python 3.11+) | Examples | What unblocks it |
|---|---|---|---|---|---|
| httpx2 | 2.14.0 | CVE-2026-142230, CVE-2026-142020 (medium), CVE-2026-140868 (low) | 2.18.0 | every example on Strands, OpenAI, Anthropic, LangGraph, CrewAI or an eval library | a fixed release for Python 3.10, or examples on Python 3.11+ |
| pillow | 12.3.0 | 60 advisories in the PyPI advisory database (for example CVE-2026-112390) | 13.0.0 | evals/mlflow, evals/ragas, tracing/crewai, tracing/llamaindex | the same |
| filelock | 4.1.0 | 44 advisories in the PyPI advisory database (for example CVE-2026-112906) | 4.2.1, 4.3.0 | evals/ragas, tracing/crewai, tracing/openai-agents | the same |

## No fixed release yet

| Package | Version | Advisories | Examples | What unblocks it |
|---|---|---|---|---|
| mlflow, mlflow-skinny | 3.18.0 | CVE-2026-142248, CVE-2026-143823 (medium) | evals/mlflow | a patched mlflow release |
| httpx2 | 2.14.0 (3.10), 2.18.1 (3.11+) | CVE-2026-132651 (medium); no fixed version is listed | as above | a release that lists the fix |
| httpx | 0.28.1, 0.29.0 | CVE-2026-142228 (medium), CVE-2026-142229 (low) | reported for tracing/crewai and tracing/llamaindex; most examples install it | a patched release (0.29.0 is the newest) |
| pyyaml | 6.0.4 | CVE-2026-142207 (medium) | reported for evals/ragas; most examples install it | a patched release (6.0.4 is the newest) |
| setuptools | 84.2.1 | CVE-2026-145817 (medium) | evals/deepeval, tracing/llamaindex | a patched release (84.2.1 is the newest) |
| diskcache | 5.6.3 | PYSEC-2026-2447 (CVE-2025-69872) | evals/ragas | a patched release (5.6.3 is the newest) |

## Checking

From an example folder, resolve its requirements for a Python version and audit the result:

```bash
uv pip compile requirements.txt --python-version 3.10 -o /tmp/pinned.txt
pip-audit -r /tmp/pinned.txt --no-deps --disable-pip
```

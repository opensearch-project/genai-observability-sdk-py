# Contributing to the OpenSearch GenAI Observability SDK for Python

Thank you for your interest in contributing to the OpenSearch GenAI Observability SDK for Python! We welcome contributions from the community.

## Code of Conduct

This project adheres to the OpenSearch [Code of Conduct](https://opensearch.org/codeofconduct.html). By participating, you are expected to uphold this code.

## Getting Started

### Prerequisites

- Python 3.10 or higher
- Git

### Development Setup

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/your-username/genai-observability-sdk-py.git
   cd genai-observability-sdk-py
   ```

3. Install the development dependencies:
   ```bash
   pip install -e ".[dev,aws]"
   ```

4. Run the tests to ensure everything is working:
   ```bash
   pytest tests/
   ```

## How to Contribute

### Reporting Bugs

Before creating bug reports, please check the existing issues to avoid duplicates. When creating a bug report, include:

- A clear and descriptive title
- Steps to reproduce the issue
- Expected vs actual behavior
- Your environment details (OS, Python version, package version)
- Code examples that demonstrate the issue

Use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md).

### Suggesting Features

Feature requests are welcome! Please use the [feature request template](.github/ISSUE_TEMPLATE/feature_request.md) and include:

- A clear description of the problem or limitation
- Your proposed solution
- Example usage of the proposed feature
- Alternative approaches you've considered

### Pull Requests

1. **Fork and Branch**: Create a feature branch from `main`
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Follow Coding Standards**:
   - Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages
   - Follow the existing code style (enforced by Ruff)
   - Add docstrings for public functions and classes
   - Include type hints where appropriate

3. **Write Tests**: Add or update tests for your changes
   ```bash
   pytest tests/ -v
   ```

4. **Run Quality Checks**:
   ```bash
   # Linting and formatting
   ruff check .
   ruff format .

   # Type checking
   mypy src/opensearch_genai_observability_sdk_py --ignore-missing-imports
   ```

5. **Update Documentation**: Update the README, `docs/`, docstrings, or examples as needed

6. **Submit PR**: Create a pull request with:
   - A clear title following conventional commit format
   - Description of changes made
   - Reference to related issues
   - Test instructions for reviewers

## Development Guidelines

### Code Style

- Follow [PEP 8](https://pep8.org/) style guidelines
- Use Ruff for linting and formatting (configured in `pyproject.toml`)
- Maximum line length: 100 characters
- Use meaningful variable and function names

### Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): description

[optional body]

[optional footer]
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`

Examples:
- `feat: add support for gRPC metadata headers`
- `fix: resolve SigV4 signing issue with temporary credentials`
- `docs: update AWS authentication examples`

### Testing

- Write unit tests for new functionality
- Use pytest with clear, descriptive test names
- Mock external dependencies (AWS services, OTEL exporters) in unit tests
- The unit tests cover every line and branch of the package; CI fails below 100%:
  ```bash
  pytest tests/ --cov=opensearch_genai_observability_sdk_py --cov-branch
  ```

#### Integration tests

`integration/` runs the SDK against a real OpenSearch 3.x, Data Prepper and OTel Collector (`integration/stack/docker-compose.yml`, the pipelines of the [observability stack](https://github.com/opensearch-project/observability-stack)): `register()` and `@observe` send spans and evaluation results over OTLP, Data Prepper writes them to `otel-v1-apm-span-*`, `otel-v1-genai-evaluation*` and `logs-otel-v1*`, and `OpenSearchTraceRetriever` reads them back with DSL and PPL. SigV4 signing is checked by a local proxy that verifies each signature with botocore, using fake credentials. The stack publishes its ports on 127.0.0.1 only (OpenSearch 19400, OTLP HTTP 19318, OTLP gRPC 19317, Data Prepper 19890) under the compose project `sdkpy-it`, so it runs next to another stack. A second OpenSearch, `opensearch-secure` (https on 19443, security plugin on), serves the retriever authentication tests: basic auth, JWT bearer tokens, client certificates and a private CA. Its users, JWT key and certificates are TEST ONLY: the certificates are generated at startup into `integration/stack/secure/certs/` (gitignored); delete that directory to get new ones.

```bash
pip install -e ".[dev,openai]" openai   # openai: the auto-instrumentation tests
docker compose -p sdkpy-it -f integration/stack/docker-compose.yml up -d --wait
pytest integration/ --cov=opensearch_genai_observability_sdk_py --cov-branch --cov-fail-under=95
docker compose -p sdkpy-it -f integration/stack/docker-compose.yml down -v
```

Every scenario listed in `tests/SCENARIOS.md` and `integration/SCENARIOS.md` is tested in both SDKs (Python and TypeScript), with its id at the start of the test name: `IT-RET-013` is `test_it_ret_013_...`. Add a listed id to a new test that covers it; ask before adding an id, so both SDKs keep the same lists. `python scripts/check_scenarios.py` (run in the CI lint job) fails when a listed id has no test or a test names an unlisted id.

The integration tests lower the cluster setting `plugins.query.size_limit` for the paging tests and restore it afterwards.

CI runs them in the `integration` job and fails below 95% line and branch coverage of the package (integration tests alone). Override the stack URLs with `SDKPY_IT_OPENSEARCH_URL`, `SDKPY_IT_OTLP_HTTP_URL`, `SDKPY_IT_OTLP_GRPC_URL` and `SDKPY_IT_DATA_PREPPER_GRPC_URL`.

### Documentation

- Update README.md and the matching file in `docs/` (for example `docs/api-reference.md`) for user-facing changes
- Add docstrings for all public functions and classes
- Update examples in the `examples/` directory
- Include type hints for better IDE support

## Release Process

Releases are handled by maintainers:

1. Update version in `pyproject.toml`
2. Create and push a version tag
3. GitHub Actions automatically builds and publishes to PyPI (release notes are auto-generated)

## Getting Help

- **Questions**: Open a [discussion](https://github.com/opensearch-project/genai-observability-sdk-py/discussions)
- **Issues**: Use the [issue tracker](https://github.com/opensearch-project/genai-observability-sdk-py/issues)
- **Security**: Report security vulnerabilities privately to security@opensearch.org

## License

By contributing to this project, you agree that your contributions will be licensed under the Apache 2.0 License.
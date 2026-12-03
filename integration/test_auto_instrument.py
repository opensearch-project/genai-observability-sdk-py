# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""register(auto_instrument=True): discovery and activation of instrumentors.

* The OpenAI instrumentor against a local fake API (127.0.0.1 only). Needs the
  ``openai`` extra and the ``openai`` library; the CI integration job installs
  both, elsewhere those tests are skipped.
* A distribution of test instrumentors put on ``sys.path``: one that works,
  and one for each way an instrumentor is skipped.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from it_helpers import OPENSEARCH_URL, OTLP_HTTP_URL, flush, wait_for_spans

from opensearch_genai_observability_sdk_py import Op, OpenSearchTraceRetriever, observe


@pytest.fixture()
def openai() -> Any:
    """The openai library, with its instrumentor installed (the ``openai`` extra)."""
    pytest.importorskip("opentelemetry.instrumentation.openai")
    return pytest.importorskip("openai")


_COMPLETION = {
    "id": "chatcmpl-it",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "gpt-fake-2026",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Sunny in Paris."},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
}


class _FakeOpenAI(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return None

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = json.dumps(_COMPLETION).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def fake_openai() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOpenAI)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


@pytest.fixture()
def uninstrument() -> Iterator[None]:
    yield
    from opentelemetry.instrumentation.openai import OpenAIInstrumentor

    OpenAIInstrumentor().uninstrument()


def test_it_auto_001_openai_calls_are_traced(
    sdk, service, openai, fake_openai, uninstrument, caplog
):
    caplog.set_level(logging.DEBUG, logger="opensearch_genai_observability_sdk_py.register")
    sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False)
    assert "Instrumented: openai" in caplog.text
    # The openai-agents instrumentor is installed by the extra, its library is not.
    assert "Skipped instrumentor openai_agents" in caplog.text or "openai_agents" not in caplog.text

    client = openai.OpenAI(base_url=fake_openai, api_key="not-a-real-key")

    @observe(name="weather_agent", op=Op.INVOKE_AGENT)
    def agent(question: str) -> str:
        reply = client.chat.completions.create(
            model="gpt-fake", messages=[{"role": "user", "content": question}]
        )
        return reply.choices[0].message.content or ""

    assert agent("Weather in Paris?") == "Sunny in Paris."
    flush()
    docs = wait_for_spans(service, 2)
    chat = next(d for d in docs if d["attributes"].get("gen_ai.operation.name") == "chat")
    assert chat["attributes"]["gen_ai.usage.input_tokens"] == 11

    retriever = OpenSearchTraceRetriever(host=OPENSEARCH_URL)
    (root,) = retriever.list_root_spans(services=[service])
    assert root.agent_name == "weather_agent"
    (trace,) = retriever.get_traces(root.trace_id).traces
    chat_span = next(s for s in trace.spans if s.operation_name == "chat")
    assert chat_span.model in ("gpt-fake", "gpt-fake-2026")
    assert (chat_span.input_tokens, chat_span.output_tokens) == (11, 4)


def test_it_auto_002_register_twice_keeps_the_instrumentation(
    sdk, service, openai, fake_openai, uninstrument, caplog
):
    from opensearch_genai_observability_sdk_py._internal import reset_warnings
    from opensearch_genai_observability_sdk_py.register import SECOND_REGISTER_MESSAGE

    reset_warnings()  # the warning is once per process
    first = sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False)
    caplog.set_level(logging.DEBUG, logger="opensearch_genai_observability_sdk_py.register")
    # A second global register() keeps the first setup: nothing new is built
    # or instrumented, one warning, and the first provider comes back.
    assert sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False) is first
    assert sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False) is first
    assert caplog.text.count(SECOND_REGISTER_MESSAGE) == 1
    assert "Instrumented" not in caplog.text


# ---------------------------------------------------------------------------
# Instrumentor discovery: a distribution of test instrumentors on sys.path
# ---------------------------------------------------------------------------

_INSTRUMENTORS = '''
"""Instrumentors for the integration tests, discovered through entry points."""

from opentelemetry import trace
from opentelemetry.instrumentation.instrumentor import BaseInstrumentor

import sdkpy_it_fake_llm


class Working(BaseInstrumentor):
    """Traces sdkpy_it_fake_llm.complete() as a chat span."""

    def instrumentation_dependencies(self):
        return []

    def _instrument(self, **kwargs):
        provider = kwargs.get("tracer_provider")
        tracer = trace.get_tracer("sdkpy-it-fake-llm", tracer_provider=provider)
        original = sdkpy_it_fake_llm.complete

        def complete(prompt):
            with tracer.start_as_current_span("chat fake-llm") as span:
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute("gen_ai.request.model", "fake-llm")
                return original(prompt)

        sdkpy_it_fake_llm.original = original
        sdkpy_it_fake_llm.complete = complete

    def _uninstrument(self, **kwargs):
        sdkpy_it_fake_llm.complete = sdkpy_it_fake_llm.original


class MissingLibrary(BaseInstrumentor):
    def instrumentation_dependencies(self):
        return ["sdkpy-it-library-that-is-not-installed >= 1.0"]

    def _instrument(self, **kwargs):
        raise AssertionError("not called")

    def _uninstrument(self, **kwargs):
        pass


class OldLibrary(BaseInstrumentor):
    def instrumentation_dependencies(self):
        return ["pytest >= 999"]

    def _instrument(self, **kwargs):
        raise AssertionError("not called")

    def _uninstrument(self, **kwargs):
        pass


class Failing(BaseInstrumentor):
    def instrumentation_dependencies(self):
        return []

    def _instrument(self, **kwargs):
        raise RuntimeError("instrumentation failed")

    def _uninstrument(self, **kwargs):
        pass


class Declining(BaseInstrumentor):
    """instrument() returns without activating."""

    def instrumentation_dependencies(self):
        return []

    def instrument(self, **kwargs):
        return None

    def _instrument(self, **kwargs):
        pass

    def _uninstrument(self, **kwargs):
        pass


class Plain:
    """Not a BaseInstrumentor: only instrument()."""

    is_instrumented_by_opentelemetry = None

    def instrument(self, **kwargs):
        self.called = True


class AnyMissing(BaseInstrumentor):
    """Needs any one of several libraries (instruments-any), none installed."""

    def instrumentation_dependencies(self):
        return []

    def _check_dependency_conflicts(self):
        from opentelemetry.instrumentation.dependencies import get_dependency_conflicts

        return get_dependency_conflicts([], ["sdkpy-it-any-a >= 1", "sdkpy-it-any-b >= 1"])

    def _instrument(self, **kwargs):
        raise AssertionError("not called")

    def _uninstrument(self, **kwargs):
        pass


class AnyTooOld(BaseInstrumentor):
    """One of the libraries it accepts is installed, at a version it does not support.

    Not a subclass of AnyMissing: a BaseInstrumentor is one instance per class tree.
    """

    def instrumentation_dependencies(self):
        return []

    def _check_dependency_conflicts(self):
        from opentelemetry.instrumentation.dependencies import get_dependency_conflicts

        return get_dependency_conflicts([], ["pytest >= 999", "sdkpy-it-any-b >= 1"])

    def _instrument(self, **kwargs):
        raise AssertionError("not called")

    def _uninstrument(self, **kwargs):
        pass


def broken_constructor():
    raise RuntimeError("cannot construct")
'''

_ENTRY_POINTS = """[opentelemetry_instrumentor]
sdkpy_it_working = sdkpy_it_instrumentors:Working
sdkpy_it_missing_library = sdkpy_it_instrumentors:MissingLibrary
sdkpy_it_old_library = sdkpy_it_instrumentors:OldLibrary
sdkpy_it_failing = sdkpy_it_instrumentors:Failing
sdkpy_it_declining = sdkpy_it_instrumentors:Declining
sdkpy_it_plain = sdkpy_it_instrumentors:Plain
sdkpy_it_broken_constructor = sdkpy_it_instrumentors:broken_constructor
sdkpy_it_any_missing = sdkpy_it_instrumentors:AnyMissing
sdkpy_it_any_too_old = sdkpy_it_instrumentors:AnyTooOld
sdkpy_it_not_importable = sdkpy_it_module_that_does_not_exist:Instrumentor
sdkpy_it_missing_dependency = sdkpy_it_needs_a_dependency:Instrumentor
"""


@pytest.fixture()
def fake_instrumentors(tmp_path, monkeypatch):
    import importlib
    import sys

    (tmp_path / "sdkpy_it_fake_llm.py").write_text(
        "def complete(prompt):\n    return 'fake answer to ' + prompt\n"
    )
    (tmp_path / "sdkpy_it_instrumentors.py").write_text(_INSTRUMENTORS)
    # An installed instrumentation whose library imports a module that is missing.
    (tmp_path / "sdkpy_it_needs_a_dependency.py").write_text(
        "import sdkpy_it_dependency_that_is_not_installed  # noqa: F401\n"
        "class Instrumentor:\n    pass\n"
    )
    dist = tmp_path / "sdkpy_it_instrumentors-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: sdkpy-it-instrumentors\nVersion: 0.1\n"
    )
    (dist / "entry_points.txt").write_text(_ENTRY_POINTS)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    yield
    for name in ("sdkpy_it_instrumentors", "sdkpy_it_fake_llm", "sdkpy_it_needs_a_dependency"):
        sys.modules.pop(name, None)


def test_it_auto_003_discovered_instrumentors(sdk, service, fake_instrumentors, caplog):
    from opensearch_genai_observability_sdk_py._internal import reset_warnings

    reset_warnings()  # errors are logged once per process
    caplog.set_level(logging.DEBUG, logger="opensearch_genai_observability_sdk_py.register")
    sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False)
    log = caplog.text
    assert "Instrumented: sdkpy_it_working" in log
    assert "Instrumented: sdkpy_it_plain" in log
    assert "Skipped instrumentor sdkpy_it_missing_library: it requires" in log
    old = [r for r in caplog.records if "sdkpy_it_old_library" in r.getMessage()]
    assert old and old[0].levelname == "ERROR" and "is installed" in old[0].getMessage()
    errors = {r.getMessage(): r for r in caplog.records if r.levelname == "ERROR"}
    # Failures are errors with the traceback, as OTel's loader logs them; never raised.
    assert errors["Instrumenting of sdkpy_it_failing failed"].exc_info is not None
    assert "Skipped instrumentor sdkpy_it_declining: not activated" in log
    assert errors["Instrumenting of sdkpy_it_broken_constructor failed"].exc_info is not None
    # A missing module is a library that is not installed: DEBUG.
    assert "Skipping instrumentation sdkpy_it_not_importable: No module named" in log
    assert "sdkpy_it_not_importable" not in " ".join(errors)
    assert (
        "Skipped instrumentor sdkpy_it_any_missing: it requires sdkpy-it-any-a >= 1 or "
        "sdkpy-it-any-b >= 1, none of which is installed" in log
    )
    too_old = [r for r in caplog.records if "sdkpy_it_any_too_old" in r.getMessage()]
    assert too_old and too_old[0].levelname == "ERROR"
    assert "it requires pytest >= 999 or sdkpy-it-any-b >= 1, but pytest" in too_old[0].getMessage()

    import sdkpy_it_fake_llm

    @observe(name="fake_llm_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return sdkpy_it_fake_llm.complete("hi")

    try:
        assert agent() == "fake answer to hi"
        flush()
        names = {d["name"] for d in wait_for_spans(service, 2)}
        assert names == {"invoke_agent fake_llm_agent", "chat fake-llm"}
    finally:
        import sdkpy_it_instrumentors

        sdkpy_it_instrumentors.Working().uninstrument()


def test_it_auto_010_a_failing_instrumentation_logs_once_per_process(fake_instrumentors, caplog):
    """Loaded again, and by two setups at once: each failure is one error."""
    import threading

    from opensearch_genai_observability_sdk_py import register
    from opensearch_genai_observability_sdk_py._internal import reset_warnings

    reset_warnings()
    caplog.set_level(logging.DEBUG, logger="opensearch_genai_observability_sdk_py.register")
    providers = [register(endpoint=OTLP_HTTP_URL, set_global=False, auto_instrument=True)]
    threads = [
        threading.Thread(
            target=lambda: providers.append(
                register(endpoint=OTLP_HTTP_URL, set_global=False, auto_instrument=True)
            )
        )
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        failed = [
            r.getMessage()
            for r in caplog.records
            if r.levelname == "ERROR" and r.getMessage().startswith("Instrumenting of")
        ]
        assert sorted(failed) == [
            "Instrumenting of sdkpy_it_broken_constructor failed",
            "Instrumenting of sdkpy_it_failing failed",
        ]
    finally:
        for provider in providers:
            provider.shutdown()
        import sdkpy_it_instrumentors

        sdkpy_it_instrumentors.Working().uninstrument()


def test_it_auto_008_the_first_non_global_pipeline_instruments_with_its_own_provider(
    fake_instrumentors, service
):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from opensearch_genai_observability_sdk_py import register

    own = InMemorySpanExporter()
    provider = register(
        exporter=own, set_global=False, auto_instrument=True, batch=False, service_name=service
    )
    import sdkpy_it_fake_llm
    import sdkpy_it_instrumentors

    later_spans = InMemorySpanExporter()
    later = register(exporter=later_spans, set_global=False, auto_instrument=True, batch=False)
    try:
        assert sdkpy_it_fake_llm.complete("hi") == "fake answer to hi"
        provider.force_flush()
        later.force_flush()
        assert [s.name for s in own.get_finished_spans()] == ["chat fake-llm"]
        # A later pipeline leaves the instrumentations on the live one.
        assert later_spans.get_finished_spans() == ()
    finally:
        sdkpy_it_instrumentors.Working().uninstrument()
        provider.shutdown()
        later.shutdown()


def test_it_auto_011_a_missing_dependency_is_skipped_with_a_debug_message(
    sdk, fake_instrumentors, caplog
):
    from opensearch_genai_observability_sdk_py._internal import reset_warnings

    reset_warnings()
    caplog.set_level(logging.DEBUG, logger="opensearch_genai_observability_sdk_py.register")
    sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False)
    try:
        mine = [r for r in caplog.records if "sdkpy_it_missing_dependency" in r.getMessage()]
        assert [r.levelname for r in mine if not r.getMessage().startswith("No instrumented")] == [
            "DEBUG"
        ]
        assert (
            mine[0]
            .getMessage()
            .startswith(
                "Skipping instrumentation sdkpy_it_missing_dependency: No module named "
                "'sdkpy_it_dependency_that_is_not_installed'"
            )
        )
    finally:
        import sdkpy_it_instrumentors

        sdkpy_it_instrumentors.Working().uninstrument()


def test_it_auto_012_the_disabled_instrumentations_env_var_is_honored(
    sdk, service, fake_instrumentors, monkeypatch, caplog
):
    """OTEL_PYTHON_DISABLED_INSTRUMENTATIONS, as opentelemetry-instrumentation reads it."""
    monkeypatch.setenv("OTEL_PYTHON_DISABLED_INSTRUMENTATIONS", " sdkpy_it_working ,sdkpy_it_plain")
    caplog.set_level(logging.DEBUG, logger="opensearch_genai_observability_sdk_py.register")
    sdk(endpoint=OTLP_HTTP_URL, auto_instrument=True, batch=False)
    assert "Instrumentation skipped for library sdkpy_it_working" in caplog.text
    assert "Instrumentation skipped for library sdkpy_it_plain" in caplog.text
    import sdkpy_it_fake_llm

    @observe(name="disabled_llm_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return sdkpy_it_fake_llm.complete("hi")

    assert agent() == "fake answer to hi"
    flush()
    # The fake LLM call is not traced: only the agent span lands.
    names = {d["name"] for d in wait_for_spans(service, 1)}
    assert names == {"invoke_agent disabled_llm_agent"}

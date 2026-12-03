# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Round 8 (integration/SCENARIOS.md): a second register(), and an offline run on a
tracer provider that cannot take span processors, against the stack."""

from __future__ import annotations

import logging
import uuid

from it_helpers import OTLP_HTTP_URL, flush, reset_otel, wait_for_spans
from opentelemetry import trace

from opensearch_genai_observability_sdk_py import Benchmark, Op, evaluate, observe, register
from opensearch_genai_observability_sdk_py._internal import agent_defaults, reset_warnings
from opensearch_genai_observability_sdk_py.benchmark import NO_SPAN_PROCESSOR_MESSAGE
from opensearch_genai_observability_sdk_py.register import SECOND_REGISTER_MESSAGE


def test_it_cfg_015_a_second_global_register_keeps_the_first_setup(sdk, service, caplog):
    reset_warnings()
    caplog.set_level(logging.WARNING)
    first = sdk(batch=False, agent_name="first_agent", agent_version="1")
    other = f"{service}-other"
    again = register(
        endpoint="http://127.0.0.1:9", service_name=other, agent_name="second", batch=False
    )
    assert again is first
    assert agent_defaults() == ("first_agent", "1")
    assert caplog.text.count(SECOND_REGISTER_MESSAGE) == 1

    @observe(name="kept_agent", op=Op.INVOKE_AGENT)
    def agent() -> str:
        return "ok"

    agent()
    flush()
    # Spans still go through the first setup, under its service.
    (span,) = wait_for_spans(service, 1)
    assert span["name"] == "invoke_agent kept_agent"
    # After the first provider is shut down, a global register() still returns it:
    # OpenTelemetry Python cannot replace a global provider.
    first.shutdown()
    assert sdk(batch=False, service_name=other) is first
    assert caplog.text.count(SECOND_REGISTER_MESSAGE) == 1  # warned once per process
    # A set_global=False pipeline works next to it.
    side = register(
        endpoint=OTLP_HTTP_URL,
        service_name=other,
        set_global=False,
        batch=False,
        auto_instrument=False,
    )
    side.get_tracer("side").start_span("side work").end()
    side.force_flush()
    (replaced,) = wait_for_spans(other, 1)
    assert replaced["name"] == "side work"
    side.shutdown()
    # After the globals are reset (test harness only), register() starts over.
    reset_otel()
    assert sdk(batch=False) is not first


def test_it_evl_024_an_offline_run_on_a_provider_without_span_processors_warns_once(caplog, uid):
    reset_otel()
    reset_warnings()
    trace.set_tracer_provider(trace.NoOpTracerProvider())
    caplog.set_level(logging.WARNING)
    try:
        result = evaluate(f"plain-{uid}", task=lambda q: q, data=[{"input": "q"}], scores=[])
        with Benchmark(name=f"plain-{uid}") as bench, bench.case(case_id=uuid.uuid4().hex):
            pass
        assert result.cases[0].output == "q"
        records = [r for r in caplog.records if r.getMessage() == NO_SPAN_PROCESSOR_MESSAGE]
        assert len(records) == 1 and records[0].levelname == "WARNING"
    finally:
        reset_otel()

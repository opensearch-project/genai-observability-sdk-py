# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Round 9 (integration/SCENARIOS.md): fixes of earlier findings, against the stack."""

from __future__ import annotations

import asyncio
import logging
import uuid

import pytest
from it_helpers import flush, wait_for_events, wait_for_spans
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from opensearch_genai_observability_sdk_py import Op, aevaluate, evaluate, observe, register, score
from opensearch_genai_observability_sdk_py._internal import reset_warnings
from opensearch_genai_observability_sdk_py.register import SIDE_LOGS_UNUSED_MESSAGE


def test_it_cfg_016_a_side_pipeline_sends_its_results_to_the_main_logs_pipeline(sdk, uid, caplog):
    reset_warnings()
    caplog.set_level(logging.WARNING)
    sdk(batch=False)
    from opensearch_genai_observability_sdk_py._otel_logs import logs_sdk_export

    side_logs = logs_sdk_export.InMemoryLogRecordExporter()
    side = register(
        exporter=InMemorySpanExporter(),
        log_exporter=side_logs,
        set_global=False,
        auto_instrument=False,
    )
    try:
        name = f"side-{uid}"
        score(name, 0.5, trace_id=uuid.uuid4().hex)
        flush()
        (event,) = wait_for_events({"term": {"attributes.gen_ai.evaluation.name": name}}, 1)
        assert event["attributes"]["gen_ai.evaluation.score.value"] == 0.5
        assert side_logs.get_finished_logs() == ()
        assert caplog.text.count(SIDE_LOGS_UNUSED_MESSAGE) == 1
    finally:
        side.shutdown()


def test_it_trc_007_a_function_without_a_name_is_traced_as_anonymous(sdk, service):
    sdk(batch=False)
    observe(op=Op.EXECUTE_TOOL)(lambda q: q)("x")
    observe()(lambda: "y")()
    flush()
    names = sorted(s["name"] for s in wait_for_spans(service, 2))
    assert names == ["anonymous", "execute_tool anonymous"]


def test_it_evl_025_invalid_options_raise_at_the_call_also_for_an_async_task(sdk, service):
    sdk(batch=False)
    ran: list = []

    async def agent(q):
        ran.append(q)
        return q

    for entry in (evaluate, aevaluate):
        with pytest.raises(ValueError, match="run_id must be a non-empty string"):
            entry("bad", task=agent, data=[{"input": "q"}], scores=[], run_id=" ")
        with pytest.raises(ValueError, match="run_name must be a string"):
            entry("bad", task=agent, data=[{"input": "q"}], scores=[], run_name=3)
    assert ran == []
    # The same run with valid options runs and is traced.
    result = asyncio.run(aevaluate("good", task=observe()(agent), data=[{"input": "q"}], scores=[]))
    assert result.cases[0].output == "q"
    flush()
    assert wait_for_spans(service, 1)

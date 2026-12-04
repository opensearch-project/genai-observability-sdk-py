# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Strands Evals compatibility: ``strands_evals.providers.OpenSearchProvider``
wraps this SDK's OpenSearchTraceRetriever and calls ``get_traces(session_id)``.
A session recorded through register() is read back and mapped by it, with the
default PPL, on the stack's node and with basic auth on the secure node."""

from __future__ import annotations

import json
import uuid
import warnings
from typing import Any

import pytest
import requests
from it_helpers import OPENSEARCH_URL, flush, search, wait_for_spans
from opentelemetry import trace

pytest.importorskip("strands_evals")
from strands_evals.providers import OpenSearchProvider  # noqa: E402
from strands_evals.types.trace import AgentInvocationSpan, ToolExecutionSpan  # noqa: E402

SECURE_URL = "https://localhost:19443"
ADMIN = ("admin", "SdkTsItAdmin_TestOnly_2026")  # TEST ONLY (integration/stack/secure/)


def _messages(role: str, text: str) -> str:
    return json.dumps([{"role": role, "parts": [{"type": "text", "content": text}]}])


def _record_session(session_id: str) -> None:
    """One agent run: an invoke_agent span with a tool call and an LLM call under it."""
    tracer = trace.get_tracer("strands-like-agent")
    with tracer.start_as_current_span("invoke_agent planner") as agent:
        agent.set_attribute("gen_ai.operation.name", "invoke_agent")
        agent.set_attribute("gen_ai.agent.name", "planner")
        agent.set_attribute("gen_ai.conversation.id", session_id)
        agent.set_attribute("gen_ai.input.messages", _messages("user", "Plan a trip to Oslo"))
        with tracer.start_as_current_span("chat model") as chat:
            chat.set_attribute("gen_ai.operation.name", "chat")
            chat.set_attribute("gen_ai.input.messages", _messages("user", "Plan a trip to Oslo"))
            chat.set_attribute("gen_ai.output.messages", _messages("assistant", "Checking flights"))
        with tracer.start_as_current_span("execute_tool flights") as tool:
            tool.set_attribute("gen_ai.operation.name", "execute_tool")
            tool.set_attribute("gen_ai.tool.name", "flights")
            tool.set_attribute("gen_ai.tool.call.arguments", json.dumps({"to": "OSL"}))
            tool.set_attribute("gen_ai.tool.call.result", "SK123")
        agent.set_attribute("gen_ai.output.messages", _messages("assistant", "Fly SK123 to Oslo"))


def _assert_mapped(provider: Any, session_id: str) -> None:
    with warnings.catch_warnings():
        # get_traces() is deprecated in this SDK, and still returns what it did.
        warnings.simplefilter("ignore", DeprecationWarning)
        data = provider.get_evaluation_data(session_id)
    assert data["output"] == "Fly SK123 to Oslo"
    session = data["trajectory"]
    assert session.session_id == session_id
    (trace_record,) = session.traces
    kinds = [type(s) for s in trace_record.spans]
    assert AgentInvocationSpan in kinds and ToolExecutionSpan in kinds
    (agent_span,) = [s for s in trace_record.spans if isinstance(s, AgentInvocationSpan)]
    assert agent_span.user_prompt == "Plan a trip to Oslo"


def test_it_ext_001_strands_evals_maps_a_session_read_through_this_sdk(sdk, service):
    sdk(batch=False)
    session_id = f"strands-{uuid.uuid4().hex[:10]}"
    _record_session(session_id)
    flush()
    wait_for_spans(service, 3)

    # The stack's node, no auth, the default query language (PPL).
    provider = OpenSearchProvider(host=OPENSEARCH_URL, verify_certs=False)
    assert provider._retriever.query_language == "ppl"
    _assert_mapped(provider, session_id)

    # The secure node with basic auth: the same span documents, copied there.
    docs = search("otel-v1-apm-span-*", {"term": {"serviceName": service}}, size=50)
    index = f"otel-v1-apm-span-strands-{uuid.uuid4().hex[:8]}"
    session = requests.Session()
    session.auth = ADMIN
    session.verify = False
    lines = []
    for doc in docs:
        lines += [json.dumps({"index": {"_index": index}}), json.dumps(doc)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the secure node's private CA is not verified here
        session.put(
            f"{SECURE_URL}/{index}",
            json={
                "mappings": {
                    "dynamic_templates": [
                        {
                            "strings": {
                                "match_mapping_type": "string",
                                "mapping": {"type": "keyword"},
                            }
                        }
                    ],
                    "properties": {
                        "startTime": {"type": "date_nanos"},
                        "endTime": {"type": "date_nanos"},
                    },
                }
            },
            timeout=30,
        ).raise_for_status()
        session.post(
            f"{SECURE_URL}/_bulk",
            params={"refresh": "true"},
            data="\n".join(lines) + "\n",
            headers={"Content-Type": "application/x-ndjson"},
            timeout=60,
        ).raise_for_status()
        try:
            secure = OpenSearchProvider(
                host=SECURE_URL, index=index, auth=ADMIN, verify_certs=False
            )
            _assert_mapped(secure, session_id)
        finally:
            session.delete(f"{SECURE_URL}/{index}", timeout=30)

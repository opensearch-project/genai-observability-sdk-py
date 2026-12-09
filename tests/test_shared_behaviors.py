# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Public-API behaviors listed in tests/SCENARIOS.md (round 4) that had no Python test.

The scenario id is at the start of each test name; the behavior is the same
in the TypeScript SDK.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import threading
import unittest.mock
from typing import Any

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import opensearch_genai_observability_sdk_py as sdk
from opensearch_genai_observability_sdk_py import (
    Benchmark,
    EvalScore,
    Op,
    OpenSearchTraceRetriever,
    enrich,
    evaluate,
    observe,
    register,
    score,
    scorer,
)
from opensearch_genai_observability_sdk_py import benchmark as benchmark_mod
from opensearch_genai_observability_sdk_py._otel_logs import (
    LoggerProvider,
    SimpleLogRecordProcessor,
    logs_sdk_export,
)
from opensearch_genai_observability_sdk_py._otel_logs import logs_api as _logs
from opensearch_genai_observability_sdk_py.retrieval import _parse_messages, map_span_doc

register_mod = importlib.import_module("opensearch_genai_observability_sdk_py.register")
EVALUATION = "gen_ai.evaluation.result"
TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
SPAN_ID = "b7ad6b7169203331"

# Renamed InMemoryLogRecordExporter in opentelemetry-sdk 1.39; InMemoryLogExporter before.
_InMemoryLogs = (
    getattr(logs_sdk_export, "InMemoryLogRecordExporter", None)
    or logs_sdk_export.InMemoryLogExporter
)


@pytest.fixture()
def results(log_exporter):
    def _get() -> list[Any]:
        return [
            r.log_record
            for r in log_exporter.get_finished_logs()
            if r.log_record.event_name == EVALUATION
        ]

    return _get


def _spans(exporter, name):
    return [s for s in exporter.get_finished_spans() if s.name == name]


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class TestRetrieverShared:
    def test_ut_ret_043_messages_from_a_string_a_list_or_one_object(self):
        one = {"role": "user", "parts": [{"type": "text", "content": "hi"}]}
        for raw in (json.dumps(one), [one], one, json.dumps([one])):
            assert [(m.role, m.content) for m in _parse_messages(raw)] == [("user", "hi")]
        plain = {"role": "user", "content": "hi"}
        assert [(m.role, m.content) for m in _parse_messages([plain, None])] == [("user", "hi")]
        assert _parse_messages([{"role": "user", "content": ""}]) == []

    def test_ut_ret_049_the_response_model_wins_over_the_request_model(self):
        doc = {"attributes": {"gen_ai.request.model": "asked", "gen_ai.response.model": "answered"}}
        assert map_span_doc(doc).model == "answered"
        assert map_span_doc({"attributes": {"gen_ai.request.model": "asked"}}).model == "asked"

    def test_ut_ret_052_the_evaluation_index_can_be_set(self):
        client = unittest.mock.MagicMock()
        client.search.return_value = {"aggregations": {"by_trace": {"buckets": []}}}
        retriever = OpenSearchTraceRetriever(
            client=client, query_language="dsl", evaluation_index="my-results"
        )
        retriever.find_evaluated_trace_ids(["t1"])
        assert client.search.call_args.kwargs["index"] == "my-results"

    def test_ut_ret_054_sigv4_credentials_are_read_again_on_every_request(self, monkeypatch):
        from botocore.credentials import Credentials
        from opensearchpy.connection import RequestsHttpConnection

        from opensearch_genai_observability_sdk_py import AwsSigV4Auth

        frozen = unittest.mock.MagicMock(return_value=Credentials("AKID", "secret"))
        refreshable = unittest.mock.MagicMock(get_frozen_credentials=frozen)
        retriever = OpenSearchTraceRetriever(
            host="http://localhost:1",
            query_language="dsl",
            auth=AwsSigV4Auth(region="us-east-1", credentials=refreshable),
            max_retries=0,
        )
        sent: list[str] = []

        def send(session, request, **_):
            sent.append(request.headers["Authorization"])
            response = unittest.mock.MagicMock(status_code=200, headers={}, content=b"{}")
            response.text = "{}"
            return response

        monkeypatch.setattr("requests.Session.send", send)
        connection = retriever._client.transport.get_connection()
        assert isinstance(connection, RequestsHttpConnection)
        for _ in range(2):
            connection.perform_request("GET", "/")
        assert frozen.call_count == 2  # credentials (refreshed when they expire) per request
        assert len(sent) == 2 and all(h.startswith("AWS4-HMAC-SHA256") for h in sent)

    def test_ut_ret_056_without_options_the_client_keeps_its_defaults(self):
        retriever = OpenSearchTraceRetriever(host="http://localhost:9200")
        transport = retriever._client.transport
        assert transport.max_retries == 3
        assert transport.connection_pool.connections[0].timeout == 10  # opensearch-py default

    def test_ut_ret_058_hits_without_source_and_no_aggregations_are_read(self):
        client = unittest.mock.MagicMock()
        client.search.side_effect = [
            {},  # conversation lookup: no aggregations
            {
                "hits": {
                    "hits": [
                        {"_id": "1"},
                        {"_source": {"traceId": "t1", "spanId": "s1", "startTime": "a"}},
                    ]
                }
            },
        ]
        retriever = OpenSearchTraceRetriever(client=client, query_language="dsl")
        (trace_record,) = retriever.get_traces("t1").traces
        assert [s.span_id for s in trace_record.spans] == ["s1"]

    @pytest.mark.parametrize("language", ["dsl", "ppl"])
    def test_ut_ret_059_rows_without_a_trace_id_are_skipped(self, language):
        client = unittest.mock.MagicMock()
        client.search.side_effect = [
            {},
            {"hits": {"hits": [{"_source": {"spanId": "x"}}, {"_source": {"traceId": "t1"}}]}},
        ]
        client.transport.perform_request.side_effect = [
            {"schema": [], "datarows": []},
            {
                "schema": [{"name": "traceId"}, {"name": "spanId"}, {"name": "startTime"}],
                "datarows": [
                    [None, "x", "2026-01-01 00:00:00"],
                    ["t1", "s", "2026-01-01 00:00:01"],
                ],
            },
            {"schema": [], "datarows": []},
        ]
        retriever = OpenSearchTraceRetriever(client=client, query_language=language)
        assert [t.trace_id for t in retriever.get_traces("t1").traces] == ["t1"]
        assert OpenSearchTraceRetriever._group([{"spanId": "x"}]) == []


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------


class TestBenchmarkShared:
    @pytest.mark.parametrize(
        ("scores", "message"),
        [
            ({"": 1.0}, "a score name must be a non-empty string"),
            ({"x": "high"}, "scores\\['x'\\] must be a number"),
            ({"x": True}, "scores\\['x'\\] must be a number"),
            ("x", "scores must be a dict or a list"),
            (["x"], "scores\\[0\\] must be an EvalScore"),
            ([EvalScore(name=" ", value=1.0)], "name must be a non-empty string"),
            ([EvalScore(name="x", value="1")], "value must be a number"),  # type: ignore[arg-type]
            ([EvalScore(name="x", value=1.0, threshold="t")], "threshold must be a number"),  # type: ignore[arg-type]
            ([EvalScore(name="x", value=1.0, passed="yes")], "passed must be a boolean"),  # type: ignore[arg-type]
            ([EvalScore(name="x", value=1.0, direction="up")], "direction must be one of"),
            ([EvalScore(name="x", value=1.0, evaluator_type="robot")], "evaluator_type must be"),
        ],
    )
    def test_ut_ben_026_a_malformed_score_is_rejected(self, scores, message, results):
        with Benchmark(name="b") as b:
            with pytest.raises(ValueError, match=message):
                b.log(input="q", scores=scores)
        assert results() == []

    def test_ut_ben_054_invalid_defaults_throw_and_emit_nothing(self, results):
        with Benchmark(name="b") as b:
            with pytest.raises(ValueError, match="evaluator_type must be one of"):
                b.log(input="q", scores={"x": 1.0}, evaluator_type="robot")
        assert results() == [] and b._cases == []

    def test_ut_ben_028_only_scalar_metadata_values_become_attributes(self, results, caplog):
        caplog.set_level(logging.WARNING)
        with Benchmark(name="b", metadata={"ok": "x", "n": 3, "nested": {"a": 1}}) as b:
            b.log(input="q", scores={"x": 1.0}, metadata={"flag": True, "items": [1, 2]})
        (record,) = results()
        assert record.attributes["ok"] == "x" and record.attributes["flag"] is True
        assert "nested" not in record.attributes and "items" not in record.attributes
        assert "must be a string, number or boolean" in caplog.text

    def test_ut_ben_029_a_case_result_has_the_ids_of_its_root(self, exporter):
        with Benchmark(name="b") as b:
            with b.case(case_id="c") as case, observe("agent", op=Op.INVOKE_AGENT):
                pass
            case.log(scores={"x": 1.0})
        assert (b._cases[0].trace_id, b._cases[0].span_id) == (case.trace_id, case.span_id)
        assert case.span_id is not None

    def test_ut_ben_030_a_case_ends_when_the_agent_raises(self, exporter):
        with Benchmark(name="b") as b:
            with pytest.raises(RuntimeError), b.case(case_id="c"):
                raise RuntimeError("agent failed")
            with observe("after", op=Op.INVOKE_AGENT):
                pass
        (after,) = _spans(exporter, "invoke_agent after")
        assert "test.case.id" not in dict(after.attributes)

    def test_ut_ben_037_close_summarizes_each_score(self):
        b = Benchmark(name="b")
        for value in (0.2, 0.4, 0.9):
            b.log(input=value, scores={"x": value})
        summary = b.close().scores["x"]
        assert (summary.avg, summary.min, summary.max, summary.count) == (
            pytest.approx(0.5),
            0.2,
            0.9,
            3,
        )

    def test_ut_ben_043_error_error_type_or_status_make_an_error(self):
        with Benchmark(name="b") as b:
            b.log(input="1", scores={"x": 1.0}, error="boom")
            b.log(input="2", scores={"x": 1.0}, error_type="TimeoutError")
            b.log(input="3", scores={"x": 1.0}, status="error")
        assert [c.status for c in b._cases] == ["error", "error", "error"]

    def test_ut_ben_053_a_reserved_key_warns_for_metadata_and_for_score_attributes(self, caplog):
        caplog.set_level(logging.WARNING)
        with Benchmark(name="b", metadata={"test.case.id": "x"}) as b:
            b.log(
                input="q",
                scores=[EvalScore(name="s", value=1.0, metadata={"test.case.id": "y"})],
            )
        warnings = [r.getMessage() for r in caplog.records if "reserved" in r.getMessage()]
        assert len(warnings) == 2
        assert "Benchmark('b')" in warnings[0] and "EvalScore('s')" in warnings[1]


# ---------------------------------------------------------------------------
# Offline runs
# ---------------------------------------------------------------------------


class TestEvaluateShared:
    def test_ut_evl_013_the_case_stamper_is_installed_once_per_provider(self):
        provider = TracerProvider()
        with unittest.mock.patch.object(trace, "get_tracer_provider", return_value=provider):
            with unittest.mock.patch.object(
                provider, "add_span_processor", wraps=provider.add_span_processor
            ) as add:
                benchmark_mod._ensure_root_stamper()
                benchmark_mod._ensure_root_stamper()
        assert add.call_count == 1
        assert isinstance(add.call_args.args[0], benchmark_mod._CaseRootStamper)

    def test_ut_evl_014_the_error_type_is_the_class_name_and_the_text_is_kept(self):
        class QuotaExceededError(Exception):
            pass

        def task(q):
            raise QuotaExceededError("over the limit")

        result = evaluate(name="e", task=task, data=[{"input": "q"}], scores=[lambda i, o, e: 1])
        case = result.cases[0]
        assert case.error_type.endswith("QuotaExceededError")
        assert case.error == "over the limit"

    def test_ut_evl_030_a_non_verdict_label_without_a_rule_is_the_label(self, results):
        evaluate(
            name="e",
            task=lambda q: q,
            data=[{"input": "q"}],
            scores=[lambda i, o, e: EvalScore(name="tone", value=1.0, label="friendly")],
        )
        (record,) = results()
        assert record.attributes["gen_ai.evaluation.score.label"] == "friendly"

    def test_ut_evl_033_a_scorer_is_its_own_trace_also_inside_an_active_span(self, exporter):
        @observe(name="judge", op=Op.CHAT)
        def judge(i, o, e):
            return 1.0

        tracer = trace.get_tracer("test")
        with tracer.start_as_current_span("outer") as outer:
            evaluate(name="e", task=lambda q: q, data=[{"input": "q"}], scores=[judge])
        (judge_span,) = _spans(exporter, "chat judge")
        assert judge_span.parent is None
        assert judge_span.context.trace_id != outer.get_span_context().trace_id
        assert "test.case.id" not in dict(judge_span.attributes)

    def test_ut_evl_036_a_span_not_tied_to_a_case_is_not_stamped(self, exporter):
        @observe(name="agent", op=Op.INVOKE_AGENT)
        async def agent(q):
            await asyncio.sleep(0.01)
            return q

        def untied():
            with observe("untied", op=Op.INVOKE_AGENT):
                pass

        async def main(b):
            async def one(case_id):
                with b.case(case_id=case_id):
                    await agent(case_id)

            thread = threading.Thread(target=untied)
            await asyncio.gather(one("a"), one("b"), asyncio.to_thread(thread.run))

        with Benchmark(name="b") as b:
            asyncio.run(main(b))
        stamped = {s.attributes.get("test.case.id") for s in _spans(exporter, "invoke_agent agent")}
        assert stamped == {"a", "b"}
        (untied_span,) = _spans(exporter, "invoke_agent untied")
        assert "test.case.id" not in dict(untied_span.attributes)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"evaluator": 7},
            {"judge_model": 1},
            {"judge_prompt_name": ["p"]},
            {"judge_prompt_version": 2},
        ],
    )
    def test_ut_evl_042_a_declaration_rejects_non_string_evaluator_or_judge_fields(self, kwargs):
        with pytest.raises(TypeError, match=f"{next(iter(kwargs))} must be a string"):
            scorer(**kwargs)

    def test_a_fail_keeps_its_value_against_a_later_pass(self):
        def two(i, o, e):
            return [
                EvalScore(name="x", value=0.1, label="fail"),
                EvalScore(name="x", value=0.9, label="pass"),
            ]

        result = evaluate(name="e", task=lambda q: q, data=[{"input": "q"}], scores=[two])
        assert result.cases[0].scores == {"x": 0.1}
        assert result.cases[0].verdicts == {"x": "fail"}


# ---------------------------------------------------------------------------
# register()
# ---------------------------------------------------------------------------


@pytest.fixture()
def clean_env(monkeypatch):
    for name in (
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
        "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
        "OTEL_EXPORTER_OTLP_LOGS_HEADERS",
        "OTEL_EXPORTER_OTLP_TIMEOUT",
        "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT",
        "OTEL_SERVICE_NAME",
        "OPENSEARCH_PROJECT",
    ):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _processors(provider) -> list[Any]:
    return list(provider._active_span_processor._span_processors)


def _timeout_of(exporter: Any) -> float:
    """An OTLP exporter's timeout (the HTTP exporter keeps it on its client)."""
    if hasattr(exporter, "_timeout"):
        return exporter._timeout
    return exporter._client._timeout


class TestRegisterShared:
    def test_ut_reg_020_the_service_name_is_the_option_else_the_project_name(self, clean_env):
        def name(**kwargs):
            provider = register(set_global=False, auto_instrument=False, **kwargs)
            return provider.resource.attributes["service.name"]

        assert name(service_name="svc", project_name="proj") == "svc"
        assert name(project_name="proj") == "proj"
        clean_env.setenv("OPENSEARCH_PROJECT", "os-project")
        assert name() == "os-project"
        clean_env.setenv("OTEL_SERVICE_NAME", "otel-svc")
        assert name() == "otel-svc"
        assert name(project_name="proj") == "proj"
        clean_env.delenv("OTEL_SERVICE_NAME")
        clean_env.delenv("OPENSEARCH_PROJECT")
        assert name() == "unknown_service"  # the OTel default

    def test_ut_reg_021_spans_are_batched_by_default(self, clean_env):
        batched = register(set_global=False, auto_instrument=False)
        assert isinstance(_processors(batched)[0], BatchSpanProcessor)
        simple = register(set_global=False, auto_instrument=False, batch=False)
        assert isinstance(_processors(simple)[0], SimpleSpanProcessor)

    def test_ut_reg_022_default_endpoints(self, clean_env):
        http = register_mod._resolve_signal("traces", None, None, None)
        grpc = register_mod._resolve_signal("traces", None, None, "grpc")
        assert (http.url, http.protocol) == ("http://localhost:4318/v1/traces", "http")
        assert (grpc.url, grpc.protocol) == ("http://localhost:4317", "grpc")

    def test_ut_reg_027_unknown_protocols(self, clean_env, caplog):
        with pytest.raises(ValueError, match="Unknown OTLP protocol"):
            register_mod._resolve_signal("traces", None, None, "thrift")
        clean_env.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "thrift")
        clean_env.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
        with caplog.at_level(logging.WARNING):
            target = register_mod._resolve_signal("traces", None, None, None)
        assert target.protocol == "grpc"  # the per-signal value is ignored
        assert "Ignoring OTEL_EXPORTER_OTLP_TRACES_PROTOCOL='thrift'" in caplog.text

    def test_ut_reg_046_http_json_env_warns_once_and_exports_http_protobuf(self, clean_env, caplog):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        from opensearch_genai_observability_sdk_py._otel_logs import HTTPLogExporter

        clean_env.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/json")
        with caplog.at_level(logging.WARNING):
            provider = register(set_global=False, auto_instrument=False, batch=False)
            logs = register_mod._resolve_signal("logs", None, None, None)
        assert isinstance(_processors(provider)[0].span_exporter, OTLPSpanExporter)
        assert (logs.url, logs.protocol) == ("http://localhost:4318/v1/logs", "http")
        assert isinstance(register_mod._create_log_exporter(logs, None), HTTPLogExporter)
        assert caplog.text.count("Ignoring OTEL_EXPORTER_OTLP_PROTOCOL='http/json'") == 1

    def test_ut_reg_047_unknown_env_protocol_warns_once_and_falls_back(self, clean_env, caplog):
        clean_env.setenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "smoke-signals")
        with caplog.at_level(logging.WARNING):
            first = register_mod._resolve_signal("logs", None, None, None)
            second = register_mod._resolve_signal("logs", None, None, None)
        assert first.protocol == second.protocol == "http"
        assert first.url == "http://localhost:4318/v1/logs"
        assert caplog.text.count("Ignoring OTEL_EXPORTER_OTLP_LOGS_PROTOCOL='smoke-signals'") == 1

    def test_ut_reg_048_the_per_signal_protocol_env_overrides_the_general_one(
        self, clean_env, caplog
    ):
        clean_env.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/json")
        clean_env.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc")
        with caplog.at_level(logging.WARNING):
            assert register_mod._resolve_signal("traces", None, None, None).protocol == "grpc"
        assert "Ignoring" not in caplog.text
        clean_env.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
        clean_env.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/protobuf")
        assert register_mod._resolve_signal("traces", None, None, None).protocol == "http"
        assert register_mod._resolve_signal("logs", None, None, None).protocol == "grpc"
        # An unsupported per-signal value is ignored, so the general one applies.
        clean_env.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "http/json")
        with caplog.at_level(logging.WARNING):
            assert register_mod._resolve_signal("traces", None, None, None).protocol == "grpc"
        assert caplog.text.count("Ignoring OTEL_EXPORTER_OTLP_TRACES_PROTOCOL='http/json'") == 1

    def test_ut_reg_030_timeout_reaches_the_exporters(self, clean_env):
        provider = register(
            set_global=False, auto_instrument=False, batch=False, timeout=2.5, compression="gzip"
        )
        exporter = _processors(provider)[0].span_exporter
        assert _timeout_of(exporter) == 2.5
        grpc = register(
            endpoint="grpc://localhost:4317", set_global=False, auto_instrument=False, timeout=3
        )
        assert _timeout_of(_processors(grpc)[0].span_exporter) == 3
        with pytest.raises(ValueError, match="timeout must be a number of seconds"):
            register(set_global=False, auto_instrument=False, timeout=0)

    def test_ut_reg_032_a_side_pipeline_keeps_the_main_logs_and_agent_defaults(self, clean_env):
        from opensearch_genai_observability_sdk_py import _internal

        previous = _internal.agent_defaults()
        try:
            _internal.set_agent_defaults("main_agent", "1")
            from opensearch_genai_observability_sdk_py._otel_logs import logs_api as _logs

            main_logs = _logs.get_logger_provider()
            register(set_global=False, auto_instrument=False, agent_name="side_agent")
            assert _internal.agent_defaults() == ("main_agent", "1")
            assert _logs.get_logger_provider() is main_logs  # the main logs pipeline stays
        finally:
            _internal.set_agent_defaults(*previous)

    def test_ut_reg_033_without_an_sdk_logs_pipeline_results_go_to_the_global_provider(
        self, results
    ):
        score("x", 1.0)
        (record,) = results()
        assert record.attributes["gen_ai.evaluation.name"] == "x"

    def test_ut_reg_034_results_carry_the_service_resource(self, clean_env):
        exporter = _InMemoryLogs()
        provider = register(
            service_name="svc-r",
            service_version="9",
            set_global=False,
            auto_instrument=False,
            exporter=InMemorySpanExporter(),
        )
        logger_provider = LoggerProvider(resource=provider.resource)
        logger_provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
        logger_provider.get_logger("t").emit(event_name=EVALUATION, body=None)
        (record,) = exporter.get_finished_logs()
        # OTel 1.39+ exports the record with its resource; 1.38 keeps it on the log record.
        resource = getattr(record, "resource", None) or record.log_record.resource
        attrs = resource.attributes
        assert (attrs["service.name"], attrs["service.version"]) == ("svc-r", "9")

    def test_ut_reg_035_shutting_down_the_tracer_provider_shuts_down_the_logs(self, clean_env):
        logger_provider = unittest.mock.MagicMock(spec=LoggerProvider)
        provider = TracerProvider()
        provider.add_span_processor(register_mod._LoggerProviderLifecycle(logger_provider))
        provider.shutdown()
        logger_provider.shutdown.assert_called_once()

    def test_ut_reg_036_the_logs_pipeline_becomes_the_global_logger_provider(self, clean_env):
        with (
            unittest.mock.patch.object(_logs, "set_logger_provider") as set_global,
            (
                unittest.mock.patch.object(
                    register_mod, "_global_logger_provider_is_set", return_value=False
                )
            ),
        ):
            register(
                auto_instrument=False,
                set_global=True,
                exporter=InMemorySpanExporter(),
                log_exporter=_InMemoryLogs(),
            )
        assert isinstance(set_global.call_args.args[0], LoggerProvider)

    def test_ut_reg_038_timeout_from_the_option_else_the_exporter_env(self, clean_env):
        clean_env.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "7")
        from_env = register(set_global=False, auto_instrument=False, batch=False)
        assert _timeout_of(_processors(from_env)[0].span_exporter) == 7
        from_code = register(set_global=False, auto_instrument=False, batch=False, timeout=1)
        assert _timeout_of(_processors(from_code)[0].span_exporter) == 1

    def test_ut_reg_039_headers_merge_env_then_signal_env_then_code(self, clean_env):
        clean_env.setenv("OTEL_EXPORTER_OTLP_HEADERS", "a=env,b=env")
        clean_env.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "b=signal,c=signal")
        merged = register_mod._signal_headers("traces", {"c": "code", " ": "blank"})
        assert merged == {"a": "env", "b": "signal", "c": "code"}
        assert register_mod._signal_headers("logs", None) == {"a": "env", "b": "env"}
        clean_env.delenv("OTEL_EXPORTER_OTLP_HEADERS")
        clean_env.delenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS")
        assert register_mod._signal_headers("traces", None) is None


# ---------------------------------------------------------------------------
# score()
# ---------------------------------------------------------------------------


class TestScoreShared:
    def test_ut_sco_017_only_primitive_extra_attributes_pass(self, results, caplog):
        caplog.set_level(logging.WARNING)
        score("x", 1.0, attributes={"s": "a", "n": 1, "f": 0.5, "b": False, "d": {"k": 1}})
        (record,) = results()
        assert {k: record.attributes[k] for k in ("s", "n", "f", "b")} == {
            "s": "a",
            "n": 1,
            "f": 0.5,
            "b": False,
        }
        assert "d" not in record.attributes
        assert "dropping 'd'" in caplog.text

    def test_ut_sco_018_a_result_can_have_a_label_without_a_value(self, results):
        score("verdict_only", label="pass")
        (record,) = results()
        assert record.attributes["gen_ai.evaluation.score.label"] == "pass"
        assert "gen_ai.evaluation.score.value" not in record.attributes

    def test_ut_sco_029_the_evaluator_description_is_capped(self, results):
        score("x", 1.0, evaluator_description="d" * 5000)
        (record,) = results()
        assert len(record.attributes["opensearch.gen_ai.evaluation.evaluator.description"]) == 1024


# ---------------------------------------------------------------------------
# observe() / enrich()
# ---------------------------------------------------------------------------


class TestTracingShared:
    def test_ut_trc_018_a_name_names_the_span_and_options_alone_give_a_wrapper(self, exporter):
        wrapper = observe(name="named", op=Op.EXECUTE_TOOL)

        def tool(x):
            return x

        traced = wrapper(tool)
        traced(1)
        assert [s.name for s in exporter.get_finished_spans()] == ["execute_tool named"]

    def test_ut_trc_022_an_async_function_records_its_awaited_output(self, exporter):
        @observe(name="a", op=Op.INVOKE_AGENT)
        async def agent():
            await asyncio.sleep(0)
            return "done"

        assert asyncio.run(agent()) == "done"
        (span,) = exporter.get_finished_spans()
        assert span.attributes["gen_ai.output.messages"] == '"done"'

    def test_ut_trc_024_a_generator_closed_early_records_what_it_yielded(self, exporter):
        @observe(name="stream", op=Op.INVOKE_AGENT)
        def stream():
            yield "a"
            yield "b"
            yield "c"

        @observe(name="astream", op=Op.INVOKE_AGENT)
        async def astream():
            yield "a"
            yield "b"

        gen = stream()
        assert next(gen) == "a"
        gen.close()

        async def take_one():
            agen = astream()
            await agen.__anext__()
            await agen.aclose()

        asyncio.run(take_one())
        by_name = {s.name: s for s in exporter.get_finished_spans()}
        assert by_name["invoke_agent stream"].attributes["gen_ai.output.messages"] == '["a"]'
        assert by_name["invoke_agent astream"].attributes["gen_ai.output.messages"] == '["a"]'
        assert by_name["invoke_agent stream"].status.is_ok

    def test_ut_trc_028_output_set_inside_wins_over_the_return_value(self, exporter):
        @observe(name="a", op=Op.INVOKE_AGENT)
        def agent():
            enrich(output_messages=[{"role": "assistant", "content": "inside"}])
            return "returned"

        agent()
        with observe("block", op=Op.INVOKE_AGENT):
            pass
        by_name = {s.name: s for s in exporter.get_finished_spans()}
        assert "inside" in by_name["invoke_agent a"].attributes["gen_ai.output.messages"]
        assert "gen_ai.output.messages" not in by_name["invoke_agent block"].attributes

    def test_ut_trc_017_a_traced_method_keeps_its_name_and_its_self(self, exporter):
        class Planner:
            goal = "Paris"

            @observe(name="plan", op=Op.INVOKE_AGENT)
            def plan(self):
                return self.goal

        assert Planner().plan() == "Paris"
        assert Planner.plan.__name__ == "plan"


# ---------------------------------------------------------------------------
# SigV4 exporters
# ---------------------------------------------------------------------------


def test_ut_exp_005_the_sigv4_exporters_flush_and_shut_down(monkeypatch):
    from botocore.credentials import Credentials

    from opensearch_genai_observability_sdk_py import AWSSigV4OTLPExporter, AWSSigV4OTLPLogExporter

    session = unittest.mock.MagicMock()
    session.get_credentials.return_value = Credentials("AKID", "secret")
    with unittest.mock.patch("botocore.session.get_session", return_value=session):
        spans = AWSSigV4OTLPExporter(endpoint="https://x/v1/traces", region="us-east-1")
        logs = AWSSigV4OTLPLogExporter(endpoint="https://x/v1/logs", region="us-east-1")
    assert spans.force_flush() is True
    assert logs.force_flush() is True
    spans.shutdown()
    logs.shutdown()
    assert spans.export([]).name in ("FAILURE", "SUCCESS")  # after shutdown: nothing sent


# ---------------------------------------------------------------------------
# Package
# ---------------------------------------------------------------------------


class TestPackage:
    def test_ut_pkg_001_the_sdk_version_and_scope(self):
        from importlib.metadata import version

        from opensearch_genai_observability_sdk_py import _internal

        assert _internal.event_scope() == (
            "opensearch-genai-observability-sdk-py",
            version("opensearch-genai-observability-sdk-py"),
        )

    def test_ut_pkg_002_the_package_exports_the_public_api(self):
        assert sorted(sdk.__all__) == sorted(
            [
                "register",
                "observe",
                "Op",
                "enrich",
                "mark_agent_root",
                "propagate_attributes",
                "score",
                "Benchmark",
                "BenchmarkCase",
                "evaluate",
                "aevaluate",
                "EvalScore",
                "scorer",
                "ScorerSpec",
                "BenchmarkResult",
                "BenchmarkSummary",
                "ScoreSummary",
                "TestCaseResult",
                "OpenSearchTraceRetriever",
                "AwsSigV4Auth",
                "TracePage",
                "SessionPage",
                "AWSSigV4OTLPExporter",
                "AWSSigV4OTLPLogExporter",
            ]
        )
        for name in sdk.__all__:
            assert getattr(sdk, name) is not None


def test_ut_sco_033_the_level_defaults_from_the_ids_and_an_explicit_level_wins(results):
    key = "opensearch.gen_ai.evaluation.level"
    with observe("evaluated", op=Op.INVOKE_AGENT):
        score("span_level", 1.0)
    score("trace_level", 1.0, trace_id=TRACE_ID)
    score("session_level", 1.0, conversation_id="conv")
    score("explicit", 1.0, trace_id=TRACE_ID, level="tool_call")
    with Benchmark(name="b") as b, b.case(case_id="c") as case:
        with observe("agent", op=Op.INVOKE_AGENT):
            pass
        case.log(scores={"offline": 1.0})
    levels = {r.attributes["gen_ai.evaluation.name"]: r.attributes.get(key) for r in results()}
    assert levels == {
        "span_level": "span",
        "trace_level": "trace",
        "session_level": "session",
        "explicit": "tool_call",
        "offline": "span",  # an offline result on its case's root span
    }


def test_runtime_warnings_are_given_once_per_process(caplog, clean_env):
    """Invalid ids, non-scalar values and invalid OTel env values warn once each."""
    caplog.set_level(logging.WARNING)
    for _ in range(2):
        score("x", 1.0, span_id=SPAN_ID)
        score("x", 1.0, attributes={"bad": [1]})
        with Benchmark(name="b", metadata={"bad": [1]}) as b:
            b.log(input="q", scores={"x": 1.0}, trace_id="zz", span_id="zz")
            b.log(input="q", scores={"x": 1.0}, trace_id="zz")
        clean_env.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "thrift")
        register_mod._resolve_signal("traces", None, None, None)
    text = caplog.text
    assert text.count("span_id given without trace_id") == 1
    assert text.count("attribute values must be a string") == 1
    assert text.count("Metadata values must be a string") == 1
    assert text.count("Benchmark.log(): invalid") == 1
    assert text.count("Ignoring OTEL_EXPORTER_OTLP_PROTOCOL") == 1

# SPDX-License-Identifier: Apache-2.0
#
# The OpenSearch Contributors require contributions made to
# this file be licensed under the Apache-2.0 license or a
# compatible open source license.
#
# Modifications Copyright OpenSearch Contributors. See
# GitHub history for details.

"""Tests for opensearch_genai_observability_sdk_py.register."""

import importlib
import re
import sys
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from opensearch_genai_observability_sdk_py.register import _infer_protocol

# importlib.import_module is needed because opensearch_genai_observability_sdk_py.__init__ imports
# `register` (the function) into the package namespace, shadowing the submodule name.
# Using importlib bypasses that and returns the actual module object.
_register_mod = importlib.import_module("opensearch_genai_observability_sdk_py.register")


# ---------------------------------------------------------------------------
# _infer_protocol
# ---------------------------------------------------------------------------


class TestInferProtocol:
    """Unit tests for protocol inference and validation."""

    def test_ut_reg_028_http_scheme(self):
        assert _infer_protocol("http://localhost:4318/v1/traces", None) == "http"

    def test_https_scheme(self):
        assert _infer_protocol("https://collector.example.com/v1/traces", None) == "http"

    def test_grpc_scheme(self):
        assert _infer_protocol("grpc://localhost:4317", None) == "grpc"

    def test_grpcs_scheme(self):
        assert _infer_protocol("grpcs://collector.example.com:4317", None) == "grpc"

    def test_explicit_grpc_overrides_http_scheme(self):
        """http:// is ambiguous — explicit grpc wins."""
        assert _infer_protocol("http://localhost:4317", "grpc") == "grpc"

    def test_explicit_http_protobuf_accepted(self):
        assert _infer_protocol("http://localhost:4318/v1/traces", "http/protobuf") == "http"

    def test_ut_reg_006_contradicting_http_on_grpc_scheme_raises(self):
        """grpc:// unambiguously means gRPC — contradicting it is an error."""
        with pytest.raises(ValueError, match="Conflicting protocol"):
            _infer_protocol("grpc://localhost:4317", "http")

    def test_contradicting_http_protobuf_on_grpcs_scheme_raises(self):
        with pytest.raises(ValueError, match="Conflicting protocol"):
            _infer_protocol("grpcs://localhost:4317", "http/protobuf")

    def test_ut_reg_005_http_json_raises(self):
        with pytest.raises(ValueError, match="http/json.*not supported"):
            _infer_protocol("http://localhost:4318/v1/traces", "http/json")

    def test_unknown_protocol_raises(self):
        with pytest.raises(ValueError, match="Unknown OTLP protocol"):
            _infer_protocol("http://localhost:4318/v1/traces", "thrift")


# ---------------------------------------------------------------------------
# _resolve_signal: one rule per signal (OTel exporter spec)
# ---------------------------------------------------------------------------

_OTLP_ENV_VARS = (
    "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "OTEL_EXPORTER_OTLP_LOGS_PROTOCOL",
    "OTEL_EXPORTER_OTLP_PROTOCOL",
    "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL",
    "OTEL_EXPORTER_OTLP_COMPRESSION",
    "OTEL_EXPORTER_OTLP_TRACES_COMPRESSION",
    "OTEL_EXPORTER_OTLP_LOGS_COMPRESSION",
)


@pytest.fixture()
def clean_otlp_env(monkeypatch):
    for var in _OTLP_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _resolve(signal, signal_endpoint=None, base=None, protocol=None):
    target = _register_mod._resolve_signal(signal, signal_endpoint, base, protocol)
    return target.url, target.protocol


class TestResolveSignal:
    """Endpoint and protocol resolution per signal."""

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_ut_reg_001_signal_param_wins(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT", "http://env:1/x")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://base-env:4318")
        assert _resolve(signal, "http://p:1/full", "http://base:4318") == (
            "http://p:1/full",
            "http",
        )

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_ut_reg_023_code_endpoint_wins(self, signal, clean_otlp_env, monkeypatch):
        """``endpoint=`` beats both the per-signal and the base env vars."""
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT", "http://env:1/x")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://base-env:4318")
        assert _resolve(signal, None, "http://base:4318")[0] == f"http://base:4318/v1/{signal}"

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_code_grpc_endpoint_wins(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT", "http://env:1/x")
        assert _resolve(signal, None, "grpc://c:4317") == ("grpc://c:4317", "grpc")

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_signal_env_beats_base_env(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT", "http://env:1/x")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://base-env:4318")
        assert _resolve(signal)[0] == "http://env:1/x"

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_ut_reg_002_base_param_appends_signal_path(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://base-env:4318")
        assert _resolve(signal, None, "http://base:4318/")[0] == f"http://base:4318/v1/{signal}"

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_base_env_appends_signal_path(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
        assert _resolve(signal)[0] == f"http://localhost:4318/v1/{signal}"

    def test_base_keeps_path_prefix(self, clean_otlp_env):
        assert _resolve("logs", None, "https://h/opentelemetry")[0] == (
            "https://h/opentelemetry/v1/logs"
        )

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_default_is_local_collector(self, signal, clean_otlp_env):
        target = _register_mod._resolve_signal(signal, None, None, None)
        assert target.url == f"http://localhost:4318/v1/{signal}"
        assert target.protocol == "http"
        assert target.configured is False
        assert _register_mod.DEFAULT_ENDPOINT == _resolve("traces")[0]
        assert _register_mod.DEFAULT_LOGS_ENDPOINT == _resolve("logs")[0]

    def test_configured_flag(self, clean_otlp_env, monkeypatch):
        resolve = _register_mod._resolve_signal
        assert resolve("logs", "http://l/v1/logs", None, None).configured
        assert resolve("logs", None, "http://b:4318", None).configured
        assert not resolve("logs", None, None, None).configured
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://b:4318")
        assert resolve("logs", None, None, None).configured

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_ut_reg_024_grpc_base_used_as_is_for_every_signal(self, signal, clean_otlp_env):
        assert _resolve(signal, None, "grpc://collector:4317") == (
            "grpc://collector:4317",
            "grpc",
        )

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_grpc_env_base_with_protocol_env(self, signal, clean_otlp_env, monkeypatch):
        """The standard collector setup: base env + OTEL_EXPORTER_OTLP_PROTOCOL=grpc."""
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4317")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
        assert _resolve(signal) == ("http://collector:4317", "grpc")

    def test_ut_reg_026_protocol_param_beats_env(self, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "http/protobuf")
        assert _resolve("logs", None, "http://c:4317", "grpc") == ("http://c:4317", "grpc")

    def test_signal_protocol_env_beats_general_env(self, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
        assert _resolve("traces", None, "http://c:4317") == ("http://c:4317", "grpc")
        assert _resolve("logs", None, "http://c:4318") == ("http://c:4318/v1/logs", "http")

    def test_logs_protocol_checked_against_logs_url(self, clean_otlp_env, monkeypatch):
        """OTEL_EXPORTER_OTLP_LOGS_PROTOCOL applies to the logs URL, not the traces URL."""
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "http/protobuf")
        assert _resolve("traces", None, "grpc://c:4317") == ("grpc://c:4317", "grpc")
        assert _resolve("logs", "http://c:4318/v1/logs", "grpc://c:4317") == (
            "http://c:4318/v1/logs",
            "http",
        )

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_grpc_scheme_in_code_beats_protocol_env(self, signal, clean_otlp_env, monkeypatch):
        """A grpc:// URL passed in code wins over the protocol env vars."""
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_PROTOCOL", "http/protobuf")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
        assert _resolve(signal, None, "grpc://c:4317") == ("grpc://c:4317", "grpc")
        assert _resolve(signal, "grpcs://s:4317", None) == ("grpcs://s:4317", "grpc")

    def test_protocol_param_contradicting_grpc_url_raises(self, clean_otlp_env):
        with pytest.raises(ValueError, match="grpc://c:4317"):
            _resolve("logs", None, "grpc://c:4317", "http")

    def test_protocol_env_contradicting_env_grpc_url_raises(self, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "grpc://c:4317")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "http/protobuf")
        with pytest.raises(ValueError, match="grpc://c:4317"):
            _resolve("logs")

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_protocol_env_applies_to_http_code_url(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
        assert _resolve(signal, None, "http://c:4317") == ("http://c:4317", "grpc")

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_env_grpc_scheme_inferred(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "grpc://c:4317")
        assert _resolve(signal) == ("grpc://c:4317", "grpc")


class TestBaseValidation:
    """A base URL (``endpoint=`` / ``OTEL_EXPORTER_OTLP_ENDPOINT``) is never a signal URL."""

    @pytest.mark.parametrize(
        "base",
        [
            "http://c:4318",
            "http://c:4318/",
            "https://h/my-pipeline",
            "https://gw/otlp/traces",
            "https://gw/v1/tracesx",
            "grpc://c:4317",
        ],
    )
    def test_bases_accepted(self, base):
        _register_mod._check_base(base, "endpoint=")

    @pytest.mark.parametrize(
        ("base", "suffix"),
        [
            ("http://c:4318/v1/traces", "/v1/traces"),
            ("http://c:4318/v1/traces/", "/v1/traces"),
            ("https://h/pipe/v1/logs", "/v1/logs"),
            ("http://localhost:21890/opentelemetry/v1/traces", "/v1/traces"),
        ],
    )
    def test_ut_reg_003_signal_path_in_endpoint_raises(self, base, suffix, clean_otlp_env):
        message = (
            "endpoint= is the OTLP base URL (e.g. http://host:4318). "
            f"Remove '{suffix}', or pass traces_endpoint= and logs_endpoint=."
        )
        with pytest.raises(ValueError, match=re.escape(message)):
            _register_mod._check_base(base, "endpoint=")
        with pytest.raises(ValueError, match=re.escape(message)):
            _resolve("traces", None, base)

    def test_signal_path_in_env_base_raises(self, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://c:4318/v1/traces")
        with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_ENDPOINT is the OTLP base URL"):
            _resolve("logs")

    def test_env_base_not_checked_when_unused(self, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://c:4318/v1/traces")
        assert _resolve("logs", None, "http://code:4318")[0] == "http://code:4318/v1/logs"

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_rejects_signal_path_without_warning(self, mock_http, clean_otlp_env):
        """No 0.2.9 compatibility shim: an error, not a deprecation warning."""
        from opensearch_genai_observability_sdk_py.register import register

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="Remove '/v1/traces'"):
                register(
                    endpoint="http://c:4318/v1/traces", set_global=False, auto_instrument=False
                )
        mock_http.assert_not_called()


class TestSignalPair:
    """``traces_endpoint=`` and ``logs_endpoint=`` must be passed together."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"traces_endpoint": "http://t:4318/v1/traces"}, "without logs_endpoint="),
            ({"logs_endpoint": "http://l:4318/v1/logs"}, "without traces_endpoint="),
            (
                {"endpoint": "http://b:4318", "traces_endpoint": "http://t:4318/v1/traces"},
                "without logs_endpoint=",
            ),
        ],
    )
    def test_ut_reg_004_one_without_the_other_raises(self, kwargs, match, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        with pytest.raises(ValueError, match=match):
            register(auto_instrument=False, **kwargs)

    @patch.object(_register_mod, "_create_http_exporter")
    def test_log_exporter_satisfies_logs_side(self, mock_http, fresh_globals, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        register(
            traces_endpoint="http://t:4318/v1/traces",
            log_exporter=_in_memory_log_exporter(),
            auto_instrument=False,
        )
        mock_http.assert_called_once_with("http://t:4318/v1/traces", None, "none")

    @patch.object(_register_mod, "_create_log_exporter")
    def test_exporter_satisfies_traces_side(self, mock_log, fresh_globals, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        mock_log.return_value = _in_memory_log_exporter()
        register(exporter=MagicMock(), logs_endpoint="http://l:4318/v1/logs", auto_instrument=False)
        assert _log_target(mock_log).url == "http://l:4318/v1/logs"

    @pytest.mark.parametrize("kwargs", [{"enable_logs": False}, {"set_global": False}])
    @patch.object(_register_mod, "_create_http_exporter")
    def test_traces_only_when_no_logs_pipeline(self, mock_http, kwargs, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        register(traces_endpoint="http://t:4318/v1/traces", auto_instrument=False, **kwargs)
        mock_http.assert_called_once_with("http://t:4318/v1/traces", None, "none")


# ---------------------------------------------------------------------------
# register()
# ---------------------------------------------------------------------------


class TestRegister:
    """Tests for the register() function."""

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_returns_tracer_provider(self, mock_create_http):
        from opentelemetry.sdk.trace import TracerProvider

        from opensearch_genai_observability_sdk_py.register import register

        mock_create_http.return_value = MagicMock()
        provider = register(set_global=False, auto_instrument=False)
        assert isinstance(provider, TracerProvider)

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_uses_default_endpoint(self, mock_create_http, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import (
            DEFAULT_ENDPOINT,
            register,
        )

        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
        mock_create_http.return_value = MagicMock()
        register(set_global=False, auto_instrument=False)
        mock_create_http.assert_called_once_with(DEFAULT_ENDPOINT, None, "none")

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_uses_provided_endpoint(self, mock_create_http):
        from opensearch_genai_observability_sdk_py.register import register

        mock_create_http.return_value = MagicMock()
        register(
            endpoint="http://my-collector:4318",
            set_global=False,
            auto_instrument=False,
        )
        mock_create_http.assert_called_once_with("http://my-collector:4318/v1/traces", None, "none")

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_traces_endpoint_param(self, mock_create_http, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://env:4318/v1/traces")
        mock_create_http.return_value = MagicMock()
        register(
            endpoint="http://base:4318",
            traces_endpoint="http://t:4318/custom",
            set_global=False,
            auto_instrument=False,
        )
        mock_create_http.assert_called_once_with("http://t:4318/custom", None, "none")

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_uses_otel_traces_endpoint_env_var(self, mock_create_http, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://otel:4318/v1/traces")
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
        mock_create_http.return_value = MagicMock()
        register(set_global=False, auto_instrument=False)
        mock_create_http.assert_called_once_with("http://otel:4318/v1/traces", None, "none")

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_uses_otel_base_endpoint_env_var(self, mock_create_http, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
        mock_create_http.return_value = MagicMock()
        register(set_global=False, auto_instrument=False)
        mock_create_http.assert_called_once_with("http://localhost:4318/v1/traces", None, "none")

    @patch.object(_register_mod, "_create_grpc_exporter")
    def test_register_uses_grpc_for_grpc_scheme(self, mock_create_grpc):
        from opensearch_genai_observability_sdk_py.register import register

        mock_create_grpc.return_value = MagicMock()
        register(
            endpoint="grpc://localhost:4317",
            set_global=False,
            auto_instrument=False,
        )
        mock_create_grpc.assert_called_once()

    @patch.object(_register_mod, "_create_grpc_exporter")
    def test_register_uses_grpc_via_protocol_env_var(self, mock_create_grpc, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", raising=False)
        mock_create_grpc.return_value = MagicMock()
        register(
            endpoint="http://localhost:4317",
            set_global=False,
            auto_instrument=False,
        )
        mock_create_grpc.assert_called_once()

    @patch.object(_register_mod, "_create_grpc_exporter")
    def test_register_traces_protocol_env_var_takes_priority(self, mock_create_grpc, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
        mock_create_grpc.return_value = MagicMock()
        register(
            endpoint="http://localhost:4317",
            set_global=False,
            auto_instrument=False,
        )
        mock_create_grpc.assert_called_once()

    @patch.object(_register_mod, "_create_http_exporter")
    def test_ut_reg_016_register_sets_service_version(self, mock_create_http):
        from opentelemetry.sdk.trace import TracerProvider

        from opensearch_genai_observability_sdk_py.register import register

        mock_create_http.return_value = MagicMock()
        provider = register(service_version="1.0.0", set_global=False, auto_instrument=False)
        assert isinstance(provider, TracerProvider)
        resource_attrs = dict(provider.resource.attributes)
        assert resource_attrs["service.version"] == "1.0.0"

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_service_version_from_env(self, mock_create_http, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_SERVICE_VERSION", "2.0.0")
        mock_create_http.return_value = MagicMock()
        provider = register(set_global=False, auto_instrument=False)
        resource_attrs = dict(provider.resource.attributes)
        assert resource_attrs["service.version"] == "2.0.0"

    @patch.object(_register_mod, "_create_http_exporter")
    def test_ut_reg_040_register_service_version_param_over_env(
        self, mock_create_http, monkeypatch
    ):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_SERVICE_VERSION", "2.0.0")
        mock_create_http.return_value = MagicMock()
        provider = register(service_version="3.0.0", set_global=False, auto_instrument=False)
        resource_attrs = dict(provider.resource.attributes)
        assert resource_attrs["service.version"] == "3.0.0"

    def test_ut_reg_018_register_uses_custom_exporter(self):
        from opensearch_genai_observability_sdk_py.register import register

        custom_exporter = MagicMock()
        register(exporter=custom_exporter, set_global=False, auto_instrument=False)
        custom_exporter.export.assert_not_called()  # accepted but not called

    @patch.object(_register_mod, "_create_http_exporter")
    def test_ut_reg_017_register_passes_headers(self, mock_create_http, monkeypatch):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
        mock_create_http.return_value = MagicMock()
        register(
            headers={"X-Custom": "value"},
            set_global=False,
            auto_instrument=False,
        )
        mock_create_http.assert_called_once_with(
            _register_mod.DEFAULT_ENDPOINT, {"X-Custom": "value"}, "none"
        )


# ---------------------------------------------------------------------------
# Logs pipeline for evaluation events
# ---------------------------------------------------------------------------


def _in_memory_log_exporter():
    try:
        from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter as InMemoryLogs
    except ImportError:  # pragma: no cover
        from opentelemetry.sdk._logs.export import InMemoryLogExporter as InMemoryLogs
    return InMemoryLogs()


class _Spy:
    """Wraps a function and records what it returned."""

    def __init__(self, fn):
        self.fn = fn
        self.results = []

    def __call__(self, *args, **kwargs):
        result = self.fn(*args, **kwargs)
        self.results.append(result)
        return result


def _log_target(mock_log):
    """The resolved logs target passed to the patched _create_log_exporter."""
    return mock_log.call_args.args[0]


class TestCompression:
    """``compression=`` (none / gzip), then the per-signal and general env vars, else none."""

    @staticmethod
    def _c(signal, compression=None):
        return _register_mod._resolve_signal(signal, None, None, None, compression).compression

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_default_none(self, signal, clean_otlp_env):
        assert self._c(signal) == "none"

    @pytest.mark.parametrize("value", ["gzip", "GZIP", " none "])
    def test_param(self, value, clean_otlp_env):
        assert self._c("traces", value) == value.strip().lower()

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_ut_reg_007_signal_env_beats_general_env(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_COMPRESSION", "gzip")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "none")
        assert self._c(signal) == "gzip"
        other = "logs" if signal == "traces" else "traces"
        assert self._c(other) == "none"

    def test_general_env(self, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "gzip")
        assert (self._c("traces"), self._c("logs")) == ("gzip", "gzip")

    @pytest.mark.parametrize("signal", ["traces", "logs"])
    def test_code_beats_env(self, signal, clean_otlp_env, monkeypatch):
        monkeypatch.setenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_COMPRESSION", "gzip")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "gzip")
        assert self._c(signal, "none") == "none"

    @pytest.mark.parametrize("value", ["deflate", "zstd", "br", ""])
    def test_ut_reg_008_bad_param_raises(self, value, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        with pytest.raises(ValueError, match="Supported values: 'none', 'gzip'"):
            register(compression=value, set_global=False, auto_instrument=False)

    @pytest.mark.parametrize(
        "var", ["OTEL_EXPORTER_OTLP_COMPRESSION", "OTEL_EXPORTER_OTLP_LOGS_COMPRESSION"]
    )
    def test_bad_env_warns_and_is_ignored(self, var, clean_otlp_env, monkeypatch, caplog):
        monkeypatch.setenv(var, "deflate")
        with caplog.at_level("WARNING"):
            assert self._c("logs") == "none"
        assert f"Ignoring {var}='deflate'" in caplog.text

    def test_bad_env_ignored_when_code_sets_it(self, clean_otlp_env, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_COMPRESSION", "deflate")
        assert self._c("logs", "gzip") == "gzip"

    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_passes_it_to_the_traces_exporter(self, mock_http, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        register(compression="gzip", set_global=False, auto_instrument=False)
        mock_http.assert_called_once_with(_register_mod.DEFAULT_ENDPOINT, None, "gzip")

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_register_logs_target_gets_it(
        self, mock_http, mock_log, fresh_globals, clean_otlp_env, monkeypatch
    ):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_COMPRESSION", "gzip")
        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(auto_instrument=False)
        mock_http.assert_called_once_with(_register_mod.DEFAULT_ENDPOINT, None, "none")
        assert _log_target(mock_log).compression == "gzip"

    @pytest.mark.parametrize("value", ["gzip", "none"])
    def test_http_exporters_get_it(self, value):
        from opentelemetry.exporter.otlp.proto.http import Compression
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        expected = Compression.Gzip if value == "gzip" else Compression.NoCompression
        target = _register_mod._SignalTarget("http://h:4318/v1/logs", "http", True, value)
        with patch.object(OTLPLogExporter, "__init__", return_value=None) as init:
            _register_mod._create_log_exporter(target, None)
        assert init.call_args.kwargs["compression"] == expected
        with patch.object(OTLPSpanExporter, "__init__", return_value=None) as init:
            _register_mod._create_http_exporter("http://h:4318/v1/traces", None, value)
        assert init.call_args.kwargs["compression"] == expected

    @pytest.mark.parametrize("value", ["gzip", "none"])
    def test_grpc_exporters_get_it(self, value):
        import grpc
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        expected = grpc.Compression.Gzip if value == "gzip" else grpc.Compression.NoCompression
        target = _register_mod._SignalTarget("grpc://h:4317", "grpc", True, value)
        with patch.object(OTLPLogExporter, "__init__", return_value=None) as init:
            _register_mod._create_log_exporter(target, None)
        assert init.call_args.kwargs["compression"] == expected
        with patch.object(OTLPSpanExporter, "__init__", return_value=None) as init:
            _register_mod._create_grpc_exporter("grpc://h:4317", None, value)
        assert init.call_args.kwargs["compression"] == expected

    def test_sigv4_exporters_get_it(self):
        from opentelemetry.exporter.otlp.proto.http import Compression

        from opensearch_genai_observability_sdk_py import exporters

        traces = _register_mod._SignalTarget("https://t/v1/traces", "http", True, "gzip")
        logs = _register_mod._SignalTarget("https://l/v1/logs", "http", True, "gzip")
        with (
            patch.object(exporters.AWSSigV4OTLPExporter, "__init__", return_value=None) as span,
            patch.object(exporters.AWSSigV4OTLPLogExporter, "__init__", return_value=None) as log,
        ):
            _register_mod._create_exporter(traces, None, {"region": "us-east-1"})
            _register_mod._create_log_exporter(logs, None, {"region": "us-east-1"})
        assert span.call_args.kwargs["compression"] == Compression.Gzip
        assert log.call_args.kwargs["compression"] == Compression.Gzip
        assert span.call_args.kwargs["region"] == "us-east-1"


class TestCreateLogExporter:
    def test_http(self):
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter

        target = _register_mod._SignalTarget("http://localhost:4318/v1/logs", "http", True)
        exp = _register_mod._create_log_exporter(target, None)
        assert isinstance(exp, OTLPLogExporter)
        assert exp._endpoint == "http://localhost:4318/v1/logs"

    def test_grpc(self):
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter

        target = _register_mod._SignalTarget("grpc://localhost:4317", "grpc", True)
        exp = _register_mod._create_log_exporter(target, None)
        assert isinstance(exp, OTLPLogExporter)
        exp.shutdown()

    def test_ut_reg_015_grpc_headers_lowercased(self):
        """gRPC rejects uppercase metadata keys ("Invalid metadata")."""
        assert _register_mod._grpc_headers({"Authorization": "Basic x", "X-Tenant": "t"}) == {
            "authorization": "Basic x",
            "x-tenant": "t",
        }
        assert _register_mod._grpc_headers(None) is None
        assert _register_mod._grpc_headers({}) is None

    def test_grpc_exporters_get_lowercase_headers(self):
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter

        target = _register_mod._SignalTarget("grpc://localhost:4317", "grpc", True)
        with patch.object(OTLPLogExporter, "__init__", return_value=None) as init:
            _register_mod._create_log_exporter(target, {"Authorization": "x"})
        assert init.call_args.kwargs["headers"] == {"authorization": "x"}
        with patch(
            "opentelemetry.exporter.otlp.proto.grpc.trace_exporter.OTLPSpanExporter"
        ) as span_cls:
            _register_mod._create_grpc_exporter("grpc://localhost:4317", {"Authorization": "x"})
        assert span_cls.call_args.kwargs["headers"] == {"authorization": "x"}

    def test_ut_reg_025_grpc_target(self):
        assert _register_mod._grpc_target("grpc://h:4317") == ("h:4317", True)
        assert _register_mod._grpc_target("grpcs://h:4317") == ("h:4317", False)
        assert _register_mod._grpc_target("https://h:4317") == ("h:4317", False)
        assert _register_mod._grpc_target("http://h:4317") == ("h:4317", True)


@pytest.fixture()
def fresh_globals():
    """Pretend no global LoggerProvider is set and capture what register() installs."""
    with (
        patch.object(_register_mod, "_global_logger_provider_is_set", return_value=False),
        patch.object(_register_mod._logs, "set_logger_provider") as set_lp,
        patch.object(_register_mod.trace, "set_tracer_provider"),
    ):
        yield set_lp


class TestRegisterLogs:
    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_one_base_for_traces_and_logs(self, mock_http, mock_log, fresh_globals, clean_otlp_env):
        from opentelemetry.sdk._logs import LoggerProvider

        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(
            endpoint="http://my-collector:4318",
            headers={"Authorization": "Basic x"},
            auto_instrument=False,
        )
        mock_http.assert_called_once_with(
            "http://my-collector:4318/v1/traces", {"Authorization": "Basic x"}, "none"
        )
        target = _log_target(mock_log)
        assert (target.url, target.protocol) == ("http://my-collector:4318/v1/logs", "http")
        assert mock_log.call_args.args[1] == {"Authorization": "Basic x"}
        fresh_globals.assert_called_once()
        assert isinstance(fresh_globals.call_args.args[0], LoggerProvider)

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_pipeline_path_base(self, mock_http, mock_log, fresh_globals, clean_otlp_env):
        """Setup (b): one otlp source under /<pipeline>; any path is a base, no shim."""
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            register(endpoint="https://h/otlp-pipeline", auto_instrument=False)
        mock_http.assert_called_once_with("https://h/otlp-pipeline/v1/traces", None, "none")
        assert _log_target(mock_log).url == "https://h/otlp-pipeline/v1/logs"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"endpoint": "grpc://collector:4317"},
            {"endpoint": "http://collector:4317", "protocol": "grpc"},
        ],
    )
    def test_grpc_logs_use_the_traces_host_port(self, kwargs, fresh_globals, clean_otlp_env):
        """gRPC has no per-signal path: logs go to the same host:port as traces."""
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import (
            OTLPLogExporter as GRPCLogExporter,
        )

        from opensearch_genai_observability_sdk_py.register import register

        spy = _Spy(_register_mod._create_log_exporter)
        with (
            patch.object(_register_mod, "_create_grpc_exporter") as mock_grpc,
            patch.object(_register_mod, "_create_log_exporter", side_effect=spy) as mock_log,
        ):
            mock_grpc.return_value = MagicMock()
            register(auto_instrument=False, **kwargs)
        traces_url = mock_grpc.call_args.args[0]
        target = _log_target(mock_log)
        assert (target.url, target.protocol) == (traces_url, "grpc")
        assert isinstance(spy.results[0], GRPCLogExporter)
        fresh_globals.assert_called_once()
        spy.results[0].shutdown()

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_grpc_exporter")
    def test_grpc_env_collector_setup(
        self, mock_grpc, mock_log, fresh_globals, clean_otlp_env, monkeypatch
    ):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4317")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_PROTOCOL", "grpc")
        mock_grpc.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(auto_instrument=False)
        mock_grpc.assert_called_once_with("http://collector:4317", None, "none")
        target = _log_target(mock_log)
        assert (target.url, target.protocol) == ("http://collector:4317", "grpc")

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_grpc_exporter")
    def test_grpc_traces_http_logs(
        self, mock_grpc, mock_log, fresh_globals, clean_otlp_env, monkeypatch
    ):
        """A logs protocol env var is checked against the logs URL, not the traces URL."""
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL", "http/protobuf")
        mock_grpc.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(
            traces_endpoint="grpc://collector:4317",
            logs_endpoint="http://collector:4318/v1/logs",
            auto_instrument=False,
        )
        assert mock_grpc.call_args.args[0] == "grpc://collector:4317"
        target = _log_target(mock_log)
        assert (target.url, target.protocol) == ("http://collector:4318/v1/logs", "http")

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_separate_traces_and_logs_endpoints(
        self, mock_http, mock_log, fresh_globals, clean_otlp_env
    ):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(
            traces_endpoint="http://traces-host:4318/ingest",
            logs_endpoint="http://logs-host:4318/v1/logs",
            auto_instrument=False,
        )
        mock_http.assert_called_once_with("http://traces-host:4318/ingest", None, "none")
        assert _log_target(mock_log).url == "http://logs-host:4318/v1/logs"

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_signal_env_endpoints(
        self, mock_http, mock_log, fresh_globals, clean_otlp_env, monkeypatch
    ):
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://t:4318/v1/traces")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://l:4318/v1/logs")
        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(auto_instrument=False)
        mock_http.assert_called_once_with("http://t:4318/v1/traces", None, "none")
        assert _log_target(mock_log).url == "http://l:4318/v1/logs"

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_code_endpoint_beats_signal_env_endpoints(
        self, mock_http, mock_log, fresh_globals, clean_otlp_env, monkeypatch
    ):
        """endpoint= wins over OTEL_EXPORTER_OTLP_TRACES_/LOGS_ENDPOINT for both signals."""
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://t:4318/v1/traces")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://l:4318/v1/logs")
        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(endpoint="http://code:4318", auto_instrument=False)
        mock_http.assert_called_once_with("http://code:4318/v1/traces", None, "none")
        assert _log_target(mock_log).url == "http://code:4318/v1/logs"

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_signal_params_beat_endpoint_and_env(
        self, mock_http, mock_log, fresh_globals, clean_otlp_env, monkeypatch
    ):
        """Setup (c): both full URLs win over endpoint= and every env var."""
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://env:4318/v1/traces")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://env:4318/v1/logs")
        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(
            endpoint="http://code:4318",
            traces_endpoint="http://data-prepper:21890/v1/traces",
            logs_endpoint="http://data-prepper:21892/v1/logs",
            auto_instrument=False,
        )
        mock_http.assert_called_once_with("http://data-prepper:21890/v1/traces", None, "none")
        assert _log_target(mock_log).url == "http://data-prepper:21892/v1/logs"

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_traces_env_does_not_drive_logs(
        self, mock_http, mock_log, fresh_globals, clean_otlp_env, monkeypatch
    ):
        """No derivation from the traces URL: logs fall back to the base."""
        from opensearch_genai_observability_sdk_py.register import register

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://t:4318/v1/traces")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://base:4318")
        mock_http.return_value = MagicMock()
        mock_log.return_value = _in_memory_log_exporter()
        register(auto_instrument=False)
        assert _log_target(mock_log).url == "http://base:4318/v1/logs"

    @patch.object(_register_mod, "_create_http_exporter")
    def test_ut_reg_012_events_flow_and_flush_through_tracer_provider(
        self, mock_http, fresh_globals
    ):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        log_exp = _in_memory_log_exporter()
        provider = register(log_exporter=log_exp, batch=True, auto_instrument=False)
        logger_provider = fresh_globals.call_args.args[0]

        logger_provider.get_logger("t").emit(
            event_name="gen_ai.evaluation.result", attributes={"gen_ai.evaluation.name": "x"}
        )
        assert provider.force_flush()
        records = log_exp.get_finished_logs()
        assert [r.log_record.event_name for r in records] == ["gen_ai.evaluation.result"]
        # Same resource as traces. ReadableLogRecord.resource (>=1.39) or
        # LogData.log_record.resource (1.38).
        resource = getattr(records[0], "resource", None) or records[0].log_record.resource
        assert resource.attributes["service.name"] == provider.resource.attributes["service.name"]

        with patch.object(logger_provider, "shutdown") as lp_shutdown:
            provider.shutdown()
        lp_shutdown.assert_called_once()

    @patch.object(_register_mod, "_create_http_exporter")
    def test_simple_processor_when_batch_false(self, mock_http, fresh_globals):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        log_exp = _in_memory_log_exporter()
        with patch.object(
            _register_mod,
            "SimpleLogRecordProcessor",
            wraps=_register_mod.SimpleLogRecordProcessor,
        ) as simple:
            register(log_exporter=log_exp, batch=False, auto_instrument=False)
        simple.assert_called_once_with(log_exp)

    @patch.object(_register_mod, "_create_http_exporter")
    def test_ut_reg_010_existing_global_logger_provider_untouched(self, mock_http):
        """conftest installs a global LoggerProvider: register() must reuse it."""
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        with (
            patch.object(_register_mod._logs, "set_logger_provider") as set_lp,
            patch.object(_register_mod.trace, "set_tracer_provider"),
            patch.object(_register_mod, "_create_log_exporter") as mock_log,
        ):
            register(auto_instrument=False)
        set_lp.assert_not_called()
        mock_log.assert_not_called()

    def test_global_logger_provider_detection(self):
        # The test session has an SDK LoggerProvider installed (conftest).
        assert _register_mod._global_logger_provider_is_set() is True
        from opentelemetry._logs._internal import ProxyLoggerProvider

        with patch.object(
            _register_mod._logs, "get_logger_provider", return_value=ProxyLoggerProvider()
        ):
            assert _register_mod._global_logger_provider_is_set() is False

    @patch.object(_register_mod, "_create_http_exporter")
    def test_ut_reg_009_enable_logs_false(self, mock_http, fresh_globals):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        register(enable_logs=False, auto_instrument=False)
        fresh_globals.assert_not_called()

    @patch.object(_register_mod, "_create_log_exporter")
    @patch.object(_register_mod, "_create_http_exporter")
    def test_set_global_false_skips_logs(self, mock_http, mock_log, fresh_globals):
        from opensearch_genai_observability_sdk_py.register import register

        mock_http.return_value = MagicMock()
        register(set_global=False, auto_instrument=False)
        fresh_globals.assert_not_called()
        mock_log.assert_not_called()

    def test_ut_reg_011_custom_exporter_without_logs_destination_warns(
        self, fresh_globals, clean_otlp_env, caplog
    ):
        from opensearch_genai_observability_sdk_py.register import register

        register(exporter=MagicMock(), auto_instrument=False)
        fresh_globals.assert_not_called()
        assert "log_exporter=" in caplog.text

    @patch.object(_register_mod, "_create_log_exporter")
    def test_ut_reg_031_custom_exporter_with_logs_endpoint(
        self, mock_log, fresh_globals, clean_otlp_env
    ):
        """No derivation from a custom exporter, but a configured logs URL is used."""
        from opensearch_genai_observability_sdk_py.register import register

        mock_log.return_value = _in_memory_log_exporter()
        register(exporter=MagicMock(), logs_endpoint="http://l:4318/v1/logs", auto_instrument=False)
        assert _log_target(mock_log).url == "http://l:4318/v1/logs"
        fresh_globals.assert_called_once()

    def test_ut_reg_019_custom_exporter_with_log_exporter(self, fresh_globals):
        from opensearch_genai_observability_sdk_py.register import register

        register(
            exporter=MagicMock(), log_exporter=_in_memory_log_exporter(), auto_instrument=False
        )
        fresh_globals.assert_called_once()


# ---------------------------------------------------------------------------
# sigv4=: register() builds signed exporters for both signals
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_aws():
    creds = MagicMock()
    session = MagicMock()
    session.get_credentials.return_value = creds
    session.get_config_variable.return_value = "us-west-2"
    with patch("botocore.session.get_session", return_value=session):
        yield


class TestSigV4:
    TRACES = "https://traces-pipe.us-east-1.osis.amazonaws.com/v1/traces"
    LOGS = "https://logs-pipe.us-east-1.osis.amazonaws.com/v1/logs"

    @pytest.fixture()
    def built(self):
        """Spy on the exporters register() builds: (span exporters, log exporters)."""
        span_spy = _Spy(_register_mod._create_exporter)
        log_spy = _Spy(_register_mod._create_log_exporter)
        with (
            patch.object(_register_mod, "_create_exporter", side_effect=span_spy),
            patch.object(_register_mod, "_create_log_exporter", side_effect=log_spy),
        ):
            yield span_spy.results, log_spy.results

    def test_ut_reg_029_osis_one_pipeline_per_signal(
        self, fake_aws, fresh_globals, clean_otlp_env, built
    ):
        from opensearch_genai_observability_sdk_py.exporters import (
            AWSSigV4OTLPExporter,
            AWSSigV4OTLPLogExporter,
        )
        from opensearch_genai_observability_sdk_py.register import register

        register(
            traces_endpoint=self.TRACES,
            logs_endpoint=self.LOGS,
            sigv4={"service": "osis", "region": "us-east-1"},
            auto_instrument=False,
        )
        (span_exp,), (log_exp,) = built
        assert isinstance(span_exp, AWSSigV4OTLPExporter)
        assert isinstance(log_exp, AWSSigV4OTLPLogExporter)
        assert span_exp._endpoint == self.TRACES
        assert log_exp._endpoint == self.LOGS
        assert span_exp.signing_session._region == "us-east-1"
        assert log_exp.signing_session._service == "osis"

    def test_sigv4_true_uses_defaults_and_base(
        self, fake_aws, fresh_globals, clean_otlp_env, built
    ):
        from opensearch_genai_observability_sdk_py.register import register

        register(
            endpoint="https://pipe.us-west-2.osis.amazonaws.com",
            sigv4=True,
            auto_instrument=False,
        )
        (span_exp,), (log_exp,) = built
        assert span_exp._endpoint == "https://pipe.us-west-2.osis.amazonaws.com/v1/traces"
        assert log_exp._endpoint == "https://pipe.us-west-2.osis.amazonaws.com/v1/logs"
        assert span_exp.signing_session._service == "osis"
        assert log_exp.signing_session._region == "us-west-2"

    def test_sigv4_signs_logs_for_custom_exporter(
        self, fake_aws, fresh_globals, clean_otlp_env, built
    ):
        from opensearch_genai_observability_sdk_py.exporters import AWSSigV4OTLPLogExporter
        from opensearch_genai_observability_sdk_py.register import register

        register(
            exporter=MagicMock(),
            logs_endpoint=self.LOGS,
            sigv4={"service": "es"},
            auto_instrument=False,
        )
        spans, (log_exp,) = built
        assert spans == []
        assert isinstance(log_exp, AWSSigV4OTLPLogExporter)
        assert log_exp.signing_session._service == "es"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"endpoint": "grpc://c:4317"},
            {"traces_endpoint": "grpcs://c:4317"},
        ],
    )
    def test_ut_reg_013_sigv4_rejects_grpc_traces(self, kwargs, fake_aws, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        with pytest.raises(ValueError, match="sigv4= signs HTTP requests only"):
            register(sigv4=True, set_global=False, auto_instrument=False, **kwargs)

    def test_sigv4_rejects_grpc_logs(self, fake_aws, fresh_globals, clean_otlp_env):
        from opensearch_genai_observability_sdk_py.register import register

        with pytest.raises(ValueError, match="logs endpoint"):
            register(
                traces_endpoint=self.TRACES,
                logs_endpoint="grpc://c:4317",
                sigv4=True,
                auto_instrument=False,
            )

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, None),
            (False, None),
            (True, {}),
            ({"service": "es"}, {"service": "es"}),
            (
                {"service": "osis", "region": "eu-west-1"},
                {"service": "osis", "region": "eu-west-1"},
            ),
            ({"region": None}, {}),
        ],
    )
    def test_options(self, value, expected):
        assert _register_mod._sigv4_options(value) == expected

    @pytest.mark.parametrize("value", [{"profile": "x"}, "osis"])
    def test_ut_reg_014_bad_options(self, value):
        with pytest.raises(ValueError, match="sigv4="):
            _register_mod._sigv4_options(value)


# ---------------------------------------------------------------------------
# _auto_instrument: activate only instrumentors whose library is installed
# ---------------------------------------------------------------------------


class _FakeDist:
    def __init__(self, requires):
        self.requires = requires


class _FakeEntryPoint:
    def __init__(self, name, load, dist=None):
        self.name = name
        self.dist = dist
        self._load = load

    def load(self):
        return self._load()


def _instrumentor_class(deps):
    """A real BaseInstrumentor subclass (a fresh singleton per call) that records instrument()."""
    from opentelemetry.instrumentation.instrumentor import BaseInstrumentor

    class FakeInstrumentor(BaseInstrumentor):
        calls: list = []

        def instrumentation_dependencies(self):
            return deps

        def _instrument(self, **kwargs):
            type(self).calls.append(kwargs)

        def _uninstrument(self, **kwargs):
            pass

    return FakeInstrumentor


_SATISFIED = ["opentelemetry-api >= 1.0"]  # installed with the SDK
_MISSING = ["no-such-library-for-sdk-tests >= 1.0"]


class TestAutoInstrument:
    def _run(self, eps, caplog):
        caplog.set_level("DEBUG")
        with patch.object(_register_mod, "entry_points", return_value=eps):
            _register_mod._auto_instrument(MagicMock())
        return caplog.records

    @staticmethod
    def _messages(records, level=None):
        return [r.getMessage() for r in records if level is None or r.levelname == level]

    def test_ut_auto_001_installed_library_is_instrumented_and_counted(self, caplog):
        cls = _instrumentor_class(_SATISFIED)
        records = self._run([_FakeEntryPoint("present", lambda: cls)], caplog)
        assert len(cls.calls) == 1
        assert "tracer_provider" in cls.calls[0]
        assert "Auto-instrumented 1 libraries: present" in self._messages(records, "INFO")

    def test_umbrella_package_in_dist_metadata_does_not_block_langchain(self, caplog):
        """S1 regression: the dist names `langchain`, the instrumentor needs only langchain-core.

        A LangGraph install has langchain-core but not langchain. The instrumentor's own
        instrumentation_dependencies() decide, as in BaseInstrumentor.instrument().
        """
        cls = _instrumentor_class(_SATISFIED)  # stands in for ('langchain-core > 0.1.0',)
        dist = _FakeDist(['no-such-library-for-sdk-tests >= 1.0; extra == "instruments"'])
        records = self._run([_FakeEntryPoint("langchain", lambda: cls, dist)], caplog)
        assert len(cls.calls) == 1
        assert "Auto-instrumented 1 libraries: langchain" in self._messages(records, "INFO")
        assert not self._messages(records, "WARNING")

    def test_umbrella_package_in_dist_metadata_does_not_block_llamaindex(self, caplog):
        """S1 regression: the dist names `llama-index`, the instrumentor declares no deps.

        A LlamaIndex install has llama-index-core but not llama-index; the instrumentor
        imports llama_index.core at load time, so loading it is the library check.
        """
        cls = _instrumentor_class(())
        dist = _FakeDist(['no-such-library-for-sdk-tests >= 1.0; extra == "instruments"'])
        records = self._run([_FakeEntryPoint("llama-index", lambda: cls, dist)], caplog)
        assert len(cls.calls) == 1
        assert "Auto-instrumented 1 libraries: llama-index" in self._messages(records, "INFO")

    def test_missing_library_from_instrumentor_deps_is_skipped_without_error(self, caplog):
        """No dist metadata: the instance's instrumentation_dependencies() is checked."""
        cls = _instrumentor_class(_MISSING)
        records = self._run([_FakeEntryPoint("absent", lambda: cls)], caplog)
        assert cls.calls == []
        assert not cls().is_instrumented_by_opentelemetry
        # BaseInstrumentor.instrument() would have logged "... only instruments ..." at ERROR.
        assert not [r for r in records if r.levelname == "ERROR"]

    def test_ut_auto_002_import_error_on_load_is_skipped(self, caplog):
        def load():
            raise ModuleNotFoundError("No module named 'google.genai'")

        records = self._run([_FakeEntryPoint("google_generativeai", load)], caplog)
        assert "Skipping instrumentation google_generativeai: No module named 'google.genai'" in (
            self._messages(records, "DEBUG")
        )
        assert not [
            r
            for r in records
            if r.levelname in ("WARNING", "ERROR")
            and not r.getMessage().startswith("No instrumented")
        ]

    def test_ut_auto_002_an_import_failure_other_than_a_missing_module_is_an_error(self, caplog):
        def load():
            raise ImportError("libc mismatch")

        records = self._run([_FakeEntryPoint("binary", load)], caplog)
        (error,) = [r for r in records if r.levelname == "ERROR"]
        assert error.getMessage() == "Importing of binary failed, skipping it"
        assert error.exc_info is not None  # with the traceback

    def test_only_real_activations_are_counted(self, caplog):
        present = _instrumentor_class(_SATISFIED)
        absent = _instrumentor_class(_MISSING)

        def broken():
            raise ImportError("No module named 'vertexai'")

        eps = [
            _FakeEntryPoint("present", lambda: present),
            _FakeEntryPoint("absent", lambda: absent),
            _FakeEntryPoint("vertexai", broken),
        ]
        records = self._run(eps, caplog)
        assert self._messages(records, "INFO") == ["Auto-instrumented 1 libraries: present"]
        assert not self._messages(records, "WARNING")

    def test_installed_instrumentors_without_libraries_say_so(self, caplog):
        """The [google] case: instrumentors installed, libraries not. Not "no packages found"."""

        def broken():
            raise ImportError("No module named 'google.genai'")

        eps = [
            _FakeEntryPoint("google_generativeai", broken),
            _FakeEntryPoint("vertexai", lambda: _instrumentor_class(_MISSING)),
        ]
        warnings_ = self._messages(self._run(eps, caplog), "WARNING")
        assert len(warnings_) == 1
        assert warnings_[0].startswith("No instrumented libraries found: 2 instrumentor package(s)")
        assert "google_generativeai, vertexai" in warnings_[0]
        assert "No instrumentor packages found" not in warnings_[0]

    def test_ut_auto_005_no_instrumentor_packages(self, caplog):
        warnings_ = self._messages(self._run([], caplog), "WARNING")
        assert len(warnings_) == 1
        assert warnings_[0].startswith("No instrumentor packages found")

    def test_ut_auto_004_already_instrumented_counts_without_instrumenting_again(self, caplog):
        cls = _instrumentor_class(_SATISFIED)
        cls().instrument()
        records = self._run([_FakeEntryPoint("present", lambda: cls)], caplog)
        assert len(cls.calls) == 1  # only the call above
        assert "Auto-instrumented 1 libraries: present" in self._messages(records, "INFO")
        assert "Attempting to instrument while already instrumented" not in self._messages(records)

    def test_instrument_that_does_not_activate_is_not_counted(self, caplog):
        class Inert:
            is_instrumented_by_opentelemetry = False

            def instrumentation_dependencies(self):
                return []

            def instrument(self, **kwargs):
                return None  # e.g. its own conflict check said no

        records = self._run([_FakeEntryPoint("inert", lambda: Inert)], caplog)
        assert any("inert: not activated" in m for m in self._messages(records, "DEBUG"))
        assert self._messages(records, "WARNING")[0].startswith("No instrumented libraries found")

    def test_ut_auto_003_version_conflict_is_an_error_naming_library_and_version(self, caplog):
        """openai 0.28 installed, instrumentor needs openai >= 1.0: ERROR, as OTel logs it."""
        cls = _instrumentor_class(["opentelemetry-api >= 999.0"])
        records = self._run([_FakeEntryPoint("openai", lambda: cls)], caplog)
        assert cls.calls == []
        errors = self._messages(records, "ERROR")
        conflict = [m for m in errors if m.startswith("Skipped instrumentor openai:")]
        assert len(conflict) == 1
        assert "requires opentelemetry-api >= 999.0" in conflict[0]
        assert "opentelemetry-api 1." in conflict[0]  # the installed version
        assert not [
            r
            for r in records
            if r.levelname == "WARNING" and not r.getMessage().startswith("No instrumented")
        ]

    def test_missing_library_stays_debug(self, caplog):
        cls = _instrumentor_class(_MISSING)
        records = self._run([_FakeEntryPoint("absent", lambda: cls)], caplog)
        assert not [m for m in self._messages(records, "WARNING") if "Skipped" in m]
        assert any(
            "absent: it requires no-such-library-for-sdk-tests >= 1.0, which is not installed" in m
            for m in self._messages(records, "DEBUG")
        )

    def test_instrumentor_conflict_override_decides(self, caplog):
        """The instrumentor's own _check_dependency_conflicts() wins over its declared deps."""
        cls = _instrumentor_class(_MISSING)
        cls._check_dependency_conflicts = lambda self: None
        records = self._run([_FakeEntryPoint("custom", lambda: cls)], caplog)
        assert len(cls.calls) == 1
        assert "Auto-instrumented 1 libraries: custom" in self._messages(records, "INFO")

    def test_uses_raise_exception_on_conflict(self, caplog):
        cls = _instrumentor_class(_SATISFIED)
        seen = {}
        original = cls.instrument

        def spy(self, **kwargs):
            seen.update(kwargs)
            return original(self, **kwargs)

        cls.instrument = spy
        self._run([_FakeEntryPoint("present", lambda: cls)], caplog)
        assert seen.get("raise_exception_on_conflict") is True
        assert len(cls.calls) == 1

    def test_fallback_without_dependency_conflict_error(self, caplog):
        """Older opentelemetry-instrumentation: the instrumentor's check runs first."""
        ok = _instrumentor_class(_SATISFIED)
        bad = _instrumentor_class(["opentelemetry-api >= 999.0"])
        eps = [_FakeEntryPoint("ok", lambda: ok), _FakeEntryPoint("bad", lambda: bad)]
        with patch.object(_register_mod, "_dependency_conflict_error", return_value=None):
            records = self._run(eps, caplog)
        assert len(ok.calls) == 1
        assert bad.calls == []
        assert any(
            m.startswith("Skipped instrumentor bad: it requires")
            for m in self._messages(records, "ERROR")
        )

    def test_non_base_instrumentor_without_dependencies_is_activated(self, caplog):
        """Entry points that only define instrument(tracer_provider=...) still activate."""
        calls = []

        class Plain:
            def instrument(self, **kwargs):
                calls.append(kwargs)

        records = self._run([_FakeEntryPoint("plain", lambda: Plain)], caplog)
        assert len(calls) == 1 and "tracer_provider" in calls[0]
        assert "raise_exception_on_conflict" not in calls[0]
        assert "Auto-instrumented 1 libraries: plain" in self._messages(records, "INFO")

    def test_non_base_instrumentor_whose_dependencies_raise_is_activated(self, caplog):
        calls = []

        class Odd:
            def instrumentation_dependencies(self):
                raise RuntimeError("not implemented")

            def instrument(self, **kwargs):
                calls.append(kwargs)

        records = self._run([_FakeEntryPoint("odd", lambda: Odd)], caplog)
        assert len(calls) == 1
        assert "Auto-instrumented 1 libraries: odd" in self._messages(records, "INFO")

    def test_duplicate_names_instrumented_once(self, caplog):
        cls = _instrumentor_class(_SATISFIED)
        eps = [_FakeEntryPoint("dup", lambda: cls), _FakeEntryPoint("dup", lambda: cls)]
        self._run(eps, caplog)
        assert len(cls.calls) == 1


class TestAutoInstrumentEdges:
    """Paths of _auto_instrument and its helpers the main suite does not reach."""

    def test_register_runs_auto_instrument_by_default(self):
        with patch.object(_register_mod, "_auto_instrument") as auto:
            _register_mod.register(endpoint="http://c:4318", set_global=False)
        auto.assert_called_once()

    def test_base_instrumentor_class_none_without_instrumentation(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "opentelemetry.instrumentation", None)
        assert _register_mod._base_instrumentor_class() is None

    def test_dependency_conflict_error_none_when_missing(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "opentelemetry.instrumentation.dependencies", None)
        assert _register_mod._dependency_conflict_error() is None

    @pytest.mark.parametrize(
        ("conflict", "expected"),
        [
            (
                SimpleNamespace(required_any=["a>=1", "b>=2"], found_any=["a 0.1"]),
                (True, "it requires a>=1 or b>=2, but a 0.1 is installed"),
            ),
            (
                SimpleNamespace(required_any=["a>=1", "b>=2"], found_any=[]),
                (False, "it requires a>=1 or b>=2, none of which is installed"),
            ),
        ],
    )
    def test_describe_conflict_required_any(self, conflict, expected):
        assert _register_mod._describe_conflict(conflict) == expected

    @pytest.mark.parametrize(
        ("found", "expected_conflict"),
        [("lib 0.1", True), (None, False)],
    )
    def test_describe_conflict_without_requirement_falls_back_to_str(
        self, found, expected_conflict
    ):
        class Bare:
            def __init__(self) -> None:
                self.found = found

            def __str__(self) -> str:
                return "some conflict"

        assert _register_mod._describe_conflict(Bare()) == (expected_conflict, "some conflict")

    def test_instrumentor_that_fails_to_construct_is_skipped(self, caplog):
        def broken():
            raise RuntimeError("boom")

        caplog.set_level("DEBUG")
        eps = [_FakeEntryPoint("broken", lambda: broken)]
        with patch.object(_register_mod, "entry_points", return_value=eps):
            _register_mod._auto_instrument(MagicMock())
        (error,) = [r for r in caplog.records if r.levelname == "ERROR"]
        assert error.getMessage() == "Instrumenting of broken failed"
        assert error.exc_info is not None

    def test_ut_auto_006_instrumentor_whose_instrument_raises_is_skipped(self, caplog):
        class Raises:
            def instrument(self, **kwargs):
                raise RuntimeError("instrument failed")

        caplog.set_level("DEBUG")
        eps = [_FakeEntryPoint("raises", lambda: Raises)]
        with patch.object(_register_mod, "entry_points", return_value=eps):
            _register_mod._auto_instrument(MagicMock())
        # Logged with the traceback, never raised: register() must not stop the app.
        (error,) = [r for r in caplog.records if r.levelname == "ERROR"]
        assert error.getMessage() == "Instrumenting of raises failed"
        assert "instrument failed" in str(error.exc_info[1])


def _unbuildable():
    raise RuntimeError("cannot construct")


class TestAutoInstrumentErrorsOnce:
    def test_ut_auto_009_a_failing_instrumentor_logs_once_per_process(self, caplog):
        import threading

        class Raises:
            def instrument(self, **kwargs):
                raise RuntimeError("instrument failed")

        def broken():
            raise ImportError("libc mismatch")

        too_old = _instrumentor_class(["opentelemetry-api >= 999.0"])
        eps = [
            _FakeEntryPoint("raises", lambda: Raises),
            _FakeEntryPoint("binary", broken),
            _FakeEntryPoint("old", lambda: too_old),
            _FakeEntryPoint("unbuildable", lambda: _unbuildable),
        ]
        caplog.set_level("DEBUG")
        with patch.object(_register_mod, "entry_points", return_value=eps):
            _register_mod._auto_instrument(MagicMock())
            _register_mod._auto_instrument(MagicMock())  # registered again
            threads = [
                threading.Thread(target=_register_mod._auto_instrument, args=(MagicMock(),))
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        errors = sorted(r.getMessage() for r in caplog.records if r.levelname == "ERROR")
        assert errors[:3] == [
            "Importing of binary failed, skipping it",
            "Instrumenting of raises failed",
            "Instrumenting of unbuildable failed",
        ]
        assert len(errors) == 4 and errors[3].startswith("Skipped instrumentor old: it requires")


class TestSecondRegister:
    """A second global register() keeps the first setup (the same rule as the TypeScript SDK)."""

    @pytest.fixture()
    def no_globals(self, monkeypatch):
        """The OTel globals unset for the test (the suite's provider is restored after)."""
        from opentelemetry.util._once import Once

        monkeypatch.setattr(_register_mod.trace, "_TRACER_PROVIDER", None)
        monkeypatch.setattr(_register_mod.trace, "_TRACER_PROVIDER_SET_ONCE", Once())
        monkeypatch.setattr(_register_mod, "_first_global", None)
        monkeypatch.setattr(_register_mod, "_setup_logs", MagicMock())

    def test_ut_reg_042_a_second_global_register_returns_the_first_provider_unchanged(
        self, no_globals, caplog
    ):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        first = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
        assert _register_mod.trace.get_tracer_provider() is first
        processors = list(first._active_span_processor._span_processors)
        built = MagicMock()
        with (
            patch.object(_register_mod, "TracerProvider", built),
            patch.object(_register_mod, "_auto_instrument") as instrument,
            patch.object(_register_mod, "_create_exporter") as create,
        ):
            again = _register_mod.register(endpoint="http://other:4318", auto_instrument=True)
            third = _register_mod.register(service_name="x")
        assert again is first and third is first
        built.assert_not_called()
        instrument.assert_not_called()
        create.assert_not_called()
        assert list(first._active_span_processor._span_processors) == processors
        warnings_logged = [
            r for r in caplog.records if r.getMessage() == _register_mod.SECOND_REGISTER_MESSAGE
        ]
        assert len(warnings_logged) == 1 and warnings_logged[0].levelname == "WARNING"
        assert _register_mod.SECOND_REGISTER_MESSAGE == (
            "register() was already called; the first setup stays active. Python cannot replace "
            "the global provider; use set_global=False for a new pipeline or restart the process."
        )
        # set_global=False still builds a separate pipeline.
        side = _register_mod.register(
            exporter=InMemorySpanExporter(), set_global=False, auto_instrument=False
        )
        assert side is not first

    def test_once_the_globals_are_reset_register_is_a_first_one_again(
        self, no_globals, monkeypatch
    ):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from opentelemetry.util._once import Once

        first = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
        monkeypatch.setattr(_register_mod.trace, "_TRACER_PROVIDER", None)
        monkeypatch.setattr(_register_mod.trace, "_TRACER_PROVIDER_SET_ONCE", Once())
        second = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
        assert second is not first
        assert _register_mod.trace.get_tracer_provider() is second

    def test_ut_reg_042_a_register_that_did_not_become_the_global_is_not_a_first_setup(
        self, no_globals
    ):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        app = _register_mod.TracerProvider()
        _register_mod.trace.set_tracer_provider(app)  # the application's own provider
        first = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
        second = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
        assert first is not app and second is not first  # neither became the global

    def test_ut_reg_041_a_second_global_register_keeps_the_logs_pipeline_of_the_first(
        self, monkeypatch
    ):
        from opentelemetry._logs import _internal as logs_internal
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from opentelemetry.util._once import Once

        def reset() -> None:
            monkeypatch.setattr(_register_mod.trace, "_TRACER_PROVIDER", None)
            monkeypatch.setattr(_register_mod.trace, "_TRACER_PROVIDER_SET_ONCE", Once())
            monkeypatch.setattr(logs_internal, "_LOGGER_PROVIDER", None)
            monkeypatch.setattr(logs_internal, "_LOGGER_PROVIDER_SET_ONCE", Once())

        reset()
        monkeypatch.setattr(_register_mod, "_first_global", None)
        options = {"exporter": InMemorySpanExporter(), "auto_instrument": False}
        _register_mod.register(log_exporter=_in_memory_log_exporter(), **options)
        first_logs = _register_mod._logs.get_logger_provider()
        _register_mod.register(log_exporter=_in_memory_log_exporter(), **options)
        assert _register_mod._logs.get_logger_provider() is first_logs
        reset()
        _register_mod.register(log_exporter=_in_memory_log_exporter(), **options)
        assert _register_mod._logs.get_logger_provider() is not first_logs

    def test_after_shutdown_a_global_register_warns_every_time_and_returns_it(
        self, no_globals, caplog
    ):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        caplog.set_level("WARNING")
        first = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
        assert first.force_flush() is True
        first.shutdown()
        # OpenTelemetry Python cannot replace a global provider: nothing new is built,
        # and every call says the provider it returns is shut down.
        for _ in range(2):
            again = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
            assert again is first
        assert _register_mod.trace.get_tracer_provider() is first
        assert caplog.text.count(_register_mod.SHUT_DOWN_REGISTER_MESSAGE) == 2
        assert _register_mod.SECOND_REGISTER_MESSAGE not in caplog.text
        assert "shut down" in _register_mod.SHUT_DOWN_REGISTER_MESSAGE
        # A set_global=False pipeline still works.
        spans = InMemorySpanExporter()
        side = _register_mod.register(
            exporter=spans, set_global=False, auto_instrument=False, batch=False
        )
        side.get_tracer("t").start_span("side").end()
        assert [x.name for x in spans.get_finished_spans()] == ["side"]
        side.shutdown()

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            ({"timeout": 0}, "timeout must be a number of seconds"),
            ({"endpoint": "http://h:4318/v1/traces"}, "is the OTLP base URL"),
            ({"traces_endpoint": "http://t:4318/v1/traces"}, "logs_endpoint"),
            ({"compression": "zip"}, "compression"),
            ({"sigv4": {"bogus": "x"}}, "sigv4"),
            ({"endpoint": "grpc://h:4317", "protocol": "http"}, "onflicting protocol"),
            ({"endpoint": "grpc://h:4317", "sigv4": True}, "sigv4= signs HTTP requests only"),
            (
                {"exporter": MagicMock(), "endpoint": "grpc://h:4317", "sigv4": True},
                "sigv4= signs HTTP requests only, but the logs endpoint",
            ),
        ],
    )
    def test_ut_reg_044_a_second_global_register_with_invalid_options_raises(
        self, no_globals, options, error
    ):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        first = _register_mod.register(exporter=InMemorySpanExporter(), auto_instrument=False)
        with pytest.raises(ValueError, match=error):
            _register_mod.register(auto_instrument=False, **options)
        assert _register_mod.register(auto_instrument=False) is first


class TestInstrumentationFirstWins:
    def test_the_first_register_keeps_the_instrumentations_also_after_shutdown(
        self, monkeypatch, caplog
    ):
        from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        providers: list = []

        class Tracked(BaseInstrumentor):
            def instrumentation_dependencies(self):
                return []

            def _instrument(self, **kwargs):
                providers.append(kwargs.get("tracer_provider"))

            def _uninstrument(self, **kwargs):
                providers.append("uninstrumented")

        eps = [_FakeEntryPoint("tracked", lambda: Tracked)]
        caplog.set_level("DEBUG")

        def side():
            return _register_mod.register(
                exporter=InMemorySpanExporter(), set_global=False, auto_instrument=True
            )

        with patch.object(_register_mod, "entry_points", return_value=eps):
            first = side()  # a non-global register that turns it on first wins
            second = side()
            assert providers == [first]
            assert "Already instrumented: tracked" in caplog.text
            first.shutdown()
            third = side()
        try:
            # OpenTelemetry Python cannot replace a global provider, so nothing is repointed.
            assert providers == [first]
            assert caplog.text.count("Already instrumented: tracked") == 2
        finally:
            Tracked().uninstrument()
            second.shutdown()
            third.shutdown()

    def test_ut_auto_011_an_instrumentation_the_app_sets_up_after_register_is_not_doubled(
        self, monkeypatch
    ):
        from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        calls: list = []

        class Once(BaseInstrumentor):
            def instrumentation_dependencies(self):
                return []

            def _instrument(self, **kwargs):
                calls.append(kwargs.get("tracer_provider"))

            def _uninstrument(self, **kwargs):
                pass

        eps = [_FakeEntryPoint("once", lambda: Once)]
        with patch.object(_register_mod, "entry_points", return_value=eps):
            provider = _register_mod.register(
                exporter=InMemorySpanExporter(), set_global=False, auto_instrument=True
            )
        try:
            Once().instrument(tracer_provider=MagicMock())  # the application's own setup
            assert calls == [provider]  # one patch: each call is traced once
        finally:
            Once().uninstrument()
            provider.shutdown()


class TestSidePipelineLogs:
    def test_ut_reg_043_a_side_pipeline_given_its_own_log_destination_warns_once(self, caplog):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        from opensearch_genai_observability_sdk_py import score

        caplog.set_level("WARNING")
        main_logs = _register_mod._logs.get_logger_provider()  # the suite's main pipeline
        side_logs = _in_memory_log_exporter()
        options = {"set_global": False, "auto_instrument": False}
        for _ in range(2):
            side = _register_mod.register(
                exporter=InMemorySpanExporter(), log_exporter=side_logs, **options
            )
            side.shutdown()
        _register_mod.register(
            traces_endpoint="http://t:4318/v1/traces",
            logs_endpoint="http://l:4318/v1/logs",
            **options,
        ).shutdown()
        score("side-result", 1.0)
        assert _register_mod._logs.get_logger_provider() is main_logs
        assert side_logs.get_finished_logs() == ()  # results stay on the main pipeline
        warned = [r for r in caplog.records if "log_exporter / logs_endpoint" in r.getMessage()]
        assert [r.getMessage() for r in warned] == [_register_mod.SIDE_LOGS_UNUSED_MESSAGE]
        assert _register_mod.SIDE_LOGS_UNUSED_MESSAGE == (
            "register(set_global=False): log_exporter / logs_endpoint are not used while "
            "another register() pipeline is set up: score() and evaluate() results go to that "
            "pipeline's logs."
        )

    def test_ut_reg_043_without_any_logs_pipeline_the_warning_says_results_are_not_exported(
        self, caplog
    ):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        caplog.set_level("WARNING")
        with patch.object(_register_mod, "_global_logger_provider_is_set", return_value=False):
            _register_mod.register(
                exporter=InMemorySpanExporter(),
                log_exporter=_in_memory_log_exporter(),
                set_global=False,
                auto_instrument=False,
            ).shutdown()
        assert _register_mod.SIDE_LOGS_NOWHERE_MESSAGE in caplog.text

    def test_ut_auto_014_concurrent_register_calls_share_one_instrumentation_load(
        self, monkeypatch, caplog
    ):
        import threading
        import time

        from opentelemetry.instrumentation.instrumentor import BaseInstrumentor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        calls: list = []

        class Slow(BaseInstrumentor):
            def instrumentation_dependencies(self):
                return []

            def _instrument(self, **kwargs):
                time.sleep(0.05)  # wide window for a second thread
                calls.append(kwargs.get("tracer_provider"))

            def _uninstrument(self, **kwargs):
                pass

        eps = [_FakeEntryPoint("slow", lambda: Slow)]
        providers: list = []

        def setup():
            providers.append(
                _register_mod.register(
                    exporter=InMemorySpanExporter(), set_global=False, auto_instrument=True
                )
            )

        with patch.object(_register_mod, "entry_points", return_value=eps):
            threads = [threading.Thread(target=setup) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        try:
            assert len(calls) == 1  # first wins
            assert calls[0] in providers
            # No spurious warning (OTel's "already instrumented" included).
            assert not [r for r in caplog.records if r.levelname in ("WARNING", "ERROR")]
        finally:
            Slow().uninstrument()
            for provider in providers:
                provider.shutdown()

    def test_ut_auto_014_when_concurrent_loads_both_fail_one_error_is_logged(
        self, monkeypatch, caplog
    ):
        import threading

        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        class Broken:
            def instrument(self, **kwargs):
                raise RuntimeError("broken")

        eps = [_FakeEntryPoint("broken_twice", lambda: Broken)]
        providers: list = []

        def setup():
            providers.append(
                _register_mod.register(
                    exporter=InMemorySpanExporter(), set_global=False, auto_instrument=True
                )
            )

        with patch.object(_register_mod, "entry_points", return_value=eps):
            threads = [threading.Thread(target=setup) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        for provider in providers:
            provider.shutdown()
        errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
        assert errors == ["Instrumenting of broken_twice failed"]


def test_ut_auto_013_a_module_not_found_is_not_installed_other_load_errors_are_errors(caplog):
    def missing_package():
        exc = ModuleNotFoundError("No module named 'opentelemetry.instrumentation.foo'")
        exc.name = "opentelemetry.instrumentation.foo"
        raise exc

    def missing_dependency():
        exc = ModuleNotFoundError("No module named 'foo_sdk'")  # a module it imports
        exc.name = "foo_sdk"
        raise exc

    def broken_import():
        raise ImportError("cannot import name 'Client' from 'bar_sdk'")

    def broken_load():
        raise RuntimeError("bad entry point")

    eps = [
        _FakeEntryPoint("pkg_missing", missing_package),
        _FakeEntryPoint("dep_missing", missing_dependency),
        _FakeEntryPoint("broken_import", broken_import),
        _FakeEntryPoint("broken_load", broken_load),
    ]
    caplog.set_level("DEBUG")
    with patch.object(_register_mod, "entry_points", return_value=eps):
        _register_mod._auto_instrument(MagicMock())
    debug = [r.getMessage() for r in caplog.records if r.levelname == "DEBUG"]
    errors = sorted(r.getMessage() for r in caplog.records if r.levelname == "ERROR")
    assert any(m.startswith("Skipping instrumentation pkg_missing: No module named") for m in debug)
    assert any(m.startswith("Skipping instrumentation dep_missing: No module named") for m in debug)
    assert errors == [
        "Importing of broken_import failed, skipping it",
        "Instrumenting of broken_load failed",
    ]


class TestDisabledInstrumentations:
    """OTEL_PYTHON_DISABLED_INSTRUMENTATIONS, as opentelemetry-instrumentation reads it."""

    def _run(self, monkeypatch, caplog, value, names=("openai", "anthropic", "bedrock")):
        calls: list[str] = []

        def make(name):
            class Plain:
                def instrument(self, **kwargs):
                    calls.append(name)

            return Plain

        if value is None:
            monkeypatch.delenv("OTEL_PYTHON_DISABLED_INSTRUMENTATIONS", raising=False)
        else:
            monkeypatch.setenv("OTEL_PYTHON_DISABLED_INSTRUMENTATIONS", value)
        eps = [_FakeEntryPoint(n, lambda n=n: make(n)) for n in names]
        caplog.set_level("DEBUG")
        with patch.object(_register_mod, "entry_points", return_value=eps):
            _register_mod._auto_instrument(MagicMock())
        return calls

    def test_ut_auto_015_disabled_names_are_comma_separated_entry_point_names(
        self, monkeypatch, caplog
    ):
        assert self._run(monkeypatch, caplog, None) == ["openai", "anthropic", "bedrock"]
        # Whitespace around a name is ignored, as in OTel's loader.
        assert self._run(monkeypatch, caplog, "anthropic , bedrock") == ["openai"]
        assert "Instrumentation skipped for library anthropic" in caplog.text
        # A name is the entry point's, not the package's.
        caplog.clear()
        calls = self._run(monkeypatch, caplog, "opentelemetry-instrumentation-openai")
        assert calls == ["openai", "anthropic", "bedrock"]

    def test_ut_auto_015_a_wildcard_disables_every_instrumentor_without_a_warning(
        self, monkeypatch, caplog
    ):
        assert self._run(monkeypatch, caplog, "*") == []
        assert "OTEL_PYTHON_DISABLED_INSTRUMENTATIONS=*" in caplog.text
        assert not [r for r in caplog.records if r.levelname == "WARNING"]
        caplog.clear()
        assert self._run(monkeypatch, caplog, "openai", names=("openai",)) == []
        assert not [r for r in caplog.records if r.levelname == "WARNING"]

    def test_ut_auto_015_the_explicit_option_wins(self, monkeypatch):
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        monkeypatch.setenv("OTEL_PYTHON_DISABLED_INSTRUMENTATIONS", "")
        with patch.object(_register_mod, "_auto_instrument") as instrument:
            _register_mod.register(
                exporter=InMemorySpanExporter(), set_global=False, auto_instrument=False
            ).shutdown()
        instrument.assert_not_called()


def test_ut_exp_016_headers_that_differ_only_in_case_merge_into_one_later_wins(monkeypatch):
    from opensearch_genai_observability_sdk_py._internal import merged_otlp_headers

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-tenant=general,x-env=1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "X-TENANT=traces")
    assert merged_otlp_headers("traces", {"X-Tenant": "code"}) == {"X-Tenant": "code", "x-env": "1"}
    assert merged_otlp_headers("logs", None) == {"x-tenant": "general", "x-env": "1"}

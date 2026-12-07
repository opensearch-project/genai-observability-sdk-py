# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The logs API layout is picked once: public ``logs`` modules on 1.46+, ``_logs`` before.

Each test loads a fresh copy of ``_otel_logs`` with ``sys.modules`` patched to
look like one OpenTelemetry release, so both layouts are checked whatever
release is installed.
"""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType
from unittest.mock import patch

import pytest

from opensearch_genai_observability_sdk_py import _otel_logs

API = ("opentelemetry.logs", "opentelemetry._logs")
API_INTERNAL = ("opentelemetry.logs._internal", "opentelemetry._logs._internal")
SDK = ("opentelemetry.sdk.logs", "opentelemetry.sdk._logs")
SDK_EXPORT = ("opentelemetry.sdk.logs.export", "opentelemetry.sdk._logs.export")
HTTP = (
    "opentelemetry.exporter.otlp.proto.http.log_exporter",
    "opentelemetry.exporter.otlp.proto.http._log_exporter",
)
GRPC = (
    "opentelemetry.exporter.otlp.proto.grpc.log_exporter",
    "opentelemetry.exporter.otlp.proto.grpc._log_exporter",
)
PAIRS = (API, API_INTERNAL, SDK, SDK_EXPORT, HTTP, GRPC)


def _fake(name: str) -> ModuleType:
    """A stand-in module whose attributes say which module they came from."""
    module = ModuleType(name)
    for attr in (
        "Logger",
        "SeverityNumber",
        "ProxyLoggerProvider",
        "LoggerProvider",
        "BatchLogRecordProcessor",
        "SimpleLogRecordProcessor",
        "OTLPLogExporter",
    ):
        setattr(module, attr, f"{name}.{attr}")
    return module


def _load_with(public: bool) -> ModuleType:
    """A fresh ``_otel_logs`` as on a release with (``public``) or without the public modules."""
    present = 0 if public else 1
    modules: dict[str, ModuleType | None] = {}
    for pair in PAIRS:
        modules[pair[present]] = _fake(pair[present])
        modules[pair[1 - present]] = None  # ``import`` of a None entry raises ImportError
    spec = importlib.util.spec_from_file_location("_otel_logs_under_test", _otel_logs.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
        # The gRPC exporter class is looked up on first use: call it inside the patch.
        module.grpc_class = module.grpc_log_exporter()  # type: ignore[attr-defined]
    return module


@pytest.mark.parametrize("public", [True, False], ids=["1.46+", "before-1.46"])
def test_otel_logs_picks_one_layout_for_every_logs_module(public: bool) -> None:
    index = 0 if public else 1
    api, internal, sdk, export, http, grpc = (pair[index] for pair in PAIRS)
    module = _load_with(public)

    assert module.logs_api.__name__ == api
    assert module.logs_api_internal.__name__ == internal
    assert module.logs_sdk_export.__name__ == export
    assert module.Logger == f"{api}.Logger"
    assert module.SeverityNumber == f"{api}.SeverityNumber"
    assert module.ProxyLoggerProvider == f"{internal}.ProxyLoggerProvider"
    assert module.LoggerProvider == f"{sdk}.LoggerProvider"
    assert module.BatchLogRecordProcessor == f"{export}.BatchLogRecordProcessor"
    assert module.SimpleLogRecordProcessor == f"{export}.SimpleLogRecordProcessor"
    assert module.HTTPLogExporter == f"{http}.OTLPLogExporter"
    assert module.grpc_class == f"{grpc}.OTLPLogExporter"


def test_otel_logs_matches_the_installed_release() -> None:
    """On the installed release the SDK uses the same objects OpenTelemetry does."""
    try:
        import opentelemetry.logs as installed_api  # type: ignore[import-not-found]
    except ImportError:  # opentelemetry-api < 1.46
        import opentelemetry._logs as installed_api  # type: ignore[no-redef]

    assert _otel_logs.logs_api is installed_api
    assert _otel_logs.Logger is installed_api.Logger
    assert _otel_logs.SeverityNumber is installed_api.SeverityNumber
    assert isinstance(installed_api.get_logger_provider(), _otel_logs.LoggerProvider)
    assert _otel_logs.logs_api_internal._LOGGER_PROVIDER is installed_api.get_logger_provider()

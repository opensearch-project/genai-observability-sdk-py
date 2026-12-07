# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""The OpenTelemetry logs modules for the installed OpenTelemetry release.

opentelemetry-api and opentelemetry-sdk 1.46 made the logs API public:
``opentelemetry.logs``, ``opentelemetry.sdk.logs`` and the OTLP exporters'
``log_exporter`` modules. The old ``_logs`` and ``_log_exporter`` modules are
deprecated aliases there, and ``opentelemetry._logs._internal`` is gone.
Releases before 1.46 only have the ``_logs`` modules.

Every module of the SDK takes the logs API from here, so the choice between
the two layouts is made once.
"""

from __future__ import annotations

from importlib import import_module
from types import ModuleType
from typing import Any

try:
    from opentelemetry.logs import Logger, SeverityNumber
    from opentelemetry.logs._internal import ProxyLoggerProvider
except ImportError:  # opentelemetry-api < 1.46
    from opentelemetry._logs import Logger, SeverityNumber  # type: ignore[assignment]
    from opentelemetry._logs._internal import (  # type: ignore[assignment,no-redef]
        ProxyLoggerProvider,
    )

try:
    from opentelemetry.sdk.logs import LoggerProvider
    from opentelemetry.sdk.logs.export import BatchLogRecordProcessor, SimpleLogRecordProcessor
except ImportError:  # opentelemetry-sdk < 1.46
    from opentelemetry.sdk._logs import LoggerProvider  # type: ignore[assignment]
    from opentelemetry.sdk._logs.export import (  # type: ignore[assignment]
        BatchLogRecordProcessor,
        SimpleLogRecordProcessor,
    )

try:
    from opentelemetry.exporter.otlp.proto.http.log_exporter import (
        OTLPLogExporter as HTTPLogExporter,
    )
except ImportError:  # opentelemetry-exporter-otlp-proto-http < 1.46
    from opentelemetry.exporter.otlp.proto.http._log_exporter import (  # type: ignore[assignment]
        OTLPLogExporter as HTTPLogExporter,
    )


def _load(public: str, private: str) -> ModuleType:
    """The ``public`` module (1.46+), else the ``private`` one of older releases."""
    try:
        return import_module(public)
    except ImportError:
        return import_module(private)


#: The logs API module: ``get_logger``, ``get_logger_provider``, ``set_logger_provider``.
logs_api = _load("opentelemetry.logs", "opentelemetry._logs")
#: Holds the global LoggerProvider (``_LOGGER_PROVIDER``); tests reset it.
logs_api_internal = _load("opentelemetry.logs._internal", "opentelemetry._logs._internal")
#: The SDK logs export module (processors, exporters, export results).
logs_sdk_export = _load("opentelemetry.sdk.logs.export", "opentelemetry.sdk._logs.export")


def grpc_log_exporter() -> Any:
    """The OTLP/gRPC ``OTLPLogExporter`` class, imported on first use (gRPC is slow to load)."""
    return _load(
        "opentelemetry.exporter.otlp.proto.grpc.log_exporter",
        "opentelemetry.exporter.otlp.proto.grpc._log_exporter",
    ).OTLPLogExporter


__all__ = [
    "BatchLogRecordProcessor",
    "HTTPLogExporter",
    "Logger",
    "LoggerProvider",
    "ProxyLoggerProvider",
    "SeverityNumber",
    "SimpleLogRecordProcessor",
    "grpc_log_exporter",
    "logs_api",
    "logs_api_internal",
    "logs_sdk_export",
]

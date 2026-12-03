# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Attributes carried to every span started in a scope, on OpenTelemetry baggage.

The shape of Langfuse's ``propagate_attributes``, the mechanism of Strands
Agents: baggage entries copied onto spans by a ``BaggageSpanProcessor``, which
``register()`` installs. Baggage crosses services in the W3C ``baggage``
header when the application propagates context, so a downstream service's
spans get the attributes too. The same keys, limits and messages as the
TypeScript SDK's ``propagateAttributes()``.
"""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable
from typing import Any, TypeVar

from opentelemetry import baggage, context

from opensearch_genai_observability_sdk_py._internal import AGENT_VERSION_KEY, first_warnings

logger = logging.getLogger(__name__)

#: ``gen_ai.conversation.id``: the session (conversation) of a span.
SESSION_ID_KEY = "gen_ai.conversation.id"
#: ``user.id`` (OTel general semantic conventions).
USER_ID_KEY = "user.id"
#: The baggage keys register() always copies onto spans.
PROPAGATED_KEYS: tuple[str, ...] = (SESSION_ID_KEY, USER_ID_KEY, AGENT_VERSION_KEY)

# The longest value propagated (Langfuse's limit); values and keys are US-ASCII.
MAX_VALUE_LENGTH = 200

# Metadata keys propagate_attributes() set in this process: copied onto spans too.
_metadata_keys: set[str] = set()
_metadata_lock = threading.Lock()

F = TypeVar("F", bound=Callable[..., Any])


def reset_propagation() -> None:
    """For tests: forget the metadata keys set in this process."""
    with _metadata_lock:
        _metadata_keys.clear()


def _drop(key: str, reason: str) -> None:
    if first_warnings("propagate", [(key, reason)]):
        logger.warning(
            'propagate_attributes(): dropped "%s": %s (warned once per key and reason)', key, reason
        )


def _ascii(text: str) -> bool:
    return text.isascii()


def _value_of(key: str, value: Any) -> str | None:
    """The value to propagate, or ``None`` (with a warning) when it cannot be one."""
    if value is None:
        return None
    if not isinstance(value, str | int | float | bool):
        _drop(key, "the value must be a string, number or boolean")
        return None
    if isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value)
    if not text or len(text) > MAX_VALUE_LENGTH or not _ascii(text):
        _drop(key, f"the value must be 1 to {MAX_VALUE_LENGTH} US-ASCII characters")
        return None
    return text


def _entries(session_id: Any, user_id: Any, version: Any, metadata: Any) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    for key, value in (
        (SESSION_ID_KEY, session_id),
        (USER_ID_KEY, user_id),
        (AGENT_VERSION_KEY, version),
    ):
        text = _value_of(key, value)
        if text is not None:
            entries.append((key, text))
    if metadata is None:
        return entries
    if not isinstance(metadata, dict):
        _drop("metadata", "metadata must be a dict of attribute names to values")
        return entries
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip() or not _ascii(key):
            _drop(str(key), "a metadata key must be a non-empty US-ASCII string")
        elif key in PROPAGATED_KEYS:
            _drop(key, "the SDK sets this key: use session_id, user_id or version")
        else:
            text = _value_of(key, value)
            if text is not None:
                with _metadata_lock:
                    _metadata_keys.add(key)
                entries.append((key, text))
    return entries


class propagate_attributes:  # noqa: N801 - used like a function, as Langfuse's
    """Attributes that every span started inside the scope gets.

    A context manager, and a decorator (sync and ``async def`` functions)::

        with propagate_attributes(session_id="s-1", user_id="u-42", version="v3"):
            agent.run(question)

        @propagate_attributes(user_id="u-42")
        async def handle(request): ...

    Spans of the agent, its tools and LLM calls, and third-party
    instrumentations get them, nested and across ``await``. An inner scope
    overrides the keys it sets; spans started before the scope, or outside
    it, do not get them.

    ``session_id`` becomes ``gen_ai.conversation.id``, ``user_id``
    ``user.id`` and ``version`` ``gen_ai.agent.version`` (the version of the
    independently versioned part of the application, such as an agent);
    ``metadata`` keys are used as given, values sent as strings. Invalid
    values (not 1 to 200 US-ASCII characters, or not a string, number or
    boolean) and metadata keys the SDK sets are dropped with a warning once
    per key and reason; the call never raises for them.

    The attributes ride on OpenTelemetry baggage, so a service that receives
    the W3C ``baggage`` header stamps its spans too: ``register()`` copies
    ``gen_ai.conversation.id``, ``user.id`` and ``gen_ai.agent.version`` from
    baggage, and the metadata keys set in its own process (see
    ``register(baggage_key_predicate=...)`` for others). Baggage is sent to
    every service the application calls with context propagation on: do not
    put secrets in it.
    """

    def __init__(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        version: str | None = None,
        metadata: dict[str, str | int | float | bool] | None = None,
    ) -> None:
        self._options = (session_id, user_id, version, metadata)
        self._tokens: list[Any] = []

    def _context(self) -> context.Context:
        ctx = context.get_current()
        for key, value in _entries(*self._options):
            ctx = baggage.set_baggage(key, value, context=ctx)
        return ctx

    def __enter__(self) -> propagate_attributes:
        self._tokens.append(context.attach(self._context()))
        return self

    def __exit__(self, *exc: Any) -> None:
        context.detach(self._tokens.pop())

    def __call__(self, fn: F) -> F:
        if not callable(fn):
            raise TypeError("propagate_attributes(): fn must be a function")
        if inspect.isgeneratorfunction(fn):
            return self._wrap_generator(fn)  # type: ignore[return-value]
        if inspect.isasyncgenfunction(fn):
            return self._wrap_async_generator(fn)  # type: ignore[return-value]
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def run_async(*args: Any, **kwargs: Any) -> Any:
                with propagate_attributes(**self._kwargs()):
                    return await fn(*args, **kwargs)

            return run_async  # type: ignore[return-value]

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            with propagate_attributes(**self._kwargs()):
                return fn(*args, **kwargs)

        return run  # type: ignore[return-value]

    def _wrap_generator(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """A generator whose body runs in the scope at every step (not the consumer)."""

        @functools.wraps(fn)
        def run(*args: Any, **kwargs: Any) -> Any:
            scope = propagate_attributes(**self._kwargs())._context()
            inner = fn(*args, **kwargs)
            sent: Any = None
            thrown: BaseException | None = None
            while True:
                token = context.attach(scope)
                try:
                    item = inner.throw(thrown) if thrown is not None else inner.send(sent)
                except StopIteration as done:
                    return done.value
                finally:
                    context.detach(token)
                sent, thrown = None, None
                try:
                    sent = yield item
                except GeneratorExit:
                    token = context.attach(scope)
                    try:
                        inner.close()
                    finally:
                        context.detach(token)
                    raise
                except BaseException as exc:  # thrown into the generator: pass it on
                    thrown = exc

        return run

    def _wrap_async_generator(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """An async generator whose body runs in the scope at every step."""

        @functools.wraps(fn)
        async def run(*args: Any, **kwargs: Any) -> Any:
            scope = propagate_attributes(**self._kwargs())._context()
            inner = fn(*args, **kwargs)
            sent: Any = None
            thrown: BaseException | None = None
            while True:
                token = context.attach(scope)
                try:
                    step = inner.athrow(thrown) if thrown is not None else inner.asend(sent)
                    item = await step
                except StopAsyncIteration:
                    return
                finally:
                    context.detach(token)
                sent, thrown = None, None
                try:
                    sent = yield item
                except GeneratorExit:
                    token = context.attach(scope)
                    try:
                        await inner.aclose()
                    finally:
                        context.detach(token)
                    raise
                except BaseException as exc:
                    thrown = exc

        return run

    def _kwargs(self) -> dict[str, Any]:
        session_id, user_id, version, metadata = self._options
        return {
            "session_id": session_id,
            "user_id": user_id,
            "version": version,
            "metadata": metadata,
        }


def baggage_key_predicate(extra: Callable[[str], bool] | None = None) -> Callable[[str], bool]:
    """The baggage keys copied onto spans: the SDK's keys, the metadata keys set with
    propagate_attributes() in this process, and those *extra* accepts."""

    def accept(key: str) -> bool:
        if key in PROPAGATED_KEYS:
            return True
        with _metadata_lock:
            if key in _metadata_keys:
                return True
        return bool(extra(key)) if extra is not None else False

    return accept


def propagation_processor(extra: Callable[[str], bool] | None = None) -> Any:
    """The span processor register() installs: copies the propagated baggage entries onto
    every span when it starts."""
    from opentelemetry.processor.baggage import BaggageSpanProcessor

    class _BaggageProcessor(BaggageSpanProcessor):  # type: ignore[misc]
        # It holds nothing to flush. Before opentelemetry-sdk 1.39 the base
        # force_flush() returned None, so TracerProvider.force_flush() reported
        # a failure for every provider register() built.
        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return True

    return _BaggageProcessor(baggage_key_predicate(extra))

# Copyright OpenSearch Contributors
# SPDX-License-Identifier: Apache-2.0

"""Attributes carried to every span started in a scope: the shape of Langfuse's
``propagate_attributes``.

In-process the attributes ride on an OpenTelemetry context value that the span
processor register() installs reads. With ``as_baggage=True`` they are also
written to W3C baggage, so a downstream service that opts in
(``register(baggage_key_predicate=...)``) stamps its spans too. Incoming baggage
is not trusted by default: any caller can set it. The same keys, limits,
options and messages as the TypeScript SDK's ``propagateAttributes()``.
"""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable
from typing import Any, TypeVar

from opentelemetry import baggage, context
from opentelemetry.sdk.trace import SpanProcessor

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

# The context value propagate_attributes() sets: the attributes of the scope.
_ATTRIBUTES_KEY = context.create_key("opensearch-genai-observability-sdk propagated attributes")

F = TypeVar("F", bound=Callable[..., Any])


def _scope_attributes(ctx: context.Context) -> dict[str, str]:
    """The attributes of the propagate_attributes() scope of *ctx* (a copy)."""
    value = ctx.get(_ATTRIBUTES_KEY)
    return dict(value) if isinstance(value, dict) else {}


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

    A key a span already has when it starts (set by its own code or
    instrumentation) keeps its value.

    In-process the attributes ride on the OpenTelemetry context, never on the
    wire. With ``as_baggage=True`` they are also written to W3C baggage,
    which crosses to every service the application calls with context
    propagation on (do not put secrets in it); a receiving service stamps
    them only when it opts in with ``register(baggage_key_predicate=...)``.
    Incoming baggage is not copied by default, because any caller can set it
    (it would let a client forge ``user.id`` or ``gen_ai.conversation.id``),
    as Langfuse (``as_baggage=False`` by default) and Strands Agents (an
    explicit baggage processor) do.
    """

    def __init__(
        self,
        *,
        session_id: str | None = None,
        user_id: str | None = None,
        version: str | None = None,
        metadata: dict[str, str | int | float | bool] | None = None,
        as_baggage: bool = False,
    ) -> None:
        self._options = (session_id, user_id, version, metadata)
        self._as_baggage = as_baggage is True
        self._tokens: list[Any] = []

    def _context(self) -> context.Context:
        return self._layer(context.get_current(), _entries(*self._options))

    def _layer(self, current: context.Context, entries: list[tuple[str, str]]) -> context.Context:
        """*current* with the scope's attributes (checked *entries*) layered on top."""
        attributes = _scope_attributes(current)
        attributes.update(entries)
        ctx = context.set_value(_ATTRIBUTES_KEY, attributes, current)
        if self._as_baggage:
            for key, value in entries:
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
            entries = _entries(*self._options)  # checked once, at the call
            body = _BodyContext(self, entries)
            inner = fn(*args, **kwargs)
            sent: Any = None
            thrown: BaseException | None = None
            while True:
                token = body.enter()
                try:
                    item = inner.throw(thrown) if thrown is not None else inner.send(sent)
                except StopIteration as done:
                    return done.value
                finally:
                    body.leave(token)
                sent, thrown = None, None
                try:
                    sent = yield item
                except GeneratorExit:
                    token = body.enter()
                    try:
                        inner.close()
                    finally:
                        body.leave(token)
                    raise
                except BaseException as exc:  # thrown into the generator: pass it on
                    thrown = exc

        return run

    def _wrap_async_generator(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """An async generator whose body runs in the scope at every step."""

        @functools.wraps(fn)
        async def run(*args: Any, **kwargs: Any) -> Any:
            entries = _entries(*self._options)  # checked once, at the call
            body = _BodyContext(self, entries)
            inner = fn(*args, **kwargs)
            sent: Any = None
            thrown: BaseException | None = None
            while True:
                token = body.enter()
                try:
                    step = inner.athrow(thrown) if thrown is not None else inner.asend(sent)
                    item = await step
                except StopAsyncIteration:
                    return
                finally:
                    body.leave(token)
                sent, thrown = None, None
                try:
                    sent = yield item
                except GeneratorExit:
                    token = body.enter()
                    try:
                        await inner.aclose()
                    finally:
                        body.leave(token)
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
            "as_baggage": self._as_baggage,
        }


class _DetachFailures(logging.Filter):
    """Counts, per thread, the context detaches OpenTelemetry reports as failed.

    ``opentelemetry.context.detach`` logs "Failed to detach context" (and goes
    on) when a token is reset in another ``contextvars.Context`` than the one
    it was made in: a generator stepped in a fresh copy of the context each
    time (a thread pool that copies the context per call, as Starlette's
    ``iterate_in_threadpool`` does). The record is left as it is.
    """

    def __init__(self) -> None:
        super().__init__()
        self._local = threading.local()

    @property
    def count(self) -> int:
        return getattr(self._local, "count", 0)

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage() == "Failed to detach context":
            self._local.count = self.count + 1
        return True


_DETACH_FAILURES = _DetachFailures()
logging.getLogger("opentelemetry.context").addFilter(_DETACH_FAILURES)


class _BodyContext:
    """The context each step of a scoped generator's body runs in.

    The first step layers the scope on the context active then (the
    consumer's active span is the starting parent). Every later step, and
    ``close()`` / ``throw()``, resumes in the context the body left at its
    last ``yield``: that same context, whatever the consumer has active
    later, or a span the body keeps open across the ``yield``
    (``with tracer.start_as_current_span(...)``), which stays the parent of
    the body's spans after it.
    """

    def __init__(self, scope: propagate_attributes, entries: list[tuple[str, str]]) -> None:
        self._scope = scope
        self._entries = entries
        self._first: context.Context | None = None
        self._body: context.Context | None = None
        self._failures = 0

    def enter(self) -> object:
        body = self._body
        if body is None:
            body = self._first = self._body = self._scope._layer(
                context.get_current(), self._entries
            )
        self._failures = _DETACH_FAILURES.count
        return context.attach(body)

    def leave(self, token: object) -> None:
        self._body = context.get_current()  # what the body left attached, if anything
        context.detach(token)  # type: ignore[arg-type]
        if _DETACH_FAILURES.count != self._failures:
            # A detach failed in this step (the step ran in another copy of the
            # context than the one the body attached in): what the body left is
            # stale, so the next steps go back to the first step's context.
            self._body = self._first


class _PropagatedAttributesProcessor(SpanProcessor):
    """The span processor register() installs.

    Copies the attributes of the propagate_attributes() scope onto every span
    when it starts and, when *baggage_key_predicate* is given (opt-in), the
    incoming baggage entries it accepts. A key the span already has, set when
    it was started, is left as is; in-process attributes win over baggage.
    """

    def __init__(self, baggage_key_predicate: Callable[[str], bool] | None = None) -> None:
        self._predicate = baggage_key_predicate

    def on_start(self, span: Any, parent_context: context.Context | None = None) -> None:
        own = set(span.attributes or {})
        found: dict[str, Any] = {}
        if self._predicate is not None:
            for key, value in baggage.get_all(parent_context).items():
                if self._predicate(key):
                    found[key] = value
        found.update(
            _scope_attributes(
                parent_context if parent_context is not None else context.get_current()
            )
        )
        for key, value in found.items():
            if key not in own:
                span.set_attribute(key, value)

    def on_end(self, span: Any) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def propagation_processor(baggage_key_predicate: Callable[[str], bool] | None = None) -> Any:
    """The span processor register() installs (see ``_PropagatedAttributesProcessor``)."""
    return _PropagatedAttributesProcessor(baggage_key_predicate)

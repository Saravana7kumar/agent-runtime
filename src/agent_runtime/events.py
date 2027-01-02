"""Lifecycle event hooks and streaming provider interfaces.

The runtimes publish :class:`AgentEvent` objects to an :class:`EventBus` at
well-defined points of a run:

* ``run_start`` - before the first model call (``data["input"]``, ``data["max_steps"]``);
* ``token`` - every streamed text delta (``data["delta"]``), only for streaming runs;
* ``model_response`` - after each model call (``data["message"]``, ``data["usage"]``);
* ``tool_start`` - before a tool call executes (``data["call"]``);
* ``tool_end`` - after a tool call finishes (``data["result"]``, ``data["duration_ms"]``);
* ``run_end`` - once per run, on every exit path (``data["result"]``).

Subscribers may be plain functions or coroutine functions. Subscriber errors are
isolated by default: they are recorded in :attr:`EventBus.errors` and never break
the agent loop.

Streaming providers implement ``stream`` (sync iterator) and/or ``astream``
(async iterator) yielding :class:`StreamChunk` objects; the runtimes use them when
``RunConfig.stream`` is enabled and assemble the final :class:`ProviderResponse`
with :func:`collect_stream`.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, get_args, runtime_checkable

from .providers import MockProvider, ScriptedResponse
from .types import Message, ProviderResponse, ToolCall

EventType = Literal["run_start", "token", "model_response", "tool_start", "tool_end", "run_end"]
EVENT_TYPES: tuple[str, ...] = get_args(EventType)

EventHandler = Callable[["AgentEvent"], "None | Awaitable[None]"]


@dataclass(frozen=True)
class AgentEvent:
    """A single lifecycle notification published during a run."""

    type: EventType
    agent: str
    step: int | None = None
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {self.type!r}")


@dataclass(frozen=True)
class EventHandlerError:
    """A subscriber failure captured by a non-raising :class:`EventBus`."""

    event: AgentEvent
    handler: EventHandler
    error: BaseException


class _Subscription:
    __slots__ = ("handler", "types")

    def __init__(self, handler: EventHandler, types: frozenset[str] | None) -> None:
        self.handler = handler
        self.types = types

    def matches(self, event: AgentEvent) -> bool:
        return self.types is None or event.type in self.types


def _normalize_types(events: str | Iterable[str] | None) -> frozenset[str] | None:
    if events is None:
        return None
    names = frozenset([events] if isinstance(events, str) else events)
    if not names:
        raise ValueError("events must not be empty; pass None to receive every event")
    unknown = sorted(names - set(EVENT_TYPES))
    if unknown:
        raise ValueError(f"unknown event type(s): {', '.join(unknown)}")
    return names


class EventBus:
    """Publish/subscribe hub for :class:`AgentEvent` objects.

    Handlers run in subscription order. With ``raise_errors=False`` (the
    default) a failing handler is recorded in :attr:`errors` and the remaining
    handlers still run; with ``raise_errors=True`` the first failure propagates.
    """

    def __init__(self, *, raise_errors: bool = False) -> None:
        self.raise_errors = raise_errors
        self.errors: list[EventHandlerError] = []
        self._subs: list[_Subscription] = []
        self._lock = threading.Lock()

    def subscribe(
        self, handler: EventHandler, events: str | Iterable[str] | None = None
    ) -> Callable[[], None]:
        """Register handler for the given event types (all when None).

        Returns a callable that removes the subscription.
        """
        if not callable(handler):
            raise TypeError("handler must be callable")
        sub = _Subscription(handler, _normalize_types(events))
        with self._lock:
            self._subs.append(sub)

        def unsubscribe() -> None:
            with self._lock:
                if sub in self._subs:
                    self._subs.remove(sub)

        return unsubscribe

    def on(self, *events: str) -> Callable[[EventHandler], EventHandler]:
        """Decorator form of :meth:`subscribe`; no arguments means every event."""

        def decorator(handler: EventHandler) -> EventHandler:
            self.subscribe(handler, events or None)
            return handler

        return decorator

    def clear(self) -> None:
        with self._lock:
            self._subs.clear()

    def __len__(self) -> int:
        return len(self._subs)

    def _matching(self, event: AgentEvent) -> list[_Subscription]:
        with self._lock:
            return [s for s in self._subs if s.matches(event)]

    def _failed(self, event: AgentEvent, handler: EventHandler, exc: Exception) -> None:
        if self.raise_errors:
            raise exc
        self.errors.append(EventHandlerError(event, handler, exc))

    def emit(self, event: AgentEvent) -> None:
        """Deliver event synchronously.

        Async handlers are driven to completion with ``asyncio.run`` when no event
        loop is running in this thread; inside a running loop use :meth:`aemit`.
        """
        for sub in self._matching(event):
            try:
                outcome = sub.handler(event)
                if inspect.isawaitable(outcome):
                    try:
                        asyncio.get_running_loop()
                    except RuntimeError:
                        asyncio.run(_await(outcome))
                    else:
                        if inspect.iscoroutine(outcome):
                            outcome.close()
                        raise RuntimeError(
                            "async event handler called from a running event loop; use aemit"
                        )
            except Exception as exc:
                self._failed(event, sub.handler, exc)

    async def aemit(self, event: AgentEvent) -> None:
        """Deliver event, awaiting async handlers in subscription order."""
        for sub in self._matching(event):
            try:
                outcome = sub.handler(event)
                if inspect.isawaitable(outcome):
                    await outcome
            except Exception as exc:
                self._failed(event, sub.handler, exc)


async def _await(awaitable: Awaitable[Any]) -> Any:
    return await awaitable


class EventRecorder:
    """Subscriber that stores every event it receives; handy in tests and demos."""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.events.append(event)

    @property
    def types(self) -> list[str]:
        return [e.type for e in self.events]

    def of_type(self, event_type: str) -> list[AgentEvent]:
        return [e for e in self.events if e.type == event_type]

    @property
    def text(self) -> str:
        """Concatenated streamed token deltas."""
        return "".join(e.data.get("delta", "") for e in self.of_type("token"))


# Streaming ---------------------------------------------------------------------


@dataclass
class StreamChunk:
    """One increment of a streamed model response.

    Text arrives as ``delta``; tool calls and usage are usually attached to the
    final chunk but may appear on any chunk.
    """

    delta: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class StreamingLLMProvider(Protocol):
    """Provider that can stream token deltas synchronously."""

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> Iterator[StreamChunk]: ...


@runtime_checkable
class AsyncStreamingLLMProvider(Protocol):
    """Provider that can stream token deltas asynchronously."""

    def astream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]: ...


def _check_chunk(chunk: Any) -> StreamChunk:
    if isinstance(chunk, str):
        return StreamChunk(delta=chunk)
    if not isinstance(chunk, StreamChunk):
        raise TypeError(f"stream yielded {type(chunk).__name__}, expected StreamChunk or str")
    return chunk


class StreamAccumulator:
    """Incrementally assembles stream chunks into a :class:`ProviderResponse`."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._tool_calls: list[ToolCall] = []
        self._usage: dict[str, int] = {}

    def add(self, chunk: StreamChunk | str) -> StreamChunk:
        c = _check_chunk(chunk)
        if c.delta:
            self._parts.append(c.delta)
        self._tool_calls.extend(c.tool_calls)
        for key, value in c.usage.items():
            self._usage[key] = self._usage.get(key, 0) + int(value)
        return c

    @property
    def text(self) -> str:
        return "".join(self._parts)

    def response(self) -> ProviderResponse:
        return ProviderResponse(
            message=Message.assistant(self.text, list(self._tool_calls)),
            usage=dict(self._usage),
        )


def collect_stream(chunks: Iterable[StreamChunk | str]) -> ProviderResponse:
    """Assemble a complete response from a finite stream of chunks."""
    acc = StreamAccumulator()
    for chunk in chunks:
        acc.add(chunk)
    return acc.response()


async def acollect_stream(chunks: AsyncIterator[StreamChunk | str]) -> ProviderResponse:
    """Asynchronous counterpart of :func:`collect_stream`."""
    acc = StreamAccumulator()
    async for chunk in chunks:
        acc.add(chunk)
    return acc.response()


def split_text(text: str, chunk_size: int) -> list[str]:
    """Split text into deltas of at most chunk_size characters."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


class MockStreamingProvider:
    """Deterministic provider that streams scripted responses as token deltas.

    Accepts the same scripted items as :class:`MockProvider`. Each response is
    emitted as text chunks of ``chunk_size`` characters followed by a final chunk
    carrying tool calls and usage. It supports ``stream``, ``astream`` and a
    non-streaming ``complete``, so it also works when streaming is disabled.
    """

    def __init__(
        self,
        responses: Iterable[ScriptedResponse | BaseException] = (),
        *,
        chunk_size: int = 4,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.chunk_size = chunk_size
        self._mock = MockProvider(responses)
        self.calls = self._mock.calls
        self.stream_calls = 0

    def add(self, response: ScriptedResponse | BaseException) -> None:
        self._mock.add(response)

    @property
    def remaining(self) -> int:
        return self._mock.remaining

    @property
    def call_count(self) -> int:
        return self._mock.call_count

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        return self._mock.complete(messages, tools)

    def _chunks(self, response: ProviderResponse) -> list[StreamChunk]:
        chunks = [StreamChunk(delta=d) for d in split_text(response.content, self.chunk_size)]
        if response.tool_calls or response.usage or not chunks:
            chunks.append(
                StreamChunk(tool_calls=list(response.tool_calls), usage=dict(response.usage))
            )
        return chunks

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> Iterator[StreamChunk]:
        self.stream_calls += 1
        # Resolve eagerly so scripted failures raise when the stream is opened.
        return iter(self._chunks(self._mock.complete(messages, tools)))

    async def astream(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        self.stream_calls += 1
        response = self._mock.complete(messages, tools)
        for chunk in self._chunks(response):
            await asyncio.sleep(0)
            yield chunk

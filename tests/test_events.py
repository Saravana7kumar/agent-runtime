"""Tests for lifecycle event hooks and streaming providers."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

import pytest

from agent_runtime import (
    EVENT_TYPES,
    Agent,
    AgentEvent,
    AsyncAgentRuntime,
    AsyncStreamingLLMProvider,
    EventBus,
    EventRecorder,
    Message,
    MockProvider,
    MockStreamingProvider,
    ProviderResponse,
    RetryPolicy,
    RunConfig,
    StreamAccumulator,
    StreamChunk,
    StreamingLLMProvider,
    ToolCall,
    acollect_stream,
    collect_stream,
    tool,
    tool_call_message,
)


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
async def slow_double(x: int) -> int:
    """Double a number asynchronously."""
    await asyncio.sleep(0.01)
    return x * 2


def make_agent(provider: Any, *, stream: bool = False, **kwargs: Any) -> tuple[Agent, EventRecorder]:
    agent = Agent(
        provider,
        [add, slow_double],
        config=RunConfig(max_steps=4, stream=stream),
        name="calc",
        **kwargs,
    )
    recorder = EventRecorder()
    agent.subscribe(recorder)
    return agent, recorder


def run(agent: Agent, prompt: str, mode: str) -> Any:
    if mode == "sync":
        return agent.run(prompt)
    return asyncio.run(AsyncAgentRuntime().run(agent, prompt))


MODES = ["sync", "async"]


# EventBus ---------------------------------------------------------------------


def test_agent_event_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="unknown event type"):
        AgentEvent("bogus", "a")  # type: ignore[arg-type]


def test_event_types_cover_lifecycle() -> None:
    assert set(EVENT_TYPES) == {
        "run_start",
        "token",
        "model_response",
        "tool_start",
        "tool_end",
        "run_end",
    }


def test_subscribe_filters_by_type_and_unsubscribes() -> None:
    bus = EventBus()
    seen: list[str] = []
    unsubscribe = bus.subscribe(lambda e: seen.append(e.type), ["tool_start", "tool_end"])
    bus.emit(AgentEvent("run_start", "a"))
    bus.emit(AgentEvent("tool_start", "a"))
    assert seen == ["tool_start"]
    unsubscribe()
    unsubscribe()  # idempotent
    bus.emit(AgentEvent("tool_end", "a"))
    assert seen == ["tool_start"]
    assert len(bus) == 0


def test_subscribe_single_string_and_validation() -> None:
    bus = EventBus()
    seen: list[str] = []
    bus.subscribe(lambda e: seen.append(e.type), "run_end")
    bus.emit(AgentEvent("run_start", "a"))
    bus.emit(AgentEvent("run_end", "a"))
    assert seen == ["run_end"]
    with pytest.raises(ValueError, match="unknown event type"):
        bus.subscribe(lambda e: None, ["nope"])
    with pytest.raises(ValueError, match="must not be empty"):
        bus.subscribe(lambda e: None, [])
    with pytest.raises(TypeError):
        bus.subscribe("not callable")  # type: ignore[arg-type]


def test_on_decorator_and_clear() -> None:
    bus = EventBus()
    seen: list[str] = []

    @bus.on("run_start")
    def handler(event: AgentEvent) -> None:
        seen.append(event.agent)

    @bus.on()
    def everything(event: AgentEvent) -> None:
        seen.append("*" + event.type)

    bus.emit(AgentEvent("run_start", "x"))
    bus.emit(AgentEvent("run_end", "x"))
    assert seen == ["x", "*run_start", "*run_end"]
    bus.clear()
    bus.emit(AgentEvent("run_start", "x"))
    assert len(seen) == 3


def test_handler_errors_are_isolated_by_default() -> None:
    bus = EventBus()
    seen: list[str] = []

    def boom(event: AgentEvent) -> None:
        raise RuntimeError("handler failed")

    bus.subscribe(boom)
    bus.subscribe(lambda e: seen.append(e.type))
    bus.emit(AgentEvent("run_start", "a"))
    assert seen == ["run_start"]
    assert len(bus.errors) == 1
    assert bus.errors[0].handler is boom
    assert isinstance(bus.errors[0].error, RuntimeError)


def test_raise_errors_propagates() -> None:
    bus = EventBus(raise_errors=True)
    bus.subscribe(lambda e: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        bus.emit(AgentEvent("run_start", "a"))
    with pytest.raises(ZeroDivisionError):
        asyncio.run(bus.aemit(AgentEvent("run_start", "a")))


def test_sync_emit_drives_async_handlers_without_loop() -> None:
    bus = EventBus()
    seen: list[str] = []

    async def handler(event: AgentEvent) -> None:
        await asyncio.sleep(0)
        seen.append(event.type)

    bus.subscribe(handler)
    bus.emit(AgentEvent("run_start", "a"))
    assert seen == ["run_start"]


def test_sync_emit_inside_running_loop_reports_async_handler() -> None:
    bus = EventBus()

    async def handler(event: AgentEvent) -> None:  # pragma: no cover - never awaited
        pass

    bus.subscribe(handler)

    async def main() -> None:
        bus.emit(AgentEvent("run_start", "a"))

    asyncio.run(main())
    assert len(bus.errors) == 1
    assert "use aemit" in str(bus.errors[0].error)


def test_aemit_awaits_async_and_sync_handlers_in_order() -> None:
    bus = EventBus()
    seen: list[str] = []

    async def first(event: AgentEvent) -> None:
        await asyncio.sleep(0)
        seen.append("async")

    bus.subscribe(first)
    bus.subscribe(lambda e: seen.append("sync"))
    asyncio.run(bus.aemit(AgentEvent("run_start", "a")))
    assert seen == ["async", "sync"]


# Streaming primitives -----------------------------------------------------------


def test_collect_stream_assembles_text_tools_and_usage() -> None:
    call = ToolCall("c1", "add", {"a": 1, "b": 2})
    response = collect_stream(
        [
            StreamChunk("Hel", usage={"output_tokens": 1}),
            "lo",
            StreamChunk(tool_calls=[call], usage={"output_tokens": 2, "input_tokens": 5}),
        ]
    )
    assert response.content == "Hello"
    assert response.tool_calls == [call]
    assert response.usage == {"output_tokens": 3, "input_tokens": 5}


def test_collect_stream_rejects_bad_chunks() -> None:
    with pytest.raises(TypeError, match="expected StreamChunk"):
        collect_stream([123])  # type: ignore[list-item]


def test_acollect_stream() -> None:
    async def gen() -> AsyncIterator[StreamChunk]:
        yield StreamChunk("a")
        yield StreamChunk("b")

    assert asyncio.run(acollect_stream(gen())).content == "ab"


def test_accumulator_empty_response() -> None:
    acc = StreamAccumulator()
    assert acc.text == ""
    assert acc.response().message == Message.assistant("")


def test_mock_streaming_provider_chunks_and_protocols() -> None:
    provider = MockStreamingProvider(
        ["Hello world", tool_call_message([("add", {"a": 1, "b": 2})])], chunk_size=5
    )
    assert isinstance(provider, StreamingLLMProvider)
    assert isinstance(provider, AsyncStreamingLLMProvider)
    chunks = list(provider.stream([Message.user("hi")]))
    assert [c.delta for c in chunks] == ["Hello", " worl", "d"]
    chunks = list(provider.stream([Message.user("hi")]))
    assert len(chunks) == 1 and chunks[0].tool_calls[0].name == "add"
    assert provider.stream_calls == 2
    assert provider.call_count == 2
    assert provider.remaining == 0


def test_mock_streaming_provider_complete_and_errors() -> None:
    provider = MockStreamingProvider(["done"])
    provider.add(RuntimeError("down"))
    assert provider.complete([]).content == "done"
    with pytest.raises(RuntimeError, match="down"):
        provider.stream([])
    with pytest.raises(ValueError):
        MockStreamingProvider(chunk_size=0)


def test_mock_streaming_provider_astream() -> None:
    provider = MockStreamingProvider(["abcdef"], chunk_size=4)

    async def main() -> list[str]:
        return [c.delta async for c in provider.astream([])]

    assert asyncio.run(main()) == ["abcd", "ef"]


def test_run_config_stream_validation() -> None:
    assert RunConfig().stream is False
    with pytest.raises(ValueError, match="stream must be a bool"):
        RunConfig(stream="yes")  # type: ignore[arg-type]


# Runtime integration ------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_lifecycle_event_order_with_tools(mode: str) -> None:
    provider = MockProvider(
        [tool_call_message([("add", {"a": 2, "b": 3})], "thinking"), "The answer is 5"]
    )
    agent, recorder = make_agent(provider)
    result = run(agent, "2+3?", mode)
    assert result.completed
    assert recorder.types == [
        "run_start",
        "model_response",
        "tool_start",
        "tool_end",
        "model_response",
        "run_end",
    ]
    start = recorder.events[0]
    assert start.agent == "calc"
    assert start.data == {"input": "2+3?", "max_steps": 4}
    tool_end = recorder.of_type("tool_end")[0]
    assert tool_end.step == 1
    assert tool_end.data["result"].content == "5"
    assert tool_end.data["duration_ms"] >= 0
    assert recorder.of_type("tool_start")[0].data["call"].name == "add"
    assert [e.step for e in recorder.of_type("model_response")] == [1, 2]
    end = recorder.events[-1]
    assert end.data["result"] is result
    assert end.step == 2


@pytest.mark.parametrize("mode", MODES)
def test_run_end_emitted_on_error_and_max_steps(mode: str) -> None:
    agent, recorder = make_agent(MockProvider([RuntimeError("provider down")]))
    result = run(agent, "hi", mode)
    assert result.termination_reason == "error"
    assert recorder.types == ["run_start", "run_end"]
    assert recorder.events[-1].step is None

    looping = MockProvider([tool_call_message([("add", {"a": 1, "b": 1})])] * 4)
    agent, recorder = make_agent(looping)
    result = run(agent, "loop", mode)
    assert result.termination_reason == "max_steps_reached"
    assert recorder.types[-1] == "run_end"
    assert len(recorder.of_type("tool_end")) == 4


def test_async_runtime_emits_events_for_concurrent_tools() -> None:
    provider = MockProvider(
        [
            tool_call_message([("slow_double", {"x": 1}), ("slow_double", {"x": 2})]),
            "done",
        ]
    )
    agent, recorder = make_agent(provider)
    result = run(agent, "go", "async")
    assert result.completed
    starts = recorder.of_type("tool_start")
    ends = recorder.of_type("tool_end")
    assert len(starts) == 2 and len(ends) == 2
    # Both tools start before either finishes: they run concurrently.
    assert recorder.types.index("tool_end") > recorder.types.index("tool_start") + 1
    assert sorted(e.data["result"].content for e in ends) == ["2", "4"]


def test_async_handlers_are_awaited_by_async_runtime() -> None:
    agent = Agent(MockProvider(["ok"]), name="a")
    seen: list[str] = []

    @agent.on("run_start", "run_end")
    async def handler(event: AgentEvent) -> None:
        await asyncio.sleep(0)
        seen.append(event.type)

    assert asyncio.run(agent.arun("hi")).completed
    assert seen == ["run_start", "run_end"]


def test_failing_handler_does_not_break_run() -> None:
    agent = Agent(MockProvider(["ok"]))
    agent.subscribe(lambda e: 1 / 0)
    result = agent.run("hi")
    assert result.completed and result.output == "ok"
    # run_start, model_response and run_end handlers all failed.
    assert len(agent.events.errors) == 3


def test_shared_event_bus_across_agents() -> None:
    bus = EventBus()
    recorder = EventRecorder()
    bus.subscribe(recorder, "run_start")
    Agent(MockProvider(["a"]), name="one", events=bus).run("x")
    Agent(MockProvider(["b"]), name="two", events=bus).run("y")
    assert [e.agent for e in recorder.events] == ["one", "two"]


def test_message_input_is_described() -> None:
    agent, recorder = make_agent(MockProvider(["ok"]))
    agent.run(Message.user("from message"))
    assert recorder.events[0].data["input"] == "from message"
    agent.run()
    assert recorder.of_type("run_start")[1].data["input"] is None


@pytest.mark.parametrize("mode", MODES)
def test_streaming_emits_tokens_and_assembles_message(mode: str) -> None:
    provider = MockStreamingProvider(
        [tool_call_message([("add", {"a": 20, "b": 22})], "Let me add"), "It is 42"],
        chunk_size=3,
    )
    agent, recorder = make_agent(provider, stream=True)
    result = run(agent, "20+22?", mode)
    assert result.completed
    assert result.output == "It is 42"
    assert provider.stream_calls == 2
    tokens = recorder.of_type("token")
    assert [t.data["delta"] for t in tokens if t.step == 2] == ["It ", "is ", "42"]
    assert recorder.text == "Let me addIt is 42"
    # Tokens for a step arrive before that step's model_response.
    types = recorder.types
    assert types.index("model_response") > types.index("token")
    assert result.tool_results[0].content == "42"


@pytest.mark.parametrize("mode", MODES)
def test_streaming_disabled_uses_complete(mode: str) -> None:
    provider = MockStreamingProvider(["plain"])
    agent, recorder = make_agent(provider, stream=False)
    assert run(agent, "hi", mode).output == "plain"
    assert provider.stream_calls == 0
    assert recorder.of_type("token") == []


@pytest.mark.parametrize("mode", MODES)
def test_stream_flag_falls_back_for_non_streaming_provider(mode: str) -> None:
    agent, recorder = make_agent(MockProvider(["fine"]), stream=True)
    assert run(agent, "hi", mode).output == "fine"
    assert recorder.of_type("token") == []


class SyncOnlyStreamer:
    """Streaming provider exposing only a synchronous stream method."""

    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, messages: Sequence[Message], tools: Any = None) -> ProviderResponse:
        raise AssertionError("complete should not be called when streaming")

    def stream(self, messages: Sequence[Message], tools: Any = None) -> Iterator[StreamChunk]:
        for word in self.text.split(" "):
            yield StreamChunk(word + " ")


def test_async_runtime_consumes_sync_only_stream() -> None:
    agent, recorder = make_agent(SyncOnlyStreamer("a b c"), stream=True)
    result = run(agent, "hi", "async")
    assert result.output == "a b c "
    assert [e.data["delta"] for e in recorder.of_type("token")] == ["a ", "b ", "c "]


class FlakyStreamer:
    """Fails mid-stream on the first attempt, then succeeds."""

    def __init__(self) -> None:
        self.attempts = 0

    def complete(self, messages: Sequence[Message], tools: Any = None) -> ProviderResponse:
        raise AssertionError("unused")

    def stream(self, messages: Sequence[Message], tools: Any = None) -> Iterator[StreamChunk]:
        self.attempts += 1
        yield StreamChunk("par")
        if self.attempts == 1:
            raise ConnectionError("dropped")
        yield StreamChunk("tial")

    async def astream(
        self, messages: Sequence[Message], tools: Any = None
    ) -> AsyncIterator[StreamChunk]:
        for chunk in self.stream(messages, tools):
            yield chunk


@pytest.mark.parametrize("mode", MODES)
def test_streaming_retries_whole_stream(mode: str) -> None:
    provider = FlakyStreamer()
    agent = Agent(
        provider,
        config=RunConfig(
            stream=True,
            provider_retry=RetryPolicy(max_attempts=2, base_delay=0, jitter=False),
        ),
    )
    recorder = EventRecorder()
    agent.subscribe(recorder, "token")
    result = run(agent, "hi", mode)
    assert result.output == "partial"
    assert provider.attempts == 2
    # Deltas from the failed attempt were already emitted before the retry.
    assert recorder.text == "parpartial"


def test_streaming_error_terminates_run() -> None:
    def broken(messages: Any, tools: Any = None) -> Iterator[StreamChunk]:
        yield StreamChunk("x")
        raise ValueError("bad stream")

    provider = MockStreamingProvider()
    provider.stream = broken  # type: ignore[method-assign]
    agent, recorder = make_agent(provider, stream=True)
    result = agent.run("hi")
    assert result.termination_reason == "error"
    assert "bad stream" in (result.error or "")
    assert recorder.types == ["run_start", "token", "run_end"]


def test_streaming_with_structured_output() -> None:
    provider = MockStreamingProvider(['{"answer": 42}'], chunk_size=2)
    agent, recorder = make_agent(provider, stream=True)
    result = agent.run(
        "q",
        response_schema={
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
        },
    )
    assert result.completed
    assert result.parsed_output == {"answer": 42}
    assert recorder.text == '{"answer": 42}'

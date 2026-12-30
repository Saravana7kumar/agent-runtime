import asyncio
import functools
import inspect
import threading
import time
from types import SimpleNamespace

import pytest

import agent_runtime
from agent_runtime import (
    Agent,
    AsyncAgentRuntime,
    AsyncLLMProvider,
    AsyncMockProvider,
    ConversationMemory,
    Message,
    MockProvider,
    MockProviderExhausted,
    ProviderResponse,
    Role,
    RunConfig,
    SyncProviderAdapter,
    ToolCall,
    ToolRegistry,
    calculate,
    tool,
    tool_call_message,
)


@tool
async def adivide(a: float, b: float = 1) -> float:
    """Divide a by b asynchronously.

    Args:
        a: Dividend.
        b: Divisor.
    """
    await asyncio.sleep(0)
    return a / b


def test_async_symbols_are_exported_and_providers_satisfy_protocol():
    for name in ("AsyncAgentRuntime", "AsyncLLMProvider", "AsyncMockProvider", "SyncProviderAdapter"):
        assert name in agent_runtime.__all__
        assert hasattr(agent_runtime, name)
    assert isinstance(AsyncMockProvider(), AsyncLLMProvider)
    assert isinstance(SyncProviderAdapter(MockProvider()), AsyncLLMProvider)


def test_async_single_turn_completion():
    provider = AsyncMockProvider(["Hello there"])
    agent = Agent(provider, system_prompt="Be nice.")
    result = asyncio.run(AsyncAgentRuntime().run(agent, "Hi"))
    assert result.completed
    assert result.output == "Hello there"
    assert len(result.steps) == 1
    assert result.steps[0].index == 1
    assert result.steps[0].tool_results == []
    assert result.steps[0].duration_ms >= 0
    sent, tools = provider.calls[0]
    assert [m.role for m in sent] == [Role.SYSTEM, Role.USER]
    assert tools == []


def test_async_tool_decorator_keeps_function_and_infers_schema():
    assert inspect.iscoroutinefunction(adivide)
    assert asyncio.run(adivide(4, 2)) == 2
    t = adivide.__tool__
    assert t.is_async
    assert t.description == "Divide a by b asynchronously."
    assert t.parameters["required"] == ["a"]
    assert t.parameters["properties"]["a"]["description"] == "Dividend."
    assert asyncio.run(t.ainvoke({"a": 9, "b": 3})) == 3
    assert asyncio.run(t.ainvoke({"a": 9})) == 9

    @tool(name="named", description="Custom description")
    async def inner() -> str:
        return "ok"

    registry = ToolRegistry()
    registry.register(inner)
    assert registry.get("named").description == "Custom description"


def test_multistep_async_tool_calling_through_agent_arun():
    provider = AsyncMockProvider(
        [
            tool_call_message([("adivide", {"a": 8, "b": 2})]),
            tool_call_message([("calculate", {"expression": "4 + 1"})]),
            "The answer is 5.",
        ]
    )
    agent = Agent(provider, [adivide, calculate])
    result = asyncio.run(agent.arun("compute"))
    assert result.output == "The answer is 5."
    assert [s.index for s in result.steps] == [1, 2, 3]
    assert [r.content for r in result.tool_results] == ["4.0", "5"]
    observation = provider.calls[1][0][-1]
    assert observation.role is Role.TOOL
    assert observation.content == "4.0"
    assert observation.tool_call_id == "call_1"
    assert [s["function"]["name"] for s in provider.calls[0][1]] == ["adivide", "calculate"]


def test_same_step_tools_run_concurrently_and_results_keep_call_order():
    finished = []

    @tool
    async def delay(label: str, seconds: float) -> str:
        await asyncio.sleep(seconds)
        finished.append(label)
        return label

    provider = AsyncMockProvider(
        [
            tool_call_message(
                [("delay", {"label": "slow", "seconds": 0.2}), ("delay", {"label": "fast", "seconds": 0.18})]
            ),
            "done",
        ]
    )
    agent = Agent(provider, [delay])
    started = time.perf_counter()
    result = asyncio.run(agent.arun("go"))
    elapsed = time.perf_counter() - started

    assert elapsed < 0.35
    assert result.completed
    assert finished == ["fast", "slow"]
    assert [r.content for r in result.steps[0].tool_results] == ["slow", "fast"]
    tool_messages = [m for m in result.messages if m.role is Role.TOOL]
    assert [(m.tool_call_id, m.content) for m in tool_messages] == [
        ("call_1", "slow"),
        ("call_2", "fast"),
    ]
    assert provider.calls[1][0][-2:] == tool_messages


def test_two_equal_sleeping_tools_finish_together():
    @tool
    async def wait(value: int) -> int:
        await asyncio.sleep(0.2)
        return value

    provider = AsyncMockProvider(
        [tool_call_message([("wait", {"value": 1}), ("wait", {"value": 2})]), "done"]
    )
    started = time.perf_counter()
    result = asyncio.run(Agent(provider, [wait]).arun("go"))
    assert time.perf_counter() - started < 0.35
    assert [r.content for r in result.tool_results] == ["1", "2"]


def test_sync_tools_run_concurrently_in_worker_threads():
    barrier = threading.Barrier(2, timeout=2)
    main_thread = threading.get_ident()

    @tool
    def blocking(value: str) -> str:
        assert threading.get_ident() != main_thread
        barrier.wait()
        return value

    provider = AsyncMockProvider(
        [tool_call_message([("blocking", {"value": "a"}), ("blocking", {"value": "b"})]), "done"]
    )
    result = asyncio.run(Agent(provider, [blocking]).arun("go"))
    assert all(r.ok for r in result.tool_results)
    assert [r.content for r in result.tool_results] == ["a", "b"]


def test_each_tool_error_is_captured_without_affecting_siblings():
    @tool
    async def aboom() -> str:
        raise ValueError("async failure")

    @tool
    def boom() -> str:
        raise RuntimeError("sync failure")

    provider = AsyncMockProvider(
        [
            tool_call_message(
                [
                    ("aboom", {}),
                    ("adivide", {"a": 6, "b": 3}),
                    ("missing", {}),
                    ("adivide", {"a": "bad"}),
                    ("boom", {}),
                    ("adivide", {}),
                ]
            ),
            "recovered",
        ]
    )
    result = asyncio.run(Agent(provider, [aboom, boom, adivide]).arun("go"))
    assert result.completed and result.output == "recovered"
    results = result.steps[0].tool_results
    assert [r.ok for r in results] == [False, True, False, False, False, False]
    assert [r.error_type for r in results] == [
        "ValueError",
        None,
        "ToolNotFoundError",
        "ToolValidationError",
        "RuntimeError",
        "ToolValidationError",
    ]
    assert results[0].error == "ValueError: async failure"
    assert [m.content for m in provider.calls[1][0] if m.role is Role.TOOL][:2] == [
        "Error: ValueError: async failure",
        "2.0",
    ]


def test_async_registry_errors_match_sync_registry():
    def fail() -> str:
        raise KeyError("x")

    registry = ToolRegistry([fail, calculate])
    calls = [
        ToolCall("1", "fail", {}),
        ToolCall("2", "unknown", {}),
        ToolCall("3", "calculate", {}),
        ToolCall("4", "calculate", '{"expression": "2+3"}'),
    ]
    for call in calls:
        assert asyncio.run(registry.aexecute(call)) == registry.execute(call)


def test_async_tool_error_does_not_execute_on_invalid_arguments():
    called = []

    async def record(value: int) -> None:
        called.append(value)

    registry = ToolRegistry([record])
    bad = asyncio.run(registry.aexecute(ToolCall("1", "record", {"value": "no"})))
    assert bad.error_type == "ToolValidationError"
    assert called == []
    good = asyncio.run(registry.aexecute(ToolCall("2", "record", {"value": 3})))
    assert good.ok and good.content == ""
    assert called == [3]


def test_async_callable_variants_and_var_kwargs():
    class Service:
        async def fetch(self, key: str) -> dict:
            return {"key": key}

    async def collect(prefix: str, **rest: str) -> list:
        return [prefix, *sorted(rest)]

    def wrapped(value: int):
        return Service().fetch(str(value))

    class AsyncObject:
        async def __call__(self) -> str:
            return "object"

    registry = ToolRegistry([Service().fetch, collect, wrapped])
    registry.register(AsyncObject(), name="object")
    calls = [
        ToolCall("1", "fetch", {"key": "a"}),
        ToolCall("2", "collect", {"prefix": "p", "z": "1", "y": "2"}),
        ToolCall("3", "wrapped", {"value": 4}),
        ToolCall("4", "object", {}),
    ]

    async def run_all():
        return await asyncio.gather(*(registry.aexecute(c) for c in calls))

    results = asyncio.run(run_all())
    assert [r.content for r in results] == [
        '{"key": "a"}',
        '["p", "y", "z"]',
        '{"key": "4"}',
        "object",
    ]
    assert registry.get("object").is_async


def test_registry_registers_partial_async_tool():
    async def base(value: int) -> int:
        return value + 2

    registry = ToolRegistry()
    registry.register(functools.partial(base), name="partial")
    assert registry.get("partial").is_async
    result = asyncio.run(registry.aexecute(ToolCall("1", "partial", {"value": 3})))
    assert result.ok and result.content == "5"


def test_sync_execution_of_async_tool_reports_clear_error():
    registry = ToolRegistry([adivide])
    result = registry.execute(ToolCall("1", "adivide", {"a": 1}))
    assert not result.ok
    assert result.error_type == "ToolError"
    assert "asynchronous" in result.error


def test_async_provider_on_sync_runtime_reports_clear_error():
    result = Agent(AsyncMockProvider(["hello"])).run("hi")
    assert result.termination_reason == "error"
    assert "AsyncAgentRuntime" in result.error


def test_async_max_steps_guard_and_override():
    looping = [
        tool_call_message([("calculate", {"expression": "1+1"})], content=f"step {i}")
        for i in range(5)
    ]
    provider = AsyncMockProvider(looping)
    agent = Agent(provider, [calculate], config=RunConfig(max_steps=3))
    result = asyncio.run(agent.arun("loop"))
    assert result.termination_reason == "max_steps_reached"
    assert len(result.steps) == 3
    assert len(result.tool_results) == 3
    assert provider.call_count == 3
    assert not result.completed

    other = AsyncMockProvider(looping)
    result = asyncio.run(
        AsyncAgentRuntime().run(
            Agent(other, [calculate]), "loop", config=RunConfig(max_steps=2)
        )
    )
    assert result.termination_reason == "max_steps_reached"
    assert len(result.steps) == 2
    assert result.output == "step 1"


def test_provider_failure_preserves_previous_steps_and_output():
    provider = AsyncMockProvider(
        [
            tool_call_message([("calculate", {"expression": "1+1"})], content="working"),
            RuntimeError("upstream down"),
        ]
    )
    result = asyncio.run(Agent(provider, [calculate]).arun("hi"))
    assert result.termination_reason == "error"
    assert result.error == "RuntimeError: upstream down"
    assert result.output == "working"
    assert len(result.steps) == 1
    assert result.tool_results[0].content == "2"


@pytest.mark.parametrize(
    "response",
    ["invalid", SimpleNamespace(message="not a message")],
)
def test_invalid_async_provider_response(response):
    class Provider:
        async def complete(self, messages, tools=None):
            return response

    result = asyncio.run(Agent(Provider()).arun("hi"))
    assert result.termination_reason == "error"
    assert result.error


def test_async_mock_provider_script_management_and_exhaustion():
    provider = AsyncMockProvider()
    provider.add(Message.assistant("one"))
    provider.add(ProviderResponse(Message.assistant("two")))
    assert provider.remaining == 2

    async def run_all():
        first = await provider.complete([])
        second = await provider.complete([])
        with pytest.raises(MockProviderExhausted):
            await provider.complete([])
        return first.content, second.content

    assert asyncio.run(run_all()) == ("one", "two")
    assert provider.call_count == 3
    result = asyncio.run(Agent(provider).arun("again"))
    assert result.termination_reason == "error"


@pytest.mark.parametrize("explicit_adapter", [False, True])
def test_sync_provider_runs_off_the_event_loop(explicit_adapter):
    threads = []

    class Provider(MockProvider):
        def complete(self, messages, tools=None):
            threads.append(threading.get_ident())
            return super().complete(messages, tools)

    sync = Provider([tool_call_message([("adivide", {"a": 3})]), "done"])
    provider = SyncProviderAdapter(sync) if explicit_adapter else sync
    result = asyncio.run(Agent(provider, [adivide]).arun(Message.user("go")))
    assert result.completed and result.output == "done"
    assert result.tool_results[0].content == "3.0"
    assert threads and all(t != threading.get_ident() for t in threads)


def test_sync_provider_failure_is_reported():
    result = asyncio.run(Agent(MockProvider([RuntimeError("offline")])).arun("hi"))
    assert result.termination_reason == "error"
    assert result.error == "RuntimeError: offline"


def test_async_memory_persists_resumes_trims_and_resets():
    provider = AsyncMockProvider(["one", "two", "three"])
    memory = ConversationMemory(max_messages=3)
    agent = Agent(provider, system_prompt="sys", memory=memory)

    async def run_all():
        await agent.arun("first")
        await agent.arun("second")
        await agent.arun()

    asyncio.run(run_all())
    assert [m.content for m in agent.memory.messages] == ["sys", "second", "two", "three"]
    agent.reset()
    assert [m.content for m in agent.memory.messages] == ["sys"]


def test_model_steps_wait_for_all_previous_tool_results():
    events = []

    @tool
    async def record(label: str) -> str:
        events.append(f"start {label}")
        await asyncio.sleep(0.01)
        events.append(f"end {label}")
        return label

    provider = AsyncMockProvider(
        [
            tool_call_message([("record", {"label": "a"}), ("record", {"label": "b"})]),
            tool_call_message([("record", {"label": "c"})]),
            "done",
        ]
    )
    result = asyncio.run(Agent(provider).add_tool(record).arun("go"))
    assert result.completed
    assert events.index("start c") > events.index("end a")
    assert events.index("start c") > events.index("end b")
    assert result.to_dict()["termination_reason"] == "completed"


def test_cancellation_stops_pending_tools_and_propagates():
    cancelled = []

    async def scenario():
        started = asyncio.Event()
        count = 0

        @tool
        async def wait() -> str:
            nonlocal count
            count += 1
            if count == 2:
                started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(True)
                raise
            return "unreachable"

        provider = AsyncMockProvider([tool_call_message([("wait", {}), ("wait", {})]), "done"])
        task = asyncio.create_task(Agent(provider, [wait]).arun("go"))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert provider.call_count == 1

    asyncio.run(scenario())
    assert len(cancelled) == 2


def test_provider_cancellation_propagates():
    async def scenario():
        provider = AsyncMockProvider([asyncio.CancelledError()])
        with pytest.raises(asyncio.CancelledError):
            await Agent(provider).arun("go")

    asyncio.run(scenario())

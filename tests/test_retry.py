import asyncio
import contextvars
import random
import threading

import pytest

import agent_runtime
from agent_runtime import (
    Agent,
    AsyncMockProvider,
    CallTimeoutError,
    Message,
    MockProvider,
    ProviderResponse,
    RetryPolicy,
    RunConfig,
    ToolCall,
    ToolRegistry,
    acall_with_timeout,
    aretry_call,
    call_with_timeout,
    retry_call,
    tool_call_message,
)


@pytest.fixture(params=["sync", "async"])
def mode(request):
    return request.param


def invoke(mode, func, *args, **kwargs):
    if mode == "sync":
        return retry_call(func, *args, **kwargs)

    async def afunc(*a):
        return func(*a)

    return asyncio.run(aretry_call(afunc, *args, **kwargs))


def run_agent(mode, agent, config=None):
    if mode == "sync":
        return agent.run("go", config=config)
    return asyncio.run(agent.arun("go", config=config))


def make_provider(mode, responses):
    return MockProvider(responses) if mode == "sync" else AsyncMockProvider(responses)


def policy(**kwargs):
    sleeps = []
    defaults = dict(base_delay=1, max_delay=10, jitter=False, sleep=sleeps.append)
    defaults.update(kwargs)
    return RetryPolicy(**defaults), sleeps


class Flaky:
    def __init__(self, failures, error=ConnectionError, result="ok"):
        self.failures = failures
        self.error = error
        self.result = result
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error(f"failure {self.calls}")
        return self.result


@pytest.mark.parametrize(
    "attempt, expected",
    [(1, 0.5), (2, 1.5), (3, 4.5), (4, 5.0), (100, 5.0), (100000, 5.0)],
)
def test_exponential_backoff_is_capped(attempt, expected):
    p = RetryPolicy(base_delay=0.5, multiplier=3, max_delay=5, jitter=False)
    assert p.delay(attempt) == pytest.approx(expected)


def test_backoff_edge_cases():
    assert RetryPolicy(base_delay=2, multiplier=1, jitter=False).delay(5) == 2
    assert RetryPolicy(base_delay=0).delay(3) == 0
    assert RetryPolicy(max_delay=0).delay(3) == 0
    assert RetryPolicy(base_delay=5, max_delay=1, jitter=False).delay(1) == 1
    with pytest.raises(ValueError):
        RetryPolicy().delay(0)


@pytest.mark.parametrize("value", [0.0, 0.25, 0.999])
@pytest.mark.parametrize("attempt, capped", [(1, 1), (2, 2), (3, 4), (4, 4)])
def test_jitter_bounds(value, attempt, capped):
    p = RetryPolicy(base_delay=1, max_delay=4, jitter=True, random=lambda: value)
    delay = p.delay(attempt)
    assert 0 <= delay <= capped
    assert delay == pytest.approx(capped * value)


def test_seeded_jitter_is_bounded():
    p = RetryPolicy(base_delay=1, max_delay=3, random=random.Random(0).random)
    delays = [p.delay(4) for _ in range(50)]
    assert all(0 <= d < 3 for d in delays)
    assert len(set(delays)) > 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_attempts": 1.5},
        {"max_attempts": True},
        {"base_delay": -1},
        {"max_delay": -1},
        {"max_delay": float("inf")},
        {"base_delay": float("nan")},
        {"multiplier": 0.5},
        {"jitter": "yes"},
        {"retry_on": KeyboardInterrupt},
        {"retry_on": (ValueError, "x")},
        {"retry_on": None},
        {"sleep": 1},
        {"random": 1},
    ],
)
def test_invalid_retry_policy(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


@pytest.mark.parametrize("field", ["provider_timeout", "tool_timeout"])
@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "1"])
def test_invalid_timeouts(field, value):
    with pytest.raises(ValueError):
        RunConfig(**{field: value})


def test_retry_succeeds_and_records_delays(mode):
    f = Flaky(2)
    p = RetryPolicy(max_attempts=3, base_delay=1, max_delay=10)
    sleeps = []
    result = invoke(mode, f, "arg", policy=p, sleep=sleeps.append, random=lambda: 0.5)
    assert result == "ok"
    assert f.calls == 3
    assert sleeps == [0.5, 1.0]


def test_success_on_first_attempt_does_not_sleep(mode):
    p, sleeps = policy()
    assert invoke(mode, lambda x: x + 1, 2, policy=p) == 3
    assert sleeps == []


@pytest.mark.parametrize("attempts", [1, 3, 5])
def test_max_attempts_raises_last_error(mode, attempts):
    f = Flaky(100)
    p, sleeps = policy(max_attempts=attempts)
    with pytest.raises(ConnectionError, match=f"failure {attempts}"):
        invoke(mode, f, policy=p)
    assert f.calls == attempts
    assert len(sleeps) == attempts - 1


@pytest.mark.parametrize(
    "retry_on",
    [ConnectionError, (ConnectionError, TimeoutError), lambda exc: isinstance(exc, ConnectionError)],
)
def test_retryable_and_non_retryable_errors(mode, retry_on):
    p, sleeps = policy(retry_on=retry_on)
    f = Flaky(1)
    assert invoke(mode, f, policy=p) == "ok"
    assert f.calls == 2

    sleeps.clear()
    bad = Flaky(1, error=ValueError)
    with pytest.raises(ValueError, match="failure 1"):
        invoke(mode, bad, policy=p)
    assert bad.calls == 1
    assert sleeps == []


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit, asyncio.CancelledError])
def test_base_exceptions_are_never_retried(mode, error):
    p, sleeps = policy(retry_on=lambda exc: True)
    f = Flaky(1, error=error)
    with pytest.raises(error):
        invoke(mode, f, policy=p)
    assert f.calls == 1
    assert sleeps == []
    assert not p.should_retry(error())


def test_sleep_error_is_not_retried(mode):
    def bad_sleep(_delay):
        raise ConnectionError("sleep failed")

    f = Flaky(5)
    p = RetryPolicy(sleep=bad_sleep)
    with pytest.raises(ConnectionError, match="sleep failed"):
        invoke(mode, f, policy=p)
    assert f.calls == 1


def test_async_sleep_injection():
    sleeps = []

    async def asleep(delay):
        await asyncio.sleep(0)
        sleeps.append(delay)

    f = Flaky(1)

    async def call():
        return f()

    p = RetryPolicy(jitter=False, base_delay=2, sleep=asleep)
    assert asyncio.run(aretry_call(call, policy=p)) == "ok"
    assert sleeps == [2]

    with pytest.raises(TypeError, match="synchronous sleep"):
        retry_call(Flaky(1), policy=p)


def test_default_sleep_functions(mode, monkeypatch):
    sleeps = []

    async def asleep(delay):
        sleeps.append(delay)

    if mode == "sync":
        monkeypatch.setattr(agent_runtime.retry.time, "sleep", sleeps.append)
    else:
        monkeypatch.setattr(agent_runtime.retry.asyncio, "sleep", asleep)

    f = Flaky(1)
    p = RetryPolicy(base_delay=0.25, jitter=False)
    if mode == "sync":
        assert retry_call(f, policy=p) == "ok"
    else:
        async def call():
            return f()
        assert asyncio.run(aretry_call(call, policy=p)) == "ok"
    assert sleeps == [0.25]


def test_sync_timeout_returns_values_errors_and_preserves_context():
    var = contextvars.ContextVar("var", default="unset")
    token = var.set("present")
    try:
        assert call_with_timeout(var.get, timeout=2) == "present"
    finally:
        var.reset(token)
    assert call_with_timeout(lambda: None, timeout=None) is None

    error = ValueError("bad")

    def fail():
        raise error

    with pytest.raises(ValueError) as info:
        call_with_timeout(fail, timeout=2)
    assert info.value is error


def test_sync_timeout_abandons_blocked_call():
    release = threading.Event()
    try:
        with pytest.raises(CallTimeoutError, match="fetch timed out") as info:
            call_with_timeout(release.wait, 2, timeout=0.01, operation="fetch")
        assert info.value.timeout == 0.01
        assert isinstance(info.value, TimeoutError)
    finally:
        release.set()


def test_async_timeout_cancels_call_and_preserves_inner_timeout():
    cancelled = []

    async def hang():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    async def inner():
        raise TimeoutError("inner")

    async def scenario():
        with pytest.raises(CallTimeoutError, match="call timed out"):
            await acall_with_timeout(hang, timeout=0.01)
        with pytest.raises(TimeoutError, match="inner") as info:
            await acall_with_timeout(inner, timeout=2)
        assert not isinstance(info.value, CallTimeoutError)
        assert await acall_with_timeout(lambda: 3, timeout=None) == 3

    asyncio.run(scenario())
    assert cancelled == [True]


def test_runtime_defaults_do_not_retry(mode):
    cfg = RunConfig(8)
    assert cfg.provider_retry is None and cfg.tool_retry is None
    assert cfg.provider_timeout is None and cfg.tool_timeout is None

    calls = []

    def fail() -> str:
        calls.append(1)
        raise ConnectionError("tool down")

    provider = make_provider(
        mode, [tool_call_message([("fail", {})]), ConnectionError("provider down"), "unused"]
    )
    result = run_agent(mode, Agent(provider, [fail], config=cfg))
    assert result.error == "ConnectionError: provider down"
    assert provider.call_count == 2
    assert calls == [1]


def test_runtime_retries_provider_and_tools(mode):
    f = Flaky(2, result="tool ok")

    def fetch(value: str) -> str:
        assert value == "x"
        return f()

    provider = make_provider(
        mode,
        [
            ConnectionError("first"),
            tool_call_message([("fetch", {"value": "x"})]),
            TimeoutError("second"),
            "done",
        ],
    )
    pp, provider_sleeps = policy(jitter=True, random=lambda: 0.5)
    tp, tool_sleeps = policy(base_delay=2)
    cfg = RunConfig(provider_retry=pp, tool_retry=tp)
    result = run_agent(mode, Agent(provider, [fetch], config=cfg))

    assert result.completed and result.output == "done"
    assert result.tool_results[0].content == "tool ok"
    assert provider.call_count == 4
    assert f.calls == 3
    assert provider_sleeps == [0.5, 0.5]
    assert tool_sleeps == [2, 4]


def test_async_runtime_retries_sync_provider_and_async_tools():
    f = Flaky(1)

    async def fetch() -> str:
        return f()

    p, sleeps = policy()
    provider = MockProvider([ConnectionError("down"), tool_call_message([("fetch", {})]), "done"])
    result = asyncio.run(
        Agent(provider, [fetch], config=RunConfig(provider_retry=p, tool_retry=p)).arun("go")
    )
    assert result.completed
    assert result.tool_results[0].content == "ok"
    assert len(sleeps) == 2


def test_runtime_provider_exhaustion_and_non_retryable_error(mode):
    p, sleeps = policy(max_attempts=3)
    provider = make_provider(mode, [ConnectionError(str(i)) for i in range(4)])
    result = run_agent(mode, Agent(provider, config=RunConfig(provider_retry=p)))
    assert result.termination_reason == "error"
    assert result.error == "ConnectionError: 2"
    assert provider.call_count == 3
    assert sleeps == [1, 2]

    sleeps.clear()
    provider = make_provider(mode, [ValueError("bad request"), "unused"])
    result = run_agent(mode, Agent(provider, config=RunConfig(provider_retry=p)))
    assert result.error == "ValueError: bad request"
    assert provider.call_count == 1
    assert sleeps == []


def test_runtime_tool_errors_become_results(mode):
    exhausted = Flaky(10)
    nonretryable = Flaky(10, error=ValueError)

    def exhausted_tool() -> str:
        return exhausted()

    def nonretryable_tool() -> str:
        return nonretryable()

    async def async_only() -> str:
        raise ValueError("async only")

    calls = [
        ("exhausted_tool", {}),
        ("nonretryable_tool", {}),
        ("missing", {}),
        ("exhausted_tool", {"unexpected": 1}),
    ]
    if mode == "sync":
        calls.append(("async_only", {}))

    p, sleeps = policy(max_attempts=2)
    provider = make_provider(mode, [tool_call_message(calls), "recovered"])
    result = run_agent(
        mode,
        Agent(
            provider,
            [exhausted_tool, nonretryable_tool, async_only],
            config=RunConfig(tool_retry=p),
        ),
    )
    assert result.completed
    errors = [r.error_type for r in result.tool_results]
    assert errors[:4] == [
        "ConnectionError",
        "ValueError",
        "ToolNotFoundError",
        "ToolValidationError",
    ]
    if mode == "sync":
        assert errors[4] == "ToolError"
    assert exhausted.calls == 2
    assert nonretryable.calls == 1
    assert sleeps == [1]


def test_validation_errors_are_not_retried_with_broad_predicate(mode):
    calls = []

    def checked(value: int) -> int:
        calls.append(value)
        return value

    p, sleeps = policy(retry_on=lambda exc: True)
    registry = ToolRegistry([checked])
    call = ToolCall("1", "checked", {"value": "bad"})
    if mode == "sync":
        result = registry.execute(call, retry=p)
    else:
        result = asyncio.run(registry.aexecute(call, retry=p))
    assert result.error_type == "ToolValidationError"
    assert calls == [] and sleeps == []


@pytest.mark.parametrize("retry", [False, True])
def test_runtime_provider_timeout(mode, retry):
    release = threading.Event()
    count = []

    class BlockingProvider:
        def complete(self, messages, tools=None):
            count.append(1)
            release.wait(2)
            return ProviderResponse(Message.assistant("late"))

    class AsyncBlockingProvider:
        async def complete(self, messages, tools=None):
            count.append(1)
            try:
                await asyncio.Event().wait()
            finally:
                count.append("cancelled")

    p, sleeps = policy(max_attempts=2)
    provider = AsyncBlockingProvider() if mode == "async" else BlockingProvider()
    cfg = RunConfig(provider_timeout=0.01, provider_retry=p if retry else None)
    try:
        result = run_agent(mode, Agent(provider, config=cfg))
    finally:
        release.set()

    attempts = 2 if retry else 1
    assert result.termination_reason == "error"
    assert result.error == "CallTimeoutError: provider call timed out after 0.01 seconds"
    assert count.count(1) == attempts
    assert sleeps == ([1] if retry else [])
    if mode == "async":
        assert count.count("cancelled") == attempts


@pytest.mark.parametrize("retry", [False, True])
def test_runtime_tool_timeout(mode, retry):
    release = threading.Event()
    calls = []

    def slow() -> str:
        calls.append(1)
        release.wait(2)
        return "late"

    async def aslow() -> str:
        calls.append(1)
        await asyncio.Event().wait()
        return "late"

    def fast() -> str:
        return "fast"

    name = "aslow" if mode == "async" else "slow"
    p, sleeps = policy(max_attempts=2)
    provider = make_provider(
        mode, [tool_call_message([(name, {}), ("fast", {})]), "recovered"]
    )
    cfg = RunConfig(tool_timeout=0.05, tool_retry=p if retry else None)
    try:
        result = run_agent(mode, Agent(provider, [slow, aslow, fast], config=cfg))
    finally:
        release.set()

    assert result.completed and result.output == "recovered"
    timed_out, ok = result.tool_results
    assert timed_out.error_type == "CallTimeoutError"
    assert f"tool '{name}'" in timed_out.error
    assert ok.ok and ok.content == "fast"
    assert len(calls) == (2 if retry else 1)
    assert sleeps == ([1] if retry else [])


def test_runtime_recovers_after_timeout(mode):
    release = threading.Event()
    calls = []

    class Provider:
        def complete(self, messages, tools=None):
            calls.append(1)
            if len(calls) == 1:
                release.wait(2)
            return ProviderResponse(Message.assistant("recovered"))

    class AProvider:
        async def complete(self, messages, tools=None):
            calls.append(1)
            if len(calls) == 1:
                await asyncio.Event().wait()
            return ProviderResponse(Message.assistant("recovered"))

    p, sleeps = policy(max_attempts=2)
    provider = AProvider() if mode == "async" else Provider()
    cfg = RunConfig(provider_timeout=0.1, provider_retry=p)
    try:
        result = run_agent(mode, Agent(provider), config=cfg)
    finally:
        release.set()
    assert result.completed and result.output == "recovered"
    assert len(calls) == 2 and sleeps == [1]


@pytest.mark.parametrize("during", ["provider", "tool", "backoff"])
def test_external_cancellation_during_retrying_run(during):
    async def scenario():
        started = asyncio.Event()
        calls = []

        async def sleeping(_delay):
            started.set()
            await asyncio.Event().wait()

        async def hang() -> str:
            calls.append("tool")
            if during == "backoff":
                raise ConnectionError("down")
            started.set()
            await asyncio.Event().wait()
            return "unreachable"

        class Provider:
            async def complete(self, messages, tools=None):
                calls.append("provider")
                if during == "provider":
                    started.set()
                    await asyncio.Event().wait()
                return ProviderResponse(tool_call_message([("hang", {})]))

        p = RetryPolicy(sleep=sleeping)
        cfg = RunConfig(provider_retry=p, tool_retry=p, provider_timeout=5, tool_timeout=5)
        task = asyncio.create_task(Agent(Provider(), [hang], config=cfg).arun("go"))
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert calls == (["provider"] if during == "provider" else ["provider", "tool"])

    asyncio.run(scenario())


def test_retry_symbols_are_exported():
    for name in (
        "CallTimeoutError",
        "RetryPolicy",
        "acall_with_timeout",
        "aretry_call",
        "call_with_timeout",
        "retry_call",
    ):
        assert name in agent_runtime.__all__
        assert hasattr(agent_runtime, name)

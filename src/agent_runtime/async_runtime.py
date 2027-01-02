"""Asynchronous agent loop with concurrent tool execution."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import Mapping
from typing import Any, Awaitable, Callable, Sequence, cast

from .events import AgentEvent, EventBus, StreamAccumulator
from .providers import LLMProvider, SyncProviderAdapter, is_async_callable
from .retry import RetryPolicy, aretry_call
from .runtime import Agent, _describe_input
from .structured import start_structured_output
from .types import AgentRunResult, AgentStep, Message, ProviderResponse, RunConfig, ToolCall, ToolResult

AsyncEmit = Callable[..., Awaitable[None]]

_EXHAUSTED = object()


def make_async_emitter(agent: Any) -> AsyncEmit:
    """Build an async emit(type, step=None, **data) bound to an agent's event bus."""
    bus: EventBus | None = getattr(agent, "events", None)
    name = str(getattr(agent, "name", "agent"))

    async def emit(event_type: str, step: int | None = None, **data: Any) -> None:
        if bus is not None and len(bus):
            await bus.aemit(AgentEvent(event_type, name, step, data))  # type: ignore[arg-type]

    return emit


async def _astream(
    provider: Any,
    messages: Sequence[Message],
    tools: Sequence[dict[str, Any]],
    emit: AsyncEmit,
    step: int,
) -> ProviderResponse:
    acc = StreamAccumulator()
    if callable(getattr(provider, "astream", None)):
        async for chunk in provider.astream(messages, tools):
            delta = acc.add(chunk).delta
            if delta:
                await emit("token", step, delta=delta)
        return acc.response()
    # Synchronous stream: pull each chunk in a worker thread so slow providers
    # do not block the event loop, while deltas are still emitted live.
    iterator = await asyncio.to_thread(lambda: iter(provider.stream(messages, tools)))
    while True:
        chunk = await asyncio.to_thread(next, iterator, _EXHAUSTED)
        if chunk is _EXHAUSTED:
            return acc.response()
        delta = acc.add(chunk).delta
        if delta:
            await emit("token", step, delta=delta)


class AsyncAgentRuntime:
    """Executes the ReAct-style loop asynchronously.

    Semantics match :class:`AgentRuntime`: the same ``max_steps`` guard, step
    traces, memory handling, and termination reasons. All tool calls requested
    by a single model step run concurrently, and their results are recorded in
    the order the model requested them.

    Synchronous providers are adapted automatically by running them in a worker
    thread.
    """

    async def run(
        self,
        agent: Agent,
        user_input: str | Message | None = None,
        *,
        config: RunConfig | None = None,
        response_schema: Mapping[str, Any] | None = None,
        max_repair_attempts: int | None = None,
    ) -> AgentRunResult:
        emit = make_async_emitter(agent)
        result = await self._run(
            agent,
            user_input,
            config=config,
            response_schema=response_schema,
            max_repair_attempts=max_repair_attempts,
            emit=emit,
        )
        await emit("run_end", len(result.steps) or None, result=result)
        return result

    async def _run(
        self,
        agent: Agent,
        user_input: str | Message | None,
        *,
        config: RunConfig | None,
        response_schema: Mapping[str, Any] | None,
        max_repair_attempts: int | None,
        emit: AsyncEmit,
    ) -> AgentRunResult:
        cfg = config or agent.config
        structured = start_structured_output(agent, response_schema, max_repair_attempts)
        memory = agent.memory
        if isinstance(user_input, str):
            memory.add_user(user_input)
        elif isinstance(user_input, Message):
            memory.add(user_input)

        steps: list[AgentStep] = []
        schemas = agent.tools.schemas()
        last_text = ""
        await emit("run_start", input=_describe_input(user_input), max_steps=cfg.max_steps)
        streaming = cfg.stream and (
            callable(getattr(agent.provider, "astream", None))
            or callable(getattr(agent.provider, "stream", None))
        )

        limit = cfg.max_steps
        for index in itertools.count(1):
            if index > limit:
                break
            started = time.perf_counter()
            request_messages = memory.messages
            if structured is not None:
                request_messages = structured.messages(request_messages)
            try:
                provider: Any = agent.provider
                complete: Callable[..., Awaitable[Any]]
                if streaming:

                    async def complete(
                        messages: Sequence[Message],
                        tools: Sequence[dict[str, Any]],
                        _step: int = index,
                    ) -> ProviderResponse:
                        return await _astream(agent.provider, messages, tools, emit, _step)

                else:
                    if not is_async_callable(provider.complete):
                        provider = SyncProviderAdapter(cast(LLMProvider, provider))
                    complete = provider.complete
                if cfg.provider_retry is None and cfg.provider_timeout is None:
                    response = await complete(request_messages, schemas)
                else:
                    response = await aretry_call(
                        complete,
                        request_messages,
                        schemas,
                        policy=cfg.provider_retry or RetryPolicy(max_attempts=1),
                        timeout=cfg.provider_timeout,
                        operation="provider call",
                    )
                assistant = response.message
                if not isinstance(assistant, Message):
                    raise TypeError("provider returned a response without a Message")
            except Exception as exc:
                return AgentRunResult(
                    output=last_text,
                    messages=memory.messages,
                    steps=steps,
                    termination_reason="error",
                    error=f"{type(exc).__name__}: {exc}",
                )

            await emit(
                "model_response",
                index,
                message=assistant,
                usage=dict(getattr(response, "usage", None) or {}),
            )
            memory.add(assistant)
            if assistant.content:
                last_text = assistant.content

            if not assistant.tool_calls:
                steps.append(
                    AgentStep(
                        index=index,
                        assistant_message=assistant,
                        duration_ms=(time.perf_counter() - started) * 1000,
                    )
                )
                if structured is not None:
                    output, repair = structured.check(assistant.content, steps)
                    if repair is not None:
                        memory.add(repair)
                        # Repair calls have their own bounded budget.
                        limit += 1
                        continue
                    assert output is not None
                    return AgentRunResult(
                        output=output,
                        messages=memory.messages,
                        steps=steps,
                        termination_reason="completed",
                        parsed_output=structured.parsed,
                    )
                return AgentRunResult(
                    output=assistant.content,
                    messages=memory.messages,
                    steps=steps,
                    termination_reason="completed",
                )

            async def run_tool(call: ToolCall, _step: int = index) -> ToolResult:
                await emit("tool_start", _step, call=call)
                tool_started = time.perf_counter()
                if cfg.tool_retry is None and cfg.tool_timeout is None:
                    result = await agent.tools.aexecute(call)
                else:
                    result = await agent.tools.aexecute(
                        call, retry=cfg.tool_retry, timeout=cfg.tool_timeout
                    )
                await emit(
                    "tool_end",
                    _step,
                    result=result,
                    duration_ms=(time.perf_counter() - tool_started) * 1000,
                )
                return result

            tasks = [asyncio.create_task(run_tool(call)) for call in assistant.tool_calls]
            try:
                results: list[ToolResult] = list(await asyncio.gather(*tasks))
            except BaseException:
                # Cancellation or an unexpected failure must not leave sibling
                # tool calls running in the background.
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

            for result in results:
                memory.add(Message.tool(result))

            steps.append(
                AgentStep(
                    index=index,
                    assistant_message=assistant,
                    tool_results=results,
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
            )

        return AgentRunResult(
            output=last_text,
            messages=memory.messages,
            steps=steps,
            termination_reason="max_steps_reached",
        )

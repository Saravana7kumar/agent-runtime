"""Asynchronous agent loop with concurrent tool execution."""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import Mapping
from typing import Any, cast

from .providers import LLMProvider, SyncProviderAdapter, is_async_callable
from .retry import RetryPolicy, aretry_call
from .runtime import Agent
from .structured import start_structured_output
from .types import AgentRunResult, AgentStep, Message, RunConfig, ToolResult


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
                if not is_async_callable(provider.complete):
                    provider = SyncProviderAdapter(cast(LLMProvider, provider))
                if cfg.provider_retry is None and cfg.provider_timeout is None:
                    response = await provider.complete(request_messages, schemas)
                else:
                    response = await aretry_call(
                        provider.complete,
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

            if cfg.tool_retry is None and cfg.tool_timeout is None:
                tasks = [
                    asyncio.create_task(agent.tools.aexecute(call))
                    for call in assistant.tool_calls
                ]
            else:
                tasks = [
                    asyncio.create_task(
                        agent.tools.aexecute(
                            call, retry=cfg.tool_retry, timeout=cfg.tool_timeout
                        )
                    )
                    for call in assistant.tool_calls
                ]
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

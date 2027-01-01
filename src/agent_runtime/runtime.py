"""The agent loop: model call -> tool dispatch -> observation -> repeat."""

from __future__ import annotations

import inspect
import itertools
import time
from collections.abc import Mapping
from typing import Any, Iterable

from .memory import ConversationMemory
from .providers import AsyncLLMProvider, LLMProvider
from .retry import RetryPolicy, retry_call
from .structured import _snapshot, start_structured_output, validate_repair_attempts
from .tools import ToolRegistry, as_tool
from .types import AgentRunResult, AgentStep, Message, RunConfig, ToolResult


class AgentRuntime:
    """Executes the ReAct-style tool-calling loop for an :class:`Agent`.

    The runtime is stateless between runs; conversation state lives in the
    agent's :class:`ConversationMemory`.
    """

    def run(
        self,
        agent: "Agent",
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
                if cfg.provider_retry is None and cfg.provider_timeout is None:
                    response = agent.provider.complete(request_messages, schemas)
                else:
                    response = retry_call(
                        agent.provider.complete,
                        request_messages,
                        schemas,
                        policy=cfg.provider_retry or RetryPolicy(max_attempts=1),
                        timeout=cfg.provider_timeout,
                        operation="provider call",
                    )
                if inspect.isawaitable(response):
                    if inspect.iscoroutine(response):
                        response.close()
                    raise TypeError(
                        "provider returned an awaitable; use AsyncAgentRuntime or Agent.arun"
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

            results: list[ToolResult] = []
            for call in assistant.tool_calls:
                if cfg.tool_retry is None and cfg.tool_timeout is None:
                    result = agent.tools.execute(call)
                else:
                    result = agent.tools.execute(
                        call, retry=cfg.tool_retry, timeout=cfg.tool_timeout
                    )
                results.append(result)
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


class Agent:
    """A model provider bound to tools, memory, and run limits."""

    def __init__(
        self,
        provider: LLMProvider | AsyncLLMProvider,
        tools: ToolRegistry | Iterable[Any] | None = None,
        *,
        system_prompt: str | None = None,
        config: RunConfig | None = None,
        memory: ConversationMemory | None = None,
        name: str = "agent",
        runtime: AgentRuntime | None = None,
        response_schema: Mapping[str, Any] | None = None,
        max_repair_attempts: int = 2,
    ) -> None:
        validate_repair_attempts(max_repair_attempts)
        self.response_schema = _snapshot(response_schema) if response_schema is not None else None
        self.max_repair_attempts = max_repair_attempts
        self.provider = provider
        self.name = name
        self.config = config or RunConfig()
        if isinstance(tools, ToolRegistry):
            self.tools = tools
        else:
            self.tools = ToolRegistry(tools or [])
        if memory is not None:
            self.memory = memory
            if system_prompt is not None:
                self.memory.system_prompt = system_prompt
        else:
            self.memory = ConversationMemory(
                system_prompt,
                max_messages=self.config.max_messages,
                max_chars=self.config.max_chars,
            )
        self.runtime = runtime or AgentRuntime()

    def add_tool(self, obj: Any, *, name: str | None = None) -> "Agent":
        self.tools.register(as_tool(obj) if name is None else obj, name=name)
        return self

    def run(
        self,
        user_input: str | Message | None = None,
        *,
        config: RunConfig | None = None,
        response_schema: Mapping[str, Any] | None = None,
        max_repair_attempts: int | None = None,
    ) -> AgentRunResult:
        """Run the agent loop until a final answer, a limit, or an error."""
        if response_schema is None and max_repair_attempts is None:
            return self.runtime.run(self, user_input, config=config)
        return self.runtime.run(
            self,
            user_input,
            config=config,
            response_schema=response_schema,
            max_repair_attempts=max_repair_attempts,
        )

    async def arun(
        self,
        user_input: str | Message | None = None,
        *,
        config: RunConfig | None = None,
        response_schema: Mapping[str, Any] | None = None,
        max_repair_attempts: int | None = None,
    ) -> AgentRunResult:
        """Run the asynchronous agent loop with concurrent tool calls."""
        from .async_runtime import AsyncAgentRuntime

        if response_schema is None and max_repair_attempts is None:
            return await AsyncAgentRuntime().run(self, user_input, config=config)
        return await AsyncAgentRuntime().run(
            self,
            user_input,
            config=config,
            response_schema=response_schema,
            max_repair_attempts=max_repair_attempts,
        )

    def reset(self) -> None:
        """Clear conversation history, keeping the system prompt."""
        self.memory.clear()

"""The agent loop: model call -> tool dispatch -> observation -> repeat."""

from __future__ import annotations

import inspect
import itertools
import time
from collections.abc import Mapping
from typing import Any, Callable, Iterable, Sequence

from .events import AgentEvent, EventBus, EventHandler, StreamAccumulator
from .memory import ConversationMemory
from .providers import AsyncLLMProvider, LLMProvider
from .retry import RetryPolicy, retry_call
from .structured import _snapshot, start_structured_output, validate_repair_attempts
from .tools import ToolRegistry, as_tool
from .types import AgentRunResult, AgentStep, Message, ProviderResponse, RunConfig, ToolResult

Emit = Callable[..., None]


def _describe_input(user_input: str | Message | None) -> str | None:
    if isinstance(user_input, Message):
        return user_input.content
    return user_input


def make_emitter(agent: Any) -> Emit:
    """Build an emit(type, step=None, **data) callable bound to an agent's event bus."""
    bus: EventBus | None = getattr(agent, "events", None)
    name = str(getattr(agent, "name", "agent"))

    def emit(event_type: str, step: int | None = None, **data: Any) -> None:
        if bus is not None and len(bus):
            bus.emit(AgentEvent(event_type, name, step, data))  # type: ignore[arg-type]

    return emit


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
        emit = make_emitter(agent)
        result = self._run(
            agent,
            user_input,
            config=config,
            response_schema=response_schema,
            max_repair_attempts=max_repair_attempts,
            emit=emit,
        )
        emit("run_end", len(result.steps) or None, result=result)
        return result

    @staticmethod
    def _stream(
        provider: Any,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]],
        emit: Emit,
        step: int,
    ) -> ProviderResponse:
        acc = StreamAccumulator()
        for chunk in provider.stream(messages, tools):
            delta = acc.add(chunk).delta
            if delta:
                emit("token", step, delta=delta)
        return acc.response()

    def _run(
        self,
        agent: "Agent",
        user_input: str | Message | None,
        *,
        config: RunConfig | None,
        response_schema: Mapping[str, Any] | None,
        max_repair_attempts: int | None,
        emit: Emit,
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
        emit("run_start", input=_describe_input(user_input), max_steps=cfg.max_steps)
        streaming = cfg.stream and callable(getattr(agent.provider, "stream", None))

        limit = cfg.max_steps
        for index in itertools.count(1):
            if index > limit:
                break
            started = time.perf_counter()
            request_messages = memory.messages
            if structured is not None:
                request_messages = structured.messages(request_messages)
            try:
                complete: Callable[..., Any] = agent.provider.complete
                if streaming:

                    def complete(
                        messages: Sequence[Message],
                        tools: Sequence[dict[str, Any]],
                        _step: int = index,
                    ) -> ProviderResponse:
                        return self._stream(agent.provider, messages, tools, emit, _step)

                if cfg.provider_retry is None and cfg.provider_timeout is None:
                    response = complete(request_messages, schemas)
                else:
                    response = retry_call(
                        complete,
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

            emit(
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

            results: list[ToolResult] = []
            for call in assistant.tool_calls:
                emit("tool_start", index, call=call)
                tool_started = time.perf_counter()
                if cfg.tool_retry is None and cfg.tool_timeout is None:
                    result = agent.tools.execute(call)
                else:
                    result = agent.tools.execute(
                        call, retry=cfg.tool_retry, timeout=cfg.tool_timeout
                    )
                emit(
                    "tool_end",
                    index,
                    result=result,
                    duration_ms=(time.perf_counter() - tool_started) * 1000,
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
        events: EventBus | None = None,
    ) -> None:
        validate_repair_attempts(max_repair_attempts)
        self.events = events if events is not None else EventBus()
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

    def on(self, *events: str) -> Callable[[EventHandler], EventHandler]:
        """Decorator subscribing a handler to this agent's lifecycle events."""
        return self.events.on(*events)

    def subscribe(
        self, handler: EventHandler, events: str | Iterable[str] | None = None
    ) -> Callable[[], None]:
        """Subscribe handler to lifecycle events; returns an unsubscribe callable."""
        return self.events.subscribe(handler, events)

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

"""LLM provider protocol and a deterministic offline mock provider."""

from __future__ import annotations

from typing import Any, Iterable, Protocol, Sequence, runtime_checkable

from .types import Message, ProviderResponse, ToolCall


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal interface every model backend must implement.

    ``tools`` is the list of OpenAI-style function schemas from the registry
    (empty when the agent has no tools).
    """

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse: ...


ScriptedResponse = ProviderResponse | Message | str


class MockProviderExhausted(RuntimeError):
    """Raised when a :class:`MockProvider` runs out of scripted responses."""


class MockProvider:
    """Deterministic provider that replays scripted responses in order.

    Each scripted item may be:

    * a ``str`` -> returned as a final assistant message;
    * a :class:`Message` -> returned as-is;
    * a :class:`ProviderResponse` -> returned as-is;
    * a ``BaseException`` instance -> raised, to simulate provider failures.

    Every call is recorded in :attr:`calls` as ``(messages, tools)`` so tests
    can assert what the runtime sent to the model.
    """

    def __init__(self, responses: Iterable[ScriptedResponse | BaseException] = ()) -> None:
        self._responses: list[ScriptedResponse | BaseException] = list(responses)
        self.calls: list[tuple[list[Message], list[dict[str, Any]]]] = []

    def add(self, response: ScriptedResponse | BaseException) -> None:
        self._responses.append(response)

    @property
    def remaining(self) -> int:
        return len(self._responses)

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        self.calls.append((list(messages), list(tools or [])))
        if not self._responses:
            raise MockProviderExhausted("MockProvider has no scripted responses left")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, ProviderResponse):
            return item
        if isinstance(item, Message):
            return ProviderResponse(message=item)
        if isinstance(item, str):
            return ProviderResponse(message=Message.assistant(item))
        raise TypeError(f"unsupported scripted response: {type(item).__name__}")


def tool_call_message(
    calls: Sequence[tuple[str, dict[str, Any]]],
    content: str = "",
    *,
    id_prefix: str = "call",
) -> Message:
    """Helper to script an assistant message that requests tool calls.

    ``calls`` is a sequence of ``(tool_name, arguments)`` pairs.
    """
    tool_calls = [
        ToolCall(id=f"{id_prefix}_{i}", name=name, arguments=dict(args))
        for i, (name, args) in enumerate(calls, start=1)
    ]
    return Message.assistant(content, tool_calls)

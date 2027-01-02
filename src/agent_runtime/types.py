"""Core typed data structures shared across the runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from .retry import RetryPolicy, validate_timeout

TerminationReason = Literal["completed", "max_steps_reached", "error"]


class Role(str, Enum):
    """Conversation roles understood by providers and memory."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

    def __str__(self) -> str:  # pragma: no cover - convenience
        return self.value


@dataclass
class ToolCall:
    """A request from the model to invoke a tool."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}


@dataclass
class ToolResult:
    """The structured outcome of executing a tool call.

    ``ok`` is ``False`` when the tool was unknown, arguments failed validation,
    or the tool raised. ``error`` then holds a human-readable message that is
    fed back to the model so it can recover.
    """

    tool_call_id: str
    name: str
    content: str
    ok: bool = True
    error: str | None = None
    error_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "content": self.content,
            "ok": self.ok,
            "error": self.error,
            "error_type": self.error_type,
        }


@dataclass
class Message:
    """A single conversation message."""

    role: Role
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.role, Role):
            self.role = Role(self.role)

    @property
    def char_count(self) -> int:
        return len(self.content or "")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.name is not None:
            data["name"] = self.name
        if self.tool_call_id is not None:
            data["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            data["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        return data

    # Convenience constructors -------------------------------------------------
    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(Role.SYSTEM, content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(Role.USER, content)

    @classmethod
    def assistant(
        cls, content: str = "", tool_calls: list[ToolCall] | None = None
    ) -> "Message":
        return cls(Role.ASSISTANT, content, tool_calls=list(tool_calls or []))

    @classmethod
    def tool(cls, result: ToolResult) -> "Message":
        content = result.content if result.ok else f"Error: {result.error}"
        return cls(Role.TOOL, content, name=result.name, tool_call_id=result.tool_call_id)


@dataclass
class ProviderResponse:
    """What an LLM provider returns from ``complete``."""

    message: Message
    usage: dict[str, int] = field(default_factory=dict)
    raw: Any = None

    @property
    def content(self) -> str:
        return self.message.content

    @property
    def tool_calls(self) -> list[ToolCall]:
        return self.message.tool_calls


@dataclass
class AgentStep:
    """One iteration of the agent loop, recorded for tracing."""

    index: int
    assistant_message: Message
    tool_results: list[ToolResult] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "assistant_message": self.assistant_message.to_dict(),
            "tool_results": [r.to_dict() for r in self.tool_results],
            "duration_ms": round(self.duration_ms, 3),
        }


@dataclass
class AgentRunResult:
    """Final result of an agent run."""

    output: str
    messages: list[Message]
    steps: list[AgentStep]
    termination_reason: TerminationReason
    error: str | None = None
    parsed_output: Any = None

    @property
    def completed(self) -> bool:
        return self.termination_reason == "completed"

    @property
    def tool_results(self) -> list[ToolResult]:
        return [r for s in self.steps for r in s.tool_results]

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": self.output,
            "termination_reason": self.termination_reason,
            "error": self.error,
            "steps": [s.to_dict() for s in self.steps],
            "messages": [m.to_dict() for m in self.messages],
            "parsed_output": self.parsed_output,
        }


@dataclass
class RunConfig:
    """Tunable limits for a run and its memory.

    Retries and timeouts are disabled by default. Tool retries should only be
    enabled for tools that are safe to call more than once.
    """

    max_steps: int = 8
    max_messages: int | None = None
    max_chars: int | None = None
    provider_retry: RetryPolicy | None = None
    tool_retry: RetryPolicy | None = None
    provider_timeout: float | None = None
    tool_timeout: float | None = None
    stream: bool = False

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.max_messages is not None and self.max_messages < 1:
            raise ValueError("max_messages must be >= 1 or None")
        if self.max_chars is not None and self.max_chars < 1:
            raise ValueError("max_chars must be >= 1 or None")
        if not isinstance(self.stream, bool):
            raise ValueError("stream must be a bool")
        validate_timeout("provider_timeout", self.provider_timeout)
        validate_timeout("tool_timeout", self.tool_timeout)
        for name in ("provider_retry", "tool_retry"):
            policy = getattr(self, name)
            if policy is not None and not isinstance(policy, RetryPolicy):
                raise ValueError(f"{name} must be a RetryPolicy or None")

"""agent-runtime: a lightweight, typed runtime for tool-calling AI agents."""

from .async_runtime import AsyncAgentRuntime
from .builtin_tools import Scratchpad, builtin_tools, calculate, json_extract, safe_eval
from .memory import ConversationMemory
from .providers import (
    AsyncLLMProvider,
    AsyncMockProvider,
    LLMProvider,
    MockProvider,
    MockProviderExhausted,
    SyncProviderAdapter,
    tool_call_message,
)
from .runtime import Agent, AgentRuntime
from .tools import (
    Tool,
    ToolError,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
    as_tool,
    tool,
    type_to_schema,
)
from .types import (
    AgentRunResult,
    AgentStep,
    Message,
    ProviderResponse,
    Role,
    RunConfig,
    TerminationReason,
    ToolCall,
    ToolResult,
)

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentRunResult",
    "AgentRuntime",
    "AgentStep",
    "AsyncAgentRuntime",
    "AsyncLLMProvider",
    "AsyncMockProvider",
    "ConversationMemory",
    "LLMProvider",
    "Message",
    "MockProvider",
    "MockProviderExhausted",
    "ProviderResponse",
    "Role",
    "RunConfig",
    "Scratchpad",
    "SyncProviderAdapter",
    "TerminationReason",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolResult",
    "ToolValidationError",
    "as_tool",
    "builtin_tools",
    "calculate",
    "json_extract",
    "safe_eval",
    "tool",
    "tool_call_message",
    "type_to_schema",
    "__version__",
]

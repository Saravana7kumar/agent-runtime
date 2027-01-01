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
from .retry import (
    CallTimeoutError,
    RetryPolicy,
    acall_with_timeout,
    aretry_call,
    call_with_timeout,
    retry_call,
)
from .runtime import Agent, AgentRuntime
from .structured import (
    JSONExtractionError,
    JSONSchemaError,
    SchemaValidationError,
    StructuredOutputError,
    check_schema,
    extract_json,
    get_validation_errors,
    validate_json,
)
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
    "CallTimeoutError",
    "ConversationMemory",
    "JSONExtractionError",
    "JSONSchemaError",
    "LLMProvider",
    "Message",
    "MockProvider",
    "MockProviderExhausted",
    "ProviderResponse",
    "RetryPolicy",
    "Role",
    "RunConfig",
    "SchemaValidationError",
    "Scratchpad",
    "StructuredOutputError",
    "SyncProviderAdapter",
    "TerminationReason",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolNotFoundError",
    "ToolRegistry",
    "ToolResult",
    "ToolValidationError",
    "acall_with_timeout",
    "aretry_call",
    "as_tool",
    "builtin_tools",
    "calculate",
    "call_with_timeout",
    "check_schema",
    "extract_json",
    "get_validation_errors",
    "json_extract",
    "retry_call",
    "safe_eval",
    "tool",
    "tool_call_message",
    "type_to_schema",
    "validate_json",
    "__version__",
]

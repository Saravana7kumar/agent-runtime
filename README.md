# agent-runtime

A lightweight, typed Python runtime for tool-calling AI agents, structured memory, and deterministic evals.

The core is **stdlib-only** (Python 3.11+), so it installs and runs anywhere. Model backends plug in through a small `LLMProvider` protocol, and a scripted `MockProvider` makes every agent run reproducible offline.

[![CI](https://github.com/Saravana7kumar/agent-runtime/actions/workflows/ci.yml/badge.svg)](https://github.com/Saravana7kumar/agent-runtime/actions/workflows/ci.yml)

## Features

- **Typed core** — `Message`, `ToolCall`, `ToolResult`, `AgentStep`, `AgentRunResult`, `RunConfig` dataclasses.
- **`@tool` decorator** — infers JSON Schema from type annotations (including `Optional`, unions, `list[...]`, `dict[...]`, `Literal`) and parameter docs from Google-style docstrings.
- **`ToolRegistry`** — registration, lookup, required/type argument validation, and structured error results: unknown tools, bad arguments, and exceptions never crash the loop.
- **`ConversationMemory`** — pinned system prompt plus sliding-window trimming by message count or character budget, keeping tool-call groups intact.
- **ReAct loop** — `Agent` / `AgentRuntime` with a `max_steps` guard, step-by-step traces, and explicit termination reasons: `completed`, `max_steps_reached`, `error`.
- **Safe built-ins** — AST-based calculator (no `eval`), JSON path extractor, and an in-memory scratchpad.
- **Deterministic testing** — `MockProvider` replays scripted responses and records every request.

## Architecture

```mermaid
flowchart LR
    U[User input] --> A[Agent]
    A --> R[AgentRuntime loop]
    R <--> M[ConversationMemory<br/>pinned system prompt<br/>budget trimming]
    R -->|messages + tool schemas| P[LLMProvider]
    P -->|MockProvider / HTTP adapters| R
    R -->|tool calls| T[ToolRegistry]
    T --> B[Built-in tools<br/>calculate · json_extract · scratchpad]
    T --> C[Custom @tool functions]
    T -->|ToolResult / structured errors| R
    R --> O[AgentRunResult<br/>output · steps · termination_reason]
```

## Quickstart

```bash
git clone https://github.com/Saravana7kumar/agent-runtime.git
cd agent-runtime
python -m pip install -e ".[dev]"
python examples/quickstart.py
```

```python
from agent_runtime import Agent, MockProvider, ToolRegistry, builtin_tools, tool_call_message

provider = MockProvider([
    tool_call_message([("calculate", {"expression": "(2 + 3) * 4"})]),
    "The result is 20.",
])

agent = Agent(
    provider,
    ToolRegistry(builtin_tools()),
    system_prompt="You are a precise assistant. Use tools for arithmetic.",
)

result = agent.run("What is (2 + 3) * 4?")
print(result.output)               # The result is 20.
print(result.termination_reason)   # completed
print(result.steps[0].tool_results[0].content)  # 20
```

### Custom tools

```python
from agent_runtime import tool

@tool
def word_count(text: str) -> int:
    """Count words in a text.

    Args:
        text: The text to count words in.
    """
    return len(text.split())

agent.add_tool(word_count)
```

### Bringing your own model

Implement one method:

```python
class MyProvider:
    def complete(self, messages, tools=None):
        ...  # return ProviderResponse(message=Message.assistant(...))
```

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Roadmap

Daily milestones (async runtime, retries, structured output, streaming, HTTP providers, multi-agent handoff, evals, guardrails, and more) live in [ROADMAP.md](ROADMAP.md).

## License

[MIT](LICENSE) © 2026 Saravana Kumar K

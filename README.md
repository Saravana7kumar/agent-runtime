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
- **Async runtime** — `AsyncAgentRuntime` executes synchronous and asynchronous tools concurrently.
- **Retries and timeouts** — optional retry policies with exponential backoff and jitter, plus per-call provider and tool timeouts.
- **Structured JSON output** — optional response schemas, JSON extraction and validation, and automatic repair retries.
- **Event hooks and streaming** — subscribe sync or async handlers to `run_start`, `token`, `model_response`, `tool_start`, `tool_end`, and `run_end`, and stream token deltas from providers that implement `stream()` / `astream()`.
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

## Async runtime

Use `AsyncAgentRuntime` (or `await agent.arun(...)`) to run agents asynchronously.
Multiple tool calls from one model step execute concurrently with `asyncio.gather`,
and results are returned to the model in the original call order. `@tool` supports
both `def` and `async def`; asynchronous runs execute synchronous tools in worker
threads.

```python
import asyncio
from agent_runtime import Agent, AsyncMockProvider, tool, tool_call_message

@tool
async def fetch(city: str) -> str:
    return f"Weather for {city}"

provider = AsyncMockProvider([
    tool_call_message([("fetch", {"city": "Chennai"}), ("fetch", {"city": "Bengaluru"})]),
    "Done.",
])
result = asyncio.run(Agent(provider, [fetch]).arun("Check both cities."))
```

An async backend implements `AsyncLLMProvider` with an `async def complete(...)`
method. Synchronous providers are also accepted by the async runtime, or can be
wrapped explicitly in `SyncProviderAdapter`. Run `python examples/async_quickstart.py`
for a complete offline example.

## Retries and timeouts

Retries and timeouts are disabled by default. Configure them separately for
provider calls and tool calls through `RunConfig`:

```python
from agent_runtime import Agent, MockProvider, RetryPolicy, RunConfig

retry = RetryPolicy(
    max_attempts=3,          # includes the initial call
    base_delay=0.5,
    max_delay=8.0,
    multiplier=2.0,
    jitter=True,             # uniform random delay up to the computed backoff
    retry_on=(TimeoutError, ConnectionError),
)

agent = Agent(
    MockProvider([ConnectionError("temporary failure"), "Recovered."]),
    config=RunConfig(
        provider_retry=retry,
        provider_timeout=30.0,
        tool_timeout=10.0,
    ),
)
print(agent.run("Hello").output)  # Recovered.
```

`retry_on` also accepts a single exception class or a predicate such as
`lambda exc: exc.args[0] == "rate limited"`. To retry tools, set `tool_retry`
as well; only do this for tools that are safe to call more than once. Unknown
tools and invalid arguments are not retried. A provider that still fails ends
the run with an error, while a failed tool returns an error result to the model.

Both the synchronous and asynchronous runtimes honor these settings. Each
attempt has its own timeout. Async timeouts cancel the pending call; synchronous
timeouts stop waiting for a background daemon thread, which Python cannot
forcibly terminate. Standalone calls can use `retry_call`, `aretry_call`,
`call_with_timeout`, and `acall_with_timeout`. Inject `sleep` and `random` into
`RetryPolicy` for deterministic testing. Run `python examples/retry_timeout_quickstart.py`.

## Structured JSON output

Set `response_schema` on an `Agent` to require its final answer to match a JSON Schema.
Both the synchronous and asynchronous runtimes enforce the same rules.

```python
from agent_runtime import Agent, MockProvider, StructuredOutputError

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "status": {"enum": ["active", "inactive"]},
    },
    "required": ["name"],
    "additionalProperties": False,
}

agent = Agent(
    MockProvider(['{"name": 42}', 'Result: {"name": "Ada", "tags": ["admin"]}']),
    response_schema=schema,
    max_repair_attempts=2,  # default; 0 disables repair retries
)
try:
    result = agent.run("Describe the user.")
    print(result.output)         # {"name": "Ada", "tags": ["admin"]}
    print(result.parsed_output)  # {'name': 'Ada', 'tags': ['admin']}
except StructuredOutputError as exc:
    print(exc.errors, exc.output, exc.attempts)
```

The runtime sends the schema to the model and extracts JSON from the final answer:
a complete JSON value, a fenced code block, or the first balanced object or array
in surrounding text. Tool calls are not treated as final answers. If extraction or
validation fails, a repair prompt listing the errors is added to memory and the
model is called again. Repair calls have their own budget, separate from
`max_steps`. When the budget is exhausted, the runtime raises `StructuredOutputError`,
which includes the last errors, output, number of attempts, and recorded steps.

You can override the schema or repair limit for one run with
`agent.run(..., response_schema=schema, max_repair_attempts=0)`; the same keyword
arguments work with `agent.arun()`, `AgentRuntime.run()`, and
`AsyncAgentRuntime.run()`. `{}` is a valid schema that accepts any JSON value.

The standalone functions `extract_json(text)`, `validate_json(value, schema)`, and
`get_validation_errors(value, schema)` are also available. The validator supports
`type` (including lists of types), `properties`, `required`, `items`, `enum`,
`additionalProperties` (a boolean or a schema), and `anyOf`, nested recursively.
Annotations such as `title`, `description`, and `default` are allowed. Invalid
schemas and unsupported keywords raise `JSONSchemaError` before the model is called.
Run `python examples/structured_output_quickstart.py` for a complete offline example.

## Event hooks and streaming

Every `Agent` owns an `EventBus` (pass `events=` to share one across agents).
Subscribers receive `AgentEvent(type, agent, step, data, timestamp)` objects:

| Event | When | `data` |
| --- | --- | --- |
| `run_start` | before the first model call | `input`, `max_steps` |
| `token` | each streamed text delta (streaming runs only) | `delta` |
| `model_response` | after each model call | `message`, `usage` |
| `tool_start` | before a tool call executes | `call` |
| `tool_end` | after a tool call finishes | `result`, `duration_ms` |
| `run_end` | once per run, on every exit path | `result` |

```python
from agent_runtime import Agent, MockStreamingProvider, RunConfig

agent = Agent(MockStreamingProvider(["Hello there!"]), config=RunConfig(stream=True))

@agent.on("token")
def show(event):
    print(event.data["delta"], end="")

unsubscribe = agent.subscribe(lambda e: print(e.type), ["run_start", "run_end"])
agent.run("Hi")
```

Handlers may be plain functions or coroutine functions; `AsyncAgentRuntime` awaits
them in subscription order. A failing handler never breaks the run: the error is
recorded in `agent.events.errors` (use `EventBus(raise_errors=True)` to propagate).
`EventRecorder` is a ready-made subscriber for tests.

With `RunConfig(stream=True)`, providers implementing the `StreamingLLMProvider`
(`stream()`) or `AsyncStreamingLLMProvider` (`astream()`) protocol are streamed: each
`StreamChunk(delta, tool_calls, usage)` emits a `token` event and the chunks are
assembled into a normal `ProviderResponse`. Providers without streaming support fall
back to `complete()`. Retry policies restart the whole stream, so deltas from a failed
attempt may already have been emitted. Run `python examples/events_streaming_quickstart.py`
for an offline demo.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Roadmap

Daily milestones (async runtime, retries, structured output, streaming, HTTP providers, multi-agent handoff, evals, guardrails, and more) live in [ROADMAP.md](ROADMAP.md).

## License

[MIT](LICENSE) © 2026 Saravana Kumar K

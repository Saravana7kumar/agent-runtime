# Roadmap

Incremental daily engineering milestones. Each day picks the next unchecked item,
ships it with tests, and checks it off.

- [x] **Day 1 — Core runtime MVP:** typed messages and results, `@tool` decorator with JSON Schema inference and argument validation, `ToolRegistry`, `ConversationMemory` with system-prompt pinning and budget trimming, `LLMProvider` protocol + deterministic `MockProvider`, ReAct tool-calling loop with `max_steps` guard and step traces, safe built-in tools (AST calculator, JSON path extractor, scratchpad), pytest suite, offline quickstart, CI on Python 3.11/3.12.
- [x] **Day 2 — Async runtime & concurrent tool calls:** `AsyncLLMProvider` protocol, `AsyncAgentRuntime`, async tool support, and parallel execution of multiple tool calls from one model step via `asyncio.gather` with ordered results.
- [x] **Day 3 — Retry/backoff & timeout policies:** configurable `RetryPolicy` (max attempts, exponential backoff with jitter, retryable error predicate) and per-call timeouts for providers and tools.
- [ ] **Day 4 — Structured JSON output enforcement:** `response_schema` support, JSON extraction from model text, schema validation, and automatic repair/retry prompts on invalid output.
- [ ] **Day 5 — Event hooks & streaming callbacks:** lifecycle events (`run_start`, `model_response`, `tool_start`, `tool_end`, `run_end`) with sync/async subscribers, plus a streaming provider interface emitting token deltas.
- [ ] **Day 6 — OpenAI-compatible HTTP provider adapter:** `OpenAICompatibleProvider` using stdlib `urllib` (optional `httpx` extra), mapping messages/tools/tool calls to and from the chat-completions format, reading the API key from the environment.
- [ ] **Day 7 — Multi-agent router & handoff protocol:** named agents, `Handoff` tool calls, a `Router` that delegates tasks between agents, and loop/cycle protection.
- [ ] **Day 8 — Deterministic evaluation harness & scoring metrics:** `EvalCase`/`EvalSuite`, scripted or recorded runs, metrics (exact match, contains, tool-call sequence match, step count), and a summary report.
- [ ] **Day 9 — Token estimator & cost/budget guardrails:** heuristic token estimator, per-model price table, cumulative usage tracking, and `BudgetExceeded` termination when limits are hit.
- [ ] **Day 10 — Tool permission policies & human-in-the-loop approval hook:** per-tool risk levels, allow/deny lists, and an approval callback that can approve, deny, or edit a tool call before execution.
- [ ] **Day 11 — Structured JSONL trace logger & replay:** write every step/event as JSONL, load traces back, and a `ReplayProvider` that reproduces a recorded run deterministically.
- [ ] **Day 12 — Persistent SQLite memory store:** `SQLiteMemory` implementing the memory interface with session ids, persistence across process restarts, and schema migrations.
- [ ] **Day 13 — Conversation summarization & context compaction:** summarize older turns with the provider when budgets are exceeded, keeping the summary pinned alongside the system prompt.
- [ ] **Day 14 — Tool output truncation & artifact store:** cap large tool outputs fed to the model, store full outputs as retrievable artifacts referenced by id.
- [ ] **Day 15 — CLI:** `agent-runtime` command with `run`, `tools`, and `replay` subcommands, JSON output mode, and config file support.
- [ ] **Day 16 — MCP client bridge:** connect to Model Context Protocol servers over stdio (JSON-RPC), discover remote tools, and register them in the `ToolRegistry`.
- [ ] **Day 17 — Retrieval tool:** in-memory document store with BM25-style ranking exposed as a `search_docs` tool, with chunking utilities.
- [ ] **Day 18 — Planner / plan-and-execute strategy:** optional planning step that produces a task list, executes steps, and re-plans on failure.
- [ ] **Day 19 — Guardrails & prompt-injection defenses:** input/output validators, tool-output sanitization markers, and blocked-pattern policies.
- [ ] **Day 20 — Observability: OpenTelemetry-style spans:** structured span tree per run (model calls, tool calls, timings) exportable as JSON.
- [ ] **Day 21 — Provider fallback chain:** `FallbackProvider` that tries providers in order on failure, with circuit-breaker style cooldown.
- [ ] **Day 22 — Gemini & Anthropic adapters:** message/tool-format mapping for the Gemini and Anthropic APIs using stdlib HTTP.
- [ ] **Day 23 — Benchmarks & performance profile:** micro-benchmarks for schema inference, memory trimming, and loop overhead; document results.
- [ ] **Day 24 — Documentation site & API reference:** expanded guides (custom tools, providers, memory, evals) and generated API docs.
- [ ] **Day 25 — Release packaging:** versioning policy, changelog, `py.typed` verification with a type checker in CI, and a tagged v0.2.0 release.

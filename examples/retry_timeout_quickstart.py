"""Offline example: retry transient failures and enforce per-call timeouts.

Run from the repository root:

    python examples/retry_timeout_quickstart.py
"""

from __future__ import annotations

from dataclasses import replace

import asyncio

from agent_runtime import Agent, AsyncMockProvider, RetryPolicy, RunConfig, tool, tool_call_message

attempts = 0


@tool
async def lookup() -> str:
    """Fail once with a transient error, then return a result."""
    global attempts
    attempts += 1
    if attempts == 1:
        raise ConnectionError("temporary lookup failure")
    return "lookup succeeded"


@tool
async def stalled() -> str:
    """Never respond, to demonstrate a timeout."""
    await asyncio.Event().wait()
    return "unreachable"


async def main() -> None:
    delays: list[float] = []
    retry = RetryPolicy(
        max_attempts=3,
        base_delay=0.1,
        max_delay=1.0,
        sleep=delays.append,
        random=lambda: 0.5,
    )
    provider = AsyncMockProvider(
        [
            ConnectionError("temporary provider failure"),
            tool_call_message([("lookup", {}), ("stalled", {})]),
            "Lookup recovered; the other tool timed out.",
        ]
    )
    config = RunConfig(
        provider_retry=retry,
        tool_retry=replace(retry, retry_on=ConnectionError),
        provider_timeout=1.0,
        tool_timeout=0.05,
    )
    result = await Agent(provider, [lookup, stalled], config=config).arun("Look up data.")

    print(f"termination: {result.termination_reason}")
    print(f"provider calls: {provider.call_count}")
    for r in result.tool_results:
        print(f"{r.name} -> {r.content if r.ok else 'error: ' + str(r.error)}")
    print(f"backoff delays: {delays}")
    print(f"final answer: {result.output}")

    if not result.completed:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

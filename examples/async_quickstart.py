"""Offline async quickstart: concurrent async and sync tools in one model step.

Run from the repository root:

    python examples/async_quickstart.py
"""

from __future__ import annotations

import asyncio

from agent_runtime import (
    Agent,
    AsyncAgentRuntime,
    AsyncMockProvider,
    calculate,
    tool,
    tool_call_message,
)


@tool
async def weather(city: str) -> dict:
    """Look up a simulated weather report for a city."""
    await asyncio.sleep(0.1 if city == "Chennai" else 0.05)
    return {"city": city, "temperature_c": 31 if city == "Chennai" else 26}


async def main() -> None:
    provider = AsyncMockProvider(
        [
            tool_call_message(
                [
                    ("weather", {"city": "Chennai"}),
                    ("weather", {"city": "Bengaluru"}),
                    ("calculate", {"expression": "31 - 26"}),
                    ("weather", {}),
                ]
            ),
            "Chennai is 5 degrees warmer than Bengaluru.",
        ]
    )
    agent = Agent(provider, [weather, calculate], system_prompt="You are a helpful assistant.")
    result = await AsyncAgentRuntime().run(agent, "Compare the weather in Chennai and Bengaluru.")

    print(f"termination: {result.termination_reason}")
    for step in result.steps:
        calls = ", ".join(tc.name for tc in step.assistant_message.tool_calls) or "-"
        print(f"step {step.index}: tool calls = {calls}")
        for r in step.tool_results:
            status = "ok" if r.ok else f"error ({r.error})"
            print(f"    {r.name} -> {status}: {r.content}")
    print(f"final answer: {result.output}")

    if not result.completed:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())

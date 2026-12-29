"""Offline quickstart: a tool-calling agent driven by the deterministic MockProvider.

Run from the repository root:

    python examples/quickstart.py
"""

from __future__ import annotations

from agent_runtime import (
    Agent,
    MockProvider,
    RunConfig,
    Scratchpad,
    ToolRegistry,
    builtin_tools,
    tool_call_message,
)


def main() -> None:
    scratchpad = Scratchpad()
    tools = ToolRegistry(builtin_tools(scratchpad))

    # Script the "model": save a note, compute a value, read the note, answer.
    provider = MockProvider(
        [
            tool_call_message([("scratchpad_write", {"key": "goal", "value": "ship v0.1"})]),
            tool_call_message(
                [
                    ("calculate", {"expression": "(1200 + 800) * 1.18"}),
                    ("json_extract", {"document": '{"order": {"id": "A-42"}}', "path": "order.id"}),
                ]
            ),
            tool_call_message([("scratchpad_read", {"key": "goal"})]),
            "Goal 'ship v0.1' noted. Total with 18% tax is 2360, order id A-42.",
        ]
    )

    agent = Agent(
        provider,
        tools,
        system_prompt="You are a careful assistant that uses tools for math and notes.",
        config=RunConfig(max_steps=6),
    )
    result = agent.run("Note my goal, total 1200+800 with 18% tax, and find the order id.")

    print(f"termination: {result.termination_reason}")
    for step in result.steps:
        calls = ", ".join(tc.name for tc in step.assistant_message.tool_calls) or "-"
        print(f"step {step.index}: tool calls = {calls}")
        for r in step.tool_results:
            status = "ok" if r.ok else f"error ({r.error})"
            print(f"    {r.name} -> {status}: {r.content}")
    print(f"final answer: {result.output}")
    print(f"scratchpad: {scratchpad.data}")

    if not result.completed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

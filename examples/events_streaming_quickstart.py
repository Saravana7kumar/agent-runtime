"""Offline example: lifecycle event hooks and streamed token deltas.

Run from the repository root:

    python examples/events_streaming_quickstart.py
"""

from __future__ import annotations

import asyncio

from agent_runtime import (
    Agent,
    AgentEvent,
    EventRecorder,
    MockStreamingProvider,
    RunConfig,
    calculate,
    tool_call_message,
)


def build_agent() -> Agent:
    provider = MockStreamingProvider(
        [
            tool_call_message([("calculate", {"expression": "17 * 23"})], "Let me compute that."),
            "17 multiplied by 23 is 391.",
        ],
        chunk_size=6,
    )
    return Agent(provider, [calculate], config=RunConfig(stream=True), name="math-bot")


def main() -> None:
    agent = build_agent()
    recorder = EventRecorder()
    agent.subscribe(recorder)

    @agent.on("token")
    def print_token(event: AgentEvent) -> None:
        print(event.data["delta"], end="", flush=True)

    @agent.on("model_response")
    def end_line(event: AgentEvent) -> None:
        print()

    @agent.on("tool_start", "tool_end")
    def log_tool(event: AgentEvent) -> None:
        if event.type == "tool_start":
            call = event.data["call"]
            print(f"  -> {call.name}({call.arguments})")
        else:
            result = event.data["result"]
            print(f"  <- {result.content} ({event.data['duration_ms']:.2f} ms)")

    result = agent.run("What is 17 * 23?")
    print(f"\nfinal: {result.output!r} [{result.termination_reason}]")
    print("event sequence:", " ".join(t for t in recorder.types if t != "token"))
    assert result.completed and result.output == "17 multiplied by 23 is 391."
    assert recorder.text == "Let me compute that.17 multiplied by 23 is 391."

    # The async runtime awaits coroutine subscribers and streams via astream().
    async_agent = build_agent()
    deltas: list[str] = []

    async def collect(event: AgentEvent) -> None:
        deltas.append(event.data["delta"])

    async_agent.subscribe(collect, "token")
    async_result = asyncio.run(async_agent.arun("What is 17 * 23?"))
    print(f"async: {len(deltas)} token events, output={async_result.output!r}")
    assert async_result.output == result.output


if __name__ == "__main__":
    main()

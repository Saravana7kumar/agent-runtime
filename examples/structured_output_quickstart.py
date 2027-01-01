"""Offline example: extract, validate, and repair structured JSON output.

Run from the repository root:

    python examples/structured_output_quickstart.py
"""

from __future__ import annotations

import json

from agent_runtime import Agent, MockProvider, Role, StructuredOutputError

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "temperature_c": {"type": "number"},
        "conditions": {"enum": ["sunny", "cloudy", "rainy"]},
        "advice": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["city", "temperature_c", "conditions", "advice"],
    "additionalProperties": False,
}

WEATHER = {
    "city": "Chennai",
    "temperature_c": 31,
    "conditions": "sunny",
    "advice": ["Carry water."],
}


def main() -> None:
    fence = '```'
    provider = MockProvider(
        [
            '{"city": "Chennai", "temperature_c": "hot"}',
            "Here is the corrected result:\n"
            + fence
            + "json\n"
            + json.dumps(WEATHER)
            + "\n"
            + fence,
        ]
    )
    agent = Agent(provider, response_schema=SCHEMA, max_repair_attempts=2)
    result = agent.run("Describe today's weather in Chennai.")

    for message in result.messages:
        if message.role is Role.USER and message.content.startswith("Your previous"):
            print("repair prompt:")
            print(message.content.split("Correct these errors")[0].rstrip())

    print(f"termination: {result.termination_reason}")
    print(f"provider calls: {provider.call_count}")
    print(f"output: {result.output}")
    print(f"city: {result.parsed_output['city']}")

    failing = Agent(
        MockProvider(["I don't know.", "Still not JSON."]),
        response_schema=SCHEMA,
        max_repair_attempts=1,
    )
    try:
        failing.run("Describe today's weather in Chennai.")
    except StructuredOutputError as exc:
        print(f"exhausted: {exc}")
    else:
        raise SystemExit("expected structured output to fail")

    if not result.completed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

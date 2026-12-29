import pytest

from agent_runtime import (
    Agent,
    LLMProvider,
    Message,
    MockProvider,
    Role,
    RunConfig,
    ToolRegistry,
    builtin_tools,
    calculate,
    tool,
    tool_call_message,
)


@tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    return a / b


def test_mock_provider_satisfies_protocol():
    assert isinstance(MockProvider(), LLMProvider)


def test_single_turn_completion():
    provider = MockProvider(["Hello there"])
    agent = Agent(provider, system_prompt="Be nice.")
    result = agent.run("Hi")
    assert result.completed
    assert result.output == "Hello there"
    assert result.termination_reason == "completed"
    assert len(result.steps) == 1
    assert result.steps[0].tool_results == []
    sent, tools = provider.calls[0]
    assert [m.role for m in sent] == [Role.SYSTEM, Role.USER]
    assert tools == []


def test_multi_step_tool_calling():
    provider = MockProvider(
        [
            tool_call_message([("calculate", {"expression": "6 * 7"})]),
            "The answer is 42.",
        ]
    )
    agent = Agent(provider, [calculate])
    result = agent.run("What is 6*7?")
    assert result.termination_reason == "completed"
    assert result.output == "The answer is 42."
    assert len(result.steps) == 2
    assert result.steps[0].tool_results[0].content == "42"
    # Second model call saw the tool observation.
    second_messages = provider.calls[1][0]
    assert second_messages[-1].role is Role.TOOL
    assert second_messages[-1].content == "42"
    assert second_messages[-1].tool_call_id == "call_1"
    # Schemas were offered to the provider.
    assert provider.calls[0][1][0]["function"]["name"] == "calculate"


def test_parallel_tool_calls_in_one_step():
    provider = MockProvider(
        [
            tool_call_message(
                [("calculate", {"expression": "1+1"}), ("calculate", {"expression": "2+2"})]
            ),
            "done",
        ]
    )
    result = Agent(provider, [calculate]).run("compute")
    assert [r.content for r in result.steps[0].tool_results] == ["2", "4"]


def test_unknown_tool_is_reported_and_loop_continues():
    provider = MockProvider(
        [tool_call_message([("missing", {})]), "Sorry, I used a tool that does not exist."]
    )
    result = Agent(provider, [calculate]).run("go")
    assert result.termination_reason == "completed"
    err = result.steps[0].tool_results[0]
    assert not err.ok and err.error_type == "ToolNotFoundError"
    observation = provider.calls[1][0][-1]
    assert observation.content.startswith("Error: unknown tool 'missing'")


def test_tool_error_recovery():
    provider = MockProvider(
        [
            tool_call_message([("divide", {"a": 1, "b": 0})]),
            tool_call_message([("divide", {"a": 1, "b": "x"})]),
            "Division by zero is undefined.",
        ]
    )
    result = Agent(provider, ToolRegistry([divide])).run("1/0?")
    assert result.termination_reason == "completed"
    first, second = result.tool_results
    assert first.error_type == "ZeroDivisionError"
    assert second.error_type == "ToolValidationError"
    assert result.output == "Division by zero is undefined."


def test_max_steps_termination():
    looping = [tool_call_message([("calculate", {"expression": "1+1"})]) for _ in range(5)]
    provider = MockProvider(looping)
    result = Agent(provider, [calculate], config=RunConfig(max_steps=3)).run("loop")
    assert result.termination_reason == "max_steps_reached"
    assert len(result.steps) == 3
    assert provider.call_count == 3
    assert not result.completed


def test_per_run_config_override():
    provider = MockProvider([tool_call_message([("calculate", {"expression": "1"})])] * 4)
    agent = Agent(provider, [calculate])
    result = agent.run("x", config=RunConfig(max_steps=2))
    assert result.termination_reason == "max_steps_reached" and len(result.steps) == 2


def test_provider_failure_yields_error_termination():
    provider = MockProvider([RuntimeError("upstream down")])
    result = Agent(provider).run("hi")
    assert result.termination_reason == "error"
    assert result.error == "RuntimeError: upstream down"


def test_exhausted_mock_provider_is_an_error_not_a_crash():
    result = Agent(MockProvider()).run("hi")
    assert result.termination_reason == "error"
    assert "MockProviderExhausted" in result.error


def test_memory_persists_across_runs_and_reset():
    provider = MockProvider(["one", "two"])
    agent = Agent(provider, system_prompt="sys")
    agent.run("first")
    agent.run("second")
    assert [m.content for m in agent.memory.messages] == ["sys", "first", "one", "second", "two"]
    agent.reset()
    assert [m.content for m in agent.memory.messages] == ["sys"]


def test_memory_budget_from_config():
    provider = MockProvider(["a", "b", "c"])
    agent = Agent(provider, config=RunConfig(max_messages=2))
    for q in ("q1", "q2", "q3"):
        agent.run(q)
    assert len(agent.memory) == 2


def test_run_accepts_message_input():
    result = Agent(MockProvider(["ok"])).run(Message.user("hi"))
    assert result.output == "ok"


def test_result_serialization():
    result = Agent(MockProvider([tool_call_message([("calculate", {"expression": "2"})]), "2" ]), builtin_tools()).run("x")
    data = result.to_dict()
    assert data["termination_reason"] == "completed"
    assert data["steps"][0]["tool_results"][0]["content"] == "2"


def test_invalid_run_config():
    with pytest.raises(ValueError):
        RunConfig(max_steps=0)


def test_add_tool_chaining():
    agent = Agent(MockProvider()).add_tool(calculate)
    assert "calculate" in agent.tools

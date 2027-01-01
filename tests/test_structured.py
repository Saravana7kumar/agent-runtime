import asyncio
import json
from types import MappingProxyType

import pytest

import agent_runtime
from agent_runtime import (
    Agent,
    AgentRuntime,
    AsyncAgentRuntime,
    AsyncMockProvider,
    JSONExtractionError,
    JSONSchemaError,
    Message,
    MockProvider,
    RetryPolicy,
    Role,
    RunConfig,
    SchemaValidationError,
    StructuredOutputError,
    calculate,
    check_schema,
    extract_json,
    get_validation_errors,
    tool_call_message,
    validate_json,
)

FENCE = chr(96) * 3

PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "status": {"enum": ["active", "inactive"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "nickname": {"type": ["string", "null"]},
        "scores": {"type": "object", "additionalProperties": {"type": "number"}},
    },
    "required": ["name", "age"],
    "additionalProperties": False,
}
VALID = {"name": "Ada", "age": 36}


@pytest.fixture(params=["sync", "async", "async-sync-adapter"])
def run_agent(request):
    def execute(responses, *, runtime_direct=False, run_kwargs=None, **agent_kwargs):
        provider = (
            AsyncMockProvider(responses)
            if request.param == "async"
            else MockProvider(responses)
        )
        agent = Agent(provider, **agent_kwargs)
        kwargs = run_kwargs or {}

        def run(user_input="Create a person"):
            if request.param == "sync":
                if runtime_direct:
                    return AgentRuntime().run(agent, user_input, **kwargs)
                return agent.run(user_input, **kwargs)
            if runtime_direct:
                return asyncio.run(AsyncAgentRuntime().run(agent, user_input, **kwargs))
            return asyncio.run(agent.arun(user_input, **kwargs))

        return agent, provider, run

    return execute


@pytest.mark.parametrize(
    "kind,value,valid",
    [
        ("object", {}, True),
        ("object", [], False),
        ("array", [1, 2], True),
        ("array", "text", False),
        ("string", "", True),
        ("string", None, False),
        ("integer", 3, True),
        ("integer", 3.0, True),
        ("integer", 3.5, False),
        ("integer", True, False),
        ("number", 3.5, True),
        ("number", 10**1000, True),
        ("number", False, False),
        ("number", float("nan"), False),
        ("number", float("inf"), False),
        ("boolean", False, True),
        ("boolean", 0, False),
        ("null", None, True),
        ("null", 0, False),
    ],
)
def test_type_validation(kind, value, valid):
    assert (get_validation_errors(value, {"type": kind}) == []) is valid


def test_nested_validation_collects_all_errors():
    value = {
        "name": 12,
        "status": "unknown",
        "tags": ["ok", 4],
        "nickname": [],
        "scores": {"math": "high", "art": 9},
        "extra key": True,
    }
    errors = get_validation_errors(value, PERSON)
    assert errors == [
        "$.age: missing required property",
        "$.name: expected string, got integer",
        '$.status: expected one of ["active", "inactive"]',
        "$.tags[1]: expected string, got integer",
        "$.nickname: expected string or null, got array",
        "$.scores.math: expected number, got string",
        '$["extra key"]: unexpected property',
    ]
    with pytest.raises(SchemaValidationError) as exc:
        validate_json(value, PERSON)
    assert exc.value.errors == errors
    assert "$.age" in str(exc.value)


def test_valid_nested_object_and_optional_properties():
    validate_json(VALID, PERSON)
    validate_json(
        {**VALID, "nickname": None, "tags": [], "scores": {"a": 1.5}, "status": "active"},
        PERSON,
    )


def test_additional_properties_default_and_arrays_of_objects():
    assert get_validation_errors({"anything": 1}, {"type": "object"}) == []
    schema = {"type": "array", "items": PERSON}
    assert get_validation_errors([VALID, {"name": "B"}], schema) == [
        "$[1].age: missing required property"
    ]
    assert get_validation_errors({"x": 1}, {"additionalProperties": False}) == [
        "$.x: unexpected property"
    ]


@pytest.mark.parametrize(
    "value,options,valid",
    [
        (True, [1], False),
        (1, [True], False),
        (1, [1.0], True),
        (None, [None, "a"], True),
        ({"a": [True]}, [{"a": [1]}], False),
        ({"a": [1, 2]}, [{"a": [1, 2]}], True),
        ([1], [[1, 2]], False),
        ("a", [], False),
    ],
)
def test_enum_uses_json_equality(value, options, valid):
    assert (get_validation_errors({"v": value}, {
        "properties": {"v": {"enum": options}}
    }) == []) is valid
    assert (get_validation_errors(value, {"enum": options}) == []) is valid


def test_any_of_and_annotations():
    schema = {
        "title": "Choice",
        "description": "A string or integer",
        "anyOf": [{"type": "string"}, {"type": "integer"}],
    }
    validate_json("hello", schema)
    validate_json(2, schema)
    assert get_validation_errors([], schema) == ["$: does not match any allowed schema"]
    validate_json({"any": [1, None]}, {})


@pytest.mark.parametrize(
    "schema",
    [
        [],
        "object",
        {"type": "date"},
        {"type": []},
        {"type": ["string", "string"]},
        {"type": [{}]},
        {"properties": []},
        {"properties": {"a": 1}},
        {"properties": {1: {}}},
        {"required": "a"},
        {"required": [1]},
        {"required": ["a", "a"]},
        {"items": []},
        {"additionalProperties": "no"},
        {"enum": "a"},
        {"enum": [object()]},
        {"anyOf": []},
        {"anyOf": [False]},
        {"minimum": 1},
        {"properties": {"a": {"$ref": "#/x"}}},
        {"title": object()},
    ],
)
def test_invalid_schema_rejected(schema):
    with pytest.raises(JSONSchemaError):
        check_schema(schema)


def test_cyclic_data_and_schema():
    schema = {"type": "object"}
    schema["items"] = schema
    with pytest.raises(JSONSchemaError, match="cyclic"):
        check_schema(schema)
    value = []
    value.append(value)
    assert get_validation_errors(value, {}) == ["$: value is not valid JSON data"]


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ("  [1, 2, 3]\n", [1, 2, 3]),
        ("null", None),
        ("true", True),
        ("42", 42),
        ('"hello"', "hello"),
        ("\ufeff{\"a\": 1}", {"a": 1}),
        ('Here is the result: {"a": {"b": [1, 2]}}. Done.', {"a": {"b": [1, 2]}}),
        ("Items: [1, [2, 3], []] and more", [1, [2, 3], []]),
        ('{"a": 1} then {"b": 2}', {"a": 1}),
        ('[note] Result: {"a": 1}', {"a": 1}),
        ('[see {"a": 1}]', {"a": 1}),
        ("[unclosed note " + '{"a": 1}', {"a": 1}),
        (FENCE + 'json\n{"a": 1}\n' + FENCE, {"a": 1}),
        ("~~~JSON\n[1, 2]\n~~~", [1, 2]),
        (FENCE + '{"a": 1}' + FENCE, {"a": 1}),
        (FENCE + "\nnull\n" + FENCE, None),
        (FENCE + "json\ntrue\n" + FENCE, True),
        (FENCE + 'json\n{"a": 1}', {"a": 1}),
        (
            "[0, 0] preliminary\n" + FENCE + 'json\n{"chosen": true}\n' + FENCE,
            {"chosen": True},
        ),
        (
            FENCE + "python\nprint('hello')\n" + FENCE + "\n"
            + FENCE + 'json\n{"second": 2}\n' + FENCE,
            {"second": 2},
        ),
        (
            FENCE + "text\nnot data\n" + FENCE + '\nResult: {"fallback": 1}',
            {"fallback": 1},
        ),
        ('{bad} {"recovered": true}', {"recovered": True}),
    ],
)
def test_extract_json(text, expected):
    assert extract_json(text) == expected


def test_extract_json_handles_brackets_and_escapes_inside_strings():
    value = {"text": 'quote: "; braces: } ] { [; slash: \\', "nested": ["\\"]}
    encoded = json.dumps(value)
    assert extract_json("Result: " + encoded + " trailing") == value
    fenced_string = json.dumps({"text": FENCE + "json\n[1]\n" + FENCE})
    assert extract_json(fenced_string) == json.loads(fenced_string)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no structured data here",
        "42 items",
        '{"a": {"inner": 1},}',
        '{"a": {"inner": 1}',
        '[{"a": 1}',
        "{'a': 1}",
        "NaN",
        "Infinity",
        '{"a": NaN}',
        '{"a": 1e999}',
        None,
    ],
)
def test_extract_json_failure(text):
    with pytest.raises(JSONExtractionError):
        extract_json(text)



def test_valid_output_is_extracted_and_parsed(run_agent):
    text = "Result:\n" + FENCE + "json\n" + json.dumps(VALID) + "\n" + FENCE
    agent, provider, run = run_agent(
        [text], response_schema=PERSON, system_prompt="Be precise."
    )
    result = run()
    assert result.completed
    assert result.parsed_output == VALID
    assert json.loads(result.output) == VALID
    assert result.output == json.dumps(VALID)
    assert result.to_dict()["parsed_output"] == VALID
    assert provider.call_count == 1
    sent = provider.calls[0][0]
    assert sent[0].role is Role.SYSTEM
    assert sent[0].content.startswith("Be precise.\n\n")
    assert json.dumps(PERSON) in sent[0].content
    assert agent.memory.system_prompt == "Be precise."
    assert result.messages[-1].content == text


def test_schema_instruction_does_not_accumulate(run_agent):
    agent, provider, run = run_agent(
        [json.dumps(VALID), json.dumps(VALID)],
        response_schema=PERSON,
        config=RunConfig(max_messages=1),
    )
    run()
    second = run("Again")
    for messages, _ in provider.calls:
        assert sum(m.role is Role.SYSTEM for m in messages) == 1
        assert messages[0].content.count("JSON Schema") == 1
    assert agent.memory.system_prompt is None
    assert all(m.role is not Role.SYSTEM for m in second.messages)


def test_repair_prompt_lists_errors_and_recovers(run_agent):
    agent, provider, run = run_agent(
        ["not json", '{"name": "Ada", "age": "old", "extra": 1}', json.dumps(VALID)],
        response_schema=PERSON,
    )
    result = run()
    assert result.completed
    assert result.parsed_output == VALID
    assert provider.call_count == 3
    assert [step.index for step in result.steps] == [1, 2, 3]

    first_repair = provider.calls[1][0][-1]
    assert first_repair.role is Role.USER
    assert "no valid JSON found" in first_repair.content
    assert provider.calls[1][0][-2].content == "not json"

    second_repair = provider.calls[2][0][-1]
    assert "$.age: expected integer, got string" in second_repair.content
    assert "$.extra: unexpected property" in second_repair.content
    assert json.dumps(PERSON) in second_repair.content


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_exhausted_repairs_raise_typed_error(run_agent, limit):
    agent, provider, run = run_agent(
        ['{"name": "Ada"}'] * (limit + 1) + [json.dumps(VALID)],
        response_schema=PERSON,
        max_repair_attempts=limit,
    )
    with pytest.raises(StructuredOutputError) as exc:
        run()
    error = exc.value
    assert error.attempts == limit + 1
    assert provider.call_count == limit + 1
    assert error.errors == ["$.age: missing required property"]
    assert error.output == '{"name": "Ada"}'
    assert len(error.steps) == limit + 1
    assert "$.age: missing required property" in str(error)
    # The next run gets a fresh repair budget.
    assert run().parsed_output == VALID


def test_default_limit_is_two_repairs(run_agent):
    _, provider, run = run_agent(["bad", "bad", "bad", json.dumps(VALID)], response_schema=PERSON)
    with pytest.raises(StructuredOutputError):
        run()
    assert provider.call_count == 3


def test_tools_are_allowed_before_and_during_repair(run_agent):
    agent, provider, run = run_agent(
        [
            tool_call_message([("calculate", {"expression": "1 + 1"})], content="Checking"),
            "invalid final answer",
            tool_call_message([("calculate", {"expression": "2 + 2"})]),
            json.dumps(VALID),
        ],
        tools=[calculate],
        response_schema=PERSON,
    )
    result = run()
    assert result.completed
    assert len(result.tool_results) == 2
    assert [s.index for s in result.steps] == [1, 2, 3, 4]
    assert provider.calls[2][0][-1].role is Role.USER
    assert provider.calls[3][0][-1].role is Role.TOOL


def test_repair_has_separate_budget_from_max_steps(run_agent):
    _, provider, run = run_agent(
        ["bad", json.dumps(VALID)],
        response_schema=PERSON,
        config=RunConfig(max_steps=1),
    )
    result = run()
    assert result.completed
    assert provider.call_count == 2


def test_max_steps_still_stops_tool_loop(run_agent):
    _, provider, run = run_agent(
        [tool_call_message([("calculate", {"expression": "1 + 1"})])],
        tools=[calculate],
        response_schema=PERSON,
        config=RunConfig(max_steps=1),
    )
    result = run()
    assert result.termination_reason == "max_steps_reached"
    assert result.parsed_output is None
    assert provider.call_count == 1


@pytest.mark.parametrize("direct", [False, True])
def test_per_run_overrides(run_agent, direct):
    agent, provider, run = run_agent(
        ["[1, 2, 3]"],
        response_schema=PERSON,
        runtime_direct=direct,
        run_kwargs={"response_schema": {"type": "array", "items": {"type": "integer"}}},
    )
    assert run().parsed_output == [1, 2, 3]
    assert agent.response_schema == PERSON


def test_per_run_repair_override(run_agent):
    agent, provider, run = run_agent(
        ["bad", json.dumps(VALID)],
        response_schema=PERSON,
        run_kwargs={"max_repair_attempts": 0},
    )
    with pytest.raises(StructuredOutputError):
        run()
    assert provider.call_count == 1


def test_nullable_and_empty_schema(run_agent):
    _, _, run = run_agent(["null"], response_schema={"type": "null"})
    result = run()
    assert result.completed and result.output == "null" and result.parsed_output is None

    _, _, run_empty = run_agent(["false"], response_schema={})
    assert run_empty().parsed_output is False


def test_without_schema_preserves_plain_text(run_agent):
    _, provider, run = run_agent(["Plain text answer."])
    result = run()
    assert result.output == "Plain text answer."
    assert result.parsed_output is None
    assert [m.role for m in provider.calls[0][0]] == [Role.USER]


def test_provider_failure_during_repair(run_agent):
    _, _, run = run_agent(["bad", RuntimeError("offline")], response_schema=PERSON)
    result = run()
    assert result.termination_reason == "error"
    assert result.error == "RuntimeError: offline"
    assert len(result.steps) == 1


def test_structured_output_with_provider_retries(run_agent):
    _, provider, run = run_agent(
        [ConnectionError("temporary"), "bad", Message.assistant(json.dumps(VALID))],
        response_schema=PERSON,
        config=RunConfig(
            provider_retry=RetryPolicy(
                max_attempts=2, base_delay=0, retry_on=(ConnectionError,), sleep=lambda _: None
            ),
            provider_timeout=5,
        ),
    )
    result = run()
    assert result.completed, result.error
    assert result.parsed_output == VALID
    assert provider.call_count == 3
    assert all(call[0][0].role is Role.SYSTEM for call in provider.calls)


@pytest.mark.parametrize("limit", [-1, 1.5, True, None, "2"])
def test_invalid_repair_limit(limit):
    with pytest.raises(ValueError, match="max_repair_attempts"):
        Agent(MockProvider(), response_schema=PERSON, max_repair_attempts=limit)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_invalid_run_schema_does_not_change_memory(asynchronous):
    provider = MockProvider()
    agent = Agent(provider)
    kwargs = {"response_schema": {"type": "invalid"}}
    with pytest.raises(JSONSchemaError):
        if asynchronous:
            asyncio.run(agent.arun("hello", **kwargs))
        else:
            agent.run("hello", **kwargs)
    assert agent.memory.messages == []
    assert provider.call_count == 0


def test_agent_copies_schema_and_accepts_mappings():
    schema = {"type": "object", "required": ["a"]}
    agent = Agent(MockProvider(['{"a": 1}']), response_schema=MappingProxyType(schema))
    schema["required"].append("b")
    assert agent.run("hello").parsed_output == {"a": 1}
    with pytest.raises(JSONSchemaError):
        Agent(MockProvider(), response_schema={"type": "invalid"})


def test_structured_exports():
    names = [
        "JSONExtractionError",
        "JSONSchemaError",
        "SchemaValidationError",
        "StructuredOutputError",
        "check_schema",
        "extract_json",
        "get_validation_errors",
        "validate_json",
    ]
    for name in names:
        assert name in agent_runtime.__all__
        assert getattr(agent_runtime, name) is not None

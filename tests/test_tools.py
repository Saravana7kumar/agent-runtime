from typing import Literal, Optional

import pytest

from agent_runtime import (
    ToolCall,
    ToolNotFoundError,
    ToolRegistry,
    ToolValidationError,
    as_tool,
    tool,
    type_to_schema,
)


@tool
def add(a: int, b: int = 0) -> int:
    """Add two integers.

    Args:
        a: First integer.
        b: Second integer, defaults to zero.
    """
    return a + b


@tool(name="greet", description="Greet someone")
def _greet(name: str, excited: bool = False) -> str:
    return f"Hello, {name}" + ("!" if excited else ".")


def test_schema_inference_types_defaults_and_docs():
    t = as_tool(add)
    assert t.name == "add"
    assert t.description == "Add two integers."
    params = t.parameters
    assert params["type"] == "object"
    assert params["required"] == ["a"]
    assert params["properties"]["a"] == {"type": "integer", "description": "First integer."}
    assert params["properties"]["b"]["default"] == 0
    assert params["properties"]["b"]["description"] == "Second integer, defaults to zero."
    assert t.schema["function"]["name"] == "add"


def test_decorator_with_options_and_function_still_callable():
    assert _greet("Sam") == "Hello, Sam."
    t = as_tool(_greet)
    assert t.name == "greet"
    assert t.description == "Greet someone"


def test_decorated_function_remains_callable():
    assert add(2, 3) == 5


def test_complex_type_schemas():
    assert type_to_schema(list[str]) == {"type": "array", "items": {"type": "string"}}
    assert type_to_schema(dict[str, int]) == {
        "type": "object",
        "additionalProperties": {"type": "integer"},
    }
    assert type_to_schema(Optional[float]) == {"type": ["number", "null"]}
    assert type_to_schema(str | None) == {"type": ["string", "null"]}
    assert type_to_schema(Literal["a", "b"]) == {"enum": ["a", "b"], "type": "string"}
    assert type_to_schema(int | str) == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_validation_applies_defaults():
    t = as_tool(add)
    assert t.validate({"a": 4}) == {"a": 4, "b": 0}


def test_validation_missing_required():
    with pytest.raises(ToolValidationError, match="missing required argument\\(s\\): a"):
        as_tool(add).validate({"b": 1})


def test_validation_wrong_type_rejects_bool_for_int():
    with pytest.raises(ToolValidationError, match="must be of type integer"):
        as_tool(add).validate({"a": True})
    with pytest.raises(ToolValidationError, match="must be of type integer"):
        as_tool(add).validate({"a": "3"})


def test_validation_unexpected_argument():
    with pytest.raises(ToolValidationError, match="unexpected argument"):
        as_tool(add).validate({"a": 1, "c": 2})


def test_validation_accepts_json_string_arguments():
    assert as_tool(add).invoke('{"a": 2, "b": 5}') == 7
    with pytest.raises(ToolValidationError, match="not valid JSON"):
        as_tool(add).validate("{bad")


def test_var_kwargs_allows_extra_arguments():
    @tool
    def collect(prefix: str, **rest: str) -> str:
        return prefix + ",".join(sorted(rest))

    t = as_tool(collect)
    assert t.parameters["additionalProperties"] is True
    assert t.invoke({"prefix": "x:", "b": "2", "a": "1"}) == "x:a,b"


def test_plain_function_can_be_wrapped():
    def shout(text: str) -> str:
        """Uppercase text."""
        return text.upper()

    t = as_tool(shout)
    assert t.name == "shout"
    assert t.description == "Uppercase text."
    assert t.invoke({"text": "hi"}) == "HI"


# --- registry --------------------------------------------------------------- #
def test_registry_register_lookup_and_names():
    reg = ToolRegistry([add])
    reg.register(_greet)
    assert reg.names == ["add", "greet"]
    assert "add" in reg and len(reg) == 2
    assert reg.get("greet").name == "greet"
    assert [s["function"]["name"] for s in reg.schemas()] == ["add", "greet"]


def test_registry_duplicate_and_replace():
    reg = ToolRegistry([add])
    with pytest.raises(ValueError, match="already registered"):
        reg.register(add)
    reg.register(add, replace=True)
    assert len(reg) == 1


def test_registry_register_under_alias_and_unregister():
    reg = ToolRegistry()
    reg.register(add, name="sum")
    assert "sum" in reg and "add" not in reg
    reg.unregister("sum")
    with pytest.raises(ToolNotFoundError):
        reg.get("sum")
    with pytest.raises(ToolNotFoundError):
        reg.unregister("sum")


def test_registry_execute_success_serializes_output():
    reg = ToolRegistry([add])
    result = reg.execute(ToolCall("c1", "add", {"a": 2, "b": 3}))
    assert result.ok and result.content == "5" and result.tool_call_id == "c1"


def test_registry_unknown_tool_returns_error_result():
    reg = ToolRegistry([add])
    result = reg.execute(ToolCall("c1", "nope", {}))
    assert not result.ok
    assert result.error_type == "ToolNotFoundError"
    assert "unknown tool 'nope'" in result.error and "add" in result.error


def test_registry_validation_error_returns_error_result():
    reg = ToolRegistry([add])
    result = reg.execute(ToolCall("c1", "add", {}))
    assert not result.ok and result.error_type == "ToolValidationError"


def test_registry_exception_in_tool_is_captured():
    @tool
    def boom() -> str:
        raise RuntimeError("kaboom")

    result = ToolRegistry([boom]).execute(ToolCall("c1", "boom", {}))
    assert not result.ok
    assert result.error == "RuntimeError: kaboom"
    assert result.error_type == "RuntimeError"


def test_registry_serializes_structured_results():
    @tool
    def info() -> dict:
        return {"ok": True, "items": [1, 2]}

    result = ToolRegistry([info]).execute(ToolCall("c1", "info", {}))
    assert result.content == '{"ok": true, "items": [1, 2]}'

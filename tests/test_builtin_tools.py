import pytest

from agent_runtime import Scratchpad, ToolCall, ToolRegistry, builtin_tools, safe_eval
from agent_runtime.builtin_tools import UnsafeExpressionError, parse_path


def run(reg, name, **args):
    return reg.execute(ToolCall("c", name, args))


# --- calculator ------------------------------------------------------------- #
@pytest.mark.parametrize(
    "expr,expected",
    [
        ("1 + 2 * 3", 7),
        ("(2 + 3) * 4", 20),
        ("7 // 2", 3),
        ("7 % 2", 1),
        ("2 ** 10", 1024),
        ("-5 + 2", -3),
        ("sqrt(16)", 4.0),
        ("max(1, 9, 3)", 9),
        ("round(2.567, 2)", 2.57),
    ],
)
def test_safe_eval(expr, expected):
    assert safe_eval(expr) == expected


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('ls')",
        "open('/etc/passwd')",
        "(1).__class__",
        "[1, 2]",
        "lambda: 1",
        "'a' * 3",
        "x + 1",
        "2 ** 100000",
    ],
)
def test_safe_eval_rejects_unsafe(expr):
    with pytest.raises((UnsafeExpressionError, ValueError)):
        safe_eval(expr)


def test_calculate_tool_output_and_errors():
    reg = ToolRegistry(builtin_tools())
    assert run(reg, "calculate", expression="10 / 4").content == "2.5"
    assert run(reg, "calculate", expression="8 / 2").content == "4"
    bad = run(reg, "calculate", expression="1 / 0")
    assert not bad.ok and bad.error_type == "ZeroDivisionError"
    unsafe = run(reg, "calculate", expression="__import__('os')")
    assert not unsafe.ok


# --- json extractor --------------------------------------------------------- #
DOC = '{"user": {"name": "Asha", "tags": ["x", "y"]}, "items": [{"id": 7}], "odd.key": 1}'


def test_json_extract_paths():
    reg = ToolRegistry(builtin_tools())
    assert run(reg, "json_extract", document=DOC, path="user.name").content == "Asha"
    assert run(reg, "json_extract", document=DOC, path="$.user.tags[1]").content == "y"
    assert run(reg, "json_extract", document=DOC, path="items[0].id").content == "7"
    assert run(reg, "json_extract", document=DOC, path="$['odd.key']").content == "1"
    assert run(reg, "json_extract", document=DOC, path="user").content == '{"name": "Asha", "tags": ["x", "y"]}'
    assert run(reg, "json_extract", document=DOC).content.startswith("{")


def test_json_extract_errors():
    reg = ToolRegistry(builtin_tools())
    assert not run(reg, "json_extract", document="{bad", path="a").ok
    missing = run(reg, "json_extract", document=DOC, path="user.age")
    assert not missing.ok and missing.error_type == "KeyError"
    oob = run(reg, "json_extract", document=DOC, path="items[5]")
    assert not oob.ok and oob.error_type == "IndexError"


def test_parse_path():
    assert parse_path("$") == []
    assert parse_path("a.b[0]['c.d']") == ["a", "b", 0, "c.d"]


# --- scratchpad ------------------------------------------------------------- #
def test_scratchpad_tools():
    pad = Scratchpad()
    reg = ToolRegistry(builtin_tools(pad))
    assert reg.names == [
        "calculate",
        "json_extract",
        "scratchpad_write",
        "scratchpad_read",
        "scratchpad_list",
        "scratchpad_delete",
    ]
    assert run(reg, "scratchpad_write", key="plan", value="ship it").ok
    assert run(reg, "scratchpad_read", key="plan").content == "ship it"
    assert run(reg, "scratchpad_list").content == '["plan"]'
    assert run(reg, "scratchpad_delete", key="plan").content == "deleted 'plan'"
    missing = run(reg, "scratchpad_read", key="plan")
    assert not missing.ok and missing.error_type == "KeyError"
    assert pad.data == {}


def test_scratchpad_limits():
    pad = Scratchpad(max_entries=1, max_value_chars=5)
    pad.write("a", "12345")
    with pytest.raises(ValueError, match="full"):
        pad.write("b", "x")
    with pytest.raises(ValueError, match="too large"):
        pad.write("a", "123456")


def test_scratchpad_schema_has_docs():
    schema = ToolRegistry(builtin_tools()).get("scratchpad_write").parameters
    assert schema["required"] == ["key", "value"]
    assert schema["properties"]["key"]["description"] == "Name of the note."

"""Safe, dependency-free built-in tools."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from typing import Any

from .tools import Tool, as_tool, tool

# --------------------------------------------------------------------------- #
# Safe arithmetic evaluator (AST based, never uses eval)
# --------------------------------------------------------------------------- #
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_MAX_POW_EXPONENT = 1000
_MAX_EXPRESSION_LENGTH = 500


class UnsafeExpressionError(ValueError):
    """Raised when an expression uses disallowed syntax."""


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError(f"unsupported constant: {node.value!r}")
        return node.value
    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise UnsafeExpressionError(f"unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW_EXPONENT:
            raise UnsafeExpressionError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise UnsafeExpressionError("only whitelisted math functions are allowed")
        if node.keywords:
            raise UnsafeExpressionError("keyword arguments are not allowed")
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise UnsafeExpressionError(f"unsupported syntax: {type(node).__name__}")


def safe_eval(expression: str) -> int | float:
    """Evaluate an arithmetic expression safely using the AST."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression: {exc.msg}") from None
    result = _eval_node(tree)
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        # Keep results like 4.0 readable only when produced by division? Keep as-is.
        pass
    return result


@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression safely (+, -, *, /, //, %, **, parentheses, sqrt, round, min, max, abs, pi, e).

    Args:
        expression: The arithmetic expression to evaluate, e.g. "(2 + 3) * 4".
    """
    value = safe_eval(expression)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# --------------------------------------------------------------------------- #
# JSON path extractor
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"\.([^.\[\]]+)|\[(\d+|\"[^\"]*\"|'[^']*')\]|([^\.\[\]]+)")


def parse_path(path: str) -> list[str | int]:
    """Parse ``a.b[0].c`` / ``$[0]['k']`` style paths into keys and indices."""
    path = path.strip()
    if path in ("", "$"):
        return []
    if path.startswith("$"):
        path = path[1:]
    parts: list[str | int] = []
    pos = 0
    while pos < len(path):
        m = _TOKEN.match(path, pos)
        if not m or m.end() == pos:
            raise ValueError(f"invalid path syntax near: {path[pos:]!r}")
        dot_key, bracket, bare = m.groups()
        if bracket is not None:
            if bracket.isdigit():
                parts.append(int(bracket))
            else:
                parts.append(bracket[1:-1])
        else:
            parts.append(dot_key if dot_key is not None else bare)
        pos = m.end()
    return parts


@tool
def json_extract(document: str, path: str = "$") -> str:
    """Extract a value from a JSON document using a dotted/bracket path.

    Args:
        document: A JSON document as text.
        path: Path such as "user.name", "items[0].id", or "$['odd.key']". Defaults to the root.
    """
    try:
        data = json.loads(document)
    except json.JSONDecodeError as exc:
        raise ValueError(f"document is not valid JSON: {exc.msg}") from None
    current = data
    for part in parse_path(path):
        if isinstance(part, int):
            if not isinstance(current, list):
                raise KeyError(f"cannot index non-array with [{part}]")
            if part >= len(current):
                raise IndexError(f"index [{part}] out of range")
            current = current[part]
        else:
            if isinstance(current, list) and part.isdigit():
                current = current[int(part)]
                continue
            if not isinstance(current, dict):
                raise KeyError(f"cannot look up key {part!r} on {type(current).__name__}")
            if part not in current:
                raise KeyError(f"key {part!r} not found")
            current = current[part]
    return current if isinstance(current, str) else json.dumps(current, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# In-memory scratchpad
# --------------------------------------------------------------------------- #
class Scratchpad:
    """A small key/value note store exposed as agent tools."""

    def __init__(self, max_entries: int = 100, max_value_chars: int = 10_000) -> None:
        self.max_entries = max_entries
        self.max_value_chars = max_value_chars
        self._data: dict[str, str] = {}

    @property
    def data(self) -> dict[str, str]:
        return dict(self._data)

    def write(self, key: str, value: str) -> str:
        """Store a note under a key, overwriting any existing value.

        Args:
            key: Name of the note.
            value: Text to store.
        """
        if key not in self._data and len(self._data) >= self.max_entries:
            raise ValueError("scratchpad is full")
        if len(value) > self.max_value_chars:
            raise ValueError("value too large for scratchpad")
        self._data[key] = value
        return f"saved '{key}'"

    def read(self, key: str) -> str:
        """Read a previously stored note.

        Args:
            key: Name of the note.
        """
        if key not in self._data:
            raise KeyError(f"no note named '{key}'")
        return self._data[key]

    def list_keys(self) -> list[str]:
        """List the names of all stored notes."""
        return sorted(self._data)

    def delete(self, key: str) -> str:
        """Delete a stored note.

        Args:
            key: Name of the note.
        """
        if key not in self._data:
            raise KeyError(f"no note named '{key}'")
        del self._data[key]
        return f"deleted '{key}'"

    def tools(self) -> list[Tool]:
        """Return the scratchpad operations as registrable tools."""
        return [
            as_tool(self.write, name="scratchpad_write"),
            as_tool(self.read, name="scratchpad_read"),
            as_tool(self.list_keys, name="scratchpad_list"),
            as_tool(self.delete, name="scratchpad_delete"),
        ]


def builtin_tools(scratchpad: Scratchpad | None = None) -> list[Tool]:
    """All built-in tools: calculator, JSON extractor, and scratchpad ops."""
    pad = scratchpad if scratchpad is not None else Scratchpad()
    return [as_tool(calculate), as_tool(json_extract), *pad.tools()]

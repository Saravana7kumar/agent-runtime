"""Structured output: a JSON Schema subset, JSON extraction, and repair prompts."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .types import AgentStep, Message, Role

Schema = Mapping[str, Any]

_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}
_KEYWORDS = {
    "type", "properties", "required", "items", "enum", "additionalProperties", "anyOf",
}
_ANNOTATIONS = {
    "$schema", "$id", "$comment", "title", "description", "default", "examples",
    "deprecated", "readOnly", "writeOnly",
}
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FENCE = re.compile(r"`{3,}|~{3,}")
_LANGUAGE = re.compile(r"[A-Za-z0-9_+.-]+(?=\s)")


class StructuredOutputError(RuntimeError):
    """Raised when the model fails to produce output matching the response schema."""

    def __init__(
        self,
        message: str,
        *,
        errors: Sequence[str] = (),
        output: str = "",
        attempts: int = 0,
        steps: Sequence[AgentStep] = (),
    ) -> None:
        self.errors = list(errors)
        self.output = output
        self.attempts = attempts
        self.steps = list(steps)
        super().__init__(message)


class JSONSchemaError(ValueError):
    """Raised when a schema definition is invalid or uses unsupported constraints."""


class JSONExtractionError(ValueError):
    """Raised when model text contains no valid JSON value."""


class SchemaValidationError(ValueError):
    """Raised when a value does not satisfy a schema; lists every problem in errors."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


def _property_path(path: str, key: str) -> str:
    if isinstance(key, str) and _IDENTIFIER.match(key):
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key, ensure_ascii=False, default=str)}]"


def _is_json(value: Any, seen: set[int] | None = None) -> bool:
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, dict)):
        active = set() if seen is None else seen
        if id(value) in active:
            return False
        active.add(id(value))
        try:
            if isinstance(value, list):
                return all(_is_json(v, active) for v in value)
            return all(isinstance(k, str) and _is_json(v, active) for k, v in value.items())
        finally:
            active.remove(id(value))
    return False


def check_schema(schema: Schema) -> None:
    """Check that schema is a valid definition in the supported JSON Schema subset."""

    def check(node: Any, path: str, active: set[int]) -> None:
        if not isinstance(node, Mapping):
            raise JSONSchemaError(f"{path}: schema must be an object")
        if id(node) in active:
            raise JSONSchemaError(f"{path}: cyclic schema definitions are not supported")
        active.add(id(node))
        try:
            for key in node:
                if not isinstance(key, str):
                    raise JSONSchemaError(f"{path}: schema keys must be strings")
                if key not in _KEYWORDS and key not in _ANNOTATIONS:
                    raise JSONSchemaError(f"{path}: unsupported schema keyword '{key}'")
            if "type" in node:
                kind = node["type"]
                kinds = kind if isinstance(kind, list) else [kind]
                if (
                    not kinds
                    or any(not isinstance(k, str) or k not in _TYPES for k in kinds)
                    or len(set(kinds)) != len(kinds)
                ):
                    raise JSONSchemaError(f"{path}.type: invalid type {kind!r}")
            if "properties" in node:
                props = node["properties"]
                if not isinstance(props, Mapping):
                    raise JSONSchemaError(f"{path}.properties: must be an object")
                for name, child in props.items():
                    if not isinstance(name, str):
                        raise JSONSchemaError(f"{path}.properties: property names must be strings")
                    check(child, _property_path(f"{path}.properties", name), active)
            if "required" in node:
                required = node["required"]
                if (
                    not isinstance(required, list)
                    or any(not isinstance(k, str) for k in required)
                    or len(set(required)) != len(required)
                ):
                    raise JSONSchemaError(f"{path}.required: must be a list of unique strings")
            if "items" in node:
                check(node["items"], f"{path}.items", active)
            if "additionalProperties" in node:
                extra = node["additionalProperties"]
                if not isinstance(extra, bool):
                    check(extra, f"{path}.additionalProperties", active)
            if "enum" in node:
                values = node["enum"]
                if not isinstance(values, list) or not _is_json(values):
                    raise JSONSchemaError(f"{path}.enum: must be a list of JSON values")
            if "anyOf" in node:
                options = node["anyOf"]
                if not isinstance(options, list) or not options:
                    raise JSONSchemaError(f"{path}.anyOf: must be a non-empty list of schemas")
                for i, option in enumerate(options):
                    check(option, f"{path}.anyOf[{i}]", active)
            for key in _ANNOTATIONS.intersection(node):
                if not _is_json(node[key]):
                    raise JSONSchemaError(f"{path}.{key}: annotation must be a JSON value")
        finally:
            active.remove(id(node))

    try:
        check(schema, "$", set())
    except RecursionError:
        raise JSONSchemaError("schema is nested too deeply") from None


def _snapshot(schema: Schema) -> dict[str, Any]:
    check_schema(schema)

    def convert(node: Mapping[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in node.items():
            if key == "properties":
                result[key] = {name: convert(child) for name, child in value.items()}
            elif key == "items":
                result[key] = convert(value)
            elif key == "additionalProperties" and not isinstance(value, bool):
                result[key] = convert(value)
            elif key == "anyOf":
                result[key] = [convert(child) for child in value]
            else:
                result[key] = copy.deepcopy(value)
        return result

    return convert(schema)


def _equal(left: Any, right: Any) -> bool:
    """JSON equality, which distinguishes booleans from numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if type(left) is not type(right):
        return False
    return bool(left == right)


def _matches(value: Any, kind: str) -> bool:
    if kind == "null":
        return value is None
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "integer":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if kind == "number":
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))
    if kind == "string":
        return isinstance(value, str)
    if kind == "array":
        return isinstance(value, list)
    if kind == "object":
        return isinstance(value, dict)
    return False


def _describe(value: Any) -> str:
    for kind in ("null", "boolean", "integer", "number", "string", "array", "object"):
        if _matches(value, kind):
            return kind
    return type(value).__name__


def _validate(value: Any, schema: Schema, path: str, errors: list[str]) -> None:
    if "type" in schema:
        kind = schema["type"]
        kinds = [kind] if isinstance(kind, str) else list(kind)
        if not any(_matches(value, k) for k in kinds):
            errors.append(f"{path}: expected {' or '.join(kinds)}, got {_describe(value)}")
            return
    if "enum" in schema and not any(_equal(value, option) for option in schema["enum"]):
        options = json.dumps(schema["enum"], ensure_ascii=False)
        errors.append(f"{path}: expected one of {options}")
    if "anyOf" in schema:
        matched = False
        for option in schema["anyOf"]:
            suberrors: list[str] = []
            _validate(value, option, path, suberrors)
            if not suberrors:
                matched = True
                break
        if not matched:
            errors.append(f"{path}: does not match any allowed schema")
    if isinstance(value, dict):
        props: Mapping[str, Any] = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{_property_path(path, name)}: missing required property")
        extra = schema.get("additionalProperties", True)
        for name, item in value.items():
            child_path = _property_path(path, name)
            if name in props:
                _validate(item, props[name], child_path, errors)
            elif extra is False:
                errors.append(f"{child_path}: unexpected property")
            elif isinstance(extra, Mapping):
                _validate(item, extra, child_path, errors)
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            _validate(item, schema["items"], f"{path}[{i}]", errors)


def get_validation_errors(value: Any, schema: Schema) -> list[str]:
    """Return all validation errors for value; an empty list means it is valid."""
    check_schema(schema)
    errors: list[str] = []
    try:
        if not _is_json(value):
            return ["$: value is not valid JSON data"]
        _validate(value, schema, "$", errors)
    except RecursionError:
        return ["$: value is nested too deeply"]
    return errors


def validate_json(value: Any, schema: Schema) -> None:
    """Raise SchemaValidationError if value does not match schema."""
    errors = get_validation_errors(value, schema)
    if errors:
        raise SchemaValidationError(errors)


_MISSING = object()


def _reject_constant(name: str) -> Any:
    raise ValueError(f"invalid JSON constant: {name}")


def _parse_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("JSON number is out of range")
    return value


def _try_load(text: str) -> Any:
    try:
        return json.loads(text, parse_constant=_reject_constant, parse_float=_parse_float)
    except (ValueError, RecursionError):
        return _MISSING


def _balanced_end(text: str, start: int) -> tuple[int | None, int]:
    """Find the exclusive end of a balanced container starting at start."""
    stack: list[str] = []
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]"):
            if not stack or stack[-1] != ch:
                return None, i
            stack.pop()
            if not stack:
                return i + 1, i + 1
    return None, len(text)


def _looks_like_json_container(text: str, start: int) -> bool:
    rest = text[start + 1 :].lstrip()
    if not rest:
        return True
    first = rest[0]
    if text[start] == "{":
        return first in ('"', "'", "}")
    if first in ('"', "'", "{", "[", "]", "-") or first.isdigit():
        return True
    return re.match(r"(?:true|false|null)\b", rest) is not None


def _scan_containers(text: str) -> tuple[Any, str] | None:
    i = 0
    opener = re.compile(r"[\[{]")
    while i < len(text):
        match = opener.search(text, i)
        if match is None:
            return None
        start = match.start()
        end, position = _balanced_end(text, start)
        json_like = _looks_like_json_container(text, start)
        if end is not None:
            fragment = text[start:end]
            value = _try_load(fragment)
            if value is not _MISSING:
                return value, fragment
            # Do not salvage a nested fragment from a malformed JSON container.
            i = end if json_like else start + 1
            continue
        if json_like:
            if position >= len(text):
                # The rest of the text is a truncated JSON value.
                return None
            i = position + 1
        else:
            i = start + 1
    return None


def _fenced_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    pos = 0
    while True:
        opening = _FENCE.search(text, pos)
        if opening is None:
            break
        fence = opening.group(0)
        close = text.find(fence, opening.end())
        if close < 0:
            break
        blocks.append(text[opening.end() : close])
        pos = close + len(fence)
    return blocks


def _extract(text: str) -> tuple[Any, str]:
    if not isinstance(text, str):
        raise JSONExtractionError("model output is not text")
    stripped = text.strip().lstrip("\ufeff").strip()

    whole = _try_load(stripped)
    if whole is not _MISSING:
        return whole, stripped

    for block in _fenced_blocks(stripped):
        body = block.strip()
        candidates = [body]
        language = _LANGUAGE.match(body)
        if language is not None:
            candidates.append(body[language.end() :].strip())
        for candidate in candidates:
            value = _try_load(candidate)
            if value is not _MISSING:
                return value, candidate
        found = _scan_containers(candidates[-1])
        if found is not None:
            return found

    found = _scan_containers(stripped)
    if found is not None:
        return found
    raise JSONExtractionError("no valid JSON found in model output")


def extract_json(text: str) -> Any:
    """Extract JSON from model text.

    Accepts a complete JSON value, prefers valid fenced code blocks, and otherwise
    returns the first balanced JSON object or array embedded in surrounding text.
    """
    return _extract(text)[0]


def validate_repair_attempts(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("max_repair_attempts must be an integer >= 0")


class StructuredOutputSession:
    """Per-run state shared by the synchronous and asynchronous runtimes."""

    def __init__(self, schema: Schema, max_repair_attempts: int = 2) -> None:
        validate_repair_attempts(max_repair_attempts)
        self.schema = _snapshot(schema)
        self.max_repair_attempts = max_repair_attempts
        self.attempts = 0
        self.repairs = 0
        self.parsed: Any = None
        self._instruction = (
            "When giving your final answer, return only valid JSON matching this JSON Schema. "
            "Tool calls are still allowed before the final answer.\n"
            + json.dumps(self.schema, ensure_ascii=False)
        )

    def messages(self, messages: list[Message]) -> list[Message]:
        """Return provider messages with a transient schema instruction."""
        result = list(messages)
        if result and result[0].role is Role.SYSTEM:
            first = result[0]
            content = (
                f"{first.content}\n\n{self._instruction}"
                if first.content
                else self._instruction
            )
            result[0] = replace(first, content=content)
        else:
            result.insert(0, Message.system(self._instruction))
        return result

    def check(
        self, content: str, steps: Sequence[AgentStep]
    ) -> tuple[str | None, Message | None]:
        """Return extracted JSON on success, or a repair message on failure.

        Raises StructuredOutputError when no repair attempts remain.
        """
        self.attempts += 1
        try:
            value, fragment = _extract(content)
            errors = get_validation_errors(value, self.schema)
        except JSONExtractionError as exc:
            value, fragment = None, ""
            errors = [str(exc)]
        if not errors:
            self.parsed = value
            return fragment, None
        if self.repairs >= self.max_repair_attempts:
            raise StructuredOutputError(
                f"structured output validation failed after {self.attempts} attempt(s): "
                + "; ".join(errors),
                errors=errors,
                output=content,
                attempts=self.attempts,
                steps=steps,
            )
        self.repairs += 1
        details = "\n".join(f"- {error}" for error in errors)
        repair = Message.user(
            "Your previous final answer was invalid:\n"
            f"{details}\n"
            "Correct these errors and return only valid JSON matching this JSON Schema:\n"
            + json.dumps(self.schema, ensure_ascii=False)
        )
        return None, repair


def start_structured_output(
    agent: Any,
    response_schema: Schema | None = None,
    max_repair_attempts: int | None = None,
) -> StructuredOutputSession | None:
    if max_repair_attempts is not None:
        validate_repair_attempts(max_repair_attempts)
    default_schema = getattr(agent, "response_schema", None)
    schema = response_schema if response_schema is not None else default_schema
    if schema is None:
        return None
    limit = (
        max_repair_attempts
        if max_repair_attempts is not None
        else getattr(agent, "max_repair_attempts", 2)
    )
    return StructuredOutputSession(schema, limit)

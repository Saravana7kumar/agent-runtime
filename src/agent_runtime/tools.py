"""Tool decorator, JSON Schema inference, and the tool registry."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import types as _types
import typing
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Union, get_args, get_origin

from .providers import is_async_callable
from .retry import RetryPolicy, aretry_call, retry_call
from .types import ToolCall, ToolResult

_ARG_SECTION = re.compile(r"^\s*(Args|Arguments|Parameters)\s*:\s*$")
_SECTION_END = re.compile(r"^\s*(Returns|Raises|Yields|Examples?|Notes?|Attributes)\s*:\s*$")
_ARG_LINE = re.compile(r"^\s*(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")


class ToolError(Exception):
    """Base class for tool-related errors."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail schema validation."""


class ToolNotFoundError(ToolError):
    """Raised when a tool name is not registered."""


# --------------------------------------------------------------------------- #
# Docstring parsing
# --------------------------------------------------------------------------- #
def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return ``(summary, {param: description})`` from a Google-style docstring."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary_lines: list[str] = []
    params: dict[str, str] = {}
    i = 0
    while i < len(lines) and not _ARG_SECTION.match(lines[i]) and not _SECTION_END.match(lines[i]):
        summary_lines.append(lines[i].strip())
        i += 1
    summary = " ".join(s for s in summary_lines if s).strip()
    if i < len(lines) and _ARG_SECTION.match(lines[i]):
        i += 1
        current: str | None = None
        while i < len(lines) and not _SECTION_END.match(lines[i]):
            m = _ARG_LINE.match(lines[i])
            if m and lines[i].strip():
                current = m.group(1).lstrip("*")
                params[current] = m.group(2).strip()
            elif current and lines[i].strip():
                params[current] = (params[current] + " " + lines[i].strip()).strip()
            i += 1
    return summary, params


# --------------------------------------------------------------------------- #
# Type -> JSON Schema
# --------------------------------------------------------------------------- #
_PRIMITIVES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    tuple: "array",
    set: "array",
    dict: "object",
    type(None): "null",
}


def type_to_schema(annotation: Any) -> dict[str, Any]:
    """Convert a Python type annotation into a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if isinstance(annotation, str):  # unresolved forward reference
        return {}
    if annotation in _PRIMITIVES:
        return {"type": _PRIMITIVES[annotation]}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (Union, _types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        nullable = len(non_none) != len(args)
        if len(non_none) == 1:
            schema = type_to_schema(non_none[0])
        else:
            schema = {"anyOf": [type_to_schema(a) for a in non_none]}
        if nullable:
            if isinstance(schema.get("type"), str):
                schema = {**schema, "type": [schema["type"], "null"]}
            else:
                schema = {"anyOf": [schema, {"type": "null"}]}
        return schema

    if origin is typing.Literal:
        values = list(args)
        schema: dict[str, Any] = {"enum": values}
        kinds = {_PRIMITIVES.get(type(v)) for v in values} - {None}
        if len(kinds) == 1:
            schema["type"] = kinds.pop()
        return schema

    if origin in (list, set, tuple, frozenset):
        schema = {"type": "array"}
        if args:
            if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
                schema["prefixItems"] = [type_to_schema(a) for a in args]
            else:
                schema["items"] = type_to_schema(args[0])
        return schema

    if origin is dict:
        schema = {"type": "object"}
        if len(args) == 2 and args[1] is not Any:
            schema["additionalProperties"] = type_to_schema(args[1])
        return schema

    return {}


def _matches_type(value: Any, schema: dict[str, Any]) -> bool:
    if "anyOf" in schema and not any(_matches_type(value, s) for s in schema["anyOf"]):
        return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    t = schema.get("type")
    if t is None:
        return True
    allowed = t if isinstance(t, list) else [t]
    for kind in allowed:
        if kind == "null" and value is None:
            return True
        if kind == "string" and isinstance(value, str):
            return True
        if kind == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if kind == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if kind == "boolean" and isinstance(value, bool):
            return True
        if kind == "array" and isinstance(value, (list, tuple)):
            items = schema.get("items")
            return items is None or all(_matches_type(v, items) for v in value)
        if kind == "object" and isinstance(value, dict):
            return True
    return False


def _describe_type(schema: dict[str, Any]) -> str:
    if "anyOf" in schema:
        return " | ".join(_describe_type(s) for s in schema["anyOf"])
    t = schema.get("type")
    if isinstance(t, list):
        return " | ".join(t)
    if t is None and "enum" in schema:
        return "one of " + ", ".join(map(repr, schema["enum"]))
    return t or "any"


# --------------------------------------------------------------------------- #
# Tool
# --------------------------------------------------------------------------- #
@dataclass
class Tool:
    """A callable wrapped with its inferred JSON Schema."""

    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict[str, Any]
    signature: inspect.Signature = field(repr=False)

    @property
    def schema(self) -> dict[str, Any]:
        """OpenAI-style function tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate(self, arguments: Any) -> dict[str, Any]:
        """Validate and bind ``arguments``; return kwargs ready for the call."""
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                raise ToolValidationError(f"arguments are not valid JSON: {exc.msg}") from None
        if not isinstance(arguments, dict):
            raise ToolValidationError("arguments must be a JSON object")

        props: dict[str, Any] = self.parameters.get("properties", {})
        required: list[str] = self.parameters.get("required", [])
        accepts_kwargs = bool(self.parameters.get("additionalProperties", False))

        missing = [r for r in required if r not in arguments]
        if missing:
            raise ToolValidationError(f"missing required argument(s): {', '.join(missing)}")

        if not accepts_kwargs:
            unknown = [k for k in arguments if k not in props]
            if unknown:
                raise ToolValidationError(f"unexpected argument(s): {', '.join(sorted(unknown))}")

        errors: list[str] = []
        for key, value in arguments.items():
            schema = props.get(key)
            if schema and not _matches_type(value, schema):
                errors.append(
                    f"argument '{key}' must be of type {_describe_type(schema)}, "
                    f"got {type(value).__name__}"
                )
        if errors:
            raise ToolValidationError("; ".join(errors))

        try:
            bound = self.signature.bind(**arguments)
        except TypeError as exc:
            raise ToolValidationError(str(exc)) from None
        bound.apply_defaults()
        return dict(bound.arguments)

    @property
    def is_async(self) -> bool:
        """Whether the underlying function is an asynchronous callable."""
        return is_async_callable(self.func)

    def _prepare_arguments(self, arguments: Any) -> dict[str, Any]:
        kwargs = self.validate(arguments)
        var_kw = [
            p.name
            for p in self.signature.parameters.values()
            if p.kind is inspect.Parameter.VAR_KEYWORD
        ]
        if var_kw:
            extra = kwargs.pop(var_kw[0], {})
            duplicates = kwargs.keys() & extra.keys()
            if duplicates:
                name = sorted(duplicates)[0]
                raise TypeError(f"multiple values for keyword argument '{name}'")
            kwargs = {**kwargs, **extra}
        return kwargs

    def invoke(self, arguments: Any) -> Any:
        kwargs = self._prepare_arguments(arguments)
        if self.is_async:
            raise ToolError(
                f"tool '{self.name}' is asynchronous; use AsyncAgentRuntime or Tool.ainvoke"
            )
        return self._invoke(kwargs)

    def _invoke(self, kwargs: dict[str, Any]) -> Any:
        return self.func(**kwargs)

    async def ainvoke(self, arguments: Any) -> Any:
        """Invoke asynchronously; synchronous functions run in a worker thread."""
        kwargs = self._prepare_arguments(arguments)
        return await self._ainvoke(kwargs)

    async def _ainvoke(self, kwargs: dict[str, Any]) -> Any:
        if self.is_async:
            value = self.func(**kwargs)
        else:
            value = await asyncio.to_thread(self.func, **kwargs)
        if inspect.isawaitable(value):
            value = await value
        return value


def _build_tool(func: Callable[..., Any], name: str | None, description: str | None) -> Tool:
    target = inspect.unwrap(func)
    try:
        hints = typing.get_type_hints(target)
    except Exception:  # unresolved annotations: fall back to raw values
        hints = getattr(target, "__annotations__", {})
    signature = inspect.signature(target)
    summary, param_docs = _parse_docstring(inspect.getdoc(target))

    properties: dict[str, Any] = {}
    required: list[str] = []
    clean_params: list[inspect.Parameter] = []
    for pname, param in signature.parameters.items():
        if pname in ("self", "cls") and not clean_params:
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            clean_params.append(param)
            continue
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            param = param.replace(kind=inspect.Parameter.POSITIONAL_OR_KEYWORD)
        clean_params.append(param)
        schema = type_to_schema(hints.get(pname, param.annotation))
        if pname in param_docs:
            schema["description"] = param_docs[pname]
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            try:
                json.dumps(param.default)
                schema["default"] = param.default
            except (TypeError, ValueError):
                schema["default"] = repr(param.default)
        properties[pname] = schema

    parameters = {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in clean_params
        ),
    }
    return Tool(
        name=name or getattr(target, "__name__", "tool"),
        description=description if description is not None else summary,
        func=func,
        parameters=parameters,
        signature=signature.replace(parameters=clean_params),
    )


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> Any:
    """Mark a function as an agent tool.

    Usable bare (``@tool``) or with options (``@tool(name="calc")``). The
    decorated function keeps working normally and gains a ``__tool__``
    attribute holding its :class:`Tool` metadata. Both ``def`` and ``async def``
    functions are supported.
    """

    def decorate(f: Callable[..., Any]) -> Callable[..., Any]:
        f.__tool__ = _build_tool(f, name, description)  # type: ignore[attr-defined]
        return f

    if func is not None:
        return decorate(func)
    return decorate


def as_tool(obj: Any, *, name: str | None = None, description: str | None = None) -> Tool:
    """Return the :class:`Tool` for a decorated function or wrap a plain callable."""
    existing = getattr(obj, "__tool__", None)
    if isinstance(existing, Tool) and name is None and description is None:
        return existing
    if not callable(obj):
        raise TypeError(f"{obj!r} is not callable")
    return _build_tool(obj, name, description)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
class ToolRegistry:
    """Holds tools by name and dispatches calls safely."""

    def __init__(self, tools: Iterable[Any] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, obj: Any, *, name: str | None = None, replace: bool = False) -> Tool:
        """Register a decorated function, plain callable, or :class:`Tool`."""
        t = obj if isinstance(obj, Tool) else as_tool(obj)
        key = name or t.name
        if key in self._tools and not replace:
            raise ValueError(f"tool '{key}' is already registered")
        if key != t.name:
            t = Tool(key, t.description, t.func, t.parameters, t.signature)
        self._tools[key] = t
        return t

    def unregister(self, name: str) -> None:
        if name not in self._tools:
            raise ToolNotFoundError(f"tool '{name}' is not registered")
        del self._tools[name]

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"tool '{name}' is not registered") from None

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """Tool schemas to send to a provider."""
        return [t.schema for t in self._tools.values()]

    def _lookup(self, call: ToolCall) -> Tool | ToolResult:
        try:
            return self.get(call.name)
        except ToolNotFoundError:
            available = ", ".join(self.names) or "none"
            return ToolResult(
                call.id,
                call.name,
                "",
                ok=False,
                error=f"unknown tool '{call.name}'. Available tools: {available}",
                error_type="ToolNotFoundError",
            )

    def execute(
        self,
        call: ToolCall,
        *,
        retry: RetryPolicy | None = None,
        timeout: float | None = None,
    ) -> ToolResult:
        """Run a tool call, converting every failure into a :class:`ToolResult`."""
        t = self._lookup(call)
        if isinstance(t, ToolResult):
            return t
        try:
            if retry is None and timeout is None:
                value = t.invoke(call.arguments)
            else:
                kwargs = t._prepare_arguments(call.arguments)
                if t.is_async:
                    raise ToolError(
                        f"tool '{t.name}' is asynchronous; use AsyncAgentRuntime or Tool.ainvoke"
                    )
                value = retry_call(
                    t._invoke,
                    kwargs,
                    policy=_tool_retry_policy(retry),
                    timeout=timeout,
                    operation=f"tool '{call.name}'",
                )
        except Exception as exc:  # tool body failed; keep the loop alive
            return _tool_failure(call, exc)
        return ToolResult(call.id, call.name, stringify(value), ok=True)

    async def aexecute(
        self,
        call: ToolCall,
        *,
        retry: RetryPolicy | None = None,
        timeout: float | None = None,
    ) -> ToolResult:
        """Run a tool call asynchronously, converting every failure into a result."""
        t = self._lookup(call)
        if isinstance(t, ToolResult):
            return t
        try:
            if retry is None and timeout is None:
                value = await t.ainvoke(call.arguments)
            else:
                kwargs = t._prepare_arguments(call.arguments)
                value = await aretry_call(
                    t._ainvoke,
                    kwargs,
                    policy=_tool_retry_policy(retry),
                    timeout=timeout,
                    operation=f"tool '{call.name}'",
                )
        except Exception as exc:  # tool body failed; keep the loop alive
            return _tool_failure(call, exc)
        return ToolResult(call.id, call.name, stringify(value), ok=True)


def _tool_retry_policy(retry: RetryPolicy | None) -> RetryPolicy:
    if retry is None:
        return RetryPolicy(max_attempts=1)

    def should_retry(exc: Exception) -> bool:
        if isinstance(exc, (ToolValidationError, ToolNotFoundError)):
            return False
        return retry.should_retry(exc)

    return replace(retry, retry_on=should_retry)


def _tool_failure(call: ToolCall, exc: Exception) -> ToolResult:
    if isinstance(exc, ToolValidationError):
        return ToolResult(
            call.id, call.name, "", ok=False, error=str(exc), error_type="ToolValidationError"
        )
    return ToolResult(
        call.id,
        call.name,
        "",
        ok=False,
        error=f"{type(exc).__name__}: {exc}",
        error_type=type(exc).__name__,
    )


def stringify(value: Any) -> str:
    """Render a tool return value as text for the model."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple, bool, int, float)):
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            return str(value)
    return str(value)

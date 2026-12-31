"""Retry, exponential backoff, and per-call timeout policies."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import math
import random as _random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, TypeVar, cast

T = TypeVar("T")

RetryOn = type[Exception] | tuple[type[Exception], ...] | Callable[[Exception], bool]
SleepFunc = Callable[[float], Any]


class CallTimeoutError(TimeoutError):
    """Raised when a single call exceeds its configured timeout."""

    def __init__(self, timeout: float, operation: str = "call") -> None:
        self.timeout = timeout
        self.operation = operation
        super().__init__(f"{operation} timed out after {timeout:g} seconds")


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_timeout(name: str, timeout: float | None) -> None:
    """Check that a timeout is positive seconds, or None when disabled."""
    if timeout is not None and (not _is_finite_number(timeout) or timeout <= 0):
        raise ValueError(f"{name} must be a positive finite number of seconds or None")


def _is_exception_class(value: Any) -> bool:
    return isinstance(value, type) and issubclass(value, Exception)


@dataclass
class RetryPolicy:
    """Controls retries for a single provider or tool call.

    max_attempts includes the initial call. After failed attempt n (1-based),
    the delay is min(max_delay, base_delay * multiplier ** (n - 1)). With
    jitter=True, full jitter picks a uniform delay between zero and that value.

    retry_on is an exception class, a tuple of exception classes, or a predicate
    returning True for retryable errors. By default only transient timeouts and
    connection errors are retried.

    sleep and random can be injected for deterministic tests. In async retries,
    sleep may be either a plain callable or a coroutine function.
    """

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 30.0
    multiplier: float = 2.0
    jitter: bool = True
    retry_on: RetryOn = (TimeoutError, ConnectionError)
    sleep: SleepFunc | None = field(default=None, repr=False, compare=False)
    random: Callable[[], float] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_attempts, bool)
            or not isinstance(self.max_attempts, int)
            or self.max_attempts < 1
        ):
            raise ValueError("max_attempts must be an integer >= 1")
        if not _is_finite_number(self.base_delay) or self.base_delay < 0:
            raise ValueError("base_delay must be a finite number >= 0")
        if not _is_finite_number(self.max_delay) or self.max_delay < 0:
            raise ValueError("max_delay must be a finite number >= 0")
        if not _is_finite_number(self.multiplier) or self.multiplier < 1:
            raise ValueError("multiplier must be a finite number >= 1")
        if not isinstance(self.jitter, bool):
            raise ValueError("jitter must be a bool")
        target = self.retry_on
        if isinstance(target, type):
            if not _is_exception_class(target):
                raise ValueError("retry_on exception types must be subclasses of Exception")
        elif isinstance(target, tuple):
            if not all(_is_exception_class(item) for item in target):
                raise ValueError("retry_on exception types must be subclasses of Exception")
        elif not callable(target):
            raise ValueError("retry_on must be an exception type, a tuple of types, or a predicate")
        if self.sleep is not None and not callable(self.sleep):
            raise ValueError("sleep must be callable or None")
        if self.random is not None and not callable(self.random):
            raise ValueError("random must be callable or None")

    def should_retry(self, exc: BaseException) -> bool:
        """Whether exc is retryable. Cancellation and interrupts never are."""
        if not isinstance(exc, Exception):
            return False
        target = self.retry_on
        if isinstance(target, type):
            return isinstance(exc, target)
        if isinstance(target, tuple):
            return isinstance(exc, target)
        return bool(target(exc))

    def delay(self, attempt: int, *, random: Callable[[], float] | None = None) -> float:
        """Return seconds to wait after failed attempt (the first is 1)."""
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        if self.base_delay == 0 or self.max_delay == 0:
            return 0.0
        try:
            raw = self.base_delay * (self.multiplier ** (attempt - 1))
        except OverflowError:
            raw = self.max_delay
        capped = float(self.max_delay) if raw >= self.max_delay else float(raw)
        if not self.jitter:
            return capped
        source = random if random is not None else self.random
        value = (source or _random.random)()
        return capped * value


def call_with_timeout(
    func: Callable[..., T],
    /,
    *args: Any,
    timeout: float | None,
    operation: str = "call",
) -> T:
    """Call func synchronously, optionally limiting how long to wait.

    A timed call runs in a daemon thread. Python cannot forcibly stop a thread,
    so a call that times out may continue running in the background.
    """
    validate_timeout("timeout", timeout)
    if timeout is None:
        return func(*args)

    done = threading.Event()
    result: list[T] = []
    errors: list[BaseException] = []
    context = contextvars.copy_context()

    def worker() -> None:
        try:
            result.append(context.run(func, *args))
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    threading.Thread(target=worker, name="agent-runtime-timeout", daemon=True).start()
    if not done.wait(timeout):
        raise CallTimeoutError(timeout, operation)
    if errors:
        raise errors[0]
    return result[0]


async def acall_with_timeout(
    func: Callable[..., Awaitable[T]],
    /,
    *args: Any,
    timeout: float | None,
    operation: str = "call",
) -> T:
    """Call a coroutine function, cancelling the call if timeout expires."""
    validate_timeout("timeout", timeout)
    inner_error: TimeoutError | None = None

    async def invoke() -> T:
        nonlocal inner_error
        try:
            value = func(*args)
            if inspect.isawaitable(value):
                return await value
            return cast(T, value)
        except TimeoutError as exc:
            inner_error = exc
            raise

    if timeout is None:
        return await invoke()
    try:
        return await asyncio.wait_for(invoke(), timeout=timeout)
    except TimeoutError as exc:
        if exc is inner_error:
            raise
        raise CallTimeoutError(timeout, operation) from None


def retry_call(
    func: Callable[..., T],
    /,
    *args: Any,
    policy: RetryPolicy | None = None,
    timeout: float | None = None,
    sleep: Callable[[float], Any] | None = None,
    random: Callable[[], float] | None = None,
    operation: str = "call",
) -> T:
    """Call func(*args), retrying according to policy.

    timeout applies to each individual attempt. The last error is re-raised
    when attempts are exhausted or the error is not retryable.
    """
    p = policy if policy is not None else RetryPolicy()
    validate_timeout("timeout", timeout)
    sleeper = sleep if sleep is not None else p.sleep
    if sleeper is None:
        sleeper = time.sleep

    for attempt in range(1, p.max_attempts + 1):
        try:
            return call_with_timeout(func, *args, timeout=timeout, operation=operation)
        except Exception as exc:
            if attempt >= p.max_attempts or not p.should_retry(exc):
                raise
            delay = p.delay(attempt, random=random)
        outcome = sleeper(delay)
        if inspect.isawaitable(outcome):
            if inspect.iscoroutine(outcome):
                outcome.close()
            raise TypeError("synchronous retry requires a synchronous sleep function")
    raise AssertionError("unreachable")  # pragma: no cover


async def aretry_call(
    func: Callable[..., Awaitable[T]],
    /,
    *args: Any,
    policy: RetryPolicy | None = None,
    timeout: float | None = None,
    sleep: SleepFunc | None = None,
    random: Callable[[], float] | None = None,
    operation: str = "call",
) -> T:
    """Asynchronous counterpart of :func:`retry_call`.

    func is called again for every attempt so each attempt gets a fresh
    awaitable.
    """
    p = policy if policy is not None else RetryPolicy()
    validate_timeout("timeout", timeout)
    sleeper = sleep if sleep is not None else p.sleep

    for attempt in range(1, p.max_attempts + 1):
        try:
            return await acall_with_timeout(func, *args, timeout=timeout, operation=operation)
        except Exception as exc:
            if attempt >= p.max_attempts or not p.should_retry(exc):
                raise
            delay = p.delay(attempt, random=random)
        if sleeper is None:
            await asyncio.sleep(delay)
        else:
            outcome = sleeper(delay)
            if inspect.isawaitable(outcome):
                await outcome
    raise AssertionError("unreachable")  # pragma: no cover

# ===- lib/result.py ------------------------------------------------------===
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause.
# For more license information:
#   https://github.com/qualcomm/hexagon-mlir/LICENSE.txt
#
# ===------------------------------------------------------------------------===

"""Rust-inspired Result type: every value is either Ok(value) or Err(error)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from functools import wraps
from typing import Any, Final, Generic, ParamSpec, TypeVar, cast, final, overload

T = TypeVar("T")
E = TypeVar("E")
U = TypeVar("U")
F = TypeVar("F")
P = ParamSpec("P")
ExceptionTypes = type[Exception] | tuple[type[Exception], ...]


class UnwrapError(Exception):
    """Raised when unwrap() is called on Err, or unwrap_err() on Ok."""


class Result(ABC, Generic[T, E]):
    """Abstract base for Ok and Err; never instantiate directly."""

    @abstractmethod
    def is_ok(self) -> bool: ...

    @abstractmethod
    def is_err(self) -> bool: ...

    @abstractmethod
    def map(self, fn: Callable[[T], U]) -> Result[U, E]: ...

    @abstractmethod
    def map_err(self, fn: Callable[[E], F]) -> Result[T, F]: ...

    @abstractmethod
    def inspect(self, fn: Callable[[T], None]) -> Result[T, E]:
        """Call fn for its side effect on the Ok value; always returns self unchanged."""
        ...

    @abstractmethod
    def inspect_err(self, fn: Callable[[E], None]) -> Result[T, E]:
        """Call fn for its side effect on the Err value; always returns self unchanged."""
        ...

    @abstractmethod
    def and_then(
        self, fn: Callable[..., Result[U, E]], *args, **kwargs
    ) -> Result[U, E]:
        """Chain a fallible step: apply fn to Ok value, or propagate Err unchanged."""
        ...

    @abstractmethod
    def or_else(self, fn: Callable[..., Result[T, F]], *args, **kwargs) -> Result[T, F]:
        """Chain a recovery step: apply fn to Err value, or propagate Ok unchanged."""
        ...

    @abstractmethod
    def unwrap(self) -> T: ...

    @abstractmethod
    def unwrap_err(self) -> E: ...

    @abstractmethod
    def unwrap_or(self, default: T) -> T: ...


@final
class Ok(Result[T, E]):
    __slots__ = ("_value",)
    __match_args__: Final = ("_value",)

    def __init__(self, value: T) -> None:
        self._value = value

    def is_ok(self) -> bool:
        return True

    def is_err(self) -> bool:
        return False

    def map(self, fn: Callable[[T], U]) -> Result[U, E]:
        return Ok(fn(self._value))

    def map_err(self, fn: Callable[[E], F]) -> Result[T, F]:
        return self  # type: ignore[return-value]

    def inspect(self, fn: Callable[[T], None]) -> Result[T, E]:
        fn(self._value)
        return self

    def inspect_err(self, fn: Callable[[E], None]) -> Result[T, E]:
        return self

    def and_then(
        self, fn: Callable[..., Result[U, E]], *args, **kwargs
    ) -> Result[U, E]:
        return fn(self._value, *args, **kwargs)

    def or_else(self, fn: Callable[..., Result[T, F]], *args, **kwargs) -> Result[T, F]:
        return self  # type: ignore[return-value]

    def unwrap(self) -> T:
        return self._value

    def unwrap_err(self) -> E:
        raise UnwrapError(f"called unwrap_err on Ok: {self._value!r}")

    def unwrap_or(self, default: T) -> T:
        return self._value

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Ok):
            return self._value == other._value
        return False

    def __repr__(self) -> str:
        return f"Ok({self._value!r})"


@final
class Err(Result[T, E]):
    __slots__ = ("_error",)
    __match_args__: Final = ("_error",)

    def __init__(self, error: E) -> None:
        self._error = error

    def is_ok(self) -> bool:
        return False

    def is_err(self) -> bool:
        return True

    def map(self, fn: Callable[[T], U]) -> Result[U, E]:
        return self  # type: ignore[return-value]

    def map_err(self, fn: Callable[[E], F]) -> Result[T, F]:
        return Err(fn(self._error))

    def inspect(self, fn: Callable[[T], None]) -> Result[T, E]:
        return self

    def inspect_err(self, fn: Callable[[E], None]) -> Result[T, E]:
        fn(self._error)
        return self

    def and_then(
        self, fn: Callable[..., Result[U, E]], *args, **kwargs
    ) -> Result[U, E]:
        return self  # type: ignore[return-value]

    def or_else(self, fn: Callable[..., Result[T, F]], *args, **kwargs) -> Result[T, F]:
        return fn(self._error, *args, **kwargs)

    def unwrap(self) -> T:
        raise UnwrapError(f"called unwrap on Err: {self._error!r}")

    def unwrap_err(self) -> E:
        return self._error

    def unwrap_or(self, default: T) -> T:
        return default

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Err):
            return self._error == other._error
        return False

    def __repr__(self) -> str:
        return f"Err({self._error!r})"


def do(
    fn: Callable[P, Generator[Result[Any, E], Any, T]],
) -> Callable[P, Result[T, E]]:
    """Decorate a Result-yielding generator as a short-circuiting Result pipeline.

    Values yielded by the generator must be ``Result`` instances. ``Ok`` values
    are sent back into the generator; the first ``Err`` is returned immediately.
    The generator's final return value is wrapped in ``Ok``.
    """

    @wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> Result[T, E]:
        generator = fn(*args, **kwargs)
        try:
            result = next(generator)
            while True:
                if not isinstance(result, Result):
                    generator.close()
                    raise TypeError(
                        "@do generator must yield Result instances, "
                        f"got {type(result).__name__}"
                    )
                if result.is_err():
                    generator.close()
                    return cast(Result[T, E], result)
                result = generator.send(result.unwrap())
        except StopIteration as completed:
            return Ok(completed.value)

    return wrapper


@overload
def safe(
    fn: Callable[P, T], *, exceptions: ExceptionTypes = Exception
) -> Callable[P, Result[T, Exception]]: ...


@overload
def safe(
    *, exceptions: ExceptionTypes = Exception
) -> Callable[[Callable[P, T]], Callable[P, Result[T, Exception]]]: ...


def safe(
    fn: Callable[P, T] | None = None,
    *,
    exceptions: ExceptionTypes = Exception,
) -> (
    Callable[P, Result[T, Exception]]
    | Callable[[Callable[P, T]], Callable[P, Result[T, Exception]]]
):
    """Convert selected exceptions from a function into ``Err`` results.

    Can be used as ``@safe`` or configured as ``@safe(exceptions=ValueError)``.
    Prefer configuring narrow exception types at boundaries where failures are
    expected; unexpected exceptions should generally remain visible.
    """

    def decorate(function: Callable[P, T]) -> Callable[P, Result[T, Exception]]:
        @wraps(function)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> Result[T, Exception]:
            try:
                return Ok(function(*args, **kwargs))
            except exceptions as error:
                return Err(error)

        return wrapper

    if fn is not None:
        return decorate(fn)
    return decorate

"""Exceptions raised by :mod:`prime_obs`.

The exceptions in this module are intentionally small and dependency free.  In
particular, validation errors retain a JSON-style path so callers can present a
useful message without having to parse exception text.
"""

from __future__ import annotations

from typing import Optional


class PrimeObsError(Exception):
    """Base class for all expected prime-observatory errors."""


class ValidationError(PrimeObsError, ValueError):
    """Raised when a domain object or capture violates the public schema."""

    def __init__(self, message: str, *, path: str = "$") -> None:
        self.message = message
        self.path = path
        super().__init__(f"{path}: {message}")


class SerializationError(PrimeObsError, ValueError):
    """Raised when JSON cannot be decoded into a valid capture."""

    def __init__(
        self,
        message: str,
        *,
        path: str = "$",
        cause: Optional[BaseException] = None,
    ) -> None:
        self.message = message
        self.path = path
        self.cause = cause
        super().__init__(f"{path}: {message}")


class MLIRParseError(PrimeObsError, ValueError):
    """Raised when a supported MLIR fragment is malformed.

    The extractor is a deterministic text analyzer, not a replacement for the
    MLIR parser.  This exception therefore means that a fragment selected by a
    public parsing helper was malformed; unsupported operations are normally
    ignored by the high-level extractor.
    """

    def __init__(
        self,
        message: str,
        *,
        line: Optional[int] = None,
        column: Optional[int] = None,
        fragment: Optional[str] = None,
    ) -> None:
        self.message = message
        self.line = line
        self.column = column
        self.fragment = fragment

        location = ""
        if line is not None:
            location = f" at line {line}"
            if column is not None:
                location += f", column {column}"
        if fragment:
            super().__init__(f"{message}{location}: {fragment!r}")
        else:
            super().__init__(f"{message}{location}")


# A concise compatibility name for callers that do not need to distinguish the
# input language in their exception handling.
ParseError = MLIRParseError


__all__ = [
    "MLIRParseError",
    "ParseError",
    "PrimeObsError",
    "SerializationError",
    "ValidationError",
]

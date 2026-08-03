"""Command-line interface for capture extraction, validation, and comparison."""

from __future__ import annotations

import argparse
import math
import re
import sys
from enum import IntEnum
from pathlib import Path
from typing import NoReturn, Optional, Sequence, TextIO, Tuple, Union

from .analysis import compare_captures, validate_capture
from .errors import PrimeObsError, SerializationError
from .mlir import extract_mlir_capture
from .models import Capture, CaptureMetadata, Metric, artifact_hash
from .report import (
    render_diff_json,
    render_diff_text,
    render_validation_failure_json,
    render_validation_failure_text,
    render_validation_json,
    render_validation_text,
)
from .serialization import capture_from_json, capture_to_json, dump_capture, load_capture

PROGRAM = "prime-obs"
VERSION = "0.1.0"


class ExitCode(IntEnum):
    """Stable process statuses used by the CLI."""

    OK = 0
    DIFFERENT_OR_INVALID = 1
    USAGE = 2
    ERROR = 3


class CLIUsageError(PrimeObsError, ValueError):
    """Raised for a semantic command-line error discovered after parsing."""


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise CLIUsageError(message)


def _parse_metric(value: str) -> Metric:
    """Parse ``NAME=VALUE[:UNIT]`` into a global numeric metric."""

    name, separator, encoded = value.partition("=")
    name = name.strip()
    encoded = encoded.strip()
    if not separator or not name or not encoded:
        raise argparse.ArgumentTypeError(
            "expected NAME=VALUE[:UNIT], for example kernel.duration_ns=1250:ns"
        )

    unit: Optional[str] = None
    number_text = encoded
    if ":" in encoded:
        number_text, unit_text = encoded.rsplit(":", 1)
        number_text = number_text.strip()
        unit = unit_text.strip()
        if not unit:
            raise argparse.ArgumentTypeError("metric unit must not be empty")
    if not number_text:
        raise argparse.ArgumentTypeError("metric value must not be empty")

    numeric_value: Union[int, float]
    try:
        if re.fullmatch(r"[+-]?\d+", number_text):
            numeric_value = int(number_text, 10)
        else:
            numeric_value = float(number_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "metric value {!r} is not numeric".format(number_text)
        ) from exc
    if isinstance(numeric_value, float) and not math.isfinite(numeric_value):
        raise argparse.ArgumentTypeError("metric value must be finite")

    try:
        return Metric(name=name, value=numeric_value, unit=unit)
    except PrimeObsError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _add_output_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        help="write to PATH instead of standard output; use '-' for stdout",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the public argument parser without reading process-global state."""

    parser = _ArgumentParser(
        prog=PROGRAM,
        description=(
            "Extract deterministic layout facts from MLIR and compare capture artifacts."
        ),
        epilog=(
            "Exit codes: 0 success/equal, 1 different or invalid, "
            "2 command usage error, 3 processing or I/O error."
        ),
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + VERSION)
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser(
        "extract",
        help="extract a capture from bounded TTIR/TTGIR text",
        description="Extract a versioned JSON capture from bounded MLIR text.",
    )
    extract_parser.add_argument("input", metavar="MLIR", help="MLIR path or '-' for stdin")
    _add_output_argument(extract_parser)
    extract_parser.add_argument(
        "--source",
        help="source provenance label (defaults to the input path)",
    )
    extract_parser.add_argument("--compiler", default="triton")
    extract_parser.add_argument("--compiler-version", default="unknown")
    extract_parser.add_argument("--target", default="unknown")
    extract_parser.add_argument(
        "--kernel", help="kernel name (defaults to the input file stem)"
    )
    extract_parser.add_argument("--stage", default="ttgir")
    extract_parser.add_argument("--capture-id")
    extract_parser.add_argument(
        "--timestamp",
        help="RFC 3339 timestamp (defaults to the current UTC time)",
    )
    extract_parser.add_argument(
        "--metric",
        action="append",
        default=[],
        metavar="NAME=VALUE[:UNIT]",
        type=_parse_metric,
        help="attach a global numeric metric; may be repeated",
    )
    extract_parser.add_argument(
        "--compact", action="store_true", help="emit compact capture JSON"
    )

    validate_parser = subparsers.add_parser(
        "validate",
        help="strictly validate a capture",
        description="Strictly decode a capture and run cross-record validation.",
    )
    validate_parser.add_argument("input", metavar="CAPTURE", help="capture path or '-' for stdin")
    validate_parser.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
    )
    _add_output_argument(validate_parser)

    diff_parser = subparsers.add_parser(
        "diff",
        help="compare baseline and candidate captures",
        description=(
            "Compare semantic layout facts and numeric metrics. "
            "A difference exits with status 1 by default."
        ),
    )
    diff_parser.add_argument("baseline", metavar="BASELINE")
    diff_parser.add_argument("candidate", metavar="CANDIDATE")
    diff_parser.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
    )
    diff_parser.add_argument(
        "--compact",
        action="store_true",
        help="emit compact JSON (only meaningful with --format json)",
    )
    diff_parser.add_argument(
        "--exit-zero",
        action="store_true",
        help="return status 0 even when differences are found",
    )
    _add_output_argument(diff_parser)
    return parser


def _read_text(path: str, stdin: TextIO) -> str:
    if path == "-":
        return stdin.read()
    with Path(path).open("r", encoding="utf-8", newline="") as stream:
        return stream.read()


def _read_capture(path: str, stdin: TextIO) -> Capture:
    if path == "-":
        return capture_from_json(stdin.read())
    return load_capture(path)


def _write_text(value: str, path: Optional[str], stdout: TextIO) -> None:
    if path is None or path == "-":
        stdout.write(value)
        stdout.flush()
        return
    Path(path).write_text(value, encoding="utf-8")


def _write_capture(
    capture: Capture,
    path: Optional[str],
    *,
    compact: bool,
    stdout: TextIO,
) -> None:
    if path is None or path == "-":
        indent = None if compact else 2
        stdout.write(capture_to_json(capture, indent=indent) + "\n")
        stdout.flush()
        return
    dump_capture(capture, path, indent=None if compact else 2)


def _command_extract(args: argparse.Namespace, stdin: TextIO, stdout: TextIO) -> ExitCode:
    text = _read_text(args.input, stdin)
    input_label = "stdin" if args.input == "-" else str(Path(args.input))
    kernel = args.kernel
    if kernel is None:
        kernel = "kernel" if args.input == "-" else Path(args.input).stem
    metadata = CaptureMetadata.create(
        source=args.source or input_label,
        compiler=args.compiler,
        compiler_version=args.compiler_version,
        target=args.target,
        kernel=kernel,
        stage=args.stage,
        artifact_hash=artifact_hash(text),
        timestamp=args.timestamp,
        capture_id=args.capture_id,
    )
    capture = extract_mlir_capture(text, metadata, metrics=tuple(args.metric))
    _write_capture(capture, args.output, compact=args.compact, stdout=stdout)
    return ExitCode.OK


def _validation_error_details(exc: PrimeObsError) -> Tuple[str, str]:
    path = getattr(exc, "path", "$")
    message = getattr(exc, "message", str(exc))
    return (str(path), str(message))


def _command_validate(args: argparse.Namespace, stdin: TextIO, stdout: TextIO) -> ExitCode:
    try:
        capture = _read_capture(args.input, stdin)
    except SerializationError as exc:
        if isinstance(exc.cause, OSError):
            raise
        path, message = _validation_error_details(exc)
        rendered = (
            render_validation_failure_json(args.input, message, path=path)
            if args.output_format == "json"
            else render_validation_failure_text(args.input, message, path=path)
        )
        _write_text(rendered, args.output, stdout)
        return ExitCode.DIFFERENT_OR_INVALID
    except PrimeObsError as exc:
        path, message = _validation_error_details(exc)
        rendered = (
            render_validation_failure_json(args.input, message, path=path)
            if args.output_format == "json"
            else render_validation_failure_text(args.input, message, path=path)
        )
        _write_text(rendered, args.output, stdout)
        return ExitCode.DIFFERENT_OR_INVALID

    issues = validate_capture(capture)
    rendered = (
        render_validation_json(capture, issues, source=args.input)
        if args.output_format == "json"
        else render_validation_text(capture, issues, source=args.input)
    )
    _write_text(rendered, args.output, stdout)
    return ExitCode.OK if not issues else ExitCode.DIFFERENT_OR_INVALID


def _command_diff(args: argparse.Namespace, stdin: TextIO, stdout: TextIO) -> ExitCode:
    if args.baseline == "-" and args.candidate == "-":
        raise CLIUsageError("baseline and candidate cannot both read from standard input")
    baseline = _read_capture(args.baseline, stdin)
    candidate = _read_capture(args.candidate, stdin)
    difference = compare_captures(baseline, candidate)
    rendered = (
        render_diff_json(difference, pretty=not args.compact)
        if args.output_format == "json"
        else render_diff_text(difference)
    )
    _write_text(rendered, args.output, stdout)
    if difference.has_differences and not args.exit_zero:
        return ExitCode.DIFFERENT_OR_INVALID
    return ExitCode.OK


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
    stderr: Optional[TextIO] = None,
) -> int:
    """Run the CLI and return a process status without terminating the interpreter."""

    input_stream = stdin or sys.stdin
    output_stream = stdout or sys.stdout
    error_stream = stderr or sys.stderr
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "extract":
            return int(_command_extract(args, input_stream, output_stream))
        if args.command == "validate":
            return int(_command_validate(args, input_stream, output_stream))
        if args.command == "diff":
            return int(_command_diff(args, input_stream, output_stream))
        raise CLIUsageError("unknown command {!r}".format(args.command))
    except CLIUsageError as exc:
        parser.print_usage(error_stream)
        error_stream.write("{}: error: {}\n".format(PROGRAM, exc))
        return int(ExitCode.USAGE)
    except BrokenPipeError:
        return int(ExitCode.OK)
    except (OSError, UnicodeError, PrimeObsError) as exc:
        error_stream.write("{}: error: {}\n".format(PROGRAM, exc))
        return int(ExitCode.ERROR)


__all__ = ["ExitCode", "build_parser", "main"]

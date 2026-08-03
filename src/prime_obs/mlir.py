"""Bounded, dependency-free extraction of layout facts from textual MLIR.

This module is intentionally not a general MLIR parser. It recognizes a small
set of Triton operations and ranked tensor types so reduced compiler artifacts
can be inspected without a matching LLVM installation. Live compiler
integrations should prefer the native observer under ``cpp/``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .errors import MLIRParseError, ValidationError
from .models import (
    SCHEMA_VERSION,
    Attribute,
    Capture,
    CaptureMetadata,
    LayoutFact,
    Metric,
    SourceLocation,
    TensorType,
    artifact_hash,
    deterministic_fact_id,
)

_OPERATION_KINDS = {
    "ttg.convert_layout": "layout_conversion",
    "tt.trans": "layout_conversion",
    "tt.reshape": "layout_conversion",
    "tt.broadcast": "layout_conversion",
    "tt.expand_dims": "layout_conversion",
    "tt.join": "layout_conversion",
    "tt.split": "layout_conversion",
    "tt.cat": "layout_conversion",
    "ttg.memdesc_trans": "layout_conversion",
    "ttg.memdesc_reshape": "layout_conversion",
    "tt.load": "load",
    "tt.descriptor_load": "load",
    "ttg.local_load": "load",
    "ttng.tmem_load": "load",
    "tt.store": "store",
    "tt.descriptor_store": "store",
    "ttg.local_store": "store",
    "ttng.tmem_store": "store",
    "tt.dot": "dot",
    "tt.dot_scaled": "dot",
    "ttng.warp_group_dot": "dot",
    "tt.reduce": "reduction",
    "tt.scan": "reduction",
}

_OPERATION_NAMES = "|".join(
    re.escape(name) for name in sorted(_OPERATION_KINDS, key=len, reverse=True)
)
_SSA_NAME = r"%[A-Za-z0-9_.$-]+"
_RESULT_ITEM = _SSA_NAME + r"(?::[0-9]+)?"
_OPERATION_PATTERN = re.compile(
    r"^[ \t]*(?:(?P<results>"
    + _RESULT_ITEM
    + r"(?:[ \t]*,[ \t]*"
    + _RESULT_ITEM
    + r")*)[ \t]*=[ \t]*)?"
    + r'(?:"(?P<quoted>'
    + _OPERATION_NAMES
    + r')"|(?P<bare>'
    + _OPERATION_NAMES
    + r'))(?![\w.])'
)
_SSA_PATTERN = re.compile(r"%[A-Za-z0-9_.$-]+(?:#[0-9]+)?")
_RESULT_ITEM_PATTERN = re.compile(
    r"(?P<name>" + _SSA_NAME + r")(?::(?P<count>[0-9]+))?"
)
_NAMED_PROPERTY_PATTERN = re.compile(
    r"\b(?P<name>evictionPolicy|cacheModifier|isVolatile)\s*=\s*"
    r"(?P<value>[A-Za-z_][A-Za-z0-9_.-]*)"
)
_ATTRIBUTE_ALIAS_PATTERN = re.compile(
    r"^[ \t]*#(?P<alias>[A-Za-z_][A-Za-z0-9_.$-]*)[ \t]*=[ \t]*(?P<value>.*)$"
)
_ALIAS_REFERENCE_PATTERN = re.compile(r"#[A-Za-z_][A-Za-z0-9_.$-]*")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_LOCATION_ALIAS_PATTERN = re.compile(
    r'#(?P<alias>[A-Za-z0-9_.$-]+)\s*=\s*loc\('
    r'"(?P<file>(?:[^"\\]|\\.)*)":(?P<line>[0-9]+):(?P<column>[0-9]+)\)'
)
_DIRECT_LOCATION_PATTERN = re.compile(
    r'loc\("(?P<file>(?:[^"\\]|\\.)*)":'
    r'(?P<line>[0-9]+):(?P<column>[0-9]+)\)'
)
_ALIASED_LOCATION_PATTERN = re.compile(r"loc\(#(?P<alias>[A-Za-z0-9_.$-]+)\)")
_SHAPED_TYPE_PREFIXES = (
    "tensor<",
    "!ttg.memdesc<",
    "!tt.tensordesc<",
    "!ttng.tensordesc_im2col<",
)


@dataclass(frozen=True)
class _Statement:
    text: str
    operation: str
    operation_offset: int
    line: int
    column: int


def _remove_comments(text: str) -> str:
    """Replace MLIR line and block comments while preserving source positions."""

    output: List[str] = []
    index = 0
    state = "code"
    while index < len(text):
        character = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""

        if state == "code":
            if character == '"':
                output.append(character)
                state = "string"
                index += 1
            elif character == "/" and following == "/":
                output.extend((" ", " "))
                state = "line_comment"
                index += 2
            elif character == "/" and following == "*":
                output.extend((" ", " "))
                state = "block_comment"
                index += 2
            else:
                output.append(character)
                index += 1
        elif state == "string":
            output.append(character)
            index += 1
            if character == "\\" and index < len(text):
                output.append(text[index])
                index += 1
            elif character == '"':
                state = "code"
        elif state == "line_comment":
            if character == "\n":
                output.append(character)
                state = "code"
            else:
                output.append(" ")
            index += 1
        else:
            if character == "*" and following == "/":
                output.extend((" ", " "))
                state = "code"
                index += 2
            else:
                output.append("\n" if character == "\n" else " ")
                index += 1
    return "".join(output)


def _delimiter_depth(text: str) -> int:
    pairs = {">": "<", ")": "(", "]": "[", "}": "{"}
    opening = set(pairs.values())
    stack: List[str] = []
    in_string = False
    escaped = False
    for character in text:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in opening:
            stack.append(character)
        elif character in pairs and stack and stack[-1] == pairs[character]:
            stack.pop()
    return len(stack)


def _iter_statements(text: str) -> Iterator[_Statement]:
    lines = text.splitlines()
    line_index = 0
    while line_index < len(lines):
        line = lines[line_index]
        match = _OPERATION_PATTERN.search(line)
        if match is None:
            line_index += 1
            continue

        fragments = [line]
        combined = "\n".join(fragments)
        while (
            _delimiter_depth(combined) > 0
            or combined.rstrip().endswith((":", "->", ",", "*", "\\"))
            or (
                line_index + 1 < len(lines)
                and lines[line_index + 1].lstrip().startswith((":", "->", "*"))
            )
        ) and line_index + 1 < len(lines):
            line_index += 1
            fragments.append(lines[line_index])
            combined = "\n".join(fragments)
        operation = match.group("quoted") or match.group("bare")
        operation_group = "quoted" if match.group("quoted") is not None else "bare"
        yield _Statement(
            text="\n".join(fragments),
            operation=operation,
            operation_offset=match.start(operation_group),
            line=line_index - len(fragments) + 2,
            column=match.start(operation_group) + 1,
        )
        line_index += 1


def _decode_filename(value: str) -> str:
    try:
        decoded = json.loads('"{}"'.format(value))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return value
    return decoded if isinstance(decoded, str) else value


def _location_aliases(text: str) -> Dict[str, SourceLocation]:
    aliases: Dict[str, SourceLocation] = {}
    for match in _LOCATION_ALIAS_PATTERN.finditer(text):
        aliases[match.group("alias")] = SourceLocation(
            file=_decode_filename(match.group("file")),
            line=max(1, int(match.group("line"))),
            column=max(1, int(match.group("column"))),
        )
    return aliases


def _attribute_aliases(text: str) -> Dict[str, str]:
    """Collect and recursively expand top-level MLIR attribute aliases."""

    definitions: Dict[str, str] = {}
    lines = text.splitlines()
    line_index = 0
    while line_index < len(lines):
        match = _ATTRIBUTE_ALIAS_PATTERN.match(lines[line_index])
        if match is None:
            line_index += 1
            continue
        fragments = [match.group("value").strip()]
        while _delimiter_depth("\n".join(fragments)) > 0 and line_index + 1 < len(lines):
            line_index += 1
            fragments.append(lines[line_index].strip())
        value = "\n".join(fragments).strip()
        if not value.startswith("loc("):
            definitions["#" + match.group("alias")] = value
        line_index += 1

    resolved: Dict[str, str] = {}

    def resolve(alias: str, active: Tuple[str, ...] = ()) -> str:
        if alias in resolved:
            return resolved[alias]
        if alias in active or alias not in definitions:
            return alias
        value = _ALIAS_REFERENCE_PATTERN.sub(
            lambda match: resolve(match.group(0), active + (alias,)),
            definitions[alias],
        )
        resolved[alias] = value
        return value

    for alias in definitions:
        resolve(alias)
    return resolved


def _resolve_aliases(value: str, aliases: Dict[str, str]) -> str:
    return _ALIAS_REFERENCE_PATTERN.sub(
        lambda match: aliases.get(match.group(0), match.group(0)),
        value,
    )


def _statement_location(
    statement: _Statement,
    aliases: Dict[str, SourceLocation],
) -> SourceLocation:
    direct_matches = tuple(_DIRECT_LOCATION_PATTERN.finditer(statement.text))
    if direct_matches:
        match = direct_matches[-1]
        return SourceLocation(
            file=_decode_filename(match.group("file")),
            line=max(1, int(match.group("line"))),
            column=max(1, int(match.group("column"))),
        )
    alias_matches = tuple(_ALIASED_LOCATION_PATTERN.finditer(statement.text))
    if alias_matches:
        resolved = aliases.get(alias_matches[-1].group("alias"))
        if resolved is not None:
            return resolved
    return SourceLocation(line=statement.line, column=statement.column)


def _split_top_level(value: str, separator: str) -> List[str]:
    parts: List[str] = []
    start = 0
    stack: List[str] = []
    pairs = {">": "<", ")": "(", "]": "[", "}": "{"}
    opening = set(pairs.values())
    in_string = False
    escaped = False
    for index, character in enumerate(value):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in opening:
            stack.append(character)
        elif character in pairs and stack and stack[-1] == pairs[character]:
            stack.pop()
        elif character == separator and not stack:
            parts.append(value[start:index].strip())
            start = index + 1
    parts.append(value[start:].strip())
    return parts


def _parse_shaped_type(raw: str) -> TensorType:
    normalized = raw.strip()
    prefix = next(
        (candidate for candidate in _SHAPED_TYPE_PREFIXES if normalized.startswith(candidate)),
        None,
    )
    if prefix is None or not normalized.endswith(">"):
        raise MLIRParseError("expected a supported ranked shaped type", fragment=raw)
    inner = normalized[len(prefix) : -1].strip()
    components = _split_top_level(inner, ",")
    shape_and_dtype = components[0]
    encoding = ", ".join(components[1:]).strip() if len(components) > 1 else None

    tokens = shape_and_dtype.split("x")
    shape: List[Optional[int]] = []
    dtype_start = 0
    for index, token in enumerate(tokens):
        stripped = token.strip()
        if stripped == "?":
            shape.append(None)
        elif re.fullmatch(r"[0-9]+", stripped):
            shape.append(int(stripped))
        else:
            dtype_start = index
            break
    else:
        raise MLIRParseError("tensor type has no element type", fragment=raw)

    dtype = "x".join(tokens[dtype_start:]).strip()
    if not dtype:
        raise MLIRParseError("tensor type has no element type", fragment=raw)
    return TensorType(
        raw=normalized,
        shape=tuple(shape),
        dtype=dtype,
        encoding=encoding,
    )


def parse_tensor_type(raw: str) -> TensorType:
    """Parse the ranked subset of MLIR's ``tensor<...>`` syntax."""

    if not raw.strip().startswith("tensor<"):
        raise MLIRParseError("expected a ranked tensor type", fragment=raw)
    return _parse_shaped_type(raw)


def _shaped_type_spans(text: str) -> Tuple[Tuple[int, int, TensorType], ...]:
    spans: List[Tuple[int, int, TensorType]] = []
    cursor = 0
    while cursor < len(text):
        if text[cursor] == '"':
            cursor += 1
            while cursor < len(text):
                if text[cursor] == "\\":
                    cursor += 2
                elif text[cursor] == '"':
                    cursor += 1
                    break
                else:
                    cursor += 1
            continue
        prefix = next(
            (
                candidate
                for candidate in _SHAPED_TYPE_PREFIXES
                if text.startswith(candidate, cursor)
            ),
            None,
        )
        if prefix is None:
            cursor += 1
            continue
        start = cursor
        depth = 0
        in_string = False
        escaped = False
        end: Optional[int] = None
        for index in range(start + len(prefix) - 1, len(text)):
            character = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue
            if character == '"':
                in_string = True
            elif character == "<":
                depth += 1
            elif character == ">":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            raise MLIRParseError("unterminated tensor type", fragment=text[start:])
        spans.append((start, end, _parse_shaped_type(text[start:end])))
        cursor = end
    return tuple(spans)


def _results(statement: _Statement) -> Tuple[str, ...]:
    assignment = statement.text[: statement.operation_offset]
    if "=" not in assignment:
        return ()
    result_spec = assignment.rsplit("=", 1)[0]
    results: List[str] = []
    for match in _RESULT_ITEM_PATTERN.finditer(result_spec):
        name = match.group("name")
        count_text = match.group("count")
        if count_text is None:
            results.append(name)
        else:
            results.extend("{}#{}".format(name, index) for index in range(int(count_text)))
    return tuple(results)


def _balanced_segment(
    text: str,
    start: int,
    opening: str,
    closing: str,
) -> Optional[Tuple[int, int]]:
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == opening:
            depth += 1
        elif character == closing:
            depth -= 1
            if depth == 0:
                return (start, index + 1)
    return None


def _top_level_braces(text: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    pairs = {">": "<", ")": "(", "]": "["}
    opening = set(pairs.values())
    stack: List[str] = []
    in_string = False
    escaped = False
    for index in range(start, end):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{" and (
            not stack
            or (stack == ["<"] and index > start and text[index - 1] == "<")
        ):
            return _balanced_segment(text, index, "{", "}")
        elif character in opening:
            stack.append(character)
        elif character in pairs and stack and stack[-1] == pairs[character]:
            stack.pop()
    return None


def _attributes(
    statement: _Statement,
    type_start: int,
    aliases: Dict[str, str],
) -> Tuple[Attribute, ...]:
    search_end = type_start if type_start >= 0 else len(statement.text)
    values: Dict[str, str] = {}
    syntax_start = statement.operation_offset + len(statement.operation)
    if syntax_start < len(statement.text) and statement.text[syntax_start] == '"':
        syntax_start += 1
    bounds = _top_level_braces(
        statement.text,
        syntax_start,
        search_end,
    )
    if bounds is not None and bounds[1] <= search_end:
        body = statement.text[bounds[0] + 1 : bounds[1] - 1]
        for item in _split_top_level(body, ","):
            name, separator, value = item.partition("=")
            if separator and name.strip():
                values[name.strip().strip('"')] = value.strip()
    property_region = statement.text[statement.operation_offset:search_end]
    for match in _NAMED_PROPERTY_PATTERN.finditer(property_region):
        values[match.group("name")] = match.group("value")
    return tuple(
        Attribute(name=name, value=_resolve_aliases(values[name], aliases))
        for name in sorted(values)
    )


def _operands(statement: _Statement, type_start: int) -> Tuple[str, ...]:
    operand_end = type_start if type_start >= 0 else len(statement.text)
    name_end = statement.operation_offset + len(statement.operation)
    is_generic = (
        statement.operation_offset > 0
        and statement.text[statement.operation_offset - 1] == '"'
        and name_end < len(statement.text)
        and statement.text[name_end] == '"'
    )
    if is_generic:
        cursor = name_end + 1
        while cursor < operand_end and statement.text[cursor].isspace():
            cursor += 1
        if cursor < operand_end and statement.text[cursor] == "(":
            bounds = _balanced_segment(statement.text, cursor, "(", ")")
            if bounds is not None:
                return tuple(
                    _SSA_PATTERN.findall(statement.text[bounds[0] + 1 : bounds[1] - 1])
                )
    operand_region = statement.text[name_end:operand_end]
    return tuple(_SSA_PATTERN.findall(operand_region))


def _element_width(dtype: str) -> Optional[int]:
    normalized = dtype.strip()
    match = re.fullmatch(r"(?:[su]?i|f)([0-9]+)(?:[A-Za-z0-9_]*)", normalized)
    if match is not None:
        return int(match.group(1))
    if normalized == "bf16":
        return 16
    complex_match = re.fullmatch(r"complex<\s*(?:[su]?i|f)([0-9]+)\s*>", normalized)
    if complex_match is not None:
        return 2 * int(complex_match.group(1))
    return None


def estimate_tensor_bytes(tensor_type: TensorType) -> Optional[int]:
    """Return the storage width of a static tensor, or ``None`` if unknown."""

    elements = tensor_type.element_count
    bits = _element_width(tensor_type.dtype)
    if elements is None or bits is None:
        return None
    total_bits = elements * bits
    return total_bits // 8 + (1 if total_bits % 8 else 0)


def _classification(operation: str) -> Optional[str]:
    if operation == "ttg.convert_layout":
        return "unknown"
    if operation in {
        "tt.trans",
        "tt.reshape",
        "tt.broadcast",
        "tt.expand_dims",
        "tt.join",
        "tt.split",
        "tt.cat",
        "ttg.memdesc_trans",
        "ttg.memdesc_reshape",
    }:
        return "register_only"
    if operation.startswith("ttg.local_"):
        return "shared_memory"
    return None


def _extract_fact(
    statement: _Statement,
    *,
    ordinal: int,
    digest: str,
    location_aliases: Dict[str, SourceLocation],
    attribute_aliases: Dict[str, str],
) -> LayoutFact:
    location = _statement_location(statement, location_aliases)
    results = _results(statement)

    spans = tuple(
        (
            start,
            end,
            TensorType(
                raw=value.raw,
                shape=value.shape,
                dtype=value.dtype,
                encoding=(
                    None
                    if value.encoding is None
                    else _resolve_aliases(value.encoding, attribute_aliases)
                ),
            ),
        )
        for start, end, value in _shaped_type_spans(statement.text)
    )
    arrow = statement.text.find("->", statement.operation_offset)
    if arrow >= 0:
        input_types = tuple(item[2] for item in spans if item[0] < arrow)
        result_types = tuple(item[2] for item in spans if item[0] > arrow)
    elif _OPERATION_KINDS[statement.operation] == "load":
        # Triton's custom load syntax prints the pointer operand type after the
        # colon, not the inferred pointee result type. Keep the evidence on the
        # input side instead of fabricating a result type.
        input_types = tuple(item[2] for item in spans)
        result_types = ()
    elif results:
        input_types = ()
        result_types = tuple(item[2] for item in spans)
    else:
        input_types = tuple(item[2] for item in spans)
        result_types = ()

    type_start = spans[0][0] if spans else -1
    operands = _operands(statement, type_start)

    estimated_bytes: Optional[int] = None
    for tensor_type in tuple(result_types) + tuple(input_types):
        estimated_bytes = estimate_tensor_bytes(tensor_type)
        if estimated_bytes is not None:
            break

    return LayoutFact(
        fact_id=deterministic_fact_id(
            digest,
            statement.operation,
            ordinal,
            location=location,
        ),
        kind=_OPERATION_KINDS[statement.operation],
        operation=statement.operation,
        ordinal=ordinal,
        location=location,
        results=results,
        operands=operands,
        input_types=input_types,
        result_types=result_types,
        attributes=_attributes(statement, type_start, attribute_aliases),
        estimated_bytes=estimated_bytes,
        classification=_classification(statement.operation),
    )


def extract_mlir_facts(
    text: str,
    *,
    artifact_digest: Optional[str] = None,
) -> Tuple[LayoutFact, ...]:
    """Extract supported layout facts from a textual TTIR/TTGIR artifact."""

    if not isinstance(text, str):
        raise ValidationError("MLIR input must be text")
    digest = artifact_digest or artifact_hash(text)
    if _SHA256_PATTERN.fullmatch(digest) is None:
        raise ValidationError("artifact digest must be a lowercase SHA-256")
    stripped = _remove_comments(text)
    location_aliases = _location_aliases(stripped)
    attribute_aliases = _attribute_aliases(stripped)
    return tuple(
        _extract_fact(
            statement,
            ordinal=ordinal,
            digest=digest,
            location_aliases=location_aliases,
            attribute_aliases=attribute_aliases,
        )
        for ordinal, statement in enumerate(_iter_statements(stripped))
    )


def extract_mlir_capture(
    text: str,
    metadata: CaptureMetadata,
    *,
    metrics: Sequence[Metric] = (),
) -> Capture:
    """Build a validated capture from textual MLIR and explicit provenance."""

    if not isinstance(metadata, CaptureMetadata):
        raise ValidationError("expected CaptureMetadata", path="$.metadata")
    observed_hash = artifact_hash(text)
    if metadata.artifact_hash != observed_hash:
        raise ValidationError(
            "does not match the supplied MLIR artifact",
            path="$.metadata.artifact_hash",
        )
    return Capture(
        schema_version=SCHEMA_VERSION,
        metadata=metadata,
        facts=extract_mlir_facts(text, artifact_digest=observed_hash),
        metrics=tuple(metrics),
    )


__all__ = [
    "estimate_tensor_bytes",
    "extract_mlir_capture",
    "extract_mlir_facts",
    "parse_tensor_type",
]

"""Strict, deterministic JSON serialization for observatory captures."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union, cast

from .errors import SerializationError, ValidationError
from .models import (
    SCHEMA_VERSION,
    Attribute,
    Capture,
    CaptureMetadata,
    LayoutFact,
    Metric,
    SourceLocation,
    TensorType,
)

PathLike = Union[str, os.PathLike[str]]


class _DuplicateKeyError(ValueError):
    def __init__(self, key: str) -> None:
        self.key = key
        super().__init__(key)


def _object_without_duplicate_keys(
    pairs: Sequence[Tuple[str, Any]],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(key)
        result[key] = value
    return result


def _reject_nonfinite_number(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r}")


def _expect_object(value: Any, *, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValidationError("expected an object", path=path)
    for key in value:
        if not isinstance(key, str):
            raise ValidationError("object keys must be strings", path=path)
    return cast(Mapping[str, Any], value)


def _expect_exact_keys(
    value: Mapping[str, Any], *, path: str, keys: Sequence[str]
) -> None:
    expected = set(keys)
    actual = set(value)
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing:
        formatted = ", ".join(repr(key) for key in missing)
        raise ValidationError(f"missing required field(s): {formatted}", path=path)
    if unknown:
        formatted = ", ".join(repr(key) for key in unknown)
        raise ValidationError(f"unknown field(s): {formatted}", path=path)


def _expect_array(value: Any, *, path: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValidationError("expected an array", path=path)
    return cast(Sequence[Any], value)


def _expect_string(value: Any, *, path: str) -> str:
    if not isinstance(value, str):
        raise ValidationError("expected a string", path=path)
    return value


def _expect_nullable_string(value: Any, *, path: str) -> Optional[str]:
    if value is None:
        return None
    return _expect_string(value, path=path)


def _expect_integer(value: Any, *, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError("expected an integer", path=path)
    return cast(int, value)


def _expect_nullable_integer(value: Any, *, path: str) -> Optional[int]:
    if value is None:
        return None
    return _expect_integer(value, path=path)


def _expect_number(value: Any, *, path: str) -> Union[int, float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError("expected a number", path=path)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValidationError("number must be finite", path=path)
    return cast(Union[int, float], value)


def source_location_to_dict(value: SourceLocation) -> Dict[str, Any]:
    if not isinstance(value, SourceLocation):
        raise ValidationError("expected SourceLocation")
    return value.to_dict()


def source_location_from_dict(
    value: Mapping[str, Any], *, path: str = "$.location"
) -> SourceLocation:
    obj = _expect_object(value, path=path)
    _expect_exact_keys(obj, path=path, keys=("file", "line", "column"))
    return SourceLocation(
        file=_expect_nullable_string(obj["file"], path=f"{path}.file"),
        line=_expect_integer(obj["line"], path=f"{path}.line"),
        column=_expect_integer(obj["column"], path=f"{path}.column"),
    )


def tensor_type_to_dict(value: TensorType) -> Dict[str, Any]:
    if not isinstance(value, TensorType):
        raise ValidationError("expected TensorType")
    return value.to_dict()


def tensor_type_from_dict(
    value: Mapping[str, Any], *, path: str = "$.tensor_type"
) -> TensorType:
    obj = _expect_object(value, path=path)
    _expect_exact_keys(
        obj,
        path=path,
        keys=("raw", "shape", "dtype", "encoding"),
    )
    shape_values = _expect_array(obj["shape"], path=f"{path}.shape")
    shape: List[Optional[int]] = []
    for index, dimension in enumerate(shape_values):
        dimension_path = f"{path}.shape[{index}]"
        if dimension is None:
            shape.append(None)
        else:
            shape.append(_expect_integer(dimension, path=dimension_path))
    return TensorType(
        raw=_expect_string(obj["raw"], path=f"{path}.raw"),
        shape=tuple(shape),
        dtype=_expect_string(obj["dtype"], path=f"{path}.dtype"),
        encoding=_expect_nullable_string(
            obj["encoding"], path=f"{path}.encoding"
        ),
    )


def fact_to_dict(value: LayoutFact) -> Dict[str, Any]:
    if not isinstance(value, LayoutFact):
        raise ValidationError("expected LayoutFact")
    return value.to_dict()


def fact_from_dict(
    value: Mapping[str, Any], *, path: str = "$.fact"
) -> LayoutFact:
    obj = _expect_object(value, path=path)
    _expect_exact_keys(
        obj,
        path=path,
        keys=(
            "fact_id",
            "kind",
            "operation",
            "ordinal",
            "location",
            "results",
            "operands",
            "input_types",
            "result_types",
            "attributes",
            "estimated_bytes",
            "classification",
        ),
    )

    results_value = _expect_array(obj["results"], path=f"{path}.results")
    results = tuple(
        _expect_string(item, path=f"{path}.results[{index}]")
        for index, item in enumerate(results_value)
    )
    operands_value = _expect_array(obj["operands"], path=f"{path}.operands")
    operands = tuple(
        _expect_string(item, path=f"{path}.operands[{index}]")
        for index, item in enumerate(operands_value)
    )

    input_types_value = _expect_array(
        obj["input_types"], path=f"{path}.input_types"
    )
    input_types = tuple(
        tensor_type_from_dict(item, path=f"{path}.input_types[{index}]")
        for index, item in enumerate(input_types_value)
    )
    result_types_value = _expect_array(
        obj["result_types"], path=f"{path}.result_types"
    )
    result_types = tuple(
        tensor_type_from_dict(item, path=f"{path}.result_types[{index}]")
        for index, item in enumerate(result_types_value)
    )

    attributes_obj = _expect_object(
        obj["attributes"], path=f"{path}.attributes"
    )
    attributes = tuple(
        Attribute(
            name=name,
            value=_expect_string(
                attributes_obj[name], path=f"{path}.attributes.{name}"
            ),
        )
        for name in sorted(attributes_obj)
    )

    return LayoutFact(
        fact_id=_expect_string(obj["fact_id"], path=f"{path}.fact_id"),
        kind=_expect_string(obj["kind"], path=f"{path}.kind"),
        operation=_expect_string(obj["operation"], path=f"{path}.operation"),
        ordinal=_expect_integer(obj["ordinal"], path=f"{path}.ordinal"),
        location=source_location_from_dict(
            obj["location"], path=f"{path}.location"
        ),
        results=results,
        operands=operands,
        input_types=input_types,
        result_types=result_types,
        attributes=attributes,
        estimated_bytes=_expect_nullable_integer(
            obj["estimated_bytes"], path=f"{path}.estimated_bytes"
        ),
        classification=_expect_nullable_string(
            obj["classification"], path=f"{path}.classification"
        ),
    )


def metric_to_dict(value: Metric) -> Dict[str, Any]:
    if not isinstance(value, Metric):
        raise ValidationError("expected Metric")
    return value.to_dict()


def metric_from_dict(
    value: Mapping[str, Any], *, path: str = "$.metric"
) -> Metric:
    obj = _expect_object(value, path=path)
    _expect_exact_keys(
        obj, path=path, keys=("name", "value", "unit", "fact_id")
    )
    return Metric(
        name=_expect_string(obj["name"], path=f"{path}.name"),
        value=_expect_number(obj["value"], path=f"{path}.value"),
        unit=_expect_nullable_string(obj["unit"], path=f"{path}.unit"),
        fact_id=_expect_nullable_string(
            obj["fact_id"], path=f"{path}.fact_id"
        ),
    )


def metadata_to_dict(value: CaptureMetadata) -> Dict[str, str]:
    if not isinstance(value, CaptureMetadata):
        raise ValidationError("expected CaptureMetadata")
    return value.to_dict()


def metadata_from_dict(
    value: Mapping[str, Any], *, path: str = "$.metadata"
) -> CaptureMetadata:
    obj = _expect_object(value, path=path)
    keys = (
        "capture_id",
        "timestamp",
        "source",
        "compiler",
        "compiler_version",
        "target",
        "kernel",
        "stage",
        "artifact_hash",
    )
    _expect_exact_keys(obj, path=path, keys=keys)
    return CaptureMetadata(
        **{
            key: _expect_string(obj[key], path=f"{path}.{key}") for key in keys
        }
    )


def capture_to_dict(capture: Capture) -> Dict[str, Any]:
    """Convert a capture to the public JSON-compatible schema."""

    if not isinstance(capture, Capture):
        raise ValidationError("expected Capture")
    return capture.to_dict()


def capture_from_dict(value: Mapping[str, Any]) -> Capture:
    """Validate and construct a capture from a decoded JSON object.

    Unknown fields are rejected.  This keeps typos and producer/schema drift
    visible instead of silently discarding provenance.
    """

    obj = _expect_object(value, path="$")
    _expect_exact_keys(
        obj,
        path="$",
        keys=("schema_version", "metadata", "facts", "metrics"),
    )
    schema_version = _expect_string(
        obj["schema_version"], path="$.schema_version"
    )
    if schema_version != SCHEMA_VERSION:
        raise ValidationError(
            f"unsupported schema version {schema_version!r}; "
            f"expected {SCHEMA_VERSION!r}",
            path="$.schema_version",
        )

    facts_value = _expect_array(obj["facts"], path="$.facts")
    facts = tuple(
        fact_from_dict(item, path=f"$.facts[{index}]")
        for index, item in enumerate(facts_value)
    )
    metrics_value = _expect_array(obj["metrics"], path="$.metrics")
    metrics = tuple(
        metric_from_dict(item, path=f"$.metrics[{index}]")
        for index, item in enumerate(metrics_value)
    )
    return Capture(
        schema_version=schema_version,
        metadata=metadata_from_dict(obj["metadata"]),
        facts=facts,
        metrics=metrics,
    )


def validate_capture(value: Union[Capture, Mapping[str, Any]]) -> Capture:
    """Return a validated capture, constructing it when given a mapping."""

    if isinstance(value, Capture):
        # Frozen nested models were validated at construction.
        return value
    return capture_from_dict(value)


def capture_to_json(capture: Capture, *, indent: Optional[int] = None) -> str:
    """Serialize a capture to stable UTF-8 JSON text."""

    data = capture_to_dict(capture)
    options: Dict[str, Any] = {
        "allow_nan": False,
        "ensure_ascii": False,
        "indent": indent,
        "sort_keys": True,
    }
    if indent is None:
        options["separators"] = (",", ":")
    try:
        return json.dumps(data, **options)
    except (TypeError, ValueError) as exc:
        raise SerializationError("capture cannot be encoded as JSON", cause=exc) from exc


def capture_from_json(payload: Union[str, bytes, bytearray]) -> Capture:
    """Decode and strictly validate one JSON capture document."""

    if not isinstance(payload, (str, bytes, bytearray)):
        raise SerializationError("JSON payload must be text or bytes")
    try:
        value = json.loads(
            payload,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_nonfinite_number,
        )
    except _DuplicateKeyError as exc:
        raise SerializationError(
            f"duplicate object key {exc.key!r}", cause=exc
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise SerializationError(f"invalid JSON: {exc}", cause=exc) from exc
    return capture_from_dict(value)


def dump_capture(
    capture: Capture,
    path: PathLike,
    *,
    indent: Optional[int] = 2,
) -> None:
    """Write a capture to ``path`` as UTF-8 JSON with a trailing newline."""

    destination = Path(path)
    text = capture_to_json(capture, indent=indent) + "\n"
    try:
        destination.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise SerializationError(
            f"could not write capture file {str(destination)!r}", cause=exc
        ) from exc


def load_capture(path: PathLike) -> Capture:
    """Read a UTF-8 JSON capture from ``path``."""

    source = Path(path)
    try:
        payload = source.read_bytes()
    except OSError as exc:
        raise SerializationError(
            f"could not read capture file {str(source)!r}", cause=exc
        ) from exc
    return capture_from_json(payload)


# Concise aliases for integrations that already establish the capture context.
dumps = capture_to_json
loads = capture_from_json
dump = dump_capture
load = load_capture


__all__ = [
    "capture_from_dict",
    "capture_from_json",
    "capture_to_dict",
    "capture_to_json",
    "dump",
    "dump_capture",
    "dumps",
    "fact_from_dict",
    "fact_to_dict",
    "load",
    "load_capture",
    "loads",
    "metadata_from_dict",
    "metadata_to_dict",
    "metric_from_dict",
    "metric_to_dict",
    "source_location_from_dict",
    "source_location_to_dict",
    "tensor_type_from_dict",
    "tensor_type_to_dict",
    "validate_capture",
]

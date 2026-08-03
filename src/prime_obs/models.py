"""Immutable domain models for the prime-observatory capture format."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from .errors import ValidationError

SCHEMA_VERSION = "1.0.0"

FACT_KINDS = frozenset(
    {"layout_conversion", "load", "store", "dot", "reduction"}
)
LAYOUT_CLASSIFICATIONS = frozenset(
    {"register_only", "warp_shuffle", "shared_memory", "unknown"}
)

JsonScalar = Union[None, bool, int, float, str]
JsonValue = Union[JsonScalar, Sequence["JsonValue"], Mapping[str, "JsonValue"]]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RFC3339_RE = re.compile(
    r"^(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]+))?"
    r"(?P<zone>Z|[+-][0-9]{2}:[0-9]{2})$"
)


def _require_string(value: object, *, path: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValidationError("expected a string", path=path)
    if not allow_empty and not value.strip():
        raise ValidationError("must not be empty", path=path)
    return value


def _require_integer(value: object, *, path: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError("expected an integer", path=path)
    if value < minimum:
        raise ValidationError(f"must be at least {minimum}", path=path)
    return value


def _canonicalize(value: Any) -> Any:
    """Convert a supported value into a canonical JSON-compatible value."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError("non-finite numbers are not canonical JSON values")
        return value
    if isinstance(value, Enum):
        return _canonicalize(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        result: Dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValidationError("canonical JSON object keys must be strings")
            result[key] = _canonicalize(item)
        return result
    if isinstance(value, (tuple, list)):
        return [_canonicalize(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _canonicalize(to_dict())
    if is_dataclass(value):
        return {
            field.name: _canonicalize(getattr(value, field.name))
            for field in fields(value)
        }
    raise ValidationError(
        f"cannot canonicalize value of type {type(value).__name__}"
    )


def canonical_json(value: Any) -> str:
    """Return the stable JSON representation used for fingerprints."""

    return json.dumps(
        _canonicalize(value),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def stable_fingerprint(value: Any) -> str:
    """Return a deterministic SHA-256 hex digest for a JSON-compatible value."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _normalize_mlir_fragment(value: str) -> str:
    """Remove insignificant whitespace while preserving quoted string data."""

    output = []
    in_string = False
    escaped = False
    for character in value.strip():
        if in_string:
            output.append(character)
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"':
            output.append(character)
            in_string = True
        elif not character.isspace():
            output.append(character)
    return "".join(output)


def artifact_hash(source: Union[str, bytes]) -> str:
    """Return the SHA-256 digest of an artifact's exact bytes.

    Strings are encoded as UTF-8 without newline or whitespace normalization.
    """

    if isinstance(source, str):
        data = source.encode("utf-8")
    elif isinstance(source, bytes):
        data = source
    else:
        raise ValidationError("artifact source must be text or bytes")
    return hashlib.sha256(data).hexdigest()


def utc_now_rfc3339() -> str:
    """Return a UTC timestamp suitable for capture metadata."""

    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def _validate_rfc3339(value: str, *, path: str) -> None:
    match = _RFC3339_RE.fullmatch(value)
    if match is None:
        raise ValidationError("expected an RFC 3339 timestamp", path=path)
    components = {
        name: int(match.group(name))
        for name in ("year", "month", "day", "hour", "minute", "second")
    }
    if (
        components["year"] == 0
        or components["hour"] > 23
        or components["minute"] > 59
        or components["second"] > 60
    ):
        raise ValidationError("expected an RFC 3339 timestamp", path=path)
    zone = match.group("zone")
    if zone != "Z":
        offset_hour, offset_minute = (int(part) for part in zone[1:].split(":"))
        if offset_hour > 23 or offset_minute > 59:
            raise ValidationError("expected an RFC 3339 timestamp", path=path)
    try:
        # Clamp the RFC-permitted leap second only for calendar validation.
        datetime(
            components["year"],
            components["month"],
            components["day"],
            components["hour"],
            components["minute"],
            min(components["second"], 59),
        )
    except ValueError as exc:
        raise ValidationError("expected an RFC 3339 timestamp", path=path) from exc


@dataclass(frozen=True)
class SourceLocation:
    """One-based source position associated with an MLIR operation."""

    line: int
    column: int
    file: Optional[str] = None

    def __post_init__(self) -> None:
        _require_integer(self.line, path="$.location.line", minimum=1)
        _require_integer(self.column, path="$.location.column", minimum=1)
        if self.file is not None:
            _require_string(self.file, path="$.location.file")

    def to_dict(self) -> Dict[str, Any]:
        return {"file": self.file, "line": self.line, "column": self.column}


@dataclass(frozen=True)
class TensorType:
    """A small, lossless view of a ranked MLIR shaped type.

    ``raw`` retains syntax that the bounded text parser does not interpret.
    Dynamic dimensions are represented by ``None`` in ``shape``. The initial
    schema uses this record for tensors, memory descriptors, and tensor
    descriptors so layout-bearing types share one comparison representation.
    """

    raw: str
    shape: Tuple[Optional[int], ...]
    dtype: str
    encoding: Optional[str] = None

    def __post_init__(self) -> None:
        _require_string(self.raw, path="$.tensor_type.raw")
        _require_string(self.dtype, path="$.tensor_type.dtype")
        object.__setattr__(self, "shape", tuple(self.shape))
        for index, dimension in enumerate(self.shape):
            if dimension is None:
                continue
            _require_integer(
                dimension,
                path=f"$.tensor_type.shape[{index}]",
                minimum=0,
            )
        if self.encoding is not None:
            _require_string(self.encoding, path="$.tensor_type.encoding")

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def element_count(self) -> Optional[int]:
        product = 1
        for dimension in self.shape:
            if dimension is None:
                return None
            product *= dimension
        return product

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw": self.raw,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "encoding": self.encoding,
        }

    def semantic_payload(self) -> Dict[str, Any]:
        """Return normalized shaped-type semantics for revision comparison."""

        constructor, separator, _ = self.raw.partition("<")
        return {
            "constructor": constructor.strip() if separator else "unknown",
            "shape": list(self.shape),
            "dtype": _normalize_mlir_fragment(self.dtype),
            "encoding": (
                None
                if self.encoding is None
                else _normalize_mlir_fragment(self.encoding)
            ),
        }


@dataclass(frozen=True, order=True)
class Attribute:
    """A printed MLIR operation attribute."""

    name: str
    value: str

    def __post_init__(self) -> None:
        _require_string(self.name, path="$.attribute.name")
        _require_string(self.value, path="$.attribute.value", allow_empty=True)


def deterministic_fact_id(
    artifact_digest: str,
    operation: str,
    ordinal: int,
    *,
    location: Optional[SourceLocation] = None,
) -> str:
    """Build the stable identifier used by extracted MLIR facts."""

    _require_string(artifact_digest, path="$.artifact_hash")
    _require_string(operation, path="$.operation")
    _require_integer(ordinal, path="$.ordinal")
    payload = {
        "artifact_hash": artifact_digest,
        "operation": operation,
        "ordinal": ordinal,
        "location": location.to_dict() if location is not None else None,
    }
    return "fact-" + stable_fingerprint(payload)[:24]


@dataclass(frozen=True)
class LayoutFact:
    """A deterministic observation of one supported MLIR operation."""

    fact_id: str
    kind: str
    operation: str
    ordinal: int
    location: SourceLocation
    results: Tuple[str, ...] = ()
    operands: Tuple[str, ...] = ()
    input_types: Tuple[TensorType, ...] = ()
    result_types: Tuple[TensorType, ...] = ()
    attributes: Tuple[Attribute, ...] = ()
    estimated_bytes: Optional[int] = None
    classification: Optional[str] = None

    def __post_init__(self) -> None:
        _require_string(self.fact_id, path="$.fact.fact_id")
        if any(character.isspace() for character in self.fact_id):
            raise ValidationError(
                "must not contain whitespace", path="$.fact.fact_id"
            )
        if self.kind not in FACT_KINDS:
            allowed = ", ".join(sorted(FACT_KINDS))
            raise ValidationError(
                f"unsupported fact kind {self.kind!r}; expected one of {allowed}",
                path="$.fact.kind",
            )
        _require_string(self.operation, path="$.fact.operation")
        _require_integer(self.ordinal, path="$.fact.ordinal")
        if not isinstance(self.location, SourceLocation):
            raise ValidationError(
                "expected a SourceLocation", path="$.fact.location"
            )

        for field_name in (
            "results",
            "operands",
            "input_types",
            "result_types",
            "attributes",
        ):
            object.__setattr__(self, field_name, tuple(getattr(self, field_name)))

        for field_name in ("results", "operands"):
            for index, value in enumerate(getattr(self, field_name)):
                _require_string(value, path=f"$.fact.{field_name}[{index}]")
        for field_name in ("input_types", "result_types"):
            for index, value in enumerate(getattr(self, field_name)):
                if not isinstance(value, TensorType):
                    raise ValidationError(
                        "expected a TensorType",
                        path=f"$.fact.{field_name}[{index}]",
                    )
        seen_attributes = set()
        for index, attribute in enumerate(self.attributes):
            if not isinstance(attribute, Attribute):
                raise ValidationError(
                    "expected an Attribute",
                    path=f"$.fact.attributes[{index}]",
                )
            if attribute.name in seen_attributes:
                raise ValidationError(
                    f"duplicate attribute {attribute.name!r}",
                    path=f"$.fact.attributes[{index}].name",
                )
            seen_attributes.add(attribute.name)
        # Attribute input order must never influence fingerprints or JSON.
        object.__setattr__(self, "attributes", tuple(sorted(self.attributes)))

        if self.estimated_bytes is not None:
            _require_integer(
                self.estimated_bytes,
                path="$.fact.estimated_bytes",
                minimum=0,
            )
        if (
            self.classification is not None
            and self.classification not in LAYOUT_CLASSIFICATIONS
        ):
            allowed = ", ".join(sorted(LAYOUT_CLASSIFICATIONS))
            raise ValidationError(
                f"unsupported classification {self.classification!r}; "
                f"expected one of {allowed}",
                path="$.fact.classification",
            )

    def identity_key(self) -> str:
        """Return a coarse revision-comparison key.

        Several lowered operations may legitimately share this key. The
        comparator groups them and performs deterministic occurrence matching;
        callers must not assume this value is unique within a capture.
        """

        location = self.location
        if location.file is not None:
            return (
                f"{self.kind}|{self.operation}|"
                f"{location.file}:{location.line}:{location.column}"
            )
        # Artifact-only line numbers and global ordinals both move when an
        # unrelated operation is inserted. Group by operation here and let the
        # comparator align exact semantic fingerprints first.
        return f"{self.kind}|{self.operation}|<artifact>"

    def semantic_payload(self) -> Dict[str, Any]:
        """Return fields that describe behavior, excluding local SSA names."""

        return {
            "kind": self.kind,
            "operation": self.operation,
            "operand_count": len(self.operands),
            "result_count": len(self.results),
            "input_types": [value.semantic_payload() for value in self.input_types],
            "result_types": [value.semantic_payload() for value in self.result_types],
            "attributes": {
                attribute.name: _normalize_mlir_fragment(attribute.value)
                for attribute in self.attributes
            },
            "estimated_bytes": self.estimated_bytes,
            "classification": self.classification,
        }

    def fingerprint(self) -> str:
        """Return a semantic digest suitable for cross-revision comparison.

        Capture-local IDs, SSA names, source positions, and global ordinals are
        deliberately excluded: inserting an unrelated operation can change all
        of them without changing behavior.
        """

        return stable_fingerprint(self.semantic_payload())

    def to_dict(self) -> Dict[str, Any]:
        # Kept local to avoid making the model module depend on JSON decoding.
        return {
            "fact_id": self.fact_id,
            "kind": self.kind,
            "operation": self.operation,
            "ordinal": self.ordinal,
            "location": self.location.to_dict(),
            "results": list(self.results),
            "operands": list(self.operands),
            "input_types": [value.to_dict() for value in self.input_types],
            "result_types": [value.to_dict() for value in self.result_types],
            "attributes": {
                attribute.name: attribute.value for attribute in self.attributes
            },
            "estimated_bytes": self.estimated_bytes,
            "classification": self.classification,
        }


@dataclass(frozen=True)
class Metric:
    """A finite numeric measurement, optionally scoped to one fact."""

    name: str
    value: Union[int, float]
    unit: Optional[str] = None
    fact_id: Optional[str] = None

    def __post_init__(self) -> None:
        _require_string(self.name, path="$.metric.name")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise ValidationError(
                "expected an integer or floating-point number",
                path="$.metric.value",
            )
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValidationError("must be finite", path="$.metric.value")
        if self.unit is not None:
            _require_string(self.unit, path="$.metric.unit")
        if self.fact_id is not None:
            _require_string(self.fact_id, path="$.metric.fact_id")

    def identity_key(self) -> Tuple[Optional[str], str, Optional[str]]:
        return (self.fact_id, self.name, self.unit)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "fact_id": self.fact_id,
        }


@dataclass(frozen=True)
class CaptureMetadata:
    """Provenance required to compare or reproduce a capture."""

    capture_id: str
    timestamp: str
    source: str
    compiler: str
    compiler_version: str
    target: str
    kernel: str
    stage: str
    artifact_hash: str

    def __post_init__(self) -> None:
        for name in (
            "capture_id",
            "timestamp",
            "source",
            "compiler",
            "compiler_version",
            "target",
            "kernel",
            "stage",
            "artifact_hash",
        ):
            _require_string(getattr(self, name), path=f"$.metadata.{name}")
        if any(character.isspace() for character in self.capture_id):
            raise ValidationError(
                "must not contain whitespace", path="$.metadata.capture_id"
            )
        _validate_rfc3339(self.timestamp, path="$.metadata.timestamp")
        if not _SHA256_RE.fullmatch(self.artifact_hash):
            raise ValidationError(
                "expected a lowercase SHA-256 hex digest",
                path="$.metadata.artifact_hash",
            )

    @classmethod
    def create(
        cls,
        *,
        source: str,
        compiler: str,
        compiler_version: str,
        target: str,
        kernel: str,
        stage: str,
        artifact_hash: str,
        timestamp: Optional[str] = None,
        capture_id: Optional[str] = None,
    ) -> "CaptureMetadata":
        """Create metadata, deriving a stable capture ID when omitted."""

        identity = {
            "source": source,
            "compiler": compiler,
            "compiler_version": compiler_version,
            "target": target,
            "kernel": kernel,
            "stage": stage,
            "artifact_hash": artifact_hash,
        }
        return cls(
            capture_id=capture_id or "capture-" + stable_fingerprint(identity)[:24],
            timestamp=timestamp or utc_now_rfc3339(),
            source=source,
            compiler=compiler,
            compiler_version=compiler_version,
            target=target,
            kernel=kernel,
            stage=stage,
            artifact_hash=artifact_hash,
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "capture_id": self.capture_id,
            "timestamp": self.timestamp,
            "source": self.source,
            "compiler": self.compiler,
            "compiler_version": self.compiler_version,
            "target": self.target,
            "kernel": self.kernel,
            "stage": self.stage,
            "artifact_hash": self.artifact_hash,
        }


@dataclass(frozen=True)
class Capture:
    """A versioned, self-contained compiler observation."""

    schema_version: str
    metadata: CaptureMetadata
    facts: Tuple[LayoutFact, ...] = ()
    metrics: Tuple[Metric, ...] = ()

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValidationError(
                f"unsupported schema version {self.schema_version!r}; "
                f"expected {SCHEMA_VERSION!r}",
                path="$.schema_version",
            )
        if not isinstance(self.metadata, CaptureMetadata):
            raise ValidationError(
                "expected CaptureMetadata", path="$.metadata"
            )
        object.__setattr__(self, "facts", tuple(self.facts))
        object.__setattr__(self, "metrics", tuple(self.metrics))

        fact_ids = set()
        for index, fact in enumerate(self.facts):
            if not isinstance(fact, LayoutFact):
                raise ValidationError(
                    "expected a LayoutFact", path=f"$.facts[{index}]"
                )
            if fact.fact_id in fact_ids:
                raise ValidationError(
                    f"duplicate fact ID {fact.fact_id!r}",
                    path=f"$.facts[{index}].fact_id",
                )
            fact_ids.add(fact.fact_id)

        metric_keys = set()
        for index, metric in enumerate(self.metrics):
            if not isinstance(metric, Metric):
                raise ValidationError(
                    "expected a Metric", path=f"$.metrics[{index}]"
                )
            if metric.fact_id is not None and metric.fact_id not in fact_ids:
                raise ValidationError(
                    f"references unknown fact ID {metric.fact_id!r}",
                    path=f"$.metrics[{index}].fact_id",
                )
            key = metric.identity_key()
            if key in metric_keys:
                raise ValidationError(
                    "duplicate metric identity",
                    path=f"$.metrics[{index}]",
                )
            metric_keys.add(key)

    def fingerprint(self) -> str:
        """Return a stable digest of the complete serialized capture."""

        return stable_fingerprint(self.to_dict())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "metadata": self.metadata.to_dict(),
            "facts": [fact.to_dict() for fact in self.facts],
            "metrics": [metric.to_dict() for metric in self.metrics],
        }


# Short aliases retain readability for integrations that do not distinguish
# compiler layout facts from future fact families.
Fact = LayoutFact
NumericMetric = Metric


__all__ = [
    "Attribute",
    "Capture",
    "CaptureMetadata",
    "FACT_KINDS",
    "Fact",
    "JsonScalar",
    "JsonValue",
    "LAYOUT_CLASSIFICATIONS",
    "LayoutFact",
    "Metric",
    "NumericMetric",
    "SCHEMA_VERSION",
    "SourceLocation",
    "TensorType",
    "artifact_hash",
    "canonical_json",
    "deterministic_fact_id",
    "stable_fingerprint",
    "utc_now_rfc3339",
]

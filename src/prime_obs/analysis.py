"""Deterministic structural comparison for PRIME captures.

This module deliberately contains no presentation or file-system logic.  It turns
two immutable captures into an immutable, structured result that can be rendered
by a CLI, a test, or a future service without changing comparison semantics.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
from typing import (
    DefaultDict,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .errors import PrimeObsError
from .models import SCHEMA_VERSION, Capture, LayoutFact, Metric


class ComparisonError(PrimeObsError, ValueError):
    """Raised when a capture is structurally valid but cannot be compared safely."""


class ChangeKind(str, Enum):
    """Kinds used by both fact and metric comparisons."""

    ADDED = "added"
    REMOVED = "removed"
    CHANGED = "changed"
    UNCHANGED = "unchanged"


@dataclass(frozen=True)
class FieldValue:
    """An immutable JSON field value which distinguishes missing from ``null``."""

    present: bool
    canonical_json: Optional[str] = None

    @classmethod
    def missing(cls) -> "FieldValue":
        return cls(present=False)

    @classmethod
    def from_value(cls, value: object) -> "FieldValue":
        return cls(
            present=True,
            canonical_json=json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            ),
        )

    def value(self) -> object:
        """Return the decoded JSON value, or ``None`` for a missing field.

        Callers that need to distinguish a missing field from JSON ``null`` must
        inspect :attr:`present` as well.
        """

        if not self.present:
            return None
        if self.canonical_json is None:  # Defensive: construction normally prevents this.
            raise ComparisonError("present field value has no JSON representation")
        return json.loads(self.canonical_json)


@dataclass(frozen=True)
class FieldChange:
    """One leaf-level difference between two serialized layout facts."""

    path: str
    baseline: FieldValue
    candidate: FieldValue


@dataclass(frozen=True)
class FactChange:
    """A changed fact paired by semantic identity."""

    identity: str
    baseline: LayoutFact
    candidate: LayoutFact
    fields: Tuple[FieldChange, ...]


@dataclass(frozen=True)
class MetricIdentity:
    """The semantic identity of a measurement.

    A metric name alone is insufficient because captures can attach the same
    measurement to more than one fact.  Unit is included to prevent silently
    comparing values expressed in incompatible units.
    """

    name: str
    fact_identity: Optional[str]
    unit: Optional[str]

    def sort_key(self) -> Tuple[int, str, str, int, str]:
        return (
            0 if self.fact_identity is None else 1,
            self.fact_identity or "",
            self.name,
            0 if self.unit is None else 1,
            self.unit or "",
        )

    def display_name(self) -> str:
        prefix = (
            "" if self.fact_identity is None else "{}:".format(self.fact_identity)
        )
        suffix = "" if self.unit is None else " [{}]".format(self.unit)
        return "{}{}{}".format(prefix, self.name, suffix)


@dataclass(frozen=True)
class MetricDelta:
    """A numeric measurement delta from baseline to candidate."""

    identity: MetricIdentity
    kind: ChangeKind
    baseline: Optional[Metric]
    candidate: Optional[Metric]
    absolute_delta: Optional[Union[int, float]]
    percent_delta: Optional[float]


@dataclass(frozen=True)
class CaptureDiff:
    """Complete structural and metric comparison of two captures."""

    baseline: Capture
    candidate: Capture
    added: Tuple[LayoutFact, ...]
    removed: Tuple[LayoutFact, ...]
    changed: Tuple[FactChange, ...]
    unchanged_count: int
    metrics: Tuple[MetricDelta, ...]

    @property
    def changed_metric_count(self) -> int:
        return sum(delta.kind is not ChangeKind.UNCHANGED for delta in self.metrics)

    @property
    def has_differences(self) -> bool:
        return bool(self.added or self.removed or self.changed or self.changed_metric_count)

    @property
    def baseline_fact_count(self) -> int:
        return len(self.baseline.facts)

    @property
    def candidate_fact_count(self) -> int:
        return len(self.candidate.facts)


@dataclass(frozen=True)
class ValidationIssue:
    """An actionable capture validation finding."""

    path: str
    code: str
    message: str


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _fact_sort_key(fact: LayoutFact) -> Tuple[str, int, str]:
    return (fact.identity_key(), fact.ordinal, fact.fingerprint())


def _fact_comparison_payload(fact: LayoutFact) -> Dict[str, object]:
    """Return fields that carry revision-comparison semantics.

    Raw SSA names and provenance remain in the capture, but they are excluded
    here because an unrelated insertion can renumber or reposition later facts.
    This mirrors ``LayoutFact.fingerprint`` while retaining a decoded payload
    for leaf-level reporting.
    """

    return dict(fact.semantic_payload())


def _group_facts(facts: Iterable[LayoutFact]) -> Mapping[str, List[LayoutFact]]:
    grouped: DefaultDict[str, List[LayoutFact]] = defaultdict(list)
    for fact in facts:
        grouped[fact.identity_key()].append(fact)
    for values in grouped.values():
        values.sort(key=_fact_sort_key)
    return grouped


def _path_for_key(parent: str, key: str) -> str:
    if key.isidentifier():
        return "{}.{}".format(parent, key)
    return "{}[{}]".format(parent, json.dumps(key, ensure_ascii=False))


def _collect_field_changes(
    baseline: object,
    candidate: object,
    path: str = "$",
) -> Tuple[FieldChange, ...]:
    changes: List[FieldChange] = []

    if isinstance(baseline, Mapping) and isinstance(candidate, Mapping):
        baseline_map = {str(key): value for key, value in baseline.items()}
        candidate_map = {str(key): value for key, value in candidate.items()}
        for key in sorted(set(baseline_map).union(candidate_map)):
            child_path = _path_for_key(path, key)
            in_baseline = key in baseline_map
            in_candidate = key in candidate_map
            if not in_baseline:
                changes.append(
                    FieldChange(
                        path=child_path,
                        baseline=FieldValue.missing(),
                        candidate=FieldValue.from_value(candidate_map[key]),
                    )
                )
            elif not in_candidate:
                changes.append(
                    FieldChange(
                        path=child_path,
                        baseline=FieldValue.from_value(baseline_map[key]),
                        candidate=FieldValue.missing(),
                    )
                )
            else:
                changes.extend(
                    _collect_field_changes(
                        baseline_map[key], candidate_map[key], path=child_path
                    )
                )
        return tuple(changes)

    if isinstance(baseline, (list, tuple)) and isinstance(candidate, (list, tuple)):
        common_length = min(len(baseline), len(candidate))
        for index in range(common_length):
            changes.extend(
                _collect_field_changes(
                    baseline[index], candidate[index], path="{}[{}]".format(path, index)
                )
            )
        for index in range(common_length, len(baseline)):
            changes.append(
                FieldChange(
                    path="{}[{}]".format(path, index),
                    baseline=FieldValue.from_value(baseline[index]),
                    candidate=FieldValue.missing(),
                )
            )
        for index in range(common_length, len(candidate)):
            changes.append(
                FieldChange(
                    path="{}[{}]".format(path, index),
                    baseline=FieldValue.missing(),
                    candidate=FieldValue.from_value(candidate[index]),
                )
            )
        return tuple(changes)

    if _canonical_json(baseline) != _canonical_json(candidate):
        changes.append(
            FieldChange(
                path=path,
                baseline=FieldValue.from_value(baseline),
                candidate=FieldValue.from_value(candidate),
            )
        )
    return tuple(changes)


def _compare_fact_groups(
    identity: str,
    baseline: Sequence[LayoutFact],
    candidate: Sequence[LayoutFact],
) -> Tuple[List[LayoutFact], List[LayoutFact], List[FactChange], int]:
    """Pair one semantic identity group, preferring exact fingerprint matches."""

    baseline_by_fingerprint: DefaultDict[str, List[LayoutFact]] = defaultdict(list)
    candidate_by_fingerprint: DefaultDict[str, List[LayoutFact]] = defaultdict(list)
    for fact in baseline:
        baseline_by_fingerprint[fact.fingerprint()].append(fact)
    for fact in candidate:
        candidate_by_fingerprint[fact.fingerprint()].append(fact)

    unchanged = 0
    unmatched_baseline: List[LayoutFact] = []
    unmatched_candidate: List[LayoutFact] = []
    fingerprints = sorted(set(baseline_by_fingerprint).union(candidate_by_fingerprint))
    for fingerprint in fingerprints:
        baseline_matches = baseline_by_fingerprint.get(fingerprint, [])
        candidate_matches = candidate_by_fingerprint.get(fingerprint, [])
        match_count = min(len(baseline_matches), len(candidate_matches))
        unchanged += match_count
        unmatched_baseline.extend(baseline_matches[match_count:])
        unmatched_candidate.extend(candidate_matches[match_count:])

    unmatched_baseline.sort(key=_fact_sort_key)
    unmatched_candidate.sort(key=_fact_sort_key)
    changed: List[FactChange] = []
    paired_count = min(len(unmatched_baseline), len(unmatched_candidate))
    for index in range(paired_count):
        baseline_fact = unmatched_baseline[index]
        candidate_fact = unmatched_candidate[index]
        baseline_payload = _fact_comparison_payload(baseline_fact)
        candidate_payload = _fact_comparison_payload(candidate_fact)
        field_changes = _collect_field_changes(baseline_payload, candidate_payload)
        changed.append(
            FactChange(
                identity=identity,
                baseline=baseline_fact,
                candidate=candidate_fact,
                fields=field_changes,
            )
        )

    return (
        unmatched_candidate[paired_count:],
        unmatched_baseline[paired_count:],
        changed,
        unchanged,
    )


def _metric_identity(
    metric: Metric, fact_identities: Mapping[str, str]
) -> MetricIdentity:
    fact_identity = (
        None
        if metric.fact_id is None
        else fact_identities.get(metric.fact_id, metric.fact_id)
    )
    return MetricIdentity(
        name=metric.name, fact_identity=fact_identity, unit=metric.unit
    )


def _index_metrics(
    metrics: Iterable[Metric],
    facts: Iterable[LayoutFact],
    capture_name: str,
) -> Dict[MetricIdentity, Metric]:
    ordered_facts = sorted(facts, key=_fact_sort_key)
    occurrences: DefaultDict[Tuple[str, str], int] = defaultdict(int)
    fact_identities: Dict[str, str] = {}
    for fact in ordered_facts:
        base_identity = fact.identity_key()
        fingerprint = fact.fingerprint()
        occurrence_key = (base_identity, fingerprint)
        occurrence = occurrences[occurrence_key]
        occurrences[occurrence_key] += 1
        fact_identities[fact.fact_id] = "{}|semantic:{}|occurrence:{}".format(
            base_identity, fingerprint[:24], occurrence
        )
    indexed: Dict[MetricIdentity, Metric] = {}
    for metric in metrics:
        identity = _metric_identity(metric, fact_identities)
        if identity in indexed:
            raise ComparisonError(
                "{} contains duplicate metric identity {!r}".format(
                    capture_name, identity.display_name()
                )
            )
        indexed[identity] = metric
    return indexed


def _compare_metrics(baseline: Capture, candidate: Capture) -> Tuple[MetricDelta, ...]:
    baseline_metrics = _index_metrics(baseline.metrics, baseline.facts, "baseline")
    candidate_metrics = _index_metrics(candidate.metrics, candidate.facts, "candidate")
    identities = sorted(
        set(baseline_metrics).union(candidate_metrics), key=MetricIdentity.sort_key
    )
    deltas: List[MetricDelta] = []
    for identity in identities:
        baseline_metric = baseline_metrics.get(identity)
        candidate_metric = candidate_metrics.get(identity)
        if baseline_metric is None:
            kind = ChangeKind.ADDED
            absolute_delta = None
            percent_delta = None
        elif candidate_metric is None:
            kind = ChangeKind.REMOVED
            absolute_delta = None
            percent_delta = None
        else:
            baseline_value = baseline_metric.value
            candidate_value = candidate_metric.value
            try:
                absolute_delta = candidate_value - baseline_value
            except OverflowError:
                absolute_delta = None
            if isinstance(absolute_delta, float) and not math.isfinite(absolute_delta):
                absolute_delta = None
            if baseline_value == 0 or absolute_delta is None:
                percent_delta = None
            else:
                try:
                    percent_delta = (absolute_delta / baseline_value) * 100.0
                except OverflowError:
                    percent_delta = None
                if percent_delta is not None and not math.isfinite(percent_delta):
                    percent_delta = None
            kind = (
                ChangeKind.UNCHANGED
                if candidate_value == baseline_value
                else ChangeKind.CHANGED
            )
        deltas.append(
            MetricDelta(
                identity=identity,
                kind=kind,
                baseline=baseline_metric,
                candidate=candidate_metric,
                absolute_delta=absolute_delta,
                percent_delta=percent_delta,
            )
        )
    return tuple(deltas)


def compare_captures(baseline: Capture, candidate: Capture) -> CaptureDiff:
    """Compare two captures deterministically.

    Facts are grouped by their model-defined semantic identity.  Exact
    fingerprints are paired first, after which remaining facts in the same group
    are reported as changes.  This makes duplicate input resilient while keeping
    results independent of capture order.
    """

    compatibility_fields = ("compiler", "target", "kernel", "stage")
    mismatches = [
        "{}={!r} vs {!r}".format(
            field,
            getattr(baseline.metadata, field),
            getattr(candidate.metadata, field),
        )
        for field in compatibility_fields
        if getattr(baseline.metadata, field) != getattr(candidate.metadata, field)
    ]
    if mismatches:
        raise ComparisonError(
            "captures are not comparable: {}".format(", ".join(mismatches))
        )

    baseline_groups = _group_facts(baseline.facts)
    candidate_groups = _group_facts(candidate.facts)
    added: List[LayoutFact] = []
    removed: List[LayoutFact] = []
    changed: List[FactChange] = []
    unchanged_count = 0

    for identity in sorted(set(baseline_groups).union(candidate_groups)):
        group_added, group_removed, group_changed, group_unchanged = _compare_fact_groups(
            identity,
            baseline_groups.get(identity, ()),
            candidate_groups.get(identity, ()),
        )
        added.extend(group_added)
        removed.extend(group_removed)
        changed.extend(group_changed)
        unchanged_count += group_unchanged

    added.sort(key=_fact_sort_key)
    removed.sort(key=_fact_sort_key)
    changed.sort(
        key=lambda value: (
            value.identity,
            value.baseline.fingerprint(),
            value.candidate.fingerprint(),
        )
    )
    return CaptureDiff(
        baseline=baseline,
        candidate=candidate,
        added=tuple(added),
        removed=tuple(removed),
        changed=tuple(changed),
        unchanged_count=unchanged_count,
        metrics=_compare_metrics(baseline, candidate),
    )


def diff_captures(baseline: Capture, candidate: Capture) -> CaptureDiff:
    """Alias for :func:`compare_captures` for discoverable API naming."""

    return compare_captures(baseline, candidate)


def validate_capture(capture: Capture) -> Tuple[ValidationIssue, ...]:
    """Perform cross-record checks not expressible in individual dataclasses."""

    issues: List[ValidationIssue] = []
    if capture.schema_version != SCHEMA_VERSION:
        issues.append(
            ValidationIssue(
                path="$.schema_version",
                code="unsupported_schema",
                message="expected {!r}, found {!r}".format(
                    SCHEMA_VERSION, capture.schema_version
                ),
            )
        )

    known_fact_ids = {fact.fact_id for fact in capture.facts}
    for index, fact in enumerate(capture.facts):
        if fact.estimated_bytes is not None and fact.estimated_bytes < 0:
            issues.append(
                ValidationIssue(
                    path="$.facts[{}].estimated_bytes".format(index),
                    code="negative_estimated_bytes",
                    message="estimated bytes must be non-negative",
                )
            )

    seen_metrics: Dict[Tuple[Optional[str], str, Optional[str]], int] = {}
    for index, metric in enumerate(capture.metrics):
        identity = metric.identity_key()
        if identity in seen_metrics:
            issues.append(
                ValidationIssue(
                    path="$.metrics[{}]".format(index),
                    code="duplicate_metric_identity",
                    message="metric identity duplicates $.metrics[{}]".format(
                        seen_metrics[identity]
                    ),
                )
            )
        else:
            seen_metrics[identity] = index
        if isinstance(metric.value, float) and not math.isfinite(metric.value):
            issues.append(
                ValidationIssue(
                    path="$.metrics[{}].value".format(index),
                    code="non_finite_metric",
                    message="metric values must be finite",
                )
            )
        if metric.fact_id is not None and metric.fact_id not in known_fact_ids:
            issues.append(
                ValidationIssue(
                    path="$.metrics[{}].fact_id".format(index),
                    code="unknown_fact_id",
                    message="metric references missing fact {!r}".format(metric.fact_id),
                )
            )

    return tuple(issues)

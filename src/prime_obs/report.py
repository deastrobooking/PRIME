"""Presentation helpers for PRIME analysis results.

Report construction is intentionally pure: callers provide model objects and
receive text.  File handling and exit-code policy belong to :mod:`prime_obs.cli`.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Union

from .analysis import (
    CaptureDiff,
    ChangeKind,
    FactChange,
    FieldValue,
    MetricDelta,
    ValidationIssue,
)
from .models import Capture, LayoutFact

REPORT_VERSION = "1.0.0"


def _capture_summary(capture: Capture) -> Dict[str, object]:
    metadata = capture.metadata
    return {
        "capture_id": metadata.capture_id,
        "fingerprint": capture.fingerprint(),
        "source": metadata.source,
        "compiler": metadata.compiler,
        "compiler_version": metadata.compiler_version,
        "target": metadata.target,
        "kernel": metadata.kernel,
        "stage": metadata.stage,
        "artifact_hash": metadata.artifact_hash,
        "fact_count": len(capture.facts),
        "metric_count": len(capture.metrics),
    }


def _fact_record(fact: LayoutFact) -> Dict[str, object]:
    return {
        "identity": fact.identity_key(),
        "fingerprint": fact.fingerprint(),
        "fact": fact.to_dict(),
    }


def _field_value_record(value: FieldValue) -> Dict[str, object]:
    record: Dict[str, object] = {"present": value.present}
    if value.present:
        record["value"] = value.value()
    return record


def _fact_change_record(change: FactChange) -> Dict[str, object]:
    return {
        "identity": change.identity,
        "baseline": _fact_record(change.baseline),
        "candidate": _fact_record(change.candidate),
        "fields": [
            {
                "path": field.path,
                "baseline": _field_value_record(field.baseline),
                "candidate": _field_value_record(field.candidate),
            }
            for field in change.fields
        ],
    }


def _metric_record(delta: MetricDelta) -> Dict[str, object]:
    return {
        "identity": {
            "name": delta.identity.name,
            "fact_identity": delta.identity.fact_identity,
            "unit": delta.identity.unit,
        },
        "kind": delta.kind.value,
        "baseline": None if delta.baseline is None else delta.baseline.to_dict(),
        "candidate": None if delta.candidate is None else delta.candidate.to_dict(),
        "absolute_delta": delta.absolute_delta,
        "percent_delta": delta.percent_delta,
    }


def diff_to_dict(diff: CaptureDiff) -> Dict[str, object]:
    """Convert a capture diff to its stable public report representation."""

    changed_metric_count = diff.changed_metric_count
    return {
        "report_version": REPORT_VERSION,
        "kind": "prime.capture_diff",
        "baseline": _capture_summary(diff.baseline),
        "candidate": _capture_summary(diff.candidate),
        "different": diff.has_differences,
        "summary": {
            "facts": {
                "baseline": diff.baseline_fact_count,
                "candidate": diff.candidate_fact_count,
                "added": len(diff.added),
                "removed": len(diff.removed),
                "changed": len(diff.changed),
                "unchanged": diff.unchanged_count,
            },
            "metrics": {
                "total": len(diff.metrics),
                "different": changed_metric_count,
                "unchanged": len(diff.metrics) - changed_metric_count,
            },
        },
        "facts": {
            "added": [_fact_record(fact) for fact in diff.added],
            "removed": [_fact_record(fact) for fact in diff.removed],
            "changed": [_fact_change_record(change) for change in diff.changed],
        },
        "metrics": [_metric_record(delta) for delta in diff.metrics],
    }


def render_diff_json(diff: CaptureDiff, *, pretty: bool = True) -> str:
    """Render a deterministic JSON report."""

    if pretty:
        return json.dumps(
            diff_to_dict(diff),
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ) + "\n"
    return json.dumps(
        diff_to_dict(diff),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ) + "\n"


def _format_number(value: Union[int, float]) -> str:
    if isinstance(value, int):
        return str(value)
    if value == 0.0:
        return "0"
    return "{:.12g}".format(value)


def _format_signed(value: Union[int, float]) -> str:
    if isinstance(value, int):
        return "0" if value == 0 else "{:+d}".format(value)
    if value == 0.0:
        return "0"
    return "{:+.12g}".format(value)


def _format_field_value(value: FieldValue) -> str:
    if not value.present:
        return "<missing>"
    if value.canonical_json is None:
        return "<invalid>"
    return value.canonical_json


def _fact_heading(fact: LayoutFact) -> str:
    location = fact.location
    source = location.file or "<artifact>"
    position = "{}:{}:{}".format(source, location.line, location.column)
    details: List[str] = [fact.kind, fact.operation, position]
    if fact.classification is not None:
        details.append("class={}".format(fact.classification))
    if fact.estimated_bytes is not None:
        details.append("bytes={}".format(fact.estimated_bytes))
    return " | ".join(details)


def _render_metric(delta: MetricDelta) -> str:
    marker = {
        ChangeKind.ADDED: "+",
        ChangeKind.REMOVED: "-",
        ChangeKind.CHANGED: "~",
        ChangeKind.UNCHANGED: "=",
    }[delta.kind]
    name = delta.identity.display_name()
    if delta.baseline is None and delta.candidate is not None:
        return "  {} {}: {}".format(
            marker, name, _format_number(delta.candidate.value)
        )
    if delta.candidate is None and delta.baseline is not None:
        return "  {} {}: {}".format(
            marker, name, _format_number(delta.baseline.value)
        )
    if delta.baseline is None or delta.candidate is None:
        return "  {} {}: <unavailable>".format(marker, name)

    baseline_value = _format_number(delta.baseline.value)
    candidate_value = _format_number(delta.candidate.value)
    absolute = (
        "n/a"
        if delta.absolute_delta is None
        else _format_signed(delta.absolute_delta)
    )
    percent = (
        "n/a"
        if delta.percent_delta is None
        else "{:+.4g}%".format(delta.percent_delta)
    )
    return "  {} {}: {} -> {} (delta {}, {})".format(
        marker, name, baseline_value, candidate_value, absolute, percent
    )


def render_diff_text(diff: CaptureDiff) -> str:
    """Render a compact, deterministic report for humans and CI logs."""

    baseline = diff.baseline.metadata
    candidate = diff.candidate.metadata
    lines = [
        "PRIME capture diff",
        "baseline: {} ({} {}, {}, {})".format(
            baseline.capture_id,
            baseline.compiler,
            baseline.compiler_version,
            baseline.target,
            baseline.stage,
        ),
        "candidate: {} ({} {}, {}, {})".format(
            candidate.capture_id,
            candidate.compiler,
            candidate.compiler_version,
            candidate.target,
            candidate.stage,
        ),
        "facts: +{} -{} ~{} ={} ({} -> {})".format(
            len(diff.added),
            len(diff.removed),
            len(diff.changed),
            diff.unchanged_count,
            diff.baseline_fact_count,
            diff.candidate_fact_count,
        ),
        "metrics: {} different, {} unchanged".format(
            diff.changed_metric_count,
            len(diff.metrics) - diff.changed_metric_count,
        ),
    ]

    if diff.added:
        lines.append("")
        lines.append("Added layout facts:")
        for fact in diff.added:
            lines.append("  + {}".format(_fact_heading(fact)))

    if diff.removed:
        lines.append("")
        lines.append("Removed layout facts:")
        for fact in diff.removed:
            lines.append("  - {}".format(_fact_heading(fact)))

    if diff.changed:
        lines.append("")
        lines.append("Changed layout facts:")
        for change in diff.changed:
            lines.append("  ~ {}".format(change.identity))
            for field in change.fields:
                lines.append(
                    "      {}: {} -> {}".format(
                        field.path,
                        _format_field_value(field.baseline),
                        _format_field_value(field.candidate),
                    )
                )

    if diff.metrics:
        lines.append("")
        lines.append("Metric deltas:")
        lines.extend(_render_metric(delta) for delta in diff.metrics)

    lines.append("")
    lines.append("result: {}".format("different" if diff.has_differences else "identical"))
    return "\n".join(lines) + "\n"


def validation_to_dict(
    capture: Capture,
    issues: Sequence[ValidationIssue],
    *,
    source: Optional[str] = None,
) -> Dict[str, object]:
    """Build a stable validation result object."""

    return {
        "report_version": REPORT_VERSION,
        "kind": "prime.capture_validation",
        "source": source,
        "valid": not issues,
        "capture": _capture_summary(capture),
        "issues": [
            {"path": issue.path, "code": issue.code, "message": issue.message}
            for issue in issues
        ],
    }


def render_validation_json(
    capture: Capture,
    issues: Sequence[ValidationIssue],
    *,
    source: Optional[str] = None,
) -> str:
    """Render capture validation as deterministic JSON."""

    return json.dumps(
        validation_to_dict(capture, issues, source=source),
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def render_validation_text(
    capture: Capture,
    issues: Sequence[ValidationIssue],
    *,
    source: Optional[str] = None,
) -> str:
    """Render capture validation for humans."""

    label = source or capture.metadata.capture_id
    if issues:
        lines = ["INVALID {} ({} issue(s))".format(label, len(issues))]
        lines.extend(
            "  {} [{}]: {}".format(issue.path, issue.code, issue.message)
            for issue in issues
        )
        return "\n".join(lines) + "\n"
    return (
        "VALID {}: capture={} facts={} metrics={} fingerprint={}\n".format(
            label,
            capture.metadata.capture_id,
            len(capture.facts),
            len(capture.metrics),
            capture.fingerprint(),
        )
    )


def validation_failure_to_dict(
    source: str,
    message: str,
    *,
    path: str = "$",
    code: str = "invalid_capture",
) -> Dict[str, object]:
    """Build a validation report when decoding failed before a Capture existed."""

    return {
        "report_version": REPORT_VERSION,
        "kind": "prime.capture_validation",
        "source": source,
        "valid": False,
        "capture": None,
        "issues": [{"path": path, "code": code, "message": message}],
    }


def render_validation_failure_json(
    source: str,
    message: str,
    *,
    path: str = "$",
    code: str = "invalid_capture",
) -> str:
    """Render an early validation failure as deterministic JSON."""

    return json.dumps(
        validation_failure_to_dict(
            source, message, path=path, code=code
        ),
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def render_validation_failure_text(
    source: str,
    message: str,
    *,
    path: str = "$",
    code: str = "invalid_capture",
) -> str:
    """Render an early validation failure for humans."""

    return "INVALID {}\n  {} [{}]: {}\n".format(source, path, code, message)


__all__ = [
    "REPORT_VERSION",
    "diff_to_dict",
    "render_diff_json",
    "render_diff_text",
    "render_validation_failure_json",
    "render_validation_failure_text",
    "render_validation_json",
    "render_validation_text",
    "validation_failure_to_dict",
    "validation_to_dict",
]

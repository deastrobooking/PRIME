from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from prime_obs.errors import ValidationError
from prime_obs.models import (
    CaptureMetadata,
    Metric,
    SourceLocation,
    artifact_hash,
)


class ModelTests(unittest.TestCase):
    def test_metadata_factory_derives_stable_capture_id(self) -> None:
        digest = artifact_hash("module {}")
        arguments = {
            "source": "mlir-text",
            "compiler": "triton",
            "compiler_version": "3.7.0",
            "target": "cuda:80",
            "kernel": "example",
            "stage": "ttgir",
            "artifact_hash": digest,
        }

        first = CaptureMetadata.create(
            **arguments,
            timestamp="2026-08-03T16:00:00Z",
        )
        second = CaptureMetadata.create(
            **arguments,
            timestamp="2026-08-03T17:00:00Z",
        )

        self.assertEqual(first.capture_id, second.capture_id)
        self.assertTrue(first.capture_id.startswith("capture-"))

    def test_domain_objects_are_immutable(self) -> None:
        location = SourceLocation(line=1, column=2, file="kernel.py")

        with self.assertRaises(FrozenInstanceError):
            location.line = 3  # type: ignore[misc]

    def test_metric_rejects_non_finite_values(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                Metric(name="kernel.duration_ns", value=value, unit="ns")

    def test_metadata_requires_timezone(self) -> None:
        with self.assertRaises(ValidationError):
            CaptureMetadata(
                capture_id="capture",
                timestamp="2026-08-03T16:00:00",
                source="mlir-text",
                compiler="triton",
                compiler_version="3.7.0",
                target="cuda:80",
                kernel="example",
                stage="ttgir",
                artifact_hash=artifact_hash("module {}"),
            )

    def test_metadata_uses_version_independent_rfc3339_grammar(self) -> None:
        valid = (
            "2026-08-03T16:00:00Z",
            "2026-08-03T16:00:00.123456Z",
            "2026-08-03T16:00:00+05:30",
            "2026-12-31T23:59:60-04:00",
        )
        invalid = (
            "20260803T160000+00:00",
            "2026-08-03 16:00:00Z",
            "2026-08-03T16:00:00+00:00:01",
            "2026-02-30T16:00:00Z",
            "2026-08-03T24:00:00Z",
            "2026-08-03T16:00:00+24:00",
        )
        common = {
            "capture_id": "capture",
            "source": "test",
            "compiler": "triton",
            "compiler_version": "3.7.0",
            "target": "cuda:80",
            "kernel": "kernel",
            "stage": "ttgir",
            "artifact_hash": artifact_hash("timestamp"),
        }

        for timestamp in valid:
            with self.subTest(timestamp=timestamp):
                CaptureMetadata(timestamp=timestamp, **common)
        for timestamp in invalid:
            with self.subTest(timestamp=timestamp), self.assertRaises(ValidationError):
                CaptureMetadata(timestamp=timestamp, **common)


if __name__ == "__main__":
    unittest.main()

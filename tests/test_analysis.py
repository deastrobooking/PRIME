from __future__ import annotations

import unittest
from pathlib import Path

from prime_obs.analysis import ChangeKind, compare_captures
from prime_obs.mlir import extract_mlir_capture
from prime_obs.models import Capture, CaptureMetadata, Metric, artifact_hash


FIXTURES = Path(__file__).parent / "fixtures"


def capture_from_fixture(name: str, duration_ns: float) -> Capture:
    text = (FIXTURES / name).read_text(encoding="utf-8")
    metadata = CaptureMetadata.create(
        source="mlir-text",
        compiler="triton",
        compiler_version="3.7.0",
        target="cuda:80",
        kernel="layout_example",
        stage="ttgir",
        artifact_hash=artifact_hash(text),
        timestamp="2026-08-03T16:00:00Z",
        capture_id=name.removesuffix(".mlir"),
    )
    return extract_mlir_capture(
        text,
        metadata,
        metrics=(Metric(name="kernel.duration_ns", value=duration_ns, unit="ns"),),
    )


class CaptureAnalysisTests(unittest.TestCase):
    def test_reports_structural_and_metric_deltas(self) -> None:
        baseline = capture_from_fixture("layout_baseline.mlir", 1000.0)
        candidate = capture_from_fixture("layout_candidate.mlir", 1250.0)

        comparison = compare_captures(baseline, candidate)

        self.assertTrue(comparison.has_differences)
        self.assertEqual(len(comparison.added), 1)
        self.assertEqual(comparison.added[0].operation, "ttg.convert_layout")
        self.assertEqual(len(comparison.changed), 1)
        self.assertEqual(comparison.changed[0].baseline.operation, "ttg.convert_layout")
        self.assertEqual(comparison.unchanged_count, 1)
        self.assertEqual(len(comparison.metrics), 1)
        metric = comparison.metrics[0]
        self.assertEqual(metric.kind, ChangeKind.CHANGED)
        self.assertEqual(metric.absolute_delta, 250.0)
        self.assertEqual(metric.percent_delta, 25.0)

    def test_identical_capture_has_no_differences(self) -> None:
        capture = capture_from_fixture("layout_baseline.mlir", 1000.0)

        comparison = compare_captures(capture, capture)

        self.assertFalse(comparison.has_differences)
        self.assertEqual(comparison.unchanged_count, len(capture.facts))


if __name__ == "__main__":
    unittest.main()

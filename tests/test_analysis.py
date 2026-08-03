from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from prime_obs.analysis import ChangeKind, ComparisonError, compare_captures, validate_capture
from prime_obs.mlir import extract_mlir_capture
from prime_obs.models import (
    SCHEMA_VERSION,
    Capture,
    CaptureMetadata,
    LayoutFact,
    Metric,
    SourceLocation,
    TensorType,
    artifact_hash,
)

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

    def test_refuses_incompatible_capture_provenance(self) -> None:
        baseline = capture_from_fixture("layout_baseline.mlir", 1000.0)
        candidate = replace(
            baseline,
            metadata=replace(baseline.metadata, target="cuda:90"),
        )

        with self.assertRaisesRegex(ComparisonError, "target"):
            compare_captures(baseline, candidate)

    def test_same_source_location_facts_and_metrics_are_disambiguated(self) -> None:
        location = SourceLocation(file="kernel.py", line=5, column=3)
        tensor = TensorType(raw="tensor<4xf32>", shape=(4,), dtype="f32")
        facts = (
            LayoutFact(
                fact_id="fact-a",
                kind="load",
                operation="tt.load",
                ordinal=0,
                location=location,
                results=("%0",),
                result_types=(tensor,),
                estimated_bytes=16,
            ),
            LayoutFact(
                fact_id="fact-b",
                kind="load",
                operation="tt.load",
                ordinal=1,
                location=location,
                results=("%1",),
                result_types=(tensor,),
                estimated_bytes=16,
            ),
        )
        metadata = CaptureMetadata.create(
            source="test",
            compiler="triton",
            compiler_version="3.7.0",
            target="cuda:80",
            kernel="kernel",
            stage="ttgir",
            artifact_hash=artifact_hash("same-location"),
            timestamp="2026-08-03T16:00:00Z",
        )
        capture = Capture(
            schema_version=SCHEMA_VERSION,
            metadata=metadata,
            facts=facts,
            metrics=(
                Metric(name="cycles", value=10, fact_id="fact-a"),
                Metric(name="cycles", value=20, fact_id="fact-b"),
            ),
        )

        self.assertEqual(validate_capture(capture), ())
        comparison = compare_captures(capture, capture)
        self.assertFalse(comparison.has_differences)
        self.assertEqual(len(comparison.metrics), 2)

    def test_fileless_insert_does_not_cascade_to_other_operation_kinds(self) -> None:
        tensor_a = TensorType(
            raw="tensor<4xf32, #a>", shape=(4,), dtype="f32", encoding="#a"
        )
        tensor_b = TensorType(
            raw="tensor<4xf32, #b>", shape=(4,), dtype="f32", encoding="#b"
        )

        def fact(
            fact_id: str,
            kind: str,
            operation: str,
            ordinal: int,
            line: int,
            result_type: TensorType,
        ) -> LayoutFact:
            return LayoutFact(
                fact_id=fact_id,
                kind=kind,
                operation=operation,
                ordinal=ordinal,
                location=SourceLocation(line=line, column=1),
                results=("%value",),
                result_types=(result_type,),
            )

        metadata = CaptureMetadata.create(
            source="test",
            compiler="triton",
            compiler_version="3.7.0",
            target="cuda:80",
            kernel="kernel",
            stage="ttgir",
            artifact_hash=artifact_hash("fileless"),
            timestamp="2026-08-03T16:00:00Z",
        )
        baseline = Capture(
            schema_version=SCHEMA_VERSION,
            metadata=metadata,
            facts=(
                fact(
                    "fact-base-convert",
                    "layout_conversion",
                    "ttg.convert_layout",
                    0,
                    1,
                    tensor_a,
                ),
                fact("fact-base-reduce", "reduction", "tt.reduce", 1, 2, tensor_b),
            ),
        )
        candidate = Capture(
            schema_version=SCHEMA_VERSION,
            metadata=metadata,
            facts=(
                fact(
                    "fact-candidate-convert",
                    "layout_conversion",
                    "ttg.convert_layout",
                    0,
                    1,
                    tensor_a,
                ),
                fact(
                    "fact-extra-convert",
                    "layout_conversion",
                    "ttg.convert_layout",
                    1,
                    2,
                    tensor_b,
                ),
                fact("fact-candidate-reduce", "reduction", "tt.reduce", 2, 3, tensor_b),
            ),
        )

        comparison = compare_captures(baseline, candidate)

        self.assertEqual(len(comparison.added), 1)
        self.assertEqual(len(comparison.removed), 0)
        self.assertEqual(comparison.unchanged_count, 2)

    def test_large_integer_metric_delta_remains_exact(self) -> None:
        baseline = capture_from_fixture("layout_baseline.mlir", 1000.0)
        baseline = replace(
            baseline,
            metrics=(Metric(name="instructions", value=2**53),),
        )
        candidate = replace(
            baseline,
            metrics=(Metric(name="instructions", value=2**53 + 1),),
        )

        comparison = compare_captures(baseline, candidate)

        self.assertTrue(comparison.has_differences)
        self.assertEqual(comparison.metrics[0].kind, ChangeKind.CHANGED)
        self.assertEqual(comparison.metrics[0].absolute_delta, 1)

    def test_fact_metrics_follow_semantics_when_same_location_fact_is_inserted(self) -> None:
        location = SourceLocation(file="kernel.py", line=5, column=3)
        f32 = TensorType(raw="tensor<4xf32>", shape=(4,), dtype="f32")
        f16 = TensorType(raw="tensor<4xf16>", shape=(4,), dtype="f16")

        def load(fact_id: str, ordinal: int, result_type: TensorType) -> LayoutFact:
            return LayoutFact(
                fact_id=fact_id,
                kind="load",
                operation="tt.load",
                ordinal=ordinal,
                location=location,
                results=("%value",),
                result_types=(result_type,),
            )

        metadata = CaptureMetadata.create(
            source="test",
            compiler="triton",
            compiler_version="3.7.0",
            target="cuda:80",
            kernel="kernel",
            stage="ttgir",
            artifact_hash=artifact_hash("metric-alignment"),
            timestamp="2026-08-03T16:00:00Z",
        )
        baseline = Capture(
            schema_version=SCHEMA_VERSION,
            metadata=metadata,
            facts=(load("fact-a", 0, f32), load("fact-b", 1, f32)),
            metrics=(
                Metric(name="cycles", value=10, fact_id="fact-a"),
                Metric(name="cycles", value=20, fact_id="fact-b"),
            ),
        )
        candidate = Capture(
            schema_version=SCHEMA_VERSION,
            metadata=metadata,
            facts=(
                load("fact-c", 0, f16),
                load("fact-a2", 1, f32),
                load("fact-b2", 2, f32),
            ),
            metrics=(
                Metric(name="cycles", value=30, fact_id="fact-c"),
                Metric(name="cycles", value=11, fact_id="fact-a2"),
                Metric(name="cycles", value=22, fact_id="fact-b2"),
            ),
        )

        comparison = compare_captures(baseline, candidate)

        changed_deltas = sorted(
            delta.absolute_delta
            for delta in comparison.metrics
            if delta.kind is ChangeKind.CHANGED
        )
        self.assertEqual(changed_deltas, [1, 2])
        self.assertEqual(
            sum(delta.kind is ChangeKind.ADDED for delta in comparison.metrics),
            1,
        )


if __name__ == "__main__":
    unittest.main()

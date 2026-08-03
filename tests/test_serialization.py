from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from prime_obs.mlir import extract_mlir_capture
from prime_obs.models import Capture, CaptureMetadata, Metric
from prime_obs.serialization import (
    capture_from_json,
    capture_to_json,
    dump_capture,
    load_capture,
)


FIXTURES = Path(__file__).parent / "fixtures"


class SerializationTests(unittest.TestCase):
    def _capture(self) -> Capture:
        text = (FIXTURES / "layout_baseline.mlir").read_text(encoding="utf-8")
        metadata = CaptureMetadata(
            capture_id="baseline",
            timestamp="2026-08-03T16:00:00Z",
            source="mlir-text",
            compiler="triton",
            compiler_version="3.7.0",
            target="cuda:80",
            kernel="layout_example",
            stage="ttgir",
            artifact_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )
        return extract_mlir_capture(
            text,
            metadata,
            metrics=(Metric(name="kernel.duration_ns", value=1200.0, unit="ns"),),
        )

    def test_json_round_trip_is_canonical(self) -> None:
        capture = self._capture()

        encoded = capture_to_json(capture)
        decoded = capture_from_json(encoded)

        self.assertEqual(decoded, capture)
        self.assertEqual(capture_to_json(decoded), encoded)
        self.assertEqual(json.loads(encoded)["schema_version"], "1.0.0")

    def test_path_round_trip(self) -> None:
        capture = self._capture()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "capture.json"

            dump_capture(capture, path)

            self.assertEqual(load_capture(path), capture)

    def test_rejects_unknown_schema_version(self) -> None:
        document = json.loads(capture_to_json(self._capture()))
        document["schema_version"] = "99.0.0"

        with self.assertRaises(ValueError):
            capture_from_json(json.dumps(document))


if __name__ == "__main__":
    unittest.main()

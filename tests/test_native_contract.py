"""Compatibility tests over a synthetic, native-pass-shaped v1 envelope.

Exact native printer fidelity belongs to the pinned CTest integration. This
fixture exercises Python's strict reader without claiming to be captured
output from a locally compiled plugin.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from prime_obs.analysis import validate_capture
from prime_obs.serialization import capture_from_json, capture_to_json, load_capture

SYNTHETIC_FIXTURE = Path(__file__).parent / "fixtures" / "native_capture_v1.json"


class NativeContractTests(unittest.TestCase):
    def test_synthetic_native_v1_envelope_is_accepted_by_python(self) -> None:
        capture = load_capture(SYNTHETIC_FIXTURE)

        self.assertEqual(capture.metadata.source, "prime_triton_plugin")
        self.assertEqual(capture.metadata.compiler_version, "3.7.0")
        self.assertEqual(capture.metadata.capture_id, "capture-5956b8d6de678a10f885e62c")
        self.assertEqual(capture.facts[0].operation, "ttg.convert_layout")
        self.assertEqual(capture.facts[0].fact_id, "fact-2fab9a6af1874af34d6476be")
        self.assertEqual(capture.facts[1].operation, "ttg.memdesc_trans")
        self.assertEqual(validate_capture(capture), ())
        self.assertEqual(capture_from_json(capture_to_json(capture)), capture)

    def test_native_memdesc_layout_participates_in_fingerprint(self) -> None:
        descriptor = load_capture(SYNTHETIC_FIXTURE).facts[1]
        result_type = descriptor.result_types[0]
        changed = replace(
            descriptor,
            result_types=(replace(result_type, encoding=descriptor.input_types[0].encoding),),
        )

        self.assertIsNotNone(result_type.encoding)
        self.assertNotEqual(descriptor.fingerprint(), changed.fingerprint())


if __name__ == "__main__":
    unittest.main()

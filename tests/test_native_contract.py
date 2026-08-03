from __future__ import annotations

import unittest
from pathlib import Path

from prime_obs.analysis import validate_capture
from prime_obs.serialization import capture_from_json, capture_to_json, load_capture

FIXTURE = Path(__file__).parent / "fixtures" / "native_capture_v1.json"


class NativeContractTests(unittest.TestCase):
    def test_native_v1_envelope_is_accepted_by_python(self) -> None:
        capture = load_capture(FIXTURE)

        self.assertEqual(capture.metadata.source, "prime_triton_plugin")
        self.assertEqual(capture.metadata.compiler_version, "3.7.0")
        self.assertEqual(capture.metadata.capture_id, "capture-5956b8d6de678a10f885e62c")
        self.assertEqual(capture.facts[0].operation, "ttg.convert_layout")
        self.assertEqual(capture.facts[0].fact_id, "fact-2fab9a6af1874af34d6476be")
        self.assertEqual(validate_capture(capture), ())
        self.assertEqual(capture_from_json(capture_to_json(capture)), capture)


if __name__ == "__main__":
    unittest.main()

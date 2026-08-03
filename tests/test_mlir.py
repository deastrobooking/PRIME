from __future__ import annotations

import unittest
from pathlib import Path

from prime_obs.mlir import extract_mlir_facts


FIXTURES = Path(__file__).parent / "fixtures"


class MlirExtractionTests(unittest.TestCase):
    def test_extracts_layout_and_reduction_facts(self) -> None:
        text = (FIXTURES / "layout_baseline.mlir").read_text(encoding="utf-8")

        facts = extract_mlir_facts(text)

        self.assertEqual([fact.kind for fact in facts], ["layout_conversion", "reduction"])
        conversion = facts[0]
        self.assertEqual(conversion.operation, "ttg.convert_layout")
        self.assertEqual(conversion.estimated_bytes, 128 * 64 * 2)
        self.assertEqual(conversion.input_types[0].shape, (128, 64))
        self.assertEqual(conversion.input_types[0].dtype, "f16")
        self.assertEqual(conversion.input_types[0].encoding, "#blocked")
        self.assertEqual(conversion.result_types[0].encoding, "#dot")

    def test_fact_ids_are_deterministic(self) -> None:
        text = (FIXTURES / "layout_candidate.mlir").read_text(encoding="utf-8")

        first = extract_mlir_facts(text)
        second = extract_mlir_facts(text)

        self.assertEqual(
            [fact.fact_id for fact in first],
            [fact.fact_id for fact in second],
        )
        self.assertEqual(len({fact.fact_id for fact in first}), len(first))

    def test_ignores_operation_names_in_comments(self) -> None:
        facts = extract_mlir_facts(
            "// %0 = ttg.convert_layout %arg0 : tensor<4xf32, #a> -> tensor<4xf32, #b>\n"
        )

        self.assertEqual(facts, ())

    def test_dynamic_shape_has_unknown_estimated_bytes(self) -> None:
        text = (
            "%0 = ttg.convert_layout %arg0 : tensor<?x64xf16, #a> "
            "-> tensor<?x64xf16, #b>\n"
        )

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertIsNone(facts[0].estimated_bytes)


if __name__ == "__main__":
    unittest.main()


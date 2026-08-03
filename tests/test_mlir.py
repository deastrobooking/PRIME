from __future__ import annotations

import unittest
from pathlib import Path

from prime_obs.errors import ValidationError
from prime_obs.mlir import extract_mlir_capture, extract_mlir_facts
from prime_obs.models import CaptureMetadata, artifact_hash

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
        self.assertTrue((conversion.input_types[0].encoding or "").startswith("#ttg.blocked"))
        self.assertTrue((conversion.result_types[0].encoding or "").startswith("#ttg.dot_op"))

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

    def test_supports_multiline_and_generic_operation_syntax(self) -> None:
        text = (
            '%result:2 = "tt.split"(%arg0) :\n'
            "  (tensor<8xf32, #a>) ->\n"
            "  (tensor<4xf32, #b>, tensor<4xf32, #b>) "
            'loc("kernel.py":7:3)\n'
        )

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].results, ("%result#0", "%result#1"))
        self.assertEqual(len(facts[0].input_types), 1)
        self.assertEqual(len(facts[0].result_types), 2)
        self.assertEqual(facts[0].location.file, "kernel.py")

    def test_ignores_operation_names_and_tensor_types_inside_strings(self) -> None:
        text = (
            '%0 = "other.op"() {note = "ttg.convert_layout tensor<8xf32>"} '
            ": () -> i32\n"
            'module attributes {note = "beware tt.load here"} {}\n'
        )

        self.assertEqual(extract_mlir_facts(text), ())

    def test_block_comments_do_not_produce_facts(self) -> None:
        text = (
            "/* %0 = ttg.convert_layout %arg0 : tensor<4xf32, #a> "
            "-> tensor<4xf32, #b> */\n"
        )

        self.assertEqual(extract_mlir_facts(text), ())

    def test_capture_rejects_stale_artifact_metadata(self) -> None:
        text = "%0 = ttg.convert_layout %arg0 : tensor<4xf32> -> tensor<4xf32>\n"
        metadata = CaptureMetadata.create(
            source="test",
            compiler="triton",
            compiler_version="3.7.0",
            target="cuda:80",
            kernel="kernel",
            stage="ttgir",
            artifact_hash=artifact_hash("different text"),
            timestamp="2026-08-03T16:00:00Z",
        )

        with self.assertRaises(ValidationError):
            extract_mlir_capture(text, metadata)

    def test_custom_load_type_is_recorded_as_pointer_input(self) -> None:
        text = (FIXTURES / "triton_custom_load.mlir").read_text(encoding="utf-8")

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].input_types[0].dtype, "!tt.ptr<f32>")
        self.assertEqual(facts[0].result_types, ())
        self.assertIsNone(facts[0].estimated_bytes)

    def test_custom_store_records_operands_without_fabricating_a_result(self) -> None:
        text = (FIXTURES / "triton_custom_store.mlir").read_text(encoding="utf-8")

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].kind, "store")
        self.assertEqual(facts[0].operands, ("%pointer", "%value"))
        self.assertEqual(facts[0].input_types[0].dtype, "!tt.ptr<f32>")
        self.assertEqual(facts[0].result_types, ())
        self.assertIsNone(facts[0].estimated_bytes)

    def test_multiline_dot_retains_all_operand_and_result_types(self) -> None:
        text = (FIXTURES / "triton_multiline_dot.mlir").read_text(encoding="utf-8")

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].operands, ("%lhs", "%rhs", "%acc"))
        self.assertEqual(len(facts[0].input_types), 2)
        self.assertEqual(len(facts[0].result_types), 1)
        self.assertEqual(facts[0].result_types[0].shape, (32, 32))

    def test_generic_reduction_excludes_region_internal_values(self) -> None:
        text = (FIXTURES / "triton_generic_reduce.mlir").read_text(encoding="utf-8")

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].operands, ("%input",))
        self.assertEqual(
            [(attribute.name, attribute.value) for attribute in facts[0].attributes],
            [("axis", "0 : i32")],
        )

    def test_memdesc_layouts_are_preserved_as_shaped_types(self) -> None:
        text = (FIXTURES / "triton_memdesc_trans.mlir").read_text(encoding="utf-8")

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].input_types[0].shape, (16, 32))
        self.assertEqual(facts[0].result_types[0].shape, (32, 16))
        self.assertIn("#shared, #smem", facts[0].input_types[0].encoding or "")
        self.assertIn("#shared_t, #smem", facts[0].result_types[0].encoding or "")
        self.assertEqual(facts[0].estimated_bytes, 1024)

    def test_custom_cache_properties_participate_in_fingerprint(self) -> None:
        first = extract_mlir_facts(
            "%0 = tt.load %pointer evictionPolicy = evict_first "
            ": tensor<32x!tt.ptr<f32>, #blocked>\n"
        )[0]
        last = extract_mlir_facts(
            "%0 = tt.load %pointer evictionPolicy = evict_last "
            ": tensor<32x!tt.ptr<f32>, #blocked>\n"
        )[0]

        self.assertNotEqual(first.fingerprint(), last.fingerprint())
        self.assertEqual(first.attributes[0].name, "evictionPolicy")

    def test_generic_property_dictionary_is_preserved(self) -> None:
        text = (FIXTURES / "triton_generic_scan.mlir").read_text(encoding="utf-8")

        facts = extract_mlir_facts(text)

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].operands, ("%input",))
        self.assertEqual(
            [(attribute.name, attribute.value) for attribute in facts[0].attributes],
            [("axis", "0 : i32"), ("reverse", "true")],
        )

    def test_fingerprint_ignores_ir_printer_whitespace(self) -> None:
        compact = extract_mlir_facts(
            "%0 = ttg.convert_layout %arg0 {axis=1:i32} : "
            "tensor<4xf32,#a> -> tensor<4xf32,#b>\n"
        )[0]
        spaced = extract_mlir_facts(
            "%0 = ttg.convert_layout %arg0 { axis = 1 : i32 } : "
            "tensor<4xf32, #a> -> tensor<4xf32, #b>\n"
        )[0]

        self.assertNotEqual(compact.input_types[0].raw, spaced.input_types[0].raw)
        self.assertEqual(compact.fingerprint(), spaced.fingerprint())

    def test_alias_definition_change_changes_semantic_fingerprint(self) -> None:
        baseline = extract_mlir_facts(
            "#layout = #ttg.blocked<{order = [1, 0]}>\n"
            "%0 = ttg.convert_layout %arg0 : "
            "tensor<4xf32, #layout> -> tensor<4xf32, #layout>\n"
        )[0]
        candidate = extract_mlir_facts(
            "#layout = #ttg.blocked<{order = [0, 1]}>\n"
            "%0 = ttg.convert_layout %arg0 : "
            "tensor<4xf32, #layout> -> tensor<4xf32, #layout>\n"
        )[0]

        self.assertNotEqual(baseline.fingerprint(), candidate.fingerprint())

    def test_equivalent_renamed_alias_has_same_semantic_fingerprint(self) -> None:
        baseline = extract_mlir_facts(
            "#layout_a = #ttg.blocked<{order = [1, 0]}>\n"
            "%0 = ttg.convert_layout %arg0 : "
            "tensor<4xf32, #layout_a> -> tensor<4xf32, #layout_a>\n"
        )[0]
        candidate = extract_mlir_facts(
            "#layout_b = #ttg.blocked<{order=[1,0]}>\n"
            "%0 = ttg.convert_layout %arg0 : "
            "tensor<4xf32, #layout_b> -> tensor<4xf32, #layout_b>\n"
        )[0]

        self.assertNotEqual(baseline.input_types[0].raw, candidate.input_types[0].raw)
        self.assertEqual(baseline.fingerprint(), candidate.fingerprint())


if __name__ == "__main__":
    unittest.main()

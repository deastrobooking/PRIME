from __future__ import annotations

import hashlib
import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from prime_obs.cli import ExitCode, main

FIXTURES = Path(__file__).parent / "fixtures"
TIMESTAMP = "2026-08-03T16:00:00Z"


class CliTests(unittest.TestCase):
    def _extract(
        self,
        mlir_name: str,
        output: Path,
        duration_ns: int,
    ) -> None:
        stdout = StringIO()
        stderr = StringIO()
        status = main(
            [
                "extract",
                str(FIXTURES / mlir_name),
                "--output",
                str(output),
                "--compiler-version",
                "3.7.0",
                "--target",
                "cuda:80",
                "--kernel",
                "layout_example",
                "--timestamp",
                TIMESTAMP,
                "--metric",
                f"kernel.duration_ns={duration_ns}:ns",
            ],
            stdout=stdout,
            stderr=stderr,
        )
        self.assertEqual(status, ExitCode.OK, stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_extract_validate_and_diff_workflow(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline.prime.json"
            candidate = root / "candidate.prime.json"
            self._extract("layout_baseline.mlir", baseline, 1000)
            self._extract("layout_candidate.mlir", candidate, 1250)

            validation_output = StringIO()
            status = main(
                ["validate", str(baseline)],
                stdout=validation_output,
                stderr=StringIO(),
            )
            self.assertEqual(status, ExitCode.OK)
            self.assertTrue(validation_output.getvalue().startswith("VALID "))

            diff_output = StringIO()
            status = main(
                [
                    "diff",
                    str(baseline),
                    str(candidate),
                    "--format",
                    "json",
                ],
                stdout=diff_output,
                stderr=StringIO(),
            )
            self.assertEqual(status, ExitCode.DIFFERENT_OR_INVALID)
            report = json.loads(diff_output.getvalue())
            self.assertTrue(report["different"])
            self.assertEqual(report["summary"]["facts"]["added"], 1)
            self.assertEqual(report["summary"]["facts"]["changed"], 1)
            self.assertEqual(report["summary"]["facts"]["unchanged"], 1)
            self.assertEqual(report["metrics"][0]["absolute_delta"], 250.0)
            self.assertEqual(report["metrics"][0]["percent_delta"], 25.0)

    def test_diff_exit_zero_is_available_for_report_only_use(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline.prime.json"
            candidate = root / "candidate.prime.json"
            self._extract("layout_baseline.mlir", baseline, 1000)
            self._extract("layout_candidate.mlir", candidate, 1250)

            status = main(
                ["diff", str(baseline), str(candidate), "--exit-zero"],
                stdout=StringIO(),
                stderr=StringIO(),
            )

            self.assertEqual(status, ExitCode.OK)

    def test_validate_reports_invalid_capture_as_data_error(self) -> None:
        output = StringIO()

        status = main(
            ["validate", "-", "--format", "json"],
            stdin=StringIO("{not-json}"),
            stdout=output,
            stderr=StringIO(),
        )

        self.assertEqual(status, ExitCode.DIFFERENT_OR_INVALID)
        self.assertFalse(json.loads(output.getvalue())["valid"])

    def test_rejects_nonfinite_metric(self) -> None:
        errors = StringIO()

        status = main(
            [
                "extract",
                str(FIXTURES / "layout_baseline.mlir"),
                "--metric",
                "kernel.duration_ns=nan:ns",
            ],
            stdout=StringIO(),
            stderr=errors,
        )

        self.assertEqual(status, ExitCode.USAGE)
        self.assertIn("metric value must be finite", errors.getvalue())

    def test_diff_cannot_consume_stdin_twice(self) -> None:
        errors = StringIO()

        status = main(
            ["diff", "-", "-"],
            stdin=StringIO(""),
            stdout=StringIO(),
            stderr=errors,
        )

        self.assertEqual(status, ExitCode.USAGE)
        self.assertIn("cannot both read from standard input", errors.getvalue())

    def test_extract_preserves_large_integer_metric(self) -> None:
        output = StringIO()
        value = 10**400

        status = main(
            [
                "extract",
                str(FIXTURES / "layout_baseline.mlir"),
                "--timestamp",
                TIMESTAMP,
                "--metric",
                "instructions={}".format(value),
                "--compact",
            ],
            stdout=output,
            stderr=StringIO(),
        )

        self.assertEqual(status, ExitCode.OK)
        self.assertEqual(json.loads(output.getvalue())["metrics"][0]["value"], value)

    def test_extract_hashes_crlf_artifact_bytes_without_newline_translation(self) -> None:
        raw = (
            b"%0 = ttg.convert_layout %arg0 : "
            b"tensor<4xf32, #a> -> tensor<4xf32, #b>\r\n"
        )
        with TemporaryDirectory() as directory:
            source = Path(directory) / "kernel.mlir"
            source.write_bytes(raw)
            output = StringIO()

            status = main(
                ["extract", str(source), "--timestamp", TIMESTAMP, "--compact"],
                stdout=output,
                stderr=StringIO(),
            )

        self.assertEqual(status, ExitCode.OK)
        self.assertEqual(
            json.loads(output.getvalue())["metadata"]["artifact_hash"],
            hashlib.sha256(raw).hexdigest(),
        )


if __name__ == "__main__":
    unittest.main()

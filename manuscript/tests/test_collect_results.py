"""Tests for the manuscript results collector and Markdown converter.

Run with the standard library only::

    python3 -m unittest discover -s manuscript/tests -v
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import collect_results  # noqa: E402
import md_to_tex  # noqa: E402


def write_results(directory: Path, data) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(json.dumps(data), encoding="utf-8")


class CollectorTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.experiments = self.root / "experiments"
        self.tables = self.root / "tables"
        self.reports = self.root / "reports"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def collect(self, check_only: bool = False) -> int:
        return collect_results.collect(self.experiments, self.tables,
                                       self.reports, check_only=check_only)

    def read(self, name: str) -> str:
        return (self.tables / name).read_text(encoding="utf-8")

    def test_family_table_renders_records(self) -> None:
        write_results(self.experiments / "e1-geometry", {
            "schema_version": 1,
            "experiment": "e1-geometry",
            "title": "Geometry",
            "family": "E1",
            "records": [{
                "hypothesis": "H1",
                "metric": "rhat_max",
                "value": 1.55,
                "config": {"chains": 4},
                "verdict": "refuted",
            }],
        })
        self.assertEqual(self.collect(), 0)
        table = self.read("e1.tex")
        self.assertIn(r"\texttt{rhat\_max}", table)
        self.assertIn("1.55", table)
        self.assertIn("chains=4", table)
        self.assertIn("refuted", table)
        # The other families are visibly placeholders, never empty tables.
        self.assertIn("PENDING", self.read("e2.tex"))
        self.assertIn("PLACEHOLDER", self.read("e2.tex"))

    def test_missing_experiments_dir_creates_placeholders(self) -> None:
        self.assertEqual(self.collect(), 0)
        for family in ("e1", "e2", "e3", "other"):
            self.assertIn("PENDING", self.read(f"{family}.tex"))
        pending = (self.reports / "e1-geometry.tex").read_text(encoding="utf-8")
        self.assertIn("PENDING", pending)
        self.assertIn(r"\input{reports/e1-geometry}",
                      (self.reports / "all.tex").read_text(encoding="utf-8"))

    def test_invalid_json_is_marked_not_crashed(self) -> None:
        directory = self.experiments / "e1-broken"
        directory.mkdir(parents=True)
        (directory / "results.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(self.collect(), 1)
        self.assertIn("INVALID", self.read("e1.tex"))
        self.assertIn("INVALID", self.read("e1-broken.tex"))

    def test_report_markdown_converted(self) -> None:
        directory = self.experiments / "e1-geometry"
        write_results(directory, {
            "experiment": "e1-geometry",
            "records": [{"hypothesis": "H1", "metric": "ess", "value": 10,
                         "verdict": "inconclusive"}],
        })
        (directory / "report.md").write_text(
            "# Finding\n\nSome **bold** and `code`.\n\n- first\n- second\n",
            encoding="utf-8")
        self.assertEqual(self.collect(), 0)
        report = (self.reports / "e1-geometry.tex").read_text(encoding="utf-8")
        self.assertIn(r"\subsubsection{Finding}", report)
        self.assertIn(r"\textbf{bold}", report)
        self.assertIn(r"\texttt{code}", report)
        self.assertIn(r"\begin{itemize}", report)
        self.assertIn(r"\item first", report)

    def test_latex_special_characters_escaped(self) -> None:
        write_results(self.experiments / "e1-geometry", {
            "experiment": "e1-geometry",
            "records": [{"hypothesis": "H1", "metric": "note",
                         "value": "50% & 3_genes", "verdict": "mixed"}],
        })
        self.collect()
        table = self.read("e1.tex")
        self.assertIn(r"50\% \& 3\_genes", table)

    def test_verdict_outside_vocabulary_warns(self) -> None:
        write_results(self.experiments / "e1-geometry", {
            "experiment": "e1-geometry",
            "records": [{"hypothesis": "H1", "metric": "x", "value": 1,
                         "verdict": "maybe"}],
        })
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(self.collect(), 0)
        self.assertIn("outside the documented vocabulary", stderr.getvalue())

    def test_family_derived_from_id_prefix(self) -> None:
        write_results(self.experiments / "e2-structure", {
            "experiment": "e2-structure",
            "records": [{"hypothesis": "H2", "metric": "loo", "value": -1.5,
                         "verdict": "supported"}],
        })
        self.collect()
        self.assertIn("loo", self.read("e2.tex"))
        self.assertIn("PENDING", self.read("e1.tex"))

    def test_report_without_results_renders_pending_table(self) -> None:
        directory = self.experiments / "e1-geometry"
        directory.mkdir(parents=True)
        (directory / "report.md").write_text("# A report only\n", encoding="utf-8")
        self.assertEqual(self.collect(), 0)
        table = self.read("e1-geometry.tex")
        self.assertIn("PENDING", table)
        self.assertIn("PLACEHOLDER", table)
        # It must not claim that rows were rendered from a results.json.
        self.assertNotIn("Rows are rendered from", table)

    def test_stale_canonical_report_is_replaced_by_pending(self) -> None:
        directory = self.experiments / "e1-geometry"
        write_results(directory, {
            "experiment": "e1-geometry",
            "records": [{"hypothesis": "H1", "metric": "x", "value": 1,
                         "verdict": "supported"}],
        })
        (directory / "report.md").write_text("# Real report\n\ncontent\n",
                                             encoding="utf-8")
        self.collect()
        self.assertIn("Real report",
                      (self.reports / "e1-geometry.tex").read_text(encoding="utf-8"))
        (directory / "report.md").unlink()
        self.collect()
        self.assertIn("PENDING",
                      (self.reports / "e1-geometry.tex").read_text(encoding="utf-8"))

    def test_adapted_results_override_native_results(self) -> None:
        directory = self.experiments / "e1-geometry"
        directory.mkdir(parents=True)
        (directory / "results.json").write_text("{not json", encoding="utf-8")
        (directory / "report.md").write_text("# Report from the experiment\n",
                                            encoding="utf-8")
        adapted = self.root / "adapted"
        adapted.mkdir()
        (adapted / "e1-geometry.json").write_text(json.dumps({
            "schema_version": 1,
            "experiment": "e1-geometry",
            "records": [{"hypothesis": "H1", "metric": "adapted_rhat",
                         "value": 1.01, "verdict": "recorded"}],
        }), encoding="utf-8")
        self.assertEqual(
            collect_results.collect(self.experiments, self.tables,
                                    self.reports, adapted_dir=adapted), 0)
        table = self.read("e1-geometry.tex")
        self.assertIn(r"adapted\_rhat", table)
        self.assertNotIn("INVALID", table)
        # The independent report still comes from the experiment directory.
        report = (self.reports / "e1-geometry.tex").read_text(encoding="utf-8")
        self.assertIn("Report from the experiment", report)

    def test_check_only_writes_nothing(self) -> None:
        write_results(self.experiments / "e1-geometry", {
            "experiment": "e1-geometry",
            "records": [{"hypothesis": "H1", "metric": "x", "value": 1,
                         "verdict": "supported"}],
        })
        self.assertEqual(self.collect(check_only=True), 0)
        self.assertFalse(self.tables.exists())
        self.assertFalse(self.reports.exists())


class CommandLineTest(unittest.TestCase):
    def test_adapted_flag_without_a_value_uses_the_manuscript_results(self) -> None:
        parser = collect_results.build_parser(Path("manuscript"), Path("."))
        self.assertEqual(parser.parse_args(["--adapted"]).adapted,
                         Path("manuscript") / "results")
        self.assertEqual(parser.parse_args(["--adapted", "elsewhere"]).adapted,
                         Path("elsewhere"))


class MarkdownTest(unittest.TestCase):
    def test_math_passes_through(self) -> None:
        latex, _ = md_to_tex.markdown_to_latex("Value $\\alpha + 1$ keeps math.")
        self.assertIn(r"$\alpha + 1$", latex)
        self.assertIn(r"keeps math.", latex)

    def test_pipe_table(self) -> None:
        latex, _ = md_to_tex.markdown_to_latex(
            "| a | b |\n|---|---|\n| 1 | 2 |\n")
        self.assertIn(r"\begin{tabular}{ll}", latex)
        self.assertIn(r"1 & 2 \\", latex)
        self.assertIn(r"\toprule", latex)

    def test_code_block_is_verbatim(self) -> None:
        latex, _ = md_to_tex.markdown_to_latex("```python\nx = 1\n```\n")
        self.assertIn(r"\begin{verbatim}", latex)
        self.assertIn("x = 1", latex)

    def test_unmatched_bold_is_plain_text(self) -> None:
        latex, _ = md_to_tex.markdown_to_latex("a ** b")
        self.assertIn(r"a ** b", latex)


if __name__ == "__main__":
    unittest.main()

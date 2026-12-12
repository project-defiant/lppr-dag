"""Regression tests for the compile-free LaTeX checks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import check_latex  # noqa: E402


def make_root(directory: Path, manuscript: str) -> Path:
    (directory / "manuscript.tex").write_text(manuscript, encoding="utf-8")
    (directory / "supplementary.tex").write_text("", encoding="utf-8")
    (directory / "references.bib").write_text("", encoding="utf-8")
    return directory


class VerbatimTest(unittest.TestCase):
    def test_closed_verbatim_environment_is_not_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = make_root(
                Path(temporary),
                "\\begin{verbatim}\ncode with {unbalanced brace\n\\end{verbatim}\n")
            self.assertEqual(check_latex.main(["--root", str(root)]), 0)

    def test_unclosed_verbatim_environment_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = make_root(Path(temporary), "\\begin{verbatim}\ncode\n")
            self.assertEqual(check_latex.main(["--root", str(root)]), 1)


if __name__ == "__main__":
    unittest.main()

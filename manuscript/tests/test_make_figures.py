"""Tests for the figure generator.

The PDF writer and the record selection are exercised directly; each figure
function is then run on a minimal synthetic results set so a renamed metric
or a broken panel fails here rather than at manuscript build time.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_figures  # noqa: E402


def record(hypothesis: str, metric: str, value: object, **config: object) -> dict:
    return {
        "hypothesis": hypothesis,
        "metric": metric,
        "value": value,
        "verdict": "recorded",
        "config": config or None,
    }


def synthetic_results() -> dict[str, list[dict]]:
    e1 = []
    for name, divergences, rhat, ess in (
            ("baseline", 174, 1.84, 7.2), ("h1-softplus", 40, 1.69, 10.1)):
        e1 += [
            record("H1", "divergences_total", divergences,
                   dataset="real", config=name),
            record("H1", "rhat_max", rhat, dataset="real", config=name),
            record("H1", "ess_min", ess, dataset="real", config=name),
        ]
    e2 = [
        record("H2", "elpd_loo_mean", elpd, k=k)
        for k, elpd in ((4, -6664.8), (6, -6344.7), (8, -6656.9), (10, -6604.9))
    ] + [
        record("H2", "best_loo_k", 6),
        record("H1", "h0_cosine", 0.782, variant="dense", seed=0),
        record("H1", "h0_cosine", 0.808, variant="dense", seed=1),
        record("H1", "h0_cosine", 0.794, variant="masked", seed=0),
        record("H1", "mask_fraction", 1.0, variant="masked", seed=0),
        record("H1", "h0_cosine", 0.966, variant="masked", seed=1),
        record("H1", "mask_fraction", 0.872, variant="masked", seed=1),
        record("H1", "h0_cosine", 0.784, variant="overspecified", seed=0),
        record("H1", "mask_fraction", 0.523, variant="overspecified", seed=0),
    ]
    e3 = [
        record("H1", "loo_difference_mean", 563.3, treated=66, seeds=[0, 1]),
        record("H1", "loo_joint_wins", 323, treated=66, seeds=[0, 1]),
    ]
    return {"e1-geometry": e1, "e2-structure": e2, "e3-novel": e3}


class PdfTest(unittest.TestCase):
    def test_pdf_has_header_and_trailer(self):
        pdf = make_figures.Pdf(100, 100)
        pdf.text(10, 10, "hello (world)")
        pdf.line(0, 0, 100, 100)
        data = pdf.to_bytes()
        self.assertTrue(data.startswith(b"%PDF-1.4"))
        self.assertTrue(data.rstrip().endswith(b"%%EOF"))
        self.assertIn(b"hello \\(world\\)", data)


class SelectionTest(unittest.TestCase):
    def test_find_requires_exactly_one_match(self):
        records = [record("H1", "ess_min", 7.2, config="baseline")]
        self.assertEqual(make_figures.value(records, "H1", "ess_min",
                                            config="baseline"), 7.2)
        with self.assertRaises(LookupError):
            make_figures.find(records, "H1", "ess_min", config="other")
        records.append(record("H1", "ess_min", 10.1, config="baseline"))
        with self.assertRaises(LookupError):
            make_figures.find(records, "H1", "ess_min", config="baseline")

    def test_load_results_rejects_an_empty_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                make_figures.load_results(Path(directory))

    def test_load_results_reads_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x.json"
            path.write_text(json.dumps({"records": [{"metric": "m"}]}),
                            encoding="utf-8")
            self.assertEqual(make_figures.load_results(Path(directory)),
                             {"x": [{"metric": "m"}]})


class FigureTest(unittest.TestCase):
    def test_every_figure_is_written(self):
        results = synthetic_results()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for name, (experiment, draw) in make_figures.FIGURES.items():
                draw(results[experiment], out / name)
                data = (out / name).read_bytes()
                self.assertTrue(data.startswith(b"%PDF-1.4"), name)
                self.assertTrue(data.rstrip().endswith(b"%%EOF"), name)


if __name__ == "__main__":
    unittest.main()

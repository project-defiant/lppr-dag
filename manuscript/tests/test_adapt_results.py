"""Tests for the results adapter (native experiment JSON -> manuscript schema).

Every experiment shape has one fixture under ``tests/fixtures/``: a trimmed
copy of the committed ``experiments/<id>/results.json`` that keeps the keys
the adapter reads.  The expected record counts below are part of the
extraction contract documented in ``scripts/adapt_results.py``.

Run with the standard library only::

    python3 -m unittest discover -s manuscript/tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(SCRIPTS))

import adapt_results  # noqa: E402
import collect_results  # noqa: E402


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def find(records: list[dict], metric: str, **config_items) -> dict:
    """Return the single record with ``metric`` whose config has those items."""
    matches = [
        record for record in records
        if record["metric"] == metric
        and all(record.get("config", {}).get(key) == value
                for key, value in config_items.items())
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected one {metric!r} record with {config_items}, got {len(matches)}")
    return matches[0]


class AdapterShapeChecks:
    """Shared assertions for every experiment shape (mixed into TestCase)."""

    fixture = ""
    family = ""
    expected_records = 0

    def adapt(self) -> dict:
        return adapt_results.adapt_experiment(self.fixture, load_fixture(self.fixture))

    def test_top_level_fields(self) -> None:
        result = self.adapt()
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["experiment"], self.fixture)
        if self.family:
            self.assertEqual(result["family"], self.family)
        else:
            self.assertNotIn("family", result)
        self.assertTrue(result["title"])

    def test_record_count(self) -> None:
        self.assertEqual(len(self.adapt()["records"]), self.expected_records)

    def test_every_record_has_the_required_fields(self) -> None:
        for record in self.adapt()["records"]:
            for key in ("hypothesis", "metric", "value", "verdict"):
                self.assertIn(key, record)
                self.assertIsNotNone(record[key], key)
                self.assertNotEqual(record[key], "", key)
            # The collector rejects boolean values; the adapter must emit
            # numbers or strings only.
            self.assertNotIsInstance(record["value"], bool)

    def test_output_passes_collector_validation(self) -> None:
        errors, _ = collect_results.validate_results(
            self.adapt(), Path(f"{self.fixture}/results.json"))
        self.assertEqual(errors, [])


class E1GeometryTest(AdapterShapeChecks, unittest.TestCase):
    fixture = "e1-geometry"
    family = "E1"
    expected_records = 16

    def test_known_metric_value_and_config(self) -> None:
        record = find(self.adapt()["records"], "rhat_max", config="h1-softplus")
        self.assertAlmostEqual(record["value"], 1.6909696321482166)
        self.assertEqual(record["config"]["link"], "softplus")
        self.assertEqual(record["config"]["chains"], 4)
        self.assertEqual(record["config"]["dataset"], "real")

    def test_recovery_cosine_from_the_fake_run(self) -> None:
        record = find(self.adapt()["records"], "recovery_h0_cosine", config="baseline")
        self.assertAlmostEqual(record["value"], 0.8637879007054924)
        self.assertEqual(record["config"]["dataset"], "fake")

    def test_no_source_verdict_is_recorded(self) -> None:
        self.assertEqual({record["verdict"] for record in self.adapt()["records"]},
                         {"recorded"})


class E2StructureTest(AdapterShapeChecks, unittest.TestCase):
    fixture = "e2-structure"
    family = "E2"
    expected_records = 51

    def test_known_metric_value_and_config(self) -> None:
        record = find(self.adapt()["records"], "elpd_loo_mean", k=6)
        self.assertAlmostEqual(record["value"], -6344.724419554166)
        self.assertEqual(record["config"]["target_accept"], 0.9)

    def test_masked_records_use_the_final_round(self) -> None:
        record = find(self.adapt()["records"], "mask_fraction", variant="masked")
        self.assertEqual(record["config"]["round"], 1)
        self.assertAlmostEqual(record["value"], 0.8722222222222222)

    def test_source_verdict_maps_to_the_documented_vocabulary(self) -> None:
        record = find(self.adapt()["records"], "permutation_gauge")
        self.assertEqual(record["verdict"], "supported")


class E3NovelTest(AdapterShapeChecks, unittest.TestCase):
    fixture = "e3-novel"
    family = "E3"
    expected_records = 50

    def test_known_metric_value_and_config(self) -> None:
        record = find(self.adapt()["records"], "abs_correlation_joint_mean")
        self.assertAlmostEqual(record["value"], 0.9972171715701165)
        self.assertEqual(record["config"]["phi"], 10.0)
        self.assertEqual(record["config"]["n_types"], 3)

    def test_infeasible_status_is_recorded_not_a_verdict(self) -> None:
        record = find(self.adapt()["records"], "constrained_arm_status")
        self.assertEqual(record["value"], "infeasible")
        self.assertEqual(record["verdict"], "recorded")


class CbComparatorsTest(AdapterShapeChecks, unittest.TestCase):
    fixture = "cb-comparators"
    family = ""
    expected_records = 9

    def test_known_metric_value_and_config(self) -> None:
        record = find(self.adapt()["records"], "control_reference_shift_corr",
                      method="cinemaot")
        self.assertAlmostEqual(record["value"], 0.7734286981133623)
        self.assertEqual(record["config"]["dataset"], "Kang PBMC IFNB (GSE96583)")
        self.assertEqual(record["config"]["genes_used"], 2000)

    def test_unrecorded_summary_is_skipped(self) -> None:
        pairs = {(record["hypothesis"], record["metric"])
                 for record in self.adapt()["records"]}
        self.assertNotIn(("m0", "control_reference_shift_corr"), pairs)

    def test_no_source_verdict_is_recorded(self) -> None:
        self.assertEqual({record["verdict"] for record in self.adapt()["records"]},
                         {"recorded"})


class VerdictMappingTest(unittest.TestCase):
    def test_no_verdict_is_recorded(self) -> None:
        self.assertEqual(adapt_results.map_verdict(None), "recorded")

    def test_identified_is_supported(self) -> None:
        self.assertEqual(
            adapt_results.map_verdict(
                "gamma identified up to component permutation under latent labels"),
            "supported")

    def test_not_identified_is_refuted_not_supported(self) -> None:
        self.assertEqual(adapt_results.map_verdict("the model is not identified"),
                         "refuted")

    def test_mixed_and_inconclusive(self) -> None:
        self.assertEqual(adapt_results.map_verdict("mixed evidence"), "mixed")
        self.assertEqual(adapt_results.map_verdict("inconclusive"), "inconclusive")

    def test_unknown_text_is_recorded(self) -> None:
        self.assertEqual(adapt_results.map_verdict("gamma is large"), "recorded")


class AdaptAllTest(unittest.TestCase):
    def test_writes_one_file_per_known_experiment_and_skips_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiments = root / "experiments"
            for name in ("e1-geometry", "e2-structure", "e3-novel",
                         "cb-comparators"):
                directory = experiments / name
                directory.mkdir(parents=True)
                (directory / "results.json").write_text(
                    json.dumps(load_fixture(name)), encoding="utf-8")
            unknown = experiments / "e4-unknown"
            unknown.mkdir()
            (unknown / "results.json").write_text("{}", encoding="utf-8")

            written = adapt_results.adapt_all(experiments, root / "results")

            self.assertEqual(
                sorted(path.name for path in written),
                ["cb-comparators.json", "e1-geometry.json",
                 "e2-structure.json", "e3-novel.json"])
            for path in written:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(data["schema_version"], 1)


class RealExperimentsTest(unittest.TestCase):
    """The committed experiment files must adapt into valid results."""

    def test_committed_experiments_produce_valid_results(self) -> None:
        experiments = Path(__file__).resolve().parents[2] / "experiments"
        for name in ("e1-geometry", "e2-structure", "e3-novel",
                     "cb-comparators"):
            data = json.loads((experiments / name / "results.json").read_text(
                encoding="utf-8"))
            result = adapt_results.adapt_experiment(name, data)
            errors, _ = collect_results.validate_results(
                result, experiments / name / "results.json")
            self.assertEqual(errors, [], name)
            self.assertGreater(len(result["records"]), 0, name)


if __name__ == "__main__":
    unittest.main()

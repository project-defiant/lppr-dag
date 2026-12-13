#!/usr/bin/env python3
"""Collect experiment results and independent reports into the manuscript.

Scans ``experiments/*/results.json`` (relative to the repository root by
default), validates every file against the schema documented in
``manuscript/docs/results-schema.md``, renders LaTeX tables into
``manuscript/tables/`` and converts each experiment's ``report.md`` into
``manuscript/reports/``.

Adapted results written by ``adapt_results.py`` into ``manuscript/results/``
take precedence over an experiment's native ``results.json``; the report is
still read from the experiment directory.

The collector is deliberately dependency-free (standard library only) so it
runs in a bare checkout.  It never invents a result: a family without a
``results.json`` gets a table that says PLACEHOLDER in the caption and in the
body, and an invalid file gets an INVALID table that quotes the validation
error.

Usage::

    python3 manuscript/scripts/collect_results.py                # repo layout
    python3 manuscript/scripts/collect_results.py --check        # validate only

Exit status is 0 unless ``--fail-on-invalid`` is given and at least one
``results.json`` fails validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:  # script directory is on sys.path when run as a script
    from md_to_tex import escape_latex, markdown_to_latex
except ImportError:  # pragma: no cover - package-style import from tests
    from .md_to_tex import escape_latex, markdown_to_latex

FAMILIES = ("E1", "E2", "E3")
# The canonical experiment directory of each family: a missing report for one
# of these still produces a visibly marked placeholder in the supplement.
CANONICAL = {
    "E1": "e1-geometry",
    "E2": "e2-structure",
    "E3": "e3-novel",
}
FAMILY_TITLES = {
    "E1": "Geometry, priors and convergence of the baseline model",
    "E2": "Model structure and identifiability",
    "E3": "Novel programmes: comparison and real-data behaviour",
}
VERDICTS = ("supported", "refuted", "inconclusive", "mixed")
SCHEMA_VERSION = 1


@dataclass
class Experiment:
    """One experiment directory with its parsed results and report."""

    identifier: str
    directory: Path
    family: str | None = None
    title: str = ""
    records: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    has_results: bool = False
    has_report: bool = False
    results_path: Path | None = None

    @property
    def sort_key(self) -> tuple[int, str]:
        order = FAMILIES.index(self.family) if self.family in FAMILIES else len(FAMILIES)
        return (order, self.identifier)


# ---------------------------------------------------------------- validation


def validate_results(data, source: Path) -> tuple[list[str], list[str]]:
    """Validate one parsed results.json.

    Returns ``(errors, warnings)``.  Errors make the experiment's table
    INVALID; warnings are printed but the table is still rendered.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(data, dict):
        return ([f"{source}: the top level must be a JSON object"], warnings)

    if "schema_version" in data and data["schema_version"] != SCHEMA_VERSION:
        warnings.append(
            f"{source}: schema_version {data['schema_version']!r} differs from "
            f"the documented version {SCHEMA_VERSION}")
    if not isinstance(data.get("experiment"), str) or not data.get("experiment"):
        errors.append(f"{source}: 'experiment' must be a non-empty string")
    if "family" in data and str(data["family"]).upper() not in FAMILIES:
        warnings.append(f"{source}: 'family' {data['family']!r} is not one of {FAMILIES}")
    records = data.get("records")
    if not isinstance(records, list) or not records:
        errors.append(f"{source}: 'records' must be a non-empty array")
        return errors, warnings
    for position, record in enumerate(records):
        where = f"{source}: records[{position}]"
        if not isinstance(record, dict):
            errors.append(f"{where} must be an object")
            continue
        for key in ("hypothesis", "metric", "verdict"):
            if not isinstance(record.get(key), str) or not record.get(key):
                errors.append(f"{where}: '{key}' must be a non-empty string")
        if "value" not in record:
            errors.append(f"{where}: 'value' is required")
        elif not isinstance(record["value"], (str, int, float)) or isinstance(record["value"], bool):
            errors.append(f"{where}: 'value' must be a number or a string")
        if not isinstance(record.get("verdict"), str):
            continue
        if record["verdict"] not in VERDICTS:
            warnings.append(
                f"{where}: verdict {record['verdict']!r} is outside the "
                f"documented vocabulary {VERDICTS}")
        if "config" in record and not isinstance(record["config"], (dict, str, list)):
            errors.append(f"{where}: 'config' must be an object, array or string")
    return errors, warnings


# ------------------------------------------------------------------ rendering


def _tt(text: str) -> str:
    return r"\texttt{" + escape_latex(text) + "}"


def _display(path: Path, root: Path) -> str:
    """Repository-relative path when possible, so generated files carry no
    machine-specific absolute path."""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _format_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "--"
    if isinstance(value, float):
        # ``str`` is the shortest round-tripping representation: the table
        # shows the number the experiment wrote, without invented rounding.
        return escape_latex(str(value))
    if isinstance(value, (dict, list)):
        return _tt(json.dumps(value, sort_keys=True))
    return escape_latex(str(value))


def _format_config(config) -> str:
    if config is None:
        return "--"
    if isinstance(config, dict):
        return "; ".join(f"{key}={value}" for key, value in sorted(config.items()))
    if isinstance(config, list):
        return ", ".join(str(item) for item in config)
    return str(config)


def _table(header: list[str], rows: list[list[str]], caption: str,
           label: str, colspec: str) -> str:
    lines = [
        r"\begin{table}[htbp]",
        r"  \centering",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{label}}}",
        r"  \small",
        f"  \\begin{{tabular}}{{{colspec}}}",
        r"    \toprule",
        "    " + " & ".join(header) + r" \\",
        r"    \midrule",
    ]
    lines.extend("    " + " & ".join(row) + r" \\" for row in rows)
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def _records(experiment: Experiment) -> list[dict]:
    return [record for record in experiment.records if isinstance(record, dict)]


def render_experiment_table(experiment: Experiment, root: Path) -> str:
    """Render one experiment's results, or its INVALID/PENDING marker."""
    if not experiment.has_results:
        return _placeholder_table(
            experiment.family or experiment.identifier,
            f"{_tt(experiment.identifier)} has a report but no "
            f"{_tt('results.json')}",
            "tab:" + experiment.identifier.replace("_", "-") + "-pending")
    source = _tt(_display(
        experiment.results_path or experiment.directory / "results.json", root))
    if experiment.errors:
        rows = [[_tt(error)] for error in experiment.errors]
        return _table(
            [r"\textbf{Validation error}"], rows,
            r"\textbf{INVALID} - " + _tt(experiment.identifier)
            + " could not be rendered. Fix the file and rerun the collector. "
            + "Source: " + source + ".",
            "tab:" + experiment.identifier.replace("_", "-") + "-invalid",
            r"@{}p{0.92\textwidth}@{}")
    rows = []
    for record in _records(experiment):
        rows.append([
            escape_latex(str(record.get("hypothesis", ""))),
            _tt(str(record.get("metric", ""))),
            _format_value(record.get("value")),
            escape_latex(_format_config(record.get("config"))),
            escape_latex(str(record.get("verdict", ""))),
        ])
    title = experiment.title or experiment.identifier
    caption = (f"{escape_latex(title)}. Rows are rendered from {source} "
               f"by {_tt('collect_results.py')}.")
    return _table([r"\textbf{Hypothesis}", r"\textbf{Metric}", r"\textbf{Value}",
                   r"\textbf{Configuration}", r"\textbf{Verdict}"],
                  rows, caption,
                  "tab:" + experiment.identifier.replace("_", "-"),
                  r"@{}p{0.10\textwidth} p{0.13\textwidth} p{0.13\textwidth} "
                  r"p{0.39\textwidth} p{0.11\textwidth}@{}")


def render_family_table(family: str, experiments: list[Experiment]) -> str:
    """Aggregate one family into the fixed table included by the manuscript."""
    rows: list[list[str]] = []
    n_records = 0
    for experiment in experiments:
        if experiment.errors:
            rows.append([_tt(experiment.identifier), r"\textbf{INVALID}",
                         _tt(experiment.errors[0]), "--", "--"])
            continue
        for record in _records(experiment):
            n_records += 1
            rows.append([
                _tt(experiment.identifier),
                escape_latex(str(record.get("hypothesis", ""))),
                _tt(str(record.get("metric", ""))),
                _format_value(record.get("value")),
                escape_latex(_format_config(record.get("config"))),
                escape_latex(str(record.get("verdict", ""))),
            ])
    if not experiments:
        return _placeholder_table(
            family,
            f"no experiment directory produced a {_tt('results.json')} for {family}",
            "tab:" + family.lower())
    if not rows:
        return _placeholder_table(
            family,
            f"the {escape_latex(family)} experiment directories contain no renderable records",
            "tab:" + family.lower())
    caption = (f"{escape_latex(FAMILY_TITLES[family])}. "
               f"{len(experiments)} experiment(s), {n_records} record(s), "
               f"rendered by {_tt('collect_results.py')}.")
    return _table(
        [r"\textbf{Experiment}", r"\textbf{Hypothesis}", r"\textbf{Metric}",
         r"\textbf{Value}", r"\textbf{Configuration}", r"\textbf{Verdict}"],
        rows, caption, "tab:" + family.lower(),
        r"@{}p{0.09\textwidth} p{0.09\textwidth} p{0.13\textwidth} "
        r"p{0.13\textwidth} p{0.32\textwidth} p{0.10\textwidth}@{}")


def _placeholder_table(family: str, reason_latex: str, label: str) -> str:
    body = (
        r"\multicolumn{1}{@{}p{0.88\textwidth}@{}}{\textbf{PENDING} - "
        + reason_latex
        + ". This table is a placeholder, not a result: run "
        + _tt("make tables")
        + " once the experiment branch has landed.}"
    )
    return _table([r"\textbf{Status}"], [[body]],
                  r"\textbf{PLACEHOLDER} - " + family + " results have not been collected yet.",
                  label, r"@{}p{0.92\textwidth}@{}")


def render_report(experiment: Experiment, root: Path,
                  heading_offset: int = 2) -> tuple[str, list[str]]:
    """Convert one experiment's report.md into an includable LaTeX file."""
    title = experiment.title or experiment.identifier
    header = (
        f"% Generated from {_display(experiment.directory / 'report.md', root)} "
        "by collect_results.py - do not edit.\n"
        f"\\subsection{{Independent report: {escape_latex(experiment.family or '')} "
        f"- {escape_latex(title)}}}\n"
    )
    markdown = (experiment.directory / "report.md").read_text(encoding="utf-8")
    body, warnings = markdown_to_latex(markdown, heading_offset=heading_offset)
    return header + body, warnings


def render_pending_report(family: str, identifier: str) -> str:
    return (
        "% Generated by collect_results.py - placeholder for a missing report.\n"
        f"\\subsection{{Independent report: {family} - "
        f"{escape_latex(FAMILY_TITLES[family])}}}\n"
        r"\begin{quote}" + "\n"
        r"\textbf{PENDING.} No independent report was found for "
        + _tt(identifier) + r" (" + _tt("report.md") + "). "
        r"This section is a placeholder, not a result." + "\n"
        r"\end{quote}" + "\n"
    )


# --------------------------------------------------------------------- driver


def _discover(experiments_dir: Path,
              adapted_dir: Path | None = None) -> list[Experiment]:
    experiments: list[Experiment] = []
    if not experiments_dir.is_dir():
        return experiments
    for directory in sorted(path for path in experiments_dir.iterdir() if path.is_dir()):
        experiment = Experiment(identifier=directory.name, directory=directory)
        # Adapted results (manuscript/results/<id>.json, written by
        # adapt_results.py) take precedence over the experiment's native file;
        # the report is always read from the experiment directory.
        adapted = adapted_dir / f"{directory.name}.json" if adapted_dir else None
        results_path = adapted if adapted is not None and adapted.is_file() \
            else directory / "results.json"
        experiment.has_report = (directory / "report.md").is_file()
        if results_path.is_file():
            experiment.has_results = True
            experiment.results_path = results_path
            try:
                data = json.loads(results_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as error:
                experiment.errors.append(f"{results_path}: {error}")
            else:
                experiment.errors, experiment.warnings = validate_results(
                    data, results_path)
                if isinstance(data, dict):
                    experiment.title = str(data.get("title", "") or "")
                    family = str(data.get("family", "") or "").upper()
                    if family in FAMILIES:
                        experiment.family = family
                    experiment.records = data.get("records", []) or []
        if experiment.family is None:
            prefix = experiment.identifier.lower().split("-", 1)[0]
            if prefix.upper() in FAMILIES:
                experiment.family = prefix.upper()
        experiments.append(experiment)
    return experiments


def collect(experiments_dir: Path, tables_dir: Path, reports_dir: Path,
            check_only: bool = False,
            adapted_dir: Path | None = None) -> int:
    """Run the collection.  Returns the number of invalid results files."""
    experiments = _discover(experiments_dir, adapted_dir)
    root = experiments_dir.parent
    invalid = sum(1 for experiment in experiments if experiment.errors)
    for experiment in experiments:
        for warning in experiment.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        for error in experiment.errors:
            print(f"error: {error}", file=sys.stderr)
    if check_only:
        print(f"checked {len(experiments)} experiment(s); {invalid} invalid")
        return invalid

    tables_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    by_family: dict[str, list[Experiment]] = {family: [] for family in FAMILIES}
    for experiment in experiments:
        (tables_dir / f"{experiment.identifier}.tex").write_text(
            render_experiment_table(experiment, root), encoding="utf-8")
        if experiment.family in FAMILIES:
            by_family[experiment.family].append(experiment)

    for family in FAMILIES:
        (tables_dir / f"{family.lower()}.tex").write_text(
            render_family_table(family, by_family[family]), encoding="utf-8")

    unassigned = [experiment for experiment in experiments
                  if experiment.family not in FAMILIES]
    if unassigned:
        rows = []
        for experiment in unassigned:
            for record in _records(experiment):
                rows.append([
                    _tt(experiment.identifier),
                    escape_latex(str(record.get("hypothesis", ""))),
                    _tt(str(record.get("metric", ""))),
                    _format_value(record.get("value")),
                    escape_latex(str(record.get("verdict", ""))),
                ])
        (tables_dir / "other.tex").write_text(
            _table([r"\textbf{Experiment}", r"\textbf{Hypothesis}", r"\textbf{Metric}",
                    r"\textbf{Value}", r"\textbf{Verdict}"], rows,
                   "Results from experiments outside the E1-E3 families.",
                   "tab:other",
                   r"@{}p{0.14\textwidth} p{0.12\textwidth} p{0.18\textwidth} "
                   r"p{0.18\textwidth} p{0.12\textwidth}@{}"),
            encoding="utf-8")
    else:
        (tables_dir / "other.tex").write_text(
            _placeholder_table("other", "no experiment outside E1-E3 has reported", "tab:other"),
            encoding="utf-8")

    index_lines = ["% Generated by collect_results.py - do not edit."]
    for experiment in sorted(experiments, key=lambda item: item.sort_key):
        index_lines.append(f"\\input{{tables/{experiment.identifier}}}")
    (tables_dir / "index.tex").write_text("\n".join(index_lines) + "\n",
                                         encoding="utf-8")

    report_inputs: list[str] = []
    for experiment in sorted(experiments, key=lambda item: item.sort_key):
        target = reports_dir / f"{experiment.identifier}.tex"
        if experiment.has_report:
            latex, warnings = render_report(experiment, root)
            for warning in warnings:
                print(f"warning: {experiment.identifier} report: {warning}",
                      file=sys.stderr)
            target.write_text(latex, encoding="utf-8")
            report_inputs.append(experiment.identifier)
    for family, identifier in CANONICAL.items():
        target = reports_dir / f"{identifier}.tex"
        # A canonical report is always included by all.tex, so a stale file
        # from a previous run must be replaced when its report.md disappears.
        experiment = next((item for item in experiments
                           if item.identifier == identifier), None)
        if experiment is None or not experiment.has_report:
            target.write_text(render_pending_report(family, identifier),
                              encoding="utf-8")
        if identifier not in report_inputs:
            report_inputs.append(identifier)
    all_lines = ["% Generated by collect_results.py - do not edit."]
    all_lines.extend(f"\\input{{reports/{identifier}}}" for identifier in report_inputs)
    (reports_dir / "all.tex").write_text("\n".join(all_lines) + "\n",
                                        encoding="utf-8")

    print(f"collected {len(experiments)} experiment(s), {invalid} invalid; "
          f"tables -> {tables_dir}, reports -> {reports_dir}")
    return invalid


def build_parser(manuscript_dir: Path,
                 repository_root: Path) -> argparse.ArgumentParser:
    """The command line of the collector (kept separate for the tests)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiments", type=Path,
                        default=repository_root / "experiments",
                        help="directory holding the experiment worktrees' output "
                             "(default: %(default)s)")
    parser.add_argument("--adapted", type=Path, nargs="?", const=manuscript_dir / "results",
                        default=manuscript_dir / "results",
                        help="directory of adapted results written by "
                             "adapt_results.py, keyed by experiment id; a file "
                             "there takes precedence over the experiment's "
                             "native results.json (default: %(default)s; "
                             "--adapted alone selects it)")
    parser.add_argument("--tables", type=Path, default=manuscript_dir / "tables")
    parser.add_argument("--reports", type=Path, default=manuscript_dir / "reports")
    parser.add_argument("--check", action="store_true",
                        help="validate only, write nothing")
    parser.add_argument("--fail-on-invalid", action="store_true",
                        help="exit 1 when a results.json fails validation")
    return parser


def main(argv: list[str] | None = None) -> int:
    manuscript_dir = Path(__file__).resolve().parents[1]
    repository_root = manuscript_dir.parent
    args = build_parser(manuscript_dir, repository_root).parse_args(argv)
    invalid = collect(args.experiments, args.tables, args.reports,
                      check_only=args.check, adapted_dir=args.adapted)
    return 1 if (invalid and args.fail_on_invalid) else 0


if __name__ == "__main__":
    sys.exit(main())

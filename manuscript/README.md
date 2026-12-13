# LPPR-DAG manuscript

LaTeX source of the manuscript describing LPPR-DAG, the staged Bayesian
programme DAG for single-cell perturbation response, following the pattern of
the Open Targets `manuscript_gentropy` repository: a main driver, `sections/`,
`figures/`, `references.bib`, a `Makefile` and a README, with a separate
Supplementary Information document.

The manuscript is built from experiment branches: E1 (geometry, priors and
convergence), E2 (model structure and identifiability) and E3 (novel
programmes). Their `results.json` and `report.md` files are collected into
this directory mechanically; see the collection workflow below.

## Dependencies

**TeX Live** with the packages used by `manuscript.tex`: `lmodern`, `helvet`,
`microtype`, `geometry`, `setspace`, `titlesec`, `natbib`, `graphicx`,
`caption`, `booktabs`, `array`, `amsmath`, `amssymb`, `sansmath`, `fancyhdr`,
`xcolor` and `hyperref`. All are in a standard TeX Live installation.

Python 3.11+ is needed for the collector and the checks; the scripts use the
standard library only (no `pip install`).

This checkout currently has **no TeX Live** (`pdflatex` is not on `PATH`), so
the PDF cannot be built here. The sources can still be validated with
`make check`, which runs the static LaTeX checks and the collector tests.

## Layout

```
manuscript.tex              Main driver: preamble + \input calls only
supplementary.tex           Supplementary Information driver (separate PDF)
references.bib              BibTeX database (seeded key references)
naturestyle.bst             Nature-style bibliography style
Makefile                    Linux TeX Live build, tables target, checks
sections/
  titleblock.tex            Title, author placeholder, abstract
  introduction.tex
  results.tex               Results driver
  findings/
    01_earlier-findings.tex Earlier LPPR findings and the baseline model
    02_e1-geometry.tex      Experiment family E1
    03_e2-structure.tex     Experiment family E2
    04_e3-novel.tex         Experiment family E3
  methods.tex               Model, identifiability, inference, workflow gate
  discussion.tex
  impact.tex                Translational impact subsection of the discussion
  backmatter.tex            Contributions, competing interests, data/code
  supplementary.tex        Supplementary body: schema, reports, tables
figures/                    Figure files (README documents the convention)
tables/                     GENERATED LaTeX tables from results.json
reports/                    GENERATED independent reports from report.md
results/                    GENERATED adapted results.json (git-ignored)
scripts/
  adapt_results.py          native experiment JSON -> results.json schema
  collect_results.py        results.json + report.md -> tables/ and reports/
  make_figures.py           results.json -> vector PDF figures (stdlib only)
  md_to_tex.py              Minimal Markdown -> LaTeX converter
  check_latex.py            Compile-free static checks of the sources
  results.schema.json       JSON Schema for results.json
tests/
  test_collect_results.py   Collector and converter tests (unittest)
docs/
  results-schema.md         The results.json contract for experiment agents
```

## Compiling

TeX Live on Linux puts its binaries on `PATH`; the Makefile uses them
directly and can be overridden:

```bash
make                 # tables + figures + manuscript.pdf + supplementary.pdf
make pdf             # manuscript.pdf only
make supplementary   # supplementary.pdf only
make figures         # draw figures/*.pdf from results/*.json
make PDFLATEX=/path/to/pdflatex BIBTEX=/path/to/bibtex
make clean           # remove build artifacts
```

The build cycle is `pdflatex -> bibtex -> pdflatex -> pdflatex`.

## Compile-free checks

```bash
make check           # collect tables and figures, then static checks + unit tests
make test            # unit tests only
```

`scripts/check_latex.py` checks brace balance, environment nesting, `\input`
and `\includegraphics` targets, citation keys against `references.bib`, and
undefined `\ref` targets. It understands comments and verbatim blocks.

## Collection workflow

Experiment worktrees write their results under `experiments/<id>/`:

```
experiments/e1-geometry/results.json
experiments/e1-geometry/report.md
```

The three committed experiment files predate `docs/results-schema.md` and
each uses its own shape, so collection is two steps:

```bash
make tables          # adapt_results.py, then collect_results.py
make adapt           # only the adapter: experiments/ -> results/
```

`scripts/adapt_results.py` reads each experiment's native JSON, applies that
experiment's explicit extraction mapping (documented at the top of the
script), and writes `results/<id>.json` in the manuscript schema
(`schema_version`, `experiment`, `family`, `title` and one record per
summary-level metric). It never invents a metric or a verdict: a number is
copied only when the source recorded it, a source verdict is mapped to the
documented vocabulary, and a record without a source verdict says
`recorded`, which the collector renders with a warning. `results/` is
derived output and is git-ignored.

`scripts/collect_results.py` then validates every adapted file against
`scripts/results.schema.json` (documented in `docs/results-schema.md`) and
prefers `results/<id>.json` over the experiment's native file; the
independent reports still come from `experiments/<id>/report.md`. It renders
one table per experiment plus one aggregate table per family
(`tables/e1.tex`, `e2`, `e3`), converts every `report.md` into
`reports/<id>.tex`, and writes `reports/all.tex` and `tables/index.tex`.
The main manuscript includes the family tables; the Supplementary Information
includes every report and every per-experiment table.

Generated tables and reports are committed: the manuscript builds without the
experiment worktrees. Regenerate and commit them when an experiment lands.

## Placeholders

No result is invented. A family without results renders a table marked
**PLACEHOLDER / PENDING**; an invalid file renders an **INVALID** table with
the validation error; prose that waits for a number uses `\pending{...}`
(rendered as a red **[PENDING: ...]** marker) or `\pendingfigure{...}`.
When the experiment lands, replace the marker with the collected value and
cite the generated table.

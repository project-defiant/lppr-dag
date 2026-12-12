# `results.json` schema

Every experiment writes one `results.json` in its experiment directory
(`experiments/<experiment-id>/results.json`). The manuscript collector
(`manuscript/scripts/collect_results.py`) reads it, validates it and renders
it into LaTeX tables. The machine-readable schema is
[`manuscript/scripts/results.schema.json`](../scripts/results.schema.json).

The rule behind the schema is that **nothing is invented**: a metric is a
number the experiment actually produced, a verdict is the experiment author's
one-line reading of it, and a missing file or an invalid record is rendered as
a visible placeholder rather than guessed.

## Top level

```json
{
  "schema_version": 1,
  "experiment": "e1-geometry",
  "family": "E1",
  "title": "Geometry, priors and convergence of the baseline model",
  "records": [
    {
      "hypothesis": "H1",
      "statement": "The softmax link removes the simplex-boundary divergences",
      "metric": "divergences",
      "value": 15,
      "unit": "per 800 draws",
      "config": {"link": "softmax", "chains": 4, "target_accept": 0.95},
      "verdict": "refuted"
    }
  ]
}
```

| Field | Required | Meaning |
| --- | --- | --- |
| `schema_version` | no | Integer, currently `1`. The collector warns when it differs. |
| `experiment` | yes | Experiment id, by convention the directory name (`e1-geometry`). |
| `family` | no | `E1`, `E2` or `E3`. When absent it is derived from the `e1-`/`e2-`/`e3-` prefix of `experiment`. |
| `title` | no | Human-readable title used in table and report captions. |
| `records` | yes | Non-empty array of records, one per metric. |

## Record

| Field | Required | Meaning |
| --- | --- | --- |
| `hypothesis` | yes | Hypothesis id (`H1`, `H2`, ...). Several records may share one. |
| `metric` | yes | Metric name (`rhat_max`, `ess_min`, `divergences`, `elpd_loo`, `h0_cosine`, ...). |
| `value` | yes | Number or string. Numbers are printed exactly as written; strings are LaTeX-escaped. |
| `verdict` | yes | One-line verdict. Documented vocabulary: `supported`, `refuted`, `inconclusive`, `mixed`; anything else renders with a warning. |
| `config` | no | Object, array or string with the configuration that produced the metric. Objects render as `key=value; ...`. |
| `statement` | no | One-line statement of the hypothesis. |
| `unit` | no | Unit of the value. |

Unknown fields are preserved in the file and ignored by the renderer, so an
experiment can add its own metadata without breaking the schema.

## Rendering

The collector writes:

```
manuscript/tables/<experiment-id>.tex   one table per experiment
manuscript/tables/e1.tex                aggregate table for family E1
manuscript/tables/e2.tex                aggregate table for family E2
manuscript/tables/e3.tex                aggregate table for family E3
manuscript/tables/other.tex             experiments outside E1-E3
manuscript/tables/index.tex             \input of every per-experiment table
manuscript/reports/<experiment-id>.tex  converted report.md
manuscript/reports/all.tex              \input of every report
```

The family tables are included by `sections/findings/*.tex` in the main
manuscript; the index and the reports are included by the Supplementary
Information. Generated files are committed, so the manuscript builds from a
checkout that has no experiment worktrees.

## Placeholder policy

| Situation | What is rendered |
| --- | --- |
| No `results.json` for a family | A table whose caption says **PLACEHOLDER** and whose only row says **PENDING**. |
| `results.json` fails validation | A table whose caption says **INVALID**, with the validation error in the body. |
| No `report.md` for a canonical experiment | A supplementary section whose body says **PENDING**. |
| A number not yet known in the prose | `\pending{...}`, rendered as a red **[PENDING: ...]** marker. |

`--fail-on-invalid` turns validation errors into a non-zero exit status for
use in CI; by default the collector reports them and still produces the
placeholder table.

## Independent reports

Each experiment also writes `report.md`: the narrative behind the records,
including failed hypotheses. The collector converts it to LaTeX and the
Supplementary Information includes it as its own section. Markdown support is
deliberately small (headings, paragraphs, lists, tables, fenced code, block
quotes, inline code, emphasis, links, `$...$` math); anything else is passed
through as text with a warning, never dropped silently.

## Adding an experiment

1. Create `experiments/<experiment-id>/` on the experiment branch.
2. Write `results.json` following this schema and `report.md`.
3. In the manuscript worktree run `make tables` (or
   `python3 manuscript/scripts/collect_results.py`).
4. Commit the regenerated `manuscript/tables/` and `manuscript/reports/`
   together with the manuscript text that discusses them.

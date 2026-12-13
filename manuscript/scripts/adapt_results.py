#!/usr/bin/env python3
"""Adapt the experiments' native results.json into the manuscript schema.

The experiment branches were written before ``manuscript/docs/results-schema.md``,
so each one records its metrics in its own shape.  This script is the only
place that knows those shapes: it reads ``experiments/<id>/results.json`` and
writes ``manuscript/results/<id>.json`` with ``schema_version`` 1, the
experiment id, family and title, and a flat list of records.

The extraction is deliberately explicit - a short mapping per experiment, not
a recursive flatten - so a reader can see exactly which numbers enter the
manuscript.  Nothing is invented:

* a metric is emitted only when the source actually recorded it;
* a source verdict is mapped to the documented vocabulary
  (``supported``/``refuted``/``inconclusive``/``mixed``);
* when the source has no verdict the record says ``recorded``.  The collector
  treats that as outside the documented vocabulary and renders it with a
  warning - the warning is the point: it marks a number that has no authors'
  one-line reading.

Mapping tables
--------------

``e1-geometry`` (top-level ``configs`` and ``meta``)::

    meta.hypotheses.<H>.statement               -> statement of every H record
    meta.hypotheses.<H>.configs[]               -> the configs read for H
    config.kwargs + meta.settings               -> config of every record
    config.fake.divergences                    -> fake_divergences_total (sum)
    config.fake.recovery.h0_cosine             -> recovery_h0_cosine
    config.fake.recovery.gamma_contrast_cosine -> recovery_gamma_cosine
    config.real.divergences_total              -> divergences_total
    config.real.rhat_max_over_blocks           -> rhat_max
    config.real.ess_min_over_blocks            -> ess_min
    config.real.ppc.n_rejected                 -> ppc_rejected
    config.real.ppc.median_p                   -> ppc_median_p

``e2-structure`` (top-level ``h1``...``h4_gauge`` and ``settings``)::

    h1.dense[]                       -> divergences, h0_cosine, elpd_loo, support_f1
    h1.masked[].rounds[-1]            -> divergences, h0_cosine, elpd_loo,
                                        mask_fraction, mask_changed
    h1.overspecified[].rounds[-1]     -> the same five
    h2.grid[].k                      -> elpd_loo_mean, stability_cosine, max_pareto_k
    h2.verdict                       -> best_loo_k, loo_supported_range,
                                        stability_discriminates, stable_k,
                                        stability_threshold
    h3.configs[]                     -> mean_elpd_loo, mean_h0_cosine
    h4.identifiability               -> permutation_gauge (verdict mapped)
    h4.latent_mixture                -> latent_mixture_{ari,gamma_cosine,elbo,n_iter,converged}
    h4.latent_on_posterior_u         -> posterior_u_{ari,gamma_cosine,elbo}
    h4.nuts                          -> nuts_{divergences,h0_cosine,gamma_cosine}
    h4.observed_labels               -> observed_labels_{gamma_cosine,elbo}
    h4.permuted_labels               -> permuted_labels_{gamma_cosine,elbo}
    h4_gauge.rows[]                  -> gauge_{ari,gamma_cosine,components_used,converged}

``e3-novel`` (top-level ``H1``, ``H2_clean``, ``H2_hard``, ``H3``, ``H4``)::

    H1.aggregate                     -> abs_correlation_{joint,sequential}_mean,
                                        usage_correlation_{joint,sequential}_mean,
                                        angle_joint_mean, loo_difference_mean,
                                        loo_joint_wins,
                                        rotation_max_abs_likelihood_difference,
                                        rotation_novelty_prior_prefers_fit
    H2_clean/H2_hard.aggregate        -> subspace_angle_mean,
                                        row_correlation_{before,after}_mean,
                                        correlation_before_pin_mean,
                                        pinned_negative_fraction_mean,
                                        rotation_max_abs_likelihood_difference
    H3.arms                          -> isg_auroc_primary, precision_at_20_primary
                                        per arm
    H3.constrained_arm / projection  -> constrained_arm_status, projection_*
    H3.isg_response                  -> isg_*
    H3.unconstrained_fit             -> unconstrained_*
    H4.gradient                      -> gradient_*
    H4.masked_projector              -> projector_*
    H4.spike_enforcement             -> spike_*
    H4.noise_levels.by_phi           -> noise_angle_mean, noise_n_infeasible per phi
    H4.mask_feasibility              -> mask_feasibility per L and fraction

``cb-comparators`` (top-level ``dataset`` and ``methods``)::

    dataset.name / genes_used / groups     -> config of every method record
    methods.<method>.status / predictions -> config
    methods.<method>.seconds             -> seconds
    methods.<method>.peak_rss_mb         -> peak_rss_mb
    methods.<method>.<reference>_<score>  -> one record per summary, where
        <reference> is control_reference or centroid_reference and <score> is
        rmse, corr, shift_corr, shift_spearman or sign_agreement.  The value is
        the summary mean, dropped when n == 0 or the mean is not finite.
        shift_rmse is not extracted because it duplicates rmse in the source.
        The methods have no E family, so ``family`` is omitted and the
        collector renders them in the ``other`` table.

Usage::

    python3 manuscript/scripts/adapt_results.py
    python3 manuscript/scripts/adapt_results.py --experiments experiments --out manuscript/results
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# The one-line verdict vocabulary of the manuscript schema.  A source verdict
# is only ever mapped onto these words when it actually says one of them.
VERDICTS = ("supported", "refuted", "inconclusive", "mixed")
# Checked in order: a negative phrase ("not identified") must win over the
# positive word it contains ("identified").
_VERDICT_PATTERNS = (
    ("refuted", ("not identified", "unidentified", "not supported", "refuted",
                 "fails", "failed", "rejected")),
    ("mixed", ("mixed", "partially")),
    ("inconclusive", ("inconclusive", "uncertain")),
    ("supported", ("identified", "supported", "holds")),
)

TITLES = {
    "e1-geometry": "Geometry, priors and convergence of the baseline model",
    "e2-structure": "Model structure and identifiability",
    "e3-novel": "Novel programmes: comparison and real-data behaviour",
    "cb-comparators": "Comparator methods on the Kang IFNB benchmark",
}
FAMILIES = {"e1-geometry": "E1", "e2-structure": "E2", "e3-novel": "E3"}

_MISSING = object()


def map_verdict(text) -> str:
    """Map a source verdict sentence onto the documented vocabulary.

    Returns ``"recorded"`` when the source has no verdict or says something
    the vocabulary does not cover; the collector renders that with a warning
    rather than pretending to a reading the experiment did not state.
    """
    if not isinstance(text, str) or not text.strip():
        return "recorded"
    lowered = text.lower()
    for verdict, needles in _VERDICT_PATTERNS:
        if any(needle in lowered for needle in needles):
            return verdict
    return "recorded"


def _get(source, path: str):
    """Follow a dotted path through nested dicts; ``_MISSING`` if absent."""
    value = source
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _value(value):
    """JSON-safe record value: booleans become strings, lists are joined.

    The collector rejects booleans (``bool`` is not a number there) and would
    otherwise render a Python repr for lists, so both are normalised here.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return ", ".join(str(_value(item)) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


def _config(**items) -> dict:
    """A config object without the absent (``None``) entries."""
    return {key: value for key, value in items.items() if value is not None}


def _add(records: list[dict], hypothesis: str, metric: str, source, path: str,
         *, config: dict | None = None, unit: str | None = None,
         verdict: str = "recorded", statement: str | None = None,
         transform=None) -> None:
    """Append one record when ``source`` actually holds ``path``."""
    value = _get(source, path)
    if value is _MISSING or value is None:
        return
    if transform is not None:
        value = transform(value)
    if isinstance(value, float) and not math.isfinite(value):
        # A NaN/inf summary is not a recorded number: never put it in a table.
        return
    record = {
        "hypothesis": hypothesis,
        "metric": metric,
        "value": _value(value),
        "verdict": verdict,
    }
    if statement:
        record["statement"] = statement
    if unit:
        record["unit"] = unit
    if config:
        record["config"] = config
    records.append(record)


# ------------------------------------------------------------------ E1


def adapt_e1(data: dict) -> list[dict]:
    """e1-geometry: per hypothesis, the configs listed in meta.hypotheses."""
    records: list[dict] = []
    configs = data.get("configs", {})
    meta = data.get("meta", {})
    settings = meta.get("settings", {})
    for hypothesis, spec in meta.get("hypotheses", {}).items():
        statement = spec.get("statement")
        for name in spec.get("configs", []):
            config = configs.get(name)
            if not isinstance(config, dict):
                continue
            base = _config(**config.get("kwargs", {}), **settings, config=name)
            fake = config.get("fake")
            if isinstance(fake, dict):
                cfg = dict(base, dataset="fake")
                _add(records, hypothesis, "fake_divergences_total", fake,
                     "divergences", config=cfg, transform=sum,
                     unit="across chains", statement=statement)
                _add(records, hypothesis, "recovery_h0_cosine", fake,
                     "recovery.h0_cosine", config=cfg, statement=statement)
                _add(records, hypothesis, "recovery_gamma_cosine", fake,
                     "recovery.gamma_contrast_cosine", config=cfg,
                     statement=statement)
            real = config.get("real")
            if isinstance(real, dict):
                cfg = dict(base, dataset="real")
                ppc = real.get("ppc") or {}
                _add(records, hypothesis, "divergences_total", real,
                     "divergences_total", config=cfg, statement=statement)
                _add(records, hypothesis, "rhat_max", real,
                     "rhat_max_over_blocks", config=cfg, statement=statement)
                _add(records, hypothesis, "ess_min", real,
                     "ess_min_over_blocks", config=cfg, statement=statement)
                _add(records, hypothesis, "ppc_rejected", ppc, "n_rejected",
                     config=cfg, statement=statement,
                     unit=f"of {ppc['n_checks']} checks" if ppc.get("n_checks") else None)
                _add(records, hypothesis, "ppc_median_p", ppc, "median_p",
                     config=cfg, statement=statement)
    return records


# ------------------------------------------------------------------ E2


def _range_text(value) -> str:
    return "-".join(str(item) for item in value)


def adapt_e2(data: dict) -> list[dict]:
    """e2-structure: one block per hypothesis, final mask round summarised."""
    records: list[dict] = []
    settings = data.get("settings", {})
    h1_settings = settings.get("h1", {})
    h2_settings = settings.get("h1+h2", {})
    h34_settings = settings.get("h1+h2+h3+h4", {})

    h1 = data.get("h1", {})
    for run in h1.get("dense", []):
        cfg = _config(variant="dense", seed=run.get("seed"), **h1_settings)
        for metric, path in (("divergences", "divergences"),
                            ("h0_cosine", "h0_cosine"),
                            ("elpd_loo", "loo.elpd_loo"),
                            ("support_f1", "support.f1")):
            _add(records, "H1", metric, run, path, config=cfg)
    for variant in ("masked", "overspecified"):
        for entry in h1.get(variant, []):
            rounds = entry.get("rounds") or []
            if not rounds:
                continue
            run = rounds[-1]
            cfg = _config(variant=variant, seed=entry.get("seed"),
                          k=entry.get("k"), round=run.get("round"), **h1_settings)
            for metric, path in (("divergences", "divergences"),
                                ("h0_cosine", "h0_cosine"),
                                ("elpd_loo", "loo.elpd_loo"),
                                ("mask_fraction", "mask_fraction"),
                                ("mask_changed", "changed")):
                _add(records, "H1", metric, run, path, config=cfg)

    h2 = data.get("h2", {})
    for entry in h2.get("grid", []):
        cfg = _config(k=entry.get("k"), **h2_settings)
        _add(records, "H2", "elpd_loo_mean", entry, "mean_elpd_loo", config=cfg)
        _add(records, "H2", "stability_cosine", entry, "stability_cosine", config=cfg)
        _add(records, "H2", "max_pareto_k", entry, "max_pareto_k", config=cfg)
    verdict = h2.get("verdict", {})
    _add(records, "H2", "best_loo_k", verdict, "best_loo_k")
    _add(records, "H2", "loo_supported_range", verdict, "loo_supported_range",
         transform=_range_text)
    _add(records, "H2", "stability_discriminates", verdict, "stability_discriminates")
    _add(records, "H2", "stable_k", verdict, "stable_k")
    _add(records, "H2", "stability_threshold", verdict, "stability_threshold")

    for entry in data.get("h3", {}).get("configs", []):
        cfg = _config(name=entry.get("name"),
                      annotation_sd=entry.get("annotation_sd"), **h34_settings)
        _add(records, "H3", "mean_elpd_loo", entry, "mean_elpd_loo", config=cfg)
        _add(records, "H3", "mean_h0_cosine", entry, "mean_h0_cosine", config=cfg)

    h4 = data.get("h4", {})
    identifiability = h4.get("identifiability", {})
    _add(records, "H4", "permutation_gauge", identifiability, "permutation_gauge",
         verdict=map_verdict(identifiability.get("verdict")))
    for metric in ("ari", "gamma_cosine", "elbo", "n_iter", "converged"):
        _add(records, "H4", f"latent_mixture_{metric}",
             h4.get("latent_mixture", {}), metric)
    for metric in ("ari", "gamma_cosine", "elbo"):
        _add(records, "H4", f"posterior_u_{metric}",
             h4.get("latent_on_posterior_u", {}), metric)
    for metric in ("divergences", "h0_cosine", "gamma_cosine"):
        _add(records, "H4", f"nuts_{metric}", h4.get("nuts", {}), metric)
    for metric in ("gamma_cosine", "elbo"):
        _add(records, "H4", f"observed_labels_{metric}",
             h4.get("observed_labels", {}), metric)
        _add(records, "H4", f"permuted_labels_{metric}",
             h4.get("permuted_labels", {}), metric)

    gauge = data.get("h4_gauge", {})
    for row in gauge.get("rows", []):
        cfg = _config(n_types=row.get("n_types"),
                      planted_types=gauge.get("planted_types"), **h34_settings)
        for metric in ("ari", "gamma_cosine", "components_used", "converged"):
            _add(records, "H4", f"gauge_{metric}", row, metric, config=cfg)
    return records


# ------------------------------------------------------------------ E3


def adapt_e3(data: dict) -> list[dict]:
    """e3-novel: the summary aggregates of each top-level hypothesis block."""
    records: list[dict] = []

    h1 = data.get("H1", {})
    aggregate = h1.get("aggregate", {})
    config = h1.get("configuration", {})
    _add(records, "H1", "abs_correlation_joint_mean", aggregate,
         "abs_correlation.joint.mean", config=config)
    _add(records, "H1", "abs_correlation_sequential_mean", aggregate,
         "abs_correlation.sequential.mean", config=config)
    _add(records, "H1", "usage_correlation_joint_mean", aggregate,
         "usage_correlation.joint.mean", config=config)
    _add(records, "H1", "usage_correlation_sequential_mean", aggregate,
         "usage_correlation.sequential.mean", config=config)
    _add(records, "H1", "angle_joint_mean", aggregate, "angle.joint.mean",
         config=config)
    _add(records, "H1", "loo_difference_mean", aggregate, "loo.difference.mean",
         config=config, unit="joint minus sequential")
    _add(records, "H1", "loo_joint_wins", aggregate, "loo.joint_wins",
         config=config, unit=f"of {aggregate.get('loo', {}).get('n_folds', '?')} folds")
    _add(records, "H1", "rotation_max_abs_likelihood_difference", aggregate,
         "rotation.max_abs_likelihood_difference", config=config)
    _add(records, "H1", "rotation_novelty_prior_prefers_fit", aggregate,
         "rotation.novelty_prior_prefers_fit", config=config)

    for block in ("H2_clean", "H2_hard"):
        section = data.get(block, {})
        aggregate = section.get("aggregate", {})
        config = section.get("configuration", {})
        _add(records, "H2", "subspace_angle_mean", aggregate,
             "subspace_angle.mean", config=config)
        _add(records, "H2", "row_correlation_before_mean", aggregate,
             "pairwise.row_correlation_before.mean", config=config)
        _add(records, "H2", "row_correlation_after_mean", aggregate,
             "pairwise.row_correlation_after.mean", config=config)
        _add(records, "H2", "correlation_before_pin_mean", aggregate,
             "correlation_before_pin.mean", config=config)
        _add(records, "H2", "pinned_negative_fraction_mean", aggregate,
             "pinned_negative_fraction.mean", config=config)
        _add(records, "H2", "rotation_max_abs_likelihood_difference", aggregate,
             "rotation.max_abs_likelihood_difference", config=config)

    h3 = data.get("H3", {})
    config = h3.get("configuration", {})
    for arm in ("h0_only", "sequential", "unconstrained"):
        values = h3.get("arms", {}).get(arm, {})
        cfg = _config(arm=arm, **config)
        _add(records, "H3", "isg_auroc_primary", values,
             "isg_auroc_primary", config=cfg)
        _add(records, "H3", "precision_at_20_primary", values,
             "precision_at_20_primary", config=cfg)
    _add(records, "H3", "constrained_arm_status", h3,
         "constrained_arm.status", config=config)
    _add(records, "H3", "projection_clipped_fraction", h3,
         "projection.clipped_fraction", config=config)
    _add(records, "H3", "projection_kkt_violation", h3,
         "projection.kkt_violation", config=config)
    _add(records, "H3", "isg_auroc_abs_log2fc", h3,
         "isg_response.auroc_abs_log2fc_for_isg", config=config)
    _add(records, "H3", "isg_mean_abs_log2fc_isg", h3,
         "isg_response.mean_abs_log2fc_isg", config=config)
    _add(records, "H3", "isg_mean_abs_log2fc_other", h3,
         "isg_response.mean_abs_log2fc_other", config=config)
    _add(records, "H3", "unconstrained_n_included", h3,
         "unconstrained_fit.n_included", config=config)
    _add(records, "H3", "unconstrained_phi", h3,
         "unconstrained_fit.phi", config=config)
    _add(records, "H3", "unconstrained_logp", h3,
         "unconstrained_fit.logp", config=config)

    h4 = data.get("H4", {})
    config = h4.get("configuration", {})
    _add(records, "H4", "gradient_max_relative_error", h4,
         "gradient.max_relative_error", config=config)
    _add(records, "H4", "gradient_n_checks", h4, "gradient.n_checks",
         config=config)
    _add(records, "H4", "projector_max_excluded_entry", h4,
         "masked_projector.max_excluded_entry", config=config)
    _add(records, "H4", "projector_max_orthogonality_violation", h4,
         "masked_projector.max_orthogonality_violation", config=config)
    _add(records, "H4", "spike_max_change", h4,
         "spike_enforcement.max_change", config=config)
    _add(records, "H4", "spike_n_excluded_moved", h4,
         "spike_enforcement.n_excluded_moved", config=config)
    for phi, values in sorted(h4.get("noise_levels", {}).get("by_phi", {}).items()):
        cfg = _config(phi=phi, **config)
        _add(records, "H4", "noise_angle_mean", values, "angle.mean", config=cfg)
        _add(records, "H4", "noise_n_infeasible", values, "n_infeasible",
             config=cfg)
    for level, fractions in sorted(h4.get("mask_feasibility", {}).items()):
        for fraction, values in sorted(fractions.items()):
            cfg = _config(L=level, fraction=fraction, **config)
            _add(records, "H4", "mask_feasibility", values, "status", config=cfg)
    return records


# ------------------------------------------------------------------ CB


_REFERENCES = ("control_reference", "centroid_reference")
_SCORES = ("rmse", "corr", "shift_corr", "shift_spearman", "sign_agreement")


def adapt_cb(data: dict) -> list[dict]:
    """cb-comparators: per method, the summary scores against two references."""
    records: list[dict] = []
    dataset = data.get("dataset", {})
    for name, method in sorted(data.get("methods", {}).items()):
        config = _config(
            method=name,
            dataset=dataset.get("name"),
            genes_used=dataset.get("genes_used"),
            groups=dataset.get("groups"),
            status=method.get("status"),
            predictions=method.get("predictions"),
        )
        for reference in _REFERENCES:
            for score in _SCORES:
                summary = method.get(f"{reference}_{score}")
                if not isinstance(summary, dict):
                    continue
                n_groups = summary.get("n")
                if not isinstance(n_groups, (int, float)) or n_groups <= 0:
                    continue
                _add(records, name, f"{reference}_{score}", summary, "mean",
                     config=config, unit=f"mean over {n_groups} groups")
        _add(records, name, "seconds", method, "seconds", config=config,
             unit="wall seconds")
        _add(records, name, "peak_rss_mb", method, "peak_rss_mb", config=config,
             unit="MB")
    return records


EXTRACTORS = {
    "e1-geometry": adapt_e1,
    "e2-structure": adapt_e2,
    "e3-novel": adapt_e3,
    "cb-comparators": adapt_cb,
}


def adapt_experiment(identifier: str, data: dict) -> dict:
    """Return the schema-conforming document for one experiment."""
    try:
        extractor = EXTRACTORS[identifier]
    except KeyError:
        raise ValueError(
            f"no extraction rules for experiment {identifier!r}") from None
    document = {"schema_version": 1, "experiment": identifier}
    if identifier in FAMILIES:
        document["family"] = FAMILIES[identifier]
    document["title"] = TITLES[identifier]
    document["records"] = extractor(data)
    return document


def adapt_all(experiments_dir: Path, out_dir: Path) -> list[Path]:
    """Adapt every registered ``experiments/<id>/results.json`` in a directory."""
    written: list[Path] = []
    if not experiments_dir.is_dir():
        print(f"warning: {experiments_dir} does not exist; nothing to adapt",
              file=sys.stderr)
        return written
    out_dir.mkdir(parents=True, exist_ok=True)
    for directory in sorted(experiments_dir.iterdir()):
        source = directory / "results.json"
        if not directory.is_dir() or not source.is_file():
            continue
        if directory.name not in EXTRACTORS:
            print(f"warning: skipping {source}: no extraction rules",
                  file=sys.stderr)
            continue
        data = json.loads(source.read_text(encoding="utf-8"))
        target = out_dir / f"{directory.name}.json"
        target.write_text(
            json.dumps(adapt_experiment(directory.name, data), indent=2) + "\n",
            encoding="utf-8")
        written.append(target)
    return written


def main(argv: list[str] | None = None) -> int:
    manuscript_dir = Path(__file__).resolve().parents[1]
    repository_root = manuscript_dir.parent
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--experiments", type=Path, default=repository_root / "experiments",
        help="directory holding the experiment results (default: %(default)s)")
    parser.add_argument(
        "--out", type=Path, default=manuscript_dir / "results",
        help="directory for the adapted results (default: %(default)s)")
    args = parser.parse_args(argv)
    written = adapt_all(args.experiments, args.out)
    print(f"adapted {len(written)} experiment(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

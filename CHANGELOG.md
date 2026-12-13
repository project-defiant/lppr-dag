# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-13

First public release of `lppr-dag`, the Python package for the LPPR-DAG model
of programme-structured gene expression.

### Added

- Baseline programme model: negative-binomial likelihood, Dirichlet usage
  prior, spike-and-slab prior on programme loadings, and NUTS sampling in the
  Rust core (`lppr_dag._core.BaselineModel`).
- Novel programme model: residual negative-binomial model with an
  orthogonal parameterisation, novelty spike-and-slab and analytic gradient.
- Structural model with donor, perturbation, cell-type and covariate effects,
  plus an identifiability report.
- Annotation priors: Reactome/GO ingestion, the sparse gene x term matrix and
  the spike-and-slab enrichment readout with credible intervals and a
  confounding guard.
- Sequential, leave-one-out and workflow utilities (prior predictive checks,
  posterior predictive checks, prior sensitivity).
- Rust extension `lppr_dag._core` built with maturin; the pure Python/NumPyro
  reference implementation remains usable without it.

[Unreleased]: https://github.com/project-defiant/lppr-dag/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/project-defiant/lppr-dag/releases/tag/v0.1.0

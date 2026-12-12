"""LPPR-DAG: Bayesian programme-structured expression models.

The package is organised around the stages in ``docs/dag.md``:

- :mod:`lppr_dag.annotations` -- Reactome/GO ingestion and the sparse
  gene x term annotation matrix ``A``;
- :mod:`lppr_dag.prior` -- the spike-and-slab annotation prior on
  programme loadings and its enrichment readout.
"""

__version__ = "0.1.0"

__all__ = ["annotations", "prior"]

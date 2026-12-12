"""LPPR-DAG: Bayesian programme-structured expression models.

The package is organised around the stages in ``docs/dag.md``:

- :mod:`lppr_dag.annotations` -- Reactome/GO ingestion and the sparse
  gene x term annotation matrix ``A``;
- :mod:`lppr_dag.prior` -- the spike-and-slab annotation prior on
  programme loadings and its enrichment readout.

The Rust extension is optional. When it is built with ``maturin develop`` it
is exposed as :class:`BaselineModel`; otherwise the pure Python/NumPyro
reference implementation in :mod:`lppr_dag.reference` is still usable.
"""

try:  # pragma: no cover - depends on whether the extension was built
    from lppr_dag._core import BaselineModel as BaselineModel
    from lppr_dag._core import __version__ as __version__

    HAS_CORE = True
except ImportError:  # pragma: no cover
    BaselineModel = None
    __version__ = "0.1.0"
    HAS_CORE = False

__all__ = ["annotations", "prior", "BaselineModel", "HAS_CORE", "__version__"]

"""LPPR-DAG: full Bayesian model of programme-structured expression.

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

__all__ = ["BaselineModel", "HAS_CORE", "__version__"]

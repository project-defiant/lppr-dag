"""End-to-end validation: simulate programme loadings H and recover psi.

The generative model is the one in ``docs/dag.md``:

    log H[k, g] = phi_k + sum_a psi[k, a] A[g, a] + eps[k, g]

with a sparse, planted ``psi`` and pathway membership in ``A``.  The readout
only sees ``log H`` and ``A``; recovery means high posterior inclusion for the
planted pathways, intervals away from zero, and low inclusion for null terms.
"""

from __future__ import annotations

import numpy as np

from lppr_dag.prior import TermInfo, enrichment_readout


def _simulate(seed: int = 0) -> tuple[np.ndarray, np.ndarray, list[TermInfo], np.ndarray]:
    rng = np.random.default_rng(seed)
    n_genes, n_terms, term_size = 600, 12, 25
    A = np.zeros((n_genes, n_terms), dtype=bool)
    for a in range(n_terms):
        A[rng.choice(n_genes, size=term_size, replace=False), a] = True
    psi = np.zeros(n_terms)
    psi[2] = 1.5
    psi[7] = -1.2
    log_h = 0.2 + A @ psi + rng.normal(0.0, 0.35, size=n_genes)
    terms = [TermInfo(f"T{a}", f"term {a}", "go") for a in range(n_terms)]
    return np.exp(log_h), A, terms, psi


def test_simulated_loadings_recover_planted_pathways() -> None:
    H, A, terms, psi = _simulate(seed=4)

    result = enrichment_readout(
        np.log(H), A, terms, n_iter=2000, burn=1000, seed=13, slab_scale=1.0
    )
    by_id = result.by_id()

    for a in (2, 7):
        term = by_id[f"T{a}"]
        assert term.pip > 0.8
        assert term.lower <= psi[a] <= term.upper or abs(term.median - psi[a]) < 0.5
        assert term.enriched
    for a in (0, 1, 3, 4, 5, 6, 8, 9, 10, 11):
        assert by_id[f"T{a}"].pip < 0.2

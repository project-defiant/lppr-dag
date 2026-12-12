"""Tests for the spike-and-slab enrichment readout."""

from __future__ import annotations

import numpy as np
import pytest

from lppr_dag.prior import TermInfo, enrichment_readout


def _simulate(
    *,
    psi: dict[int, float],
    noise: float = 0.4,
    n_genes: int = 400,
    n_terms: int = 10,
    term_size: int = 30,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[TermInfo]]:
    rng = np.random.default_rng(seed)
    X = np.zeros((n_genes, n_terms), dtype=bool)
    for a in range(n_terms):
        X[rng.choice(n_genes, size=term_size, replace=False), a] = True
    coefficients = np.zeros(n_terms)
    for a, value in psi.items():
        coefficients[a] = value
    y = X @ coefficients + rng.normal(0.0, noise, size=n_genes)
    terms = [TermInfo(term_id=f"T{a}", name=f"term {a}", source="go") for a in range(n_terms)]
    return y, X, terms


def test_readout_recovers_planted_signal_with_interval() -> None:
    y, X, terms = _simulate(psi={1: 2.0}, seed=3)

    result = enrichment_readout(y, X, terms, n_iter=2000, burn=1000, seed=7, slab_scale=1.0)
    by_id = result.by_id()

    assert by_id["T1"].pip > 0.8
    assert abs(by_id["T1"].median - 2.0) < 0.5
    assert by_id["T1"].upper - by_id["T1"].lower < 1.0  # informative interval
    assert by_id["T0"].pip < 0.2
    assert by_id["T0"].lower <= 0.0 <= by_id["T0"].upper


def test_readout_is_deterministic_given_seed() -> None:
    y, X, terms = _simulate(psi={2: 1.5}, seed=1)

    first = enrichment_readout(y, X, terms, n_iter=800, burn=400, seed=11, slab_scale=1.0)
    second = enrichment_readout(y, X, terms, n_iter=800, burn=400, seed=11, slab_scale=1.0)

    assert [t.pip for t in first.terms] == [t.pip for t in second.terms]
    assert [t.median for t in first.terms] == [t.median for t in second.terms]


def test_guard_prevents_mitochondrial_confounding() -> None:
    rng = np.random.default_rng(5)
    n_genes = 500
    mito = np.zeros(n_genes, dtype=bool)
    mito[:80] = True
    X = np.zeros((n_genes, 7), dtype=bool)
    X[:, 0] = mito  # MITO guard
    X[:40, 1] = True  # OXPHOS 1, subset of MITO
    X[40:80, 2] = True  # OXPHOS 2, subset of MITO
    for a in range(3, 7):
        X[rng.choice(n_genes, size=20, replace=False), a] = True
    terms = [
        TermInfo("GO:MITO", "mitochondrion", "go"),
        TermInfo("GO:OX1", "oxidative phosphorylation 1", "go"),
        TermInfo("GO:OX2", "oxidative phosphorylation 2", "go"),
        *[TermInfo(f"GO:N{a}", f"null {a}", "go") for a in range(3, 7)],
    ]
    y = 3.0 * mito.astype(float) + rng.normal(0.0, 0.2, size=n_genes)
    guard = np.zeros(7, dtype=bool)
    guard[0] = True

    guarded = enrichment_readout(
        y, X, terms, guard_mask=guard, n_iter=2000, burn=1000, seed=2, slab_scale=1.0
    ).by_id()
    unguarded = enrichment_readout(
        y, X, terms, n_iter=2000, burn=1000, seed=2, slab_scale=1.0
    ).by_id()

    assert guarded["GO:OX1"].lower <= 0.0 <= guarded["GO:OX1"].upper
    assert guarded["GO:OX2"].lower <= 0.0 <= guarded["GO:OX2"].upper
    assert guarded["GO:OX1"].pip < 0.5
    assert guarded["GO:OX2"].pip < 0.5
    assert any(unguarded[t].pip > 0.8 for t in ("GO:OX1", "GO:OX2"))


def test_guard_terms_are_reported_separately() -> None:
    y, X, terms = _simulate(psi={0: 2.0}, seed=2)
    guard = np.zeros(X.shape[1], dtype=bool)
    guard[0] = True

    result = enrichment_readout(
        y, X, terms, guard_mask=guard, n_iter=800, burn=400, seed=1, slab_scale=1.0
    )

    assert "T0" not in result.by_id()
    assert result.guard_terms[0].term_id == "T0"
    assert result.guard_terms[0].median > 1.0


def test_readout_validates_inputs() -> None:
    y, X, terms = _simulate(psi={0: 1.0}, seed=0)

    with pytest.raises(ValueError, match="length"):
        enrichment_readout(y[:-1], X, terms)
    with pytest.raises(ValueError, match="guard_mask"):
        enrichment_readout(y, X, terms, guard_mask=np.zeros(X.shape[1] - 1, dtype=bool))
    with pytest.raises(ValueError, match="pi"):
        enrichment_readout(y, X, terms, pi=0.0)
    with pytest.raises(ValueError, match="terms"):
        enrichment_readout(y, X, terms[:-1])

"""Planted-data generator and recovery metrics shared by the E2 experiments.

Every experiment uses the same synthetic panel family so the numbers are
comparable across hypotheses: a sparse block-structured loading matrix, usage
driven by cell type, two donors and negative-binomial counts drawn from the
model's own likelihood. Nothing here touches the real data sets; they stay
out of git and are not needed for structural questions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

PHI = 30.0


@dataclass(frozen=True)
class Planted:
    """One synthetic panel with its truth."""

    counts: np.ndarray  # n x g
    size_factors: np.ndarray  # n
    donor: np.ndarray  # n
    cell_type: np.ndarray  # n
    n_cell_type: int
    h0: np.ndarray  # k x g, columns sum to one
    u: np.ndarray  # n x k, rows sum to one
    gamma: np.ndarray  # k x t, double-centred
    mu0: np.ndarray  # k, zero-sum
    phi: float
    annotation: np.ndarray | None = None  # g x a
    psi: np.ndarray | None = None  # k x a

    @property
    def n(self) -> int:
        return self.counts.shape[0]

    @property
    def g(self) -> int:
        return self.counts.shape[1]

    @property
    def k(self) -> int:
        return self.h0.shape[0]

    @property
    def t(self) -> int:
        return self.n_cell_type


def double_centre(values: np.ndarray) -> np.ndarray:
    """Remove row and column means (the identifiable gamma interaction)."""
    values = np.asarray(values, dtype=float)
    return (
        values
        - values.mean(axis=1, keepdims=True)
        - values.mean(axis=0, keepdims=True)
        + values.mean()
    )


def softmax(values: np.ndarray, axis: int) -> np.ndarray:
    shifted = values - values.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def _panel_from_h0(
    h0: np.ndarray,
    rng: np.random.Generator,
    *,
    n_cells: int,
    n_types: int,
    n_donors: int,
    alpha0: float,
    gamma_scale: float,
    phi: float,
    annotation: np.ndarray | None = None,
    psi: np.ndarray | None = None,
) -> Planted:
    """Draw usage and counts around a planted loading matrix."""
    k, n_genes = h0.shape
    gamma = rng.normal(0.0, gamma_scale, (k, n_types))
    gamma = double_centre(gamma)
    mu0 = rng.normal(0.0, 0.5, k)
    mu0 -= mu0.mean()

    cell_type = rng.integers(0, n_types, n_cells)
    donor = rng.integers(0, n_donors, n_cells)
    v = mu0[None, :] + gamma[:, cell_type].T
    m0 = softmax(v, axis=1)
    u = np.stack([rng.dirichlet(alpha0 * row) for row in m0])

    size_factors = rng.lognormal(mean=np.log(400.0), sigma=0.3, size=n_cells)
    mean = size_factors[:, None] * (u @ h0)
    counts = rng.negative_binomial(phi, phi / (phi + mean)).astype(float)
    return Planted(
        counts=counts,
        size_factors=size_factors,
        donor=donor,
        cell_type=cell_type,
        n_cell_type=n_types,
        h0=h0,
        u=u,
        gamma=gamma,
        mu0=mu0,
        phi=phi,
        annotation=annotation,
        psi=psi,
    )


def planted_panel(
    seed: int = 0,
    *,
    k: int = 6,
    n_cells: int = 48,
    n_genes: int = 30,
    n_types: int = 3,
    n_donors: int = 2,
    dominant: float = 0.7,
    alpha0: float = 8.0,
    gamma_scale: float = 1.5,
    phi: float = PHI,
) -> Planted:
    """Draw one planted panel.

    Each gene is owned by one programme: its loading is ``dominant`` on that
    programme and the remaining mass is shared by the others, so the truth is
    concentrated without being exactly zero. Usage is drawn from the model's
    Dirichlet prior around a cell-type-driven mean, and counts come from the
    negative binomial with the planted dispersion.
    """
    rng = np.random.default_rng(seed)
    owner = np.arange(n_genes) % k
    h0 = np.full((k, n_genes), (1.0 - dominant) / max(k - 1, 1))
    for gene in range(n_genes):
        h0[owner[gene], gene] = dominant
    h0 /= h0.sum(axis=0, keepdims=True)
    return _panel_from_h0(
        h0,
        rng,
        n_cells=n_cells,
        n_types=n_types,
        n_donors=n_donors,
        alpha0=alpha0,
        gamma_scale=gamma_scale,
        phi=phi,
    )


def annotation_panel(
    seed: int = 0,
    *,
    k: int = 6,
    n_cells: int = 48,
    n_genes: int = 30,
    n_types: int = 3,
    n_donors: int = 2,
    n_terms: int = 10,
    alpha0: float = 8.0,
    gamma_scale: float = 1.5,
    phi: float = PHI,
) -> tuple[Planted, np.ndarray, np.ndarray]:
    """Draw a panel whose loadings really come from a sparse annotation prior.

    Returns ``(panel, A, psi_true)``. ``A`` is ``n_genes x n_terms`` binary,
    every gene belongs to one to three terms, and each programme loads on two
    terms with weights of opposite sign, so the annotation is informative and
    a shuffled control has nothing to find.
    """
    rng = np.random.default_rng(seed)
    annotation = np.zeros((n_genes, n_terms))
    for gene in range(n_genes):
        n_in = rng.integers(1, 4)
        terms = rng.choice(n_terms, size=n_in, replace=False)
        annotation[gene, terms] = 1.0

    psi = np.zeros((k, n_terms))
    for prog in range(k):
        first = (2 * prog) % n_terms
        second = (2 * prog + 1) % n_terms
        psi[prog, first] = rng.uniform(0.8, 1.5)
        psi[prog, second] = -rng.uniform(0.5, 1.0)

    phi0 = rng.normal(0.0, 0.3, k)
    phi0 -= phi0.mean()
    eps = rng.normal(0.0, 0.1, (k, n_genes))
    eps -= eps.mean(axis=0, keepdims=True)
    eta = phi0[:, None] + psi @ annotation.T + eps
    h0 = softmax(eta, axis=0)
    panel = _panel_from_h0(
        h0,
        rng,
        n_cells=n_cells,
        n_types=n_types,
        n_donors=n_donors,
        alpha0=alpha0,
        gamma_scale=gamma_scale,
        phi=phi,
        annotation=annotation,
        psi=psi,
    )
    return panel, annotation, psi


def match_rows(posterior: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign posterior rows to truth rows by maximum cosine similarity.

    Returns ``(order, scores)`` where ``order[i]`` is the truth row matched
    to posterior row ``i`` (``-1`` when there are more posterior than truth
    rows) and ``scores`` are the cosines of the matched pairs.
    """
    posterior = np.asarray(posterior, dtype=float)
    truth = np.asarray(truth, dtype=float)

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        return 0.0 if denominator == 0 else float(a @ b / denominator)

    cost = np.array([[cos(p, t) for t in truth] for p in posterior])
    rows, cols = linear_sum_assignment(-cost)
    order = -np.ones(posterior.shape[0], dtype=int)
    order[rows] = cols
    return order, cost[rows, cols]


def h0_cosine(posterior: np.ndarray, truth: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean matched row cosine of the loading matrix."""
    order, scores = match_rows(posterior, truth)
    return float(np.mean(scores)), order


def support_f1(
    posterior: np.ndarray, truth: np.ndarray, threshold: float = 0.05
) -> dict[str, float]:
    """Entry-level support F1 after matching programmes."""
    order, _ = match_rows(posterior, truth)
    matched = order >= 0
    post = posterior[matched]
    true = truth[order[matched]]
    true_support = true > 1.0 / truth.shape[0]
    post_support = post > threshold
    tp = int(np.sum(true_support & post_support))
    fp = int(np.sum(~true_support & post_support))
    fn = int(np.sum(true_support & ~post_support))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "n_false_positive": fp,
    }


def gamma_cosine(
    posterior: np.ndarray, truth: np.ndarray, order: np.ndarray
) -> float:
    """Cosine of the double-centred gamma contrasts under the H0 matching."""
    post = double_centre(posterior[order])
    true = double_centre(truth)
    denominator = np.linalg.norm(post) * np.linalg.norm(true)
    return 0.0 if denominator == 0 else float((post * true).sum() / denominator)


def draws_matrix(run: dict, key: str, shape: tuple[int, ...]) -> np.ndarray:
    """Reshape a flat draw matrix from the extension into ``shape``."""
    return np.asarray(run[key]).reshape((run["h0"].shape[0],) + shape)


def posterior_mean_h0(run: dict, k: int, g: int) -> np.ndarray:
    draws = np.asarray(run["h0"]).reshape(-1, k, g)
    return draws.mean(axis=0)

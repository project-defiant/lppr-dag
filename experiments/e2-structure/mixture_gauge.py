"""H4 companion: the mixture when the number of cell types is wrong.

The latent mixture is only identified up to a permutation, and an
over-specified number of components can split one true type or add a
degenerate one. This script re-fits the same planted usage for
``t = 1, 2, 3, 4, 5, 8`` (the truth is 3) and records ARI, how many
components are actually used, the ELBO and the matched gamma cosine. It is
purely EM, no sampler, so it is cheap enough to record every setting.

Usage:
    uv run python experiments/e2-structure/mixture_gauge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import planted as P  # noqa: E402
from lppr_dag.latent import adjusted_rand_index, fit_mixture, match_gamma  # noqa: E402


def gamma_cosine(posterior: np.ndarray, truth: np.ndarray) -> float:
    matched, true = match_gamma(posterior, truth)
    denominator = np.linalg.norm(matched) * np.linalg.norm(true)
    return 0.0 if denominator == 0 else float((matched * true).sum() / denominator)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    panel = P.planted_panel(seed=17, k=6, n_cells=60, n_genes=30, n_types=3, alpha0=8.0)
    truth = panel.gamma.T
    rows = []
    for n_types in [1, 2, 3, 4, 5, 8]:
        fit = fit_mixture(
            panel.u, n_types, alpha0=8.0, restarts=5, seed=0, max_iter=200
        )
        rows.append(
            {
                "n_types": n_types,
                "ari": adjusted_rand_index(fit.labels, panel.cell_type),
                "components_used": int(np.unique(fit.labels).size),
                "elbo": fit.elbo,
                "gamma_cosine": gamma_cosine(fit.gamma, truth),
                "n_iter": fit.n_iter,
                "converged": fit.converged,
            }
        )
        print(rows[-1], flush=True)

    path = args.out
    results = json.loads(path.read_text()) if path.exists() else {}
    results["h4_gauge"] = {"planted_types": 3, "rows": rows}
    path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

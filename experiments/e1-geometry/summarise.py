"""Render the E1 results as the Markdown tables of ``report.md``.

Usage:
    uv run python experiments/e1-geometry/summarise.py [results.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def block(entry: dict, name: str) -> dict | None:
    for item in entry.get("blocks", []):
        if item["block"] == name:
            return item
    return None


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def convergence_table(results: dict) -> str:
    rows = [
        "| config | divergences (4 chains) | H0 R-hat med/max | H0 ESS med/min | "
        "gamma R-hat med/max | gamma ESS med/min | phi/prog R-hat max | phi/prog ESS min | PPC rejected |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, config in results["configs"].items():
        real = config.get("real")
        if not real:
            continue
        h0 = block(real, "H0")
        gamma = block(real, "gamma")
        phi = block(real, "phi")
        prog = block(real, "phi_programme")
        prog_rhat = max(phi["rhat_max"], prog["rhat_max"] if prog else 0.0)
        prog_ess = min(phi["ess_min"], prog["ess_min"] if prog else float("inf"))
        rows.append(
            "| {name} | {div} | {h0r} | {h0e} | {gr} | {ge} | {pr} | {pe} | {ppc}/{ppc_n} |".format(
                name=name,
                div=", ".join(str(d) for d in real["divergences"]),
                h0r=f"{fmt(h0['rhat_median'], 3)}/{fmt(h0['rhat_max'], 3)}",
                h0e=f"{h0['ess_median']:.0f}/{h0['ess_min']:.0f}",
                gr=f"{fmt(gamma['rhat_median'], 3)}/{fmt(gamma['rhat_max'], 3)}",
                ge=f"{gamma['ess_median']:.0f}/{gamma['ess_min']:.0f}",
                pr=fmt(prog_rhat, 3),
                pe=f"{prog_ess:.0f}",
                ppc=real["ppc"]["n_rejected"],
                ppc_n=real["ppc"]["n_checks"],
            )
        )
    return "\n".join(rows)


def ppc_table(results: dict) -> str:
    rows = [
        "| config | mean rej. | variance rej. | zero-fraction rej. | median p |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, config in results["configs"].items():
        real = config.get("real")
        if not real:
            continue
        stats = real["ppc"]["by_statistic"]
        rows.append(
            "| {name} | {m} | {v} | {z} | {p} |".format(
                name=name,
                m=stats["mean"]["n_rejected"],
                v=stats["variance"]["n_rejected"],
                z=stats["zero_fraction"]["n_rejected"],
                p=fmt(real["ppc"]["median_p"]),
            )
        )
    return "\n".join(rows)


def recovery_table(results: dict) -> str:
    rows = [
        "| config | H0 cosine | gamma contrast cosine | divergences (2 chains) |",
        "| --- | --- | --- | --- |",
    ]
    for name, config in results["configs"].items():
        fake = config.get("fake")
        if not fake:
            continue
        rec = fake["recovery"]
        rows.append(
            f"| {name} | {fmt(rec['h0_cosine'], 3)} | "
            f"{fmt(rec['gamma_contrast_cosine'], 3)} | "
            f"{', '.join(str(d) for d in fake['divergences'])} |"
        )
    return "\n".join(rows)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results.json"
    results = json.loads(path.read_text())
    print("## Convergence on the Kang panel\n")
    print(convergence_table(results))
    print("\n## Posterior predictive checks\n")
    print(ppc_table(results))
    print("\n## Recovery of the planted truth\n")
    print(recovery_table(results))


if __name__ == "__main__":
    main()

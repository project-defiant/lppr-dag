#!/usr/bin/env python3
"""Generate the main-text figures from ``manuscript/results/*.json``.

The script reads the adapted results files (written by ``adapt_results.py``;
``results/`` is git-ignored), selects the records behind each figure and draws
a vector PDF into ``manuscript/figures/``.  It uses only the Python standard
library: the PDFs are written directly, with the base-14 Helvetica fonts, so
no plotting package or TeX installation is needed.

Every number in a figure is a record from the results JSON; nothing is
computed beyond the selection of a record and the axis scaling.  A missing
record is an error, not a silently empty panel: the figure is not written and
the script exits non-zero.

Figures
-------
figure_link_diagnostics.pdf   E1 H1: divergences, R-hat max and ESS min,
                              softmax vs softplus link (Kang panel)
figure_k_selection.pdf        E2 H2: PSIS-LOO ELPD over the k grid
figure_mask_recovery.pdf      E2 H1: H0 cosine of the dense, masked and
                              over-specified fits, with the mask fraction
figure_loo_joint_sequential.pdf  E3 H1: exact-LOO difference, joint vs
                              sequential NMF

Usage::

    python3 manuscript/scripts/make_figures.py
    python3 manuscript/scripts/make_figures.py --results manuscript/results \\
        --out manuscript/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# ----------------------------------------------------------------
# A minimal single-page PDF canvas
# ----------------------------------------------------------------


class Pdf:
    """One-page vector PDF with text, lines and filled rectangles."""

    def __init__(self, width: float, height: float):
        self.width = width
        self.height = height
        self.operations: list[str] = []

    # -- primitives -------------------------------------------------
    def text(self, x: float, y: float, value: str, size: float = 8.0,
             bold: bool = False, anchor: str = "start",
             gray: float = 0.0) -> None:
        width = _text_width(value, size, bold)
        if anchor == "middle":
            x -= width / 2
        elif anchor == "end":
            x -= width
        font = "F2" if bold else "F1"
        self.operations.append(
            f"BT /{font} {size:.2f} Tf {gray:.3f} g "
            f"{x:.2f} {y:.2f} Td ({_escape(value)}) Tj ET")

    def line(self, x0: float, y0: float, x1: float, y1: float,
             width: float = 0.6, gray: float = 0.0) -> None:
        self.operations.append(
            f"{width:.2f} w {gray:.3f} G {x0:.2f} {y0:.2f} m "
            f"{x1:.2f} {y1:.2f} l S")

    def rect(self, x: float, y: float, width: float, height: float,
             fill: tuple[float, float, float] | None = None,
             stroke_gray: float | None = None,
             stroke_width: float = 0.5) -> None:
        if fill is not None:
            self.operations.append(
                f"{fill[0]:.3f} {fill[1]:.3f} {fill[2]:.3f} rg "
                f"{x:.2f} {y:.2f} {width:.2f} {height:.2f} re f")
        if stroke_gray is not None:
            self.operations.append(
                f"{stroke_width:.2f} w {stroke_gray:.3f} G "
                f"{x:.2f} {y:.2f} {width:.2f} {height:.2f} re S")

    # -- output -----------------------------------------------------
    def to_bytes(self) -> bytes:
        content = "\n".join(self.operations).encode("latin-1")
        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.width:.0f} "
             f"{self.height:.0f}] /Resources << /Font << /F1 5 0 R /F2 6 0 R "
             f">> >> /Contents 4 0 R >>").encode("latin-1"),
            (f"<< /Length {len(content)} >>\nstream\n").encode("latin-1")
            + content + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
        ]
        output = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for number, body in enumerate(objects, start=1):
            offsets.append(len(output))
            output += f"{number} 0 obj\n".encode("latin-1")
            output += body + b"\nendobj\n"
        xref = len(output)
        output += f"xref\n0 {len(objects) + 1}\n".encode("latin-1")
        output += b"0000000000 65535 f \n"
        for offset in offsets[1:]:
            output += f"{offset:010d} 00000 n \n".encode("latin-1")
        output += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                   f"startxref\n{xref}\n%%EOF\n").encode("latin-1")
        return bytes(output)


def _escape(value: str) -> str:
    return value.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _text_width(value: str, size: float, bold: bool) -> float:
    """Approximate Helvetica advance width, good enough for anchoring."""
    factor = 0.56 if bold else 0.52
    return len(value) * size * factor


# ----------------------------------------------------------------
# Charts
# ----------------------------------------------------------------


class Panel:
    """A rectangular plotting area with a linear y axis."""

    def __init__(self, pdf: Pdf, left: float, bottom: float,
                 width: float, height: float, ymin: float, ymax: float):
        self.pdf = pdf
        self.left = left
        self.bottom = bottom
        self.width = width
        self.height = height
        self.ymin = ymin
        self.ymax = ymax
        if ymax <= ymin:
            raise ValueError("ymax must exceed ymin")

    def y(self, value: float) -> float:
        return self.bottom + (value - self.ymin) / (self.ymax - self.ymin) * self.height

    def axes(self, ticks: list[float], ylabel: str = "",
             yformat: str = "{:.0f}") -> None:
        self.pdf.line(self.left, self.bottom, self.left,
                      self.bottom + self.height, gray=0.2)
        self.pdf.line(self.left, self.bottom,
                      self.left + self.width, self.bottom, gray=0.2)
        for tick in ticks:
            y = self.y(tick)
            self.pdf.line(self.left - 3, y, self.left, y, gray=0.2)
            self.pdf.text(self.left - 5, y - 2.5, yformat.format(tick),
                          size=7, anchor="end", gray=0.25)
        if ylabel:
            self.pdf.text(self.left - 4, self.bottom + self.height + 8,
                          ylabel, size=7, gray=0.25)

    def bar(self, center: float, width: float, value: float,
            fill: tuple[float, float, float], label: str | None = None,
            label_size: float = 6.5) -> None:
        top = self.y(value)
        base = self.y(max(self.ymin, 0.0)) if self.ymin <= 0 <= self.ymax else self.bottom
        y0, y1 = min(base, top), max(base, top)
        self.pdf.rect(center - width / 2, y0, width, y1 - y0, fill=fill)
        if label is not None:
            self.pdf.text(center, max(top, base) + 2.5, label,
                          size=label_size, anchor="middle", gray=0.15)


def _category_x(panel: Panel, index: int, count: int) -> float:
    return panel.left + (index + 0.5) / count * panel.width


def _category_width(panel: Panel, count: int, fraction: float = 0.7) -> float:
    return panel.width / count * fraction


def _figure_title(pdf: Pdf, title: str) -> None:
    pdf.text(pdf.width / 2, pdf.height - 22, title, size=10, bold=True,
             anchor="middle")


def _save(pdf: Pdf, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pdf.to_bytes())


# ----------------------------------------------------------------
# Result selection
# ----------------------------------------------------------------


def load_results(results_dir: Path) -> dict[str, list[dict]]:
    files = sorted(results_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(
            f"no results JSON in {results_dir}; run 'make -C manuscript tables' first")
    loaded: dict[str, list[dict]] = {}
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        loaded[path.stem] = document["records"]
    return loaded


def find(records: list[dict], hypothesis: str, metric: str,
         **config: object) -> dict:
    """One record matching hypothesis, metric and config keys exactly."""
    matches = []
    for record in records:
        if record.get("hypothesis") != hypothesis or record.get("metric") != metric:
            continue
        record_config = record.get("config") or {}
        if all(record_config.get(key) == value for key, value in config.items()):
            matches.append(record)
    if len(matches) != 1:
        raise LookupError(
            f"expected one record for {hypothesis}/{metric}/{config}, "
            f"found {len(matches)}")
    return matches[0]


def value(records: list[dict], hypothesis: str, metric: str,
          **config: object) -> float:
    return float(find(records, hypothesis, metric, **config)["value"])


# ----------------------------------------------------------------
# Figures
# ----------------------------------------------------------------

GREY = (0.62, 0.62, 0.62)
ORANGE = (0.80, 0.40, 0.10)
BLUE = (0.16, 0.38, 0.60)
RED = (0.70, 0.16, 0.16)


def figure_link_diagnostics(e1: list[dict], path: Path) -> None:
    """E1 H1: diagnostics of the softmax baseline vs the softplus link."""
    metrics = [
        ("divergences_total", "Divergences", "{:.0f}"),
        ("rhat_max", "R-hat max", "{:.2f}"),
        ("ess_min", "ESS min", "{:.1f}"),
    ]
    pdf = Pdf(420, 220)
    _figure_title(pdf, "E1 H1 - baseline softmax vs softplus link (Kang panel)")
    panel_width, gap, left = 105.0, 30.0, 55.0
    for index, (metric, title, yformat) in enumerate(metrics):
        values = [
            value(e1, "H1", metric, dataset="real", config="baseline"),
            value(e1, "H1", metric, dataset="real", config="h1-softplus"),
        ]
        top = max(values) * 1.25 or 1.0
        panel = Panel(pdf, left + index * (panel_width + gap), 45,
                      panel_width, 110, 0.0, top)
        panel.axes(ticks=[0, top / 2, top], yformat=yformat)
        pdf.text(panel.left + panel.width / 2, 165, title, size=8,
                 bold=True, anchor="middle")
        for bar_index, (label, fill) in enumerate(
                (("softmax", GREY), ("softplus", ORANGE))):
            x = _category_x(panel, bar_index, 2)
            panel.bar(x, _category_width(panel, 2), values[bar_index], fill,
                      label=yformat.format(values[bar_index]))
            pdf.text(x, 32, label, size=7, anchor="middle", gray=0.25)
    _save(pdf, path)


def figure_k_selection(e2: list[dict], path: Path) -> None:
    """E2 H2: mean PSIS-LOO ELPD over the k grid."""
    ks = [4, 6, 8, 10]
    values = [value(e2, "H2", "elpd_loo_mean", k=k) for k in ks]
    best = int(find(e2, "H2", "best_loo_k")["value"])
    bottom = min(values) - 100
    top = max(values) + 100
    pdf = Pdf(330, 240)
    _figure_title(pdf, "E2 H2 - programme number k selected by PSIS-LOO")
    panel = Panel(pdf, 55, 45, 240, 140, bottom, top)
    panel.axes(ticks=[bottom, (bottom + top) / 2, top], ylabel="mean ELPD",
               yformat="{:.0f}")
    for index, (k, elpd) in enumerate(zip(ks, values)):
        x = _category_x(panel, index, len(ks))
        fill = ORANGE if k == best else GREY
        panel.bar(x, _category_width(panel, len(ks)), elpd, fill,
                  label=f"{elpd:.1f}")
        pdf.text(x, 32, f"k = {k}", size=7.5, anchor="middle", gray=0.25)
    pdf.text(panel.left + panel.width / 2, 18,
             f"planted k = 6; best LOO k = {best}", size=7,
             anchor="middle", gray=0.35)
    _save(pdf, path)


def figure_mask_recovery(e2: list[dict], path: Path) -> None:
    """E2 H1: H0 recovery of the dense, masked and k = 10 fits."""
    fits = [
        ("dense, s0", value(e2, "H1", "h0_cosine", variant="dense", seed=0),
         None, GREY),
        ("dense, s1", value(e2, "H1", "h0_cosine", variant="dense", seed=1),
         None, GREY),
        ("masked, s0", value(e2, "H1", "h0_cosine", variant="masked", seed=0),
         value(e2, "H1", "mask_fraction", variant="masked", seed=0), BLUE),
        ("masked, s1", value(e2, "H1", "h0_cosine", variant="masked", seed=1),
         value(e2, "H1", "mask_fraction", variant="masked", seed=1), BLUE),
        ("k = 10", value(e2, "H1", "h0_cosine", variant="overspecified",
                         seed=0),
         value(e2, "H1", "mask_fraction", variant="overspecified", seed=0), RED),
    ]
    pdf = Pdf(330, 240)
    _figure_title(pdf, "E2 H1 - H0 recovery with a hard spike-and-slab mask")
    panel = Panel(pdf, 55, 60, 240, 125, 0.0, 1.05)
    panel.axes(ticks=[0, 0.25, 0.5, 0.75, 1.0], ylabel="H0 cosine",
               yformat="{:.2f}")
    for index, (label, cosine, mask, fill) in enumerate(fits):
        x = _category_x(panel, index, len(fits))
        panel.bar(x, _category_width(panel, len(fits)), cosine, fill,
                  label=f"{cosine:.3f}")
        pdf.text(x, 32, label, size=7, anchor="middle", gray=0.25)
        if mask is not None:
            pdf.text(x, 21, f"mask {mask:.3f}", size=6.5, anchor="middle",
                     gray=0.45)
    _save(pdf, path)


def figure_loo_joint_sequential(e3: list[dict], path: Path) -> None:
    """E3 H1: profiled predictive LOO difference, joint over sequential NMF."""
    difference = value(e3, "H1", "loo_difference_mean")
    wins_record = find(e3, "H1", "loo_joint_wins")
    wins = int(wins_record["value"])
    config = wins_record.get("config") or {}
    folds = int(config["treated"]) * len(config["seeds"])
    pdf = Pdf(300, 220)
    _figure_title(pdf, "E3 H1 - profiled predictive LOO, joint vs sequential NMF")
    panel = Panel(pdf, 55, 55, 190, 120, 0.0, difference * 1.3)
    panel.axes(ticks=[0, difference / 2, difference], ylabel="nats",
               yformat="{:.0f}")
    x = _category_x(panel, 0, 1)
    panel.bar(x, _category_width(panel, 1, fraction=0.42), difference, ORANGE,
              label=f"+{difference:.0f}")
    pdf.text(x, 32, "joint - sequential", size=7.5, anchor="middle",
             gray=0.25)
    pdf.text(panel.left + panel.width / 2, 18,
             f"joint wins {wins} of {folds} held-out folds", size=7,
             anchor="middle", gray=0.35)
    _save(pdf, path)


FIGURES = {
    "figure_link_diagnostics.pdf": ("e1-geometry", figure_link_diagnostics),
    "figure_k_selection.pdf": ("e2-structure", figure_k_selection),
    "figure_mask_recovery.pdf": ("e2-structure", figure_mask_recovery),
    "figure_loo_joint_sequential.pdf": ("e3-novel", figure_loo_joint_sequential),
}


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=root / "results",
                        help="adapted results directory (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=root / "figures",
                        help="figure output directory (default: %(default)s)")
    args = parser.parse_args(argv)

    try:
        results = load_results(args.results)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    written = []
    for name, (experiment, draw) in FIGURES.items():
        if experiment not in results:
            print(f"error: {experiment} has no results file", file=sys.stderr)
            return 1
        try:
            draw(results[experiment], args.out / name)
        except LookupError as error:
            print(f"error: {name}: {error}", file=sys.stderr)
            return 1
        written.append(args.out / name)

    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

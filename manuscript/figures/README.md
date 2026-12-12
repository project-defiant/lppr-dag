# Figures

The main-text figures are generated from the adapted experiment results by
`manuscript/scripts/make_figures.py`, which reads `manuscript/results/*.json`
and writes one vector PDF per figure:

| File | Experiment | Content |
| --- | --- | --- |
| `figure_link_diagnostics.pdf` | E1 H1 | divergences, R-hat max and ESS min, softmax vs softplus link |
| `figure_k_selection.pdf` | E2 H2 | mean PSIS-LOO ELPD over the `k` grid |
| `figure_mask_recovery.pdf` | E2 H1 | H0 cosine of dense, masked and over-specified fits |
| `figure_loo_joint_sequential.pdf` | E3 H1 | exact-LOO difference, joint vs sequential NMF |

Regenerate them with:

```bash
make -C manuscript figures   # adapt the experiment JSON, then draw the PDFs
```

The PDFs are committed so the manuscript builds from a checkout that has no
experiment worktrees, exactly like the generated tables and reports. The
script uses only the Python standard library (it writes the PDFs directly
with the base-14 Helvetica fonts), so no plotting package is needed. Every
number in a figure is a record of `results.json`; a missing record makes the
script exit non-zero instead of drawing an empty panel.

## Naming convention

| Pattern | Use |
| --- | --- |
| `figure_<n>.pdf` | Main figure `n` (`figure_1.pdf`, `figure_2.pdf`, ...) |
| `extended_figure_<n>.pdf` | Extended Data figure `n` |
| `figure_s<n>.pdf` | Supplementary figure `n` |

Every figure is a single vector PDF (`.pdf`) unless a raster format is
unavoidable, in which case use `.png` at 300 dpi or more. One file per
figure, no version suffixes (`_v2`, `_final`): git history is the version
record.

## Referencing

From a section:

```latex
\includegraphics[width=\textwidth]{figures/figure_1}
```

The matching caption is written explicitly in the style of the template:

```latex
\textbf{Figure 1 | Title.} Description.
```

A figure that does not exist yet is written as

```latex
\pendingfigure{what the figure will show}
```

which renders a visibly marked box and still compiles.

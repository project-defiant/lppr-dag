# Control-cell data

The baseline programme model is fitted on control cells only. Raw inputs are
read-only and never committed; `data/` is git-ignored (`.gitignore`). The
download is `scripts/fetch_controls.sh`, the pinned hashes are in
`config/control-checksums.sha256`, the extraction is
`scripts/prepare_controls.py` (which verifies every input against the
manifest before use) and its record `data/processed/controls.json` pins every
input and output hash.

Raw files land under `$LPPR_DATA_RAW` (default `data/raw`): `kang/` for the
Kang PBMC files and `sciplex/` for the sci-Plex h5ad.

## Frozen gene order

`config/gene_order_k562_gwps.tsv` (8,248 Ensembl ids, K562 GWPS order),
SHA-256 `82657f1c81752cfbe55dd5bf6998130c6b721476c03f59e83235c93407f49a4c`.
It is the frozen order of the LPPR projection convention
(`config/projection.yaml`, version 1, frozen 2026-12-10), copied read-only
from the LPPR repository (`main`) and committed here because it is
configuration, not data. Both control matrices are mapped onto it by Ensembl
id; genes of a source that are absent from the order are dropped and frozen
genes without a source are zero columns (counts recorded in the JSON).

## Kang 2018 PBMC (small data set)

Source: GEO GSE96583 (Kang et al., *Nat. Biotechnol.* 2018), public GEO
accession (no explicit licence; NCBI data-usage policy applies). Raw files
(git-ignored `data/raw/kang/`, fetched by `scripts/fetch_controls.sh` from
`https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl`):

| File | SHA-256 |
| --- | --- |
| `GSE96583_RAW.tar` | `e5d41a3248a813f99d68fd5c9eb9773de7f46a83680a67f4a02d683b8955fe80` |
| `GSE96583_genes.txt.gz` | `2311e9339507fc4f4cbaef99df62093251e48e1b6980d1860eaafc58591bec81` |
| `GSE96583_batch2.total.tsne.df.tsv.gz` | `1d57e72e92ca8695250e88cc0f1c3fa8c0be1175d974f8b427c58f1274dc6c09` |
| `GSE96583_batch1.total.tsne.df.tsv.gz` | `adfa8a71afc155682185f7cfd5906374b83379ff897404fc21e662437c8f7ea8` |
| `filelist.txt` | `a2c580e6f7e929654f3118ad036db545e35dd7666153fa37ecd842226d27dc27` |

Selection:

- the untreated 10x pool `GSM2560248_2.1.mtx.gz` from `GSE96583_RAW.tar`;
- demuxlet singlets only (`multiplets == "singlet"`);
- at least 500 UMI counts and 250 detected genes per cell;
- donor = demuxlet `ind`, cell type = annotated `cell`;
- one 10x library, so no batch contrast is stored (`n_batch = 0`).

Result: `data/processed/kang_controls.npz`, 12,248 cells x 8,248 genes
(sparse CSR), 8 donors, 8 cell types, SHA-256
`a03b7892d810fa95ab382216e2c60972d97d687473ac1ab583a5d4dc05874147`.

## K562 sci-Plex controls

Input: the sci-Plex h5ad `SrivatsanTrapnell2020_sciplex3.h5ad` (read-only,
outside this repository; `scripts/fetch_controls.sh` downloads it to
`data/raw/sciplex/`). It is the scPerturb harmonisation of GEO GSE139944,
distributed on Zenodo record 13350497 (DOI `10.5281/zenodo.13350497`,
CC-BY-4.0) at
`https://zenodo.org/records/13350497/files/SrivatsanTrapnell2020_sciplex3.h5ad?download=1`,
SHA-256 `603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a`.
It is read column-wise with `h5py`, so only the selected cells are
materialised.

Selection:

- `cell_line == "K562"` and `perturbation == "control"` (non-targeting);
- at least 500 UMI counts and 250 detected genes per cell (3,921 of 3,935);
- donor = the K562 cell line (one level);
- batch = plate, 16 levels stored as 15 centred contrasts (last plate
  dropped; the centred one-hot columns sum to zero, so one column is
  redundant otherwise).

Result: `data/processed/k562_controls.npz`, 3,921 cells x 8,248 genes
(sparse CSR), SHA-256
`318854fefbfb0a18ce1ec0b71dc9178e31a89611b264b693e3910915e1fa1b54`.

The K562 GWPS pseudobulk h5ad used by the LPPR repo is **not** used here:
its `X` is normalised and contains negative values, so it cannot feed a count
likelihood.

## Stored arrays

Each `*_controls.npz` holds:

| Key | Meaning |
| --- | --- |
| `counts_data`, `counts_indices`, `counts_indptr`, `counts_shape` | CSR count matrix, cells x frozen genes |
| `size_factors` | library size (total UMI) per cell, the negative-binomial offset |
| `donor` | integer donor label |
| `cell_type` | integer cell-type label |
| `batch` | centred batch design (cells x contrasts) |
| `cell_type_levels`, `donor_levels` | label names |

`lppr_dag.data.load_controls` reads the files and
`lppr_dag.data.select_panel` selects the most variable genes and a
stratified cell subset for the dense model panel.

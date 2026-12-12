"""Tahoe-100M chemical-perturbation preparation and power assessment.

Tahoe-100M (Hugging Face ``tahoebio/Tahoe-100M``, CC0-1.0) is a mixed-cell
spheroid screen: each well of a 96-well plate receives one compound at one
dose, and the well contains cells from tens of cancer cell lines. The well is
the unit of treatment - a cell is never a replicate - and cell-line identity
is a per-cell readout, so the pseudobulk unit is (well, cell line).

The expression parquet stores sparse raw counts per cell: parallel ``genes``
(token ids) and ``expressions`` lists whose first entry is a CLS marker to
drop. Token ids map to Ensembl ids through ``gene_metadata``; genes are
intersected with the frozen K562 basis gene order and projected with the same
two-block NNLS convention as the sci-Plex preparation.

Ported from the LPPR proof-of-concept repository (``src/lppr/tahoe.py`` on
``feat/tahoe-prep``, merged to its main), extended to aggregate several plates
of shards and to pool control wells across plates.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "ACCESSION",
    "LICENCE",
    "REPLICATE_UNIT",
    "TahoeAggregate",
    "aggregate_shards",
    "encode_signed",
    "filter_plates",
    "frozen_token_lookup",
    "interaction_noise",
    "nnls_project",
    "parse_drug_conc",
    "power_assessment",
    "prepare_tahoe",
    "project_usage",
    "replicate_variability",
    "usage_composition",
    "zscore_log_cpm",
]

ACCESSION = "tahoebio/Tahoe-100M"
LICENCE = "CC0-1.0"
REPLICATE_UNIT = "well"


def parse_drug_conc(value: str) -> tuple[str, float, str]:
    """Parse ``drugname_drugconc`` into ``(compound, concentration, unit)``.

    The metadata stores a stringified one-tuple list, e.g.
    ``[('Erdafitinib ', 0.05, 'uM')]``; compound names may carry a trailing
    space.

    Parameters
    ----------
    value
        The ``drugname_drugconc`` string.

    Returns
    -------
    tuple
        ``(compound, concentration, unit)``.

    Raises
    ------
    ValueError
        If the string is not a list of ``(name, conc, unit)``.
    """
    try:
        parsed = ast.literal_eval(str(value))
        name, conc, unit = parsed[0]
    except (ValueError, SyntaxError, TypeError, IndexError) as exc:
        raise ValueError(f"cannot parse drugname_drugconc: {value!r}") from exc
    return str(name).strip(), float(conc), str(unit)


def frozen_token_lookup(gene_metadata, frozen_ids) -> np.ndarray:
    """Map expression token ids to positions in the frozen gene order.

    Parameters
    ----------
    gene_metadata
        Table with ``ensembl_id`` and ``token_id`` columns.
    frozen_ids
        Frozen gene order of Ensembl ids.

    Returns
    -------
    np.ndarray
        Integer array indexed by token id: the frozen position, or ``-1`` for
        a token whose gene is not in the frozen order.
    """
    max_token = int(np.max(gene_metadata["token_id"].to_numpy()))
    lookup = np.full(max_token + 1, -1, dtype=int)
    position = {str(g): i for i, g in enumerate(frozen_ids)}
    for token, ensembl in zip(
        gene_metadata["token_id"].to_numpy(), gene_metadata["ensembl_id"].to_numpy()
    ):
        p = position.get(str(ensembl), -1)
        if p >= 0:
            lookup[int(token)] = p
    return lookup


@dataclass
class TahoeAggregate:
    """Pseudobulk counts aggregated per (well, cell line).

    Attributes
    ----------
    counts
        ``(n_groups, n_frozen)`` sparse raw counts on the frozen gene order.
    total_counts
        ``(n_groups,)`` counts over every measured gene, including genes
        outside the frozen order.
    n_cells
        ``(n_groups,)`` cells aggregated into each row.
    sample
        ``(n_groups,)`` well (sample) label.
    cell_line
        ``(n_groups,)`` Cellosaurus id.
    plate
        ``(n_groups,)`` plate label.
    record
        JSON-serialisable audit record.
    """

    counts: object
    total_counts: np.ndarray
    n_cells: np.ndarray
    sample: np.ndarray
    cell_line: np.ndarray
    plate: np.ndarray
    record: dict = field(default_factory=dict)


def _plate_sort_key(plate: str) -> tuple[str, int]:
    """Natural order of plate labels (``plate10`` after ``plate9``)."""
    text = str(plate)
    head = text.rstrip("0123456789")
    tail = text[len(head) :]
    return head, int(tail) if tail else -1


def _unique_pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique ``(a, b)`` pairs of a chunk and the inverse mapping of each row."""
    stacked = np.stack([a.astype(str), b.astype(str)], axis=1)
    uniq, inverse = np.unique(stacked, axis=0, return_inverse=True)
    return uniq, inverse


def aggregate_shards(
    paths,
    token_to_frozen: np.ndarray,
    n_frozen: int,
    min_cells: int = 10,
    batch_row_groups: int = 25,
) -> TahoeAggregate:
    """Aggregate the cells of Tahoe parquet shards per (well, cell line).

    The sparse expression lists are summed over the cells of each
    (sample, cell line) group. The first list entry of every cell is the CLS
    marker and is dropped; its token is never a real gene.

    Parameters
    ----------
    paths
        Parquet shards (any number of plates; cells are shuffled across the
        shards of a plate, so all shards of a plate belong together).
    token_to_frozen
        Token id -> frozen gene position (``-1`` outside).
    n_frozen
        Number of frozen genes.
    min_cells
        Minimum cells of a (well, cell line) group to keep.
    batch_row_groups
        Row groups folded into the dense running total at a time; bounds the
        memory of the sparse accumulation.

    Returns
    -------
    TahoeAggregate
        In group order of first appearance.

    Raises
    ------
    ValueError
        If a sample appears on more than one plate.
    ImportError
        If pyarrow or SciPy is not installed.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("aggregate_shards needs pyarrow") from exc
    try:
        import scipy.sparse as sp
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("aggregate_shards needs SciPy") from exc

    group_lookup: dict[tuple[str, str], int] = {}
    samples: list[str] = []
    lines: list[str] = []
    sample_plate: dict[str, str] = {}
    shard_plates: dict[str, list[str]] = {}
    n_cells = np.zeros(0, dtype=np.int64)
    totals = np.zeros(0)
    total_counts = np.zeros((0, n_frozen))
    pending: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cells_seen = 0

    def flush() -> None:
        """Fold the pending triplets into the dense running total."""
        nonlocal total_counts
        if not pending:
            return
        rows = np.concatenate([p[0] for p in pending])
        cols = np.concatenate([p[1] for p in pending])
        vals = np.concatenate([p[2] for p in pending])
        pending.clear()
        m = sp.coo_matrix((vals, (rows, cols)), shape=(len(samples), n_frozen)).tocsr()
        if total_counts.shape[0] < len(samples):
            total_counts = np.vstack(
                [total_counts, np.zeros((len(samples) - total_counts.shape[0], n_frozen))]
            )
        total_counts += m.toarray()

    for path in paths:
        pf = pq.ParquetFile(path)
        shard_seen: set[str] = set()
        for rg_i in range(pf.num_row_groups):
            table = pf.read_row_group(
                rg_i, columns=["genes", "expressions", "sample", "cell_line_id", "plate"]
            )
            genes = table["genes"].combine_chunks()
            expr = table["expressions"].combine_chunks()
            offsets = np.asarray(genes.offsets)
            tokens = np.asarray(genes.values)
            values = np.asarray(expr.values, dtype=np.float64)
            n = table.num_rows
            cells_seen += n

            sample = table["sample"].to_numpy(zero_copy_only=False).astype(str)
            line = table["cell_line_id"].to_numpy(zero_copy_only=False).astype(str)
            plate = table["plate"].to_numpy(zero_copy_only=False).astype(str)
            shard_seen.update(plate.tolist())
            for s, p in zip(sample, plate):
                known = sample_plate.get(s)
                if known is not None and known != p:
                    raise ValueError(f"sample {s} appears on plates {known} and {p}")
                sample_plate[s] = p

            uniq, inverse = _unique_pairs(sample, line)
            gids = np.empty(uniq.shape[0], dtype=int)
            for u, (s, l) in enumerate(zip(uniq[:, 0], uniq[:, 1])):
                key = (str(s), str(l))
                if key not in group_lookup:
                    group_lookup[key] = len(samples)
                    samples.append(key[0])
                    lines.append(key[1])
                gids[u] = group_lookup[key]
            gid = gids[inverse]
            n_groups = len(samples)

            # Drop the CLS marker (first entry of every cell row).
            lengths = np.diff(offsets)
            entry_row = np.repeat(np.arange(n), lengths)
            first = np.zeros(tokens.shape[0], dtype=bool)
            first[offsets[:-1]] = True
            keep = ~first
            rows = entry_row[keep]
            tok = tokens[keep]
            val = values[keep]
            cell_totals = np.bincount(rows, weights=val, minlength=n)

            in_range = tok < token_to_frozen.shape[0]
            frozen = np.where(
                in_range,
                token_to_frozen[np.minimum(tok, token_to_frozen.shape[0] - 1)],
                -1,
            )
            sel = frozen >= 0
            chunk = sp.coo_matrix(
                (val[sel], (rows[sel], frozen[sel])), shape=(n, n_frozen)
            ).tocsr()
            indicator = sp.csr_matrix(
                (np.ones(n), (gid, np.arange(n))), shape=(n_groups, n)
            )
            agg = (indicator @ chunk).tocoo()
            pending.append((agg.row.astype(int), agg.col.astype(int), agg.data))
            if len(pending) >= batch_row_groups:
                flush()

            if n_groups > n_cells.shape[0]:
                pad = n_groups - n_cells.shape[0]
                n_cells = np.concatenate([n_cells, np.zeros(pad, dtype=np.int64)])
                totals = np.concatenate([totals, np.zeros(pad)])
            n_cells += np.bincount(gid, minlength=n_groups)
            totals += np.bincount(gid, weights=cell_totals, minlength=n_groups)
        shard_plates[Path(path).name] = sorted(shard_seen)

    flush()
    counts = sp.csr_matrix(total_counts)

    keep = n_cells >= min_cells
    plate_labels = np.asarray([sample_plate[s] for s in samples], dtype=object)
    plate_shard_ranges = {}
    for plate_label in sorted(
        {p for seen in shard_plates.values() for p in seen}, key=_plate_sort_key
    ):
        indices = [
            int(name.split("-")[1])
            for name, seen in shard_plates.items()
            if plate_label in seen
            and len(name.split("-")) > 1
            and name.split("-")[1].isdigit()
        ]
        if indices:
            plate_shard_ranges[plate_label] = [min(indices), max(indices)]
    record = {
        "cells": cells_seen,
        "groups_before_filter": int(len(samples)),
        "groups_after_filter": int(keep.sum()),
        "min_cells": int(min_cells),
        "genes_frozen": int(n_frozen),
        "counts_nonzero": int(counts[keep].nnz),
        "cells_per_group": {
            "min": int(n_cells[keep].min()) if keep.any() else 0,
            "median": float(np.median(n_cells[keep])) if keep.any() else 0.0,
            "max": int(n_cells[keep].max()) if keep.any() else 0,
        },
        "plates": {
            str(p): int((plate_labels[keep] == p).sum())
            for p in sorted(set(plate_labels[keep].tolist()), key=_plate_sort_key)
        },
        "plate_shard_ranges": plate_shard_ranges,
    }
    return TahoeAggregate(
        counts=counts[keep],
        total_counts=totals[keep],
        n_cells=n_cells[keep],
        sample=np.asarray(samples, dtype=object)[keep],
        cell_line=np.asarray(lines, dtype=object)[keep],
        plate=plate_labels[keep],
        record=record,
    )


def zscore_log_cpm(counts, totals) -> np.ndarray:
    """Per-row z-score of ``log1p(CPM)`` across genes.

    Parameters
    ----------
    counts
        ``(n, g)`` non-negative counts.
    totals
        ``(n,)`` library size of each row (over all genes, including the ones
        not in ``counts``).

    Returns
    -------
    np.ndarray
        ``(n, g)`` z-scored matrix (rows with zero variance are left at zero).

    Raises
    ------
    ValueError
        If the shapes disagree.
    """
    counts = np.asarray(counts, dtype=float)
    totals = np.asarray(totals, dtype=float)
    if counts.ndim != 2 or totals.shape != (counts.shape[0],):
        raise ValueError(
            f"counts must be (n, g) and totals (n,), got {counts.shape} and {totals.shape}"
        )
    cpm = 1e6 * counts / np.maximum(totals, 1.0)[:, None]
    values = np.log1p(cpm)
    centred = values - values.mean(axis=1, keepdims=True)
    sd = values.std(axis=1, ddof=1, keepdims=True)
    return centred / np.where(sd > 0, sd, 1.0)


def encode_signed(x: np.ndarray) -> np.ndarray:
    """Two-block non-negative encoding ``[max(x, 0), max(-x, 0)]``.

    Raises
    ------
    ValueError
        If ``x`` is not two-dimensional.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D, got {x.ndim}-D")
    return np.concatenate([np.clip(x, 0.0, None), np.clip(-x, 0.0, None)], axis=1)


def nnls_project(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Project rows of ``x`` onto the programme basis ``h`` with NNLS.

    Solves ``min_w ||x_i - w H||_2`` subject to ``w >= 0`` for every row.

    Parameters
    ----------
    x
        ``(n_samples, n_genes)`` non-negative expression matrix.
    h
        ``(k, n_genes)`` non-negative programme basis.

    Returns
    -------
    np.ndarray
        ``(n_samples, k)`` non-negative usage matrix.

    Raises
    ------
    ValueError
        On shape mismatch or negative input.
    ImportError
        If SciPy is not installed.
    """
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    if x.ndim != 2 or h.ndim != 2 or x.shape[1] != h.shape[1]:
        raise ValueError(f"x must be (n, g) and h (k, g), got {x.shape} and {h.shape}")
    if np.any(x < 0) or np.any(h < 0):
        raise ValueError("NNLS requires non-negative x and h")
    try:
        from scipy.optimize import nnls
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("nnls_project needs SciPy") from exc
    usage = np.zeros((x.shape[0], h.shape[0]))
    for i in range(x.shape[0]):
        usage[i], _ = nnls(h.T, x[i])
    return usage


def usage_composition(usage: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Normalise usage to strictly positive compositions (Dirichlet input).

    Raises
    ------
    ValueError
        If ``usage`` is not 2-D, has negative entries or a zero row total.
    """
    usage = np.asarray(usage, dtype=float)
    if usage.ndim != 2:
        raise ValueError(f"usage must be 2-D, got {usage.ndim}-D")
    if np.any(usage < 0):
        raise ValueError("usage must be non-negative")
    totals = usage.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("a guide has zero total usage")
    y = usage / totals
    y = np.maximum(y, floor)
    return y / y.sum(axis=1, keepdims=True)


def project_usage(
    expression: np.ndarray, h_encoded: np.ndarray, floor: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Project normalised pseudobulk expression onto the frozen basis.

    Parameters
    ----------
    expression
        ``(n_rows, n_genes)`` log-normalised expression.
    h_encoded
        ``(k, 2 * n_genes)`` two-block non-negative basis.
    floor
        Dirichlet floor of the composition.

    Returns
    -------
    tuple
        ``(usage, y)``: the NNLS usage ``(n_rows, k)`` and its strictly
        positive composition.
    """
    usage = nnls_project(encode_signed(expression), np.asarray(h_encoded, float))
    return usage, usage_composition(usage, floor=floor)


def _read_metadata(metadata_dir: Path) -> dict:
    import pandas as pd

    out = {}
    for name in (
        "sample_metadata",
        "gene_metadata",
        "drug_metadata",
        "cell_line_metadata",
    ):
        path = metadata_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"missing Tahoe metadata file: {path}")
        out[name] = pd.read_parquet(path)
    return out


def prepare_tahoe(
    raw_dir,
    frozen_gene_ids,
    h_encoded,
    min_cells: int = 50,
    min_control_cells: int = 10,
    floor: float = 1e-6,
    shard_dir: str = "shards",
) -> dict:
    """Prepare Tahoe-100M plate pseudobulks on the frozen programme basis.

    Cell-line abundance in the mixed spheroids is very uneven, so a line can
    have a well-supported treated pseudobulk but only a handful of DMSO cells.
    The reference is a covariate estimated once per line from every control
    well (all plates), so controls use the lower ``min_control_cells``
    threshold; treated rows use ``min_cells``.

    Parameters
    ----------
    raw_dir
        Root with ``metadata/*.parquet`` and ``<shard_dir>/*.parquet``.
    frozen_gene_ids
        Frozen gene order (Ensembl ids).
    h_encoded
        ``(k, 2G)`` frozen two-block basis on the same order.
    min_cells
        Minimum cells per treated (well, cell line) row.
    min_control_cells
        Minimum cells per control row used for the reference composition.
    floor
        Dirichlet floor of the usage compositions.
    shard_dir
        Subdirectory of ``raw_dir`` holding the expression shards.

    Returns
    -------
    dict
        With ``y`` compositions, ``x`` reference compositions (DMSO control
        of the row's cell line), ``usage``, ``activity``, the row labels and a
        JSON-ready ``record``.

    Raises
    ------
    FileNotFoundError
        If metadata or shards are missing.
    ValueError
        If a sample is missing from the sample metadata.
    """
    raw_dir = Path(raw_dir)
    meta = _read_metadata(raw_dir / "metadata")
    frozen_gene_ids = [str(g) for g in frozen_gene_ids]
    lookup = frozen_token_lookup(meta["gene_metadata"], frozen_gene_ids)
    paths = sorted((raw_dir / shard_dir).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet shards under {raw_dir / shard_dir}")
    agg = aggregate_shards(
        paths,
        lookup,
        n_frozen=len(frozen_gene_ids),
        min_cells=min(min_cells, min_control_cells),
    )

    sample_meta = meta["sample_metadata"].set_index("sample")
    line_names = dict(
        zip(
            meta["cell_line_metadata"]["Cell_ID_Cellosaur"].astype(str),
            meta["cell_line_metadata"]["cell_name"].astype(str),
        )
    )
    compound = np.empty(agg.sample.shape[0], dtype=object)
    conc = np.zeros(agg.sample.shape[0])
    unit = np.empty(agg.sample.shape[0], dtype=object)
    for i, s in enumerate(agg.sample):
        if s not in sample_meta.index:
            raise ValueError(f"sample {s} is missing from sample_metadata")
        name, c, u = parse_drug_conc(sample_meta.loc[s, "drugname_drugconc"])
        compound[i], conc[i], unit[i] = name, c, u
    is_control = np.array(["DMSO" in c.upper() for c in compound])

    # Controls need only enough cells for a reference; treated rows need the
    # full threshold.
    keep = np.where(is_control, agg.n_cells >= min_control_cells, agg.n_cells >= min_cells)
    counts = agg.counts[keep]
    total_counts = agg.total_counts[keep]
    n_cells = agg.n_cells[keep]
    sample = agg.sample[keep]
    cell_line = agg.cell_line[keep]
    plate = agg.plate[keep]
    compound = compound[keep]
    conc = conc[keep]
    unit = unit[keep]
    is_control = is_control[keep]

    control_lines = set(cell_line[is_control])
    lines_without_control = sorted(set(cell_line) - control_lines)
    has_reference = np.array([line in control_lines for line in cell_line])
    n_no_control = int((~has_reference).sum())
    counts = counts[has_reference]
    total_counts = total_counts[has_reference]
    n_cells = n_cells[has_reference]
    sample = sample[has_reference]
    cell_line = cell_line[has_reference]
    plate = plate[has_reference]
    compound = compound[has_reference]
    conc = conc[has_reference]
    unit = unit[has_reference]
    is_control = is_control[has_reference]

    expression = zscore_log_cpm(counts.toarray(), total_counts)
    usage, y = project_usage(expression, h_encoded, floor=floor)

    x = np.empty_like(y)
    for line in np.unique(cell_line):
        mask = is_control & (cell_line == line)
        ref = y[mask].mean(axis=0)
        x[cell_line == line] = ref / ref.sum()

    cell_line_name = np.array([line_names.get(c, c) for c in cell_line], dtype=object)
    order = np.lexsort((cell_line, sample))
    present = np.unique(lookup[lookup >= 0])
    missing = [g for i, g in enumerate(frozen_gene_ids) if i not in set(present.tolist())]
    max_share = np.maximum(x.max(axis=0), y.max(axis=0))
    active = max_share > 1e-3
    plates = sorted(set(plate.tolist()), key=_plate_sort_key)
    record = {
        "accession": ACCESSION,
        "licence": LICENCE,
        "replicate_unit": REPLICATE_UNIT,
        "shards": len(paths),
        "plate": plates,
        "n_plates": len(plates),
        "plate_shard_ranges": agg.record.get("plate_shard_ranges", {}),
        "n_cells_total": agg.record["cells"],
        "n_cells_used": int(n_cells.sum()),
        "n_rows": int(y.shape[0]),
        "n_wells": int(np.unique(sample).shape[0]),
        "wells_per_plate": {
            str(p): int(np.unique(sample[plate == p]).shape[0]) for p in plates
        },
        "n_cell_lines": int(np.unique(cell_line).shape[0]),
        "min_cells": int(min_cells),
        "min_control_cells": int(min_control_cells),
        "rows_dropped_low_cells": int((~keep).sum()),
        "lines_without_control": lines_without_control,
        "rows_dropped_no_control": n_no_control,
        "n_genes_basis": len(frozen_gene_ids),
        "n_genes_matched": int(present.shape[0]),
        "n_genes_missing": len(missing),
        "missing_examples": missing[:10],
        "active_programmes": {
            "rule": "max of x and y over rows > 1e-3",
            "keep": [int(j) for j in np.flatnonzero(active)],
            "drop": [int(j) for j in np.flatnonzero(~active)],
        },
        "compounds": sorted(set(compound[~is_control].tolist())),
        "doses": sorted(set(float(d) for d in conc[~is_control])),
        "dose_unit": sorted(set(unit.tolist())),
        "controls": {
            "label": "DMSO_TF",
            "rows": int(is_control.sum()),
            "wells": int(np.unique(sample[is_control]).shape[0]),
        },
        "cells_per_row": {
            "min": int(n_cells.min()),
            "median": float(np.median(n_cells)),
            "max": int(n_cells.max()),
        },
        "normalisation": (
            "per (well, cell line) pseudobulk: log1p(CPM) over all measured "
            "genes, then z-scored across the frozen genes"
        ),
        "projection": {
            "method": "NNLS on the frozen two-block K562 basis",
            "k": int(np.asarray(h_encoded).shape[0]),
            "floor": float(floor),
        },
    }
    return {
        "usage": usage[order],
        "y": y[order],
        "x": x[order],
        "active": active,
        "activity": (total_counts / n_cells)[order],
        "is_control": is_control[order],
        "plate": plate[order],
        "well": sample[order],
        "cell_line": cell_line[order],
        "cell_line_name": cell_line_name[order],
        "compound": compound[order],
        "dose": conc[order],
        "n_cells": n_cells[order],
        "total_counts": total_counts[order],
        "record": record,
    }


def filter_plates(prepared: dict, exclude: list[str]) -> dict:
    """Drop the rows of excluded plates and re-estimate the control reference.

    Aggregation is per (well, cell line), so a row's pseudobulk does not depend
    on the other plates: filtering the prepared rows is equivalent to never
    having downloaded the excluded plate, provided the DMSO reference is
    recomputed from the remaining control rows.

    Parameters
    ----------
    prepared
        Output of :func:`prepare_tahoe` (the row arrays plus ``record``).
    exclude
        Plate labels to drop.

    Returns
    -------
    dict
        A filtered copy with ``x`` recomputed per cell line and the record
        counts updated.

    Raises
    ------
    ValueError
        If every row or no row would be dropped, or a cell line is left
        without a control row.
    """
    kept = ~np.isin(prepared["plate"], list(exclude))
    if kept.all() or not kept.any():
        raise ValueError(f"cannot exclude {exclude}: kept rows {int(kept.sum())}")
    out = {
        key: (value[kept] if isinstance(value, np.ndarray) and value.shape[:1] == (kept.shape[0],) else value)
        for key, value in prepared.items()
    }
    y = np.asarray(out["y"], dtype=float)
    cell_line = np.asarray(out["cell_line"])
    is_control = np.asarray(out["is_control"], dtype=bool)
    x = np.empty_like(y)
    for line in np.unique(cell_line):
        mask = is_control & (cell_line == line)
        if not mask.any():
            raise ValueError(f"cell line {line} has no control row after filtering")
        ref = y[mask].mean(axis=0)
        x[cell_line == line] = ref / ref.sum()
    out["x"] = x

    record = dict(out.get("record", {}))
    plates = sorted(set(out["plate"].tolist()), key=_plate_sort_key)
    record["plate"] = plates
    record["n_plates"] = len(plates)
    record["n_rows"] = int(y.shape[0])
    record["n_wells"] = int(np.unique(out["well"]).shape[0])
    record["n_cells_used"] = int(np.asarray(out["n_cells"]).sum())
    record["wells_per_plate"] = {
        str(p): int(np.unique(np.asarray(out["well"])[out["plate"] == p]).shape[0])
        for p in plates
    }
    record["controls"] = {
        **record.get("controls", {}),
        "rows": int(is_control.sum()),
        "wells": int(np.unique(np.asarray(out["well"])[is_control]).shape[0]),
    }
    n_cells = np.asarray(out["n_cells"])
    record["cells_per_row"] = {
        "min": int(n_cells.min()),
        "median": float(np.median(n_cells)),
        "max": int(n_cells.max()),
    }
    record["excluded_plates"] = sorted(set(exclude), key=_plate_sort_key)
    out["record"] = record
    return out


def interaction_noise(y, row_labels, col_labels) -> dict:
    """Per-programme residual sd of the cell line x condition interaction.

    Fits the additive model ``y ~ row + column`` by alternating means on the
    observed entries and reports a robust (MAD) residual sd per programme,
    together with the Marchenko-Pastur edge ``sd * (sqrt(n_rows) +
    sqrt(n_cols))`` that a rank-1 signal must exceed. The residual contains
    the interaction signal as well as noise, so the edge is conservative.

    Parameters
    ----------
    y
        ``(n, k)`` compositions or usages.
    row_labels
        ``(n,)`` cell line labels.
    col_labels
        ``(n,)`` condition labels.

    Returns
    -------
    dict
        With ``rows``, ``cols``, and per-programme ``sd``, the MP ``edge``,
        ``active``, ``top_singular`` and the number of singular values above
        the edge (``n_above_edge``). A programme pinned at the composition
        floor has zero residual variance: it is marked inactive and
        contributes no above-edge count. Medians are reported over all
        programmes and over the active ones. Missing entries enter the SVD as
        zero.
    """
    y = np.asarray(y, dtype=float)
    row_labels = np.asarray(row_labels)
    col_labels = np.asarray(col_labels)
    row_u, ri = np.unique(row_labels, return_inverse=True)
    col_u, ci = np.unique(col_labels, return_inverse=True)
    if y.ndim != 2 or ri.shape != (y.shape[0],) or ci.shape != (y.shape[0],):
        raise ValueError(f"y must be (n, k) and labels (n,), got {y.shape}")
    programmes = []
    for p in range(y.shape[1]):
        sums = np.zeros((row_u.shape[0], col_u.shape[0]))
        counts = np.zeros_like(sums)
        np.add.at(sums, (ri, ci), y[:, p])
        np.add.at(counts, (ri, ci), 1.0)
        m = np.where(counts > 0, sums / np.maximum(counts, 1.0), np.nan)
        mu = np.nanmean(m)
        r = np.nanmean(m - mu, axis=1)
        c = np.nanmean(m - mu - r[:, None], axis=0)
        resid = m - mu - r[:, None] - c[None, :]
        centre = np.nanmedian(resid)
        sd = float(1.4826 * np.nanmedian(np.abs(resid - centre)))
        edge = float(sd * (np.sqrt(row_u.shape[0]) + np.sqrt(col_u.shape[0])))
        singular = np.linalg.svd(np.nan_to_num(resid), compute_uv=False)
        active = sd > 1e-12  # a floor-pinned programme has a numerical-zero residual
        programmes.append(
            {
                "sd": sd,
                "edge": edge,
                "active": bool(active),
                "top_singular": float(singular[0]),
                "n_above_edge": int((singular > edge).sum()) if active else 0,
            }
        )
    active_sd = [p["sd"] for p in programmes if p["active"]]
    active_edge = [p["edge"] for p in programmes if p["active"]]
    return {
        "rows": int(row_u.shape[0]),
        "cols": int(col_u.shape[0]),
        "programmes": programmes,
        "n_active": len(active_sd),
        "median_sd": float(np.median([p["sd"] for p in programmes])),
        "median_edge": float(np.median([p["edge"] for p in programmes])),
        "median_sd_active": float(np.median(active_sd)) if active_sd else 0.0,
        "median_edge_active": float(np.median(active_edge)) if active_edge else 0.0,
    }


def replicate_variability(y, row_labels, col_labels) -> dict:
    """Pooled within-(row, condition) sd of replicate wells.

    Replicate wells of the same (cell line, condition) are the only place
    where a cell-line-specific well effect can be seen: for a group with
    ``n_g`` wells the within-group sum of squares is pooled with ``n_g - 1``
    degrees of freedom. For a pair this is the sd of ``(a - b) / sqrt(2)``.

    Parameters
    ----------
    y
        ``(n, k)`` compositions or usages, one row per (well, cell line).
    row_labels
        ``(n,)`` cell line labels.
    col_labels
        ``(n,)`` condition labels ((compound, dose), not well).

    Returns
    -------
    dict
        With ``n_groups``, ``n_replicated_groups``, ``df`` and per-programme
        ``sd`` (``None`` when no group is replicated).

    Raises
    ------
    ValueError
        If the shapes disagree.
    """
    y = np.asarray(y, dtype=float)
    row_labels = np.asarray(row_labels)
    col_labels = np.asarray(col_labels)
    if (
        y.ndim != 2
        or row_labels.shape != (y.shape[0],)
        or col_labels.shape != (y.shape[0],)
    ):
        raise ValueError(f"y must be (n, k) and labels (n,), got {y.shape}")
    stacked = np.stack([row_labels.astype(str), col_labels.astype(str)], axis=1)
    keys, inverse = np.unique(stacked, axis=0, return_inverse=True)
    n_groups = keys.shape[0]
    counts = np.bincount(inverse, minlength=n_groups).astype(float)
    df = counts - 1
    total_df = int(df.sum())
    programmes = []
    for p in range(y.shape[1]):
        sums = np.bincount(inverse, weights=y[:, p], minlength=n_groups)
        squares = np.bincount(inverse, weights=y[:, p] ** 2, minlength=n_groups)
        ss = squares - sums**2 / np.maximum(counts, 1.0)
        sd = float(np.sqrt(max(ss.sum(), 0.0) / total_df)) if total_df > 0 else None
        programmes.append({"sd": sd})
    sds = [p["sd"] for p in programmes if p["sd"] is not None]
    return {
        "n_groups": int(n_groups),
        "n_replicated_groups": int((counts >= 2).sum()),
        "df": total_df,
        "programmes": programmes,
        "median_sd": float(np.median(sds)) if sds else None,
    }


def power_assessment(
    sample_metadata,
    n_cell_lines: int,
    k: int = 12,
    noise_sd: float | None = None,
) -> dict:
    """Quantify the replication and interaction power of the Tahoe design.

    The treatment is assigned to a whole well, so the well - never a cell -
    is the replicate of a condition. Cell lines are measured within the same
    well, which is what makes the cell line x perturbation interaction
    identifiable even with one well per condition.

    Parameters
    ----------
    sample_metadata
        ``sample_metadata`` table.
    n_cell_lines
        Number of cell lines measured in every well.
    k
        Number of programmes of the frozen basis.
    noise_sd
        Optional per-entry noise sd of a pseudobulk programme usage; when
        given, the Marchenko-Pastur edge of the noise spectrum gives the
        signal sd a rank-1 interaction must exceed.

    Returns
    -------
    dict
        JSON-serialisable design counts and interaction arithmetic.
    """
    parsed = [parse_drug_conc(v) for v in sample_metadata["drugname_drugconc"]]
    names = np.array([p[0] for p in parsed])
    conc = np.array([p[1] for p in parsed])
    is_control = np.array(["DMSO" in n.upper() for n in names])
    keys = [f"{n}@{c:g}" for n, c in zip(names[~is_control], conc[~is_control])]
    _, counts = np.unique(keys, return_counts=True)
    histogram = (
        {str(int(v)): int((counts == v).sum()) for v in np.unique(counts)}
        if counts.size
        else {}
    )
    n_conditions = int(counts.shape[0])
    rank_bound = int(n_cell_lines - 1)
    observations = int(n_conditions * rank_bound)
    ranks = (1, 3, 5, 10)
    return {
        "n_wells": int(sample_metadata.shape[0]),
        "n_plates": int(sample_metadata["plate"].nunique()),
        "n_compounds": int(np.unique(names[~is_control]).shape[0]),
        "n_doses": int(np.unique(conc[~is_control]).shape[0]),
        "n_control_wells": int(is_control.sum()),
        "n_conditions": n_conditions,
        "wells_per_condition": {
            "min": int(counts.min()) if counts.size else 0,
            "max": int(counts.max()) if counts.size else 0,
            "median": float(np.median(counts)) if counts.size else 0.0,
            "mean": float(counts.mean()) if counts.size else 0.0,
            "histogram": histogram,
        },
        "n_conditions_with_one_well": int((counts == 1).sum()),
        "n_cell_lines": int(n_cell_lines),
        "lines_per_well": int(n_cell_lines),
        "interaction": {
            "k": int(k),
            "rank_bound": rank_bound,
            "observations": observations,
            "params": {str(r): int(r * (n_cell_lines + k - r)) for r in ranks},
            "residual_df_rank1": int(observations * k - (n_cell_lines + k - 1)),
            "detectable_sd_rank1": (
                float(noise_sd * (np.sqrt(n_cell_lines) + np.sqrt(n_conditions)))
                if noise_sd is not None
                else None
            ),
        },
    }

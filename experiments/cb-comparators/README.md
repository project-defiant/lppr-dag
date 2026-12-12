# Comparator benchmark

CellCap, CINEMA-OT, CellOT and D-SPIN on one shared dataset and split.
The comparison, fairness notes and results are in
`docs/comparator-benchmark.md`; this file only records how to reproduce it.

Data (git-ignored) is prepared from the Kang GSE96583 raw files:

```bash
uv run python experiments/cb-comparators/prepare_kang.py \
    --raw-dir /path/to/baseline-programmes/data/raw/kang
```

The method environment is pinned in `requirements.txt` (CellOT, CINEMA-OT,
D-SPIN) and `requirements-cellcap.txt` (CellCap's separate jax/scvi stack).
With those environments active:

```bash
uv run python experiments/cb-comparators/run_benchmark.py --methods m0 cinemaot dspin cellot
# CellCap runs in its own environment:
python experiments/cb-comparators/run_benchmark.py --methods cellcap --out /tmp/results_cellcap.json
uv run python experiments/cb-comparators/summarise.py
```

`run_benchmark.py` merges each method into `results.json`, so a method can be
re-run without losing the others. Every method that fails is recorded with
its error and traceback instead of being dropped.

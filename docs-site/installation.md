# Installation

LLPR requires Python 3.11 or newer.

## From PyPI

```bash
pip install llpr
```

or, with `uv`:

```bash
uv add llpr
```

The package depends on `numpy` and `scipy`. The Rust extension is optional:
without it, the pure Python/NumPyro reference implementations still work.

### Optional extras

- `llpr[audit]` adds `pandas` and `h5py` for the annotation audit workflow
  (`pip install "llpr[audit]"`).

## From source

The repository builds the Python package with [maturin](https://www.maturin.rs/)
and manages the environment with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/project-defiant/lppr-dag
cd lppr-dag
uv sync
uv run maturin develop --release   # build the Rust extension lppr_dag._core
```

`uv sync` installs the Python and development dependencies; without
`maturin develop` the package falls back to the NumPyro reference model and
`lppr_dag.BaselineModel` is `None`.

Run the test suites:

```bash
uv run pytest
cargo test --workspace --exclude lppr-py
```

## GPU

There is no dedicated `gpu` extra in this distribution. The Rust kernels
(density, gradient and NUTS) run on the CPU. The NumPyro reference model
uses whatever JAX device you install: JAX itself provides the CUDA extras,
for example

```bash
pip install "jax[cuda12]"
```

for a CUDA 12 setup (or `jax[cuda13]` for CUDA 13). Without a CUDA-enabled
`jaxlib`, JAX falls back to the CPU and prints a warning.

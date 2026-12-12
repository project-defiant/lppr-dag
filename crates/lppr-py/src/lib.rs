//! PyO3 bindings for the LPPR-DAG baseline programme model.
//!
//! The extension module is built with `maturin` and imported as
//! `lppr_dag._core`. It is intentionally excluded from the Rust unit-test
//! workspace (`cargo test --workspace --exclude lppr-py`) because it needs a
//! Python interpreter; its behaviour is covered by `uv run pytest`.

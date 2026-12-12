#!/usr/bin/env bash
# Download the pinned annotation sources and verify their checksums.
#
# Raw files land in data/annotations/raw (git-ignored).  The expected
# checksums live in config/annotation-checksums.sha256; use
# `--update-checksums` only when intentionally re-pinning a source.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

exec uv run --project "${ROOT}" python -m lppr_dag.fetch "$@"

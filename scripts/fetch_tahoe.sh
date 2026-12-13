#!/usr/bin/env bash
# Reproducible download of a Tahoe-100M subset.
#
# Source: Hugging Face dataset `tahoebio/Tahoe-100M` (CC0-1.0), pinned to the
# revision recorded below. The full dataset is ~338 GB of parquet (95.6M
# cells); only the small metadata tables and a contiguous range of expression
# shards are downloaded. The parquet shards are ordered in contiguous
# per-plate blocks (verified by reading the plate column of every downloaded
# shard): shards 0-235 are plate4, shard 236 mixes plate4 and plate5, and
# 237 onward is plate5. One plate is ~236-242 shards (~22 GB).
#
# Ported from the LPPR proof-of-concept `scripts/fetch_tahoe.sh`
# (feat/tahoe-prep), extended with a shard range so several plates can be
# fetched in one call.
#
# Usage: scripts/fetch_tahoe.sh [--start-shard N] [--end-shard M] [--jobs J]
#   --start-shard N  first shard index (default 0)
#   --end-shard M    one past the last shard index (default 236 = plate4)
#   --jobs J         parallel downloads (default 8)
# Existing files are kept; checksums in config/tahoe-checksums.sha256 are
# verified afterwards for every downloaded file they cover.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="${LPPR_DATA_RAW:-$ROOT/data/raw}/tahoe"
CHECKSUM_FILE="$ROOT/config/tahoe-checksums.sha256"
REV="349e2a55f5538a3e73b32a06c6bdd8e9e87011e8"
BASE="https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/$REV"

START=0
END=236
JOBS=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --start-shard) START="$2"; shift 2 ;;
    --end-shard) END="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

fetch() {
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then
    echo "exists: $dest"
  else
    echo "fetching: $url"
    mkdir -p "$(dirname "$dest")"
    curl -fL --retry 3 --retry-delay 5 -o "$dest.part" "$url"
    mv "$dest.part" "$dest"
  fi
}

export BASE RAW
fetch_shard() {
  local i="$1"
  local name
  name=$(printf 'train-%05d-of-03388.parquet' "$i")
  local dest="$RAW/shards/$name"
  if [[ -s "$dest" ]]; then
    return 0
  fi
  mkdir -p "$RAW/shards"
  curl -fsL --retry 5 --retry-delay 5 -o "$dest.part" "$BASE/data/$name"
  mv "$dest.part" "$dest"
}

mkdir -p "$RAW/metadata" "$RAW/shards"
for f in sample_metadata gene_metadata drug_metadata cell_line_metadata; do
  fetch "$BASE/metadata/$f.parquet" "$RAW/metadata/$f.parquet"
done
export -f fetch_shard
seq "$START" "$((END - 1))" | xargs -P "$JOBS" -I{} bash -c 'fetch_shard "$@"' _ {}

if [[ -f "$CHECKSUM_FILE" ]]; then
  echo "verifying sha256 checksums"
  (cd "$RAW" && sha256sum -c "$CHECKSUM_FILE" --quiet --ignore-missing)
else
  echo "no checksum file at $CHECKSUM_FILE; skipping verification"
fi

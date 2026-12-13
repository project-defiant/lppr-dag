#!/usr/bin/env bash
# Reproducible download of the control-cell data.
#
# Sources (raw files land in data/raw, git-ignored; checksums in
# config/control-checksums.sha256):
#
# - Kang 2018 PBMC, GEO GSE96583 (public GEO accession): the two 10x pools,
#   the genes file and the demuxlet metadata tables.
# - Sci-Plex K562, Srivatsan & Trapnell 2020: the scPerturb harmonisation of
#   GEO GSE139944 distributed on Zenodo record 13350497 (CC-BY-4.0), file
#   SrivatsanTrapnell2020_sciplex3.h5ad (~2.5 GB).
#
# Usage: scripts/fetch_controls.sh [--skip-sciplex]
#   --skip-sciplex  download only the Kang files (the h5ad is ~2.5 GB)
# Existing files are kept; checksums are verified afterwards and a mismatch
# aborts the script.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="${LPPR_DATA_RAW:-$ROOT/data/raw}"
CHECKSUM_FILE="$ROOT/config/control-checksums.sha256"

KANG_BASE="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl"
KANG_FILES=(
  GSE96583_RAW.tar
  GSE96583_genes.txt.gz
  GSE96583_batch1.total.tsne.df.tsv.gz
  GSE96583_batch2.total.tsne.df.tsv.gz
  filelist.txt
)
SCIPLEX_URL="https://zenodo.org/records/13350497/files/SrivatsanTrapnell2020_sciplex3.h5ad?download=1"
SCIPLEX_FILE="SrivatsanTrapnell2020_sciplex3.h5ad"

SKIP_SCIPLEX=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-sciplex) SKIP_SCIPLEX=1; shift ;;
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

mkdir -p "$RAW/kang" "$RAW/sciplex"
for f in "${KANG_FILES[@]}"; do
  fetch "$KANG_BASE/$f" "$RAW/kang/$f"
done
if [[ "$SKIP_SCIPLEX" -eq 0 ]]; then
  fetch "$SCIPLEX_URL" "$RAW/sciplex/$SCIPLEX_FILE"
fi

if [[ -f "$CHECKSUM_FILE" ]]; then
  echo "verifying sha256 checksums"
  if [[ "$SKIP_SCIPLEX" -eq 1 ]]; then
    grep -v '  sciplex/' "$CHECKSUM_FILE" | (cd "$RAW" && sha256sum -c --quiet)
  else
    (cd "$RAW" && sha256sum -c --quiet "$CHECKSUM_FILE")
  fi
else
  echo "no checksum file at $CHECKSUM_FILE; skipping verification"
fi

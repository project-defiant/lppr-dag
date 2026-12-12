"""Deterministic download and checksum handling for annotation sources.

The raw annotation files are large and must never enter git.  This module
owns their layout under ``data/annotations/raw`` and verifies them against
the committed ``config/annotation-checksums.sha256`` (``sha256sum -c``
format).  ``scripts/fetch_annotations.sh`` is a thin wrapper around
``python -m lppr_dag.fetch``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "ChecksumError",
    "SourceSpec",
    "fetch_source",
    "load_sources",
    "main",
    "read_checksums",
    "sha256_file",
    "verify_checksums",
    "write_checksums",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHUNK = 1 << 20


class ChecksumError(ValueError):
    """A downloaded file is missing or does not match its pinned checksum."""


@dataclass(frozen=True)
class SourceSpec:
    """One pinned annotation source."""

    name: str
    url: str
    filename: str
    release: str = ""


def load_sources(path: Path | str) -> tuple[SourceSpec, ...]:
    """Read and validate ``config/annotation-sources.json``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "sources" not in payload:
        raise ValueError(f"{path}: expected a JSON object with a 'sources' list")
    specs: list[SourceSpec] = []
    seen: set[str] = set()
    for item in payload["sources"]:
        if not isinstance(item, dict):
            raise ValueError(f"{path}: every source must be an object")
        for key in ("name", "url", "filename"):
            if not item.get(key):
                raise ValueError(f"{path}: source entry is missing {key!r}")
        filename = str(item["filename"])
        if Path(filename).name != filename:
            raise ValueError(f"{path}: filename must be a plain file name, got {filename!r}")
        if filename in seen:
            raise ValueError(f"{path}: duplicate filename {filename!r}")
        seen.add(filename)
        specs.append(
            SourceSpec(
                name=str(item["name"]),
                url=str(item["url"]),
                filename=filename,
                release=str(item.get("release", "")),
            )
        )
    if not specs:
        raise ValueError(f"{path}: no sources listed")
    return tuple(specs)


def sha256_file(path: Path | str) -> str:
    """Hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def read_checksums(path: Path | str) -> dict[str, str]:
    """Parse a ``sha256sum``-style checksum file into ``filename -> hex``."""
    checksums: dict[str, str] = {}
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"{path}:{line_no}: expected '<sha256>  <filename>'")
        digest, filename = parts[0].lower(), parts[1].strip()
        if filename in checksums:
            raise ValueError(f"{path}:{line_no}: duplicate entry for {filename!r}")
        checksums[filename] = digest
    return checksums


def write_checksums(root: Path | str, path: Path | str, filenames: Iterable[str]) -> None:
    """Write checksums of ``root/<filename>`` in deterministic order."""
    root = Path(root)
    lines = [f"{sha256_file(root / name)}  {name}\n" for name in sorted(filenames)]
    Path(path).write_text("".join(lines), encoding="utf-8")


def verify_checksums(root: Path | str, checksum_path: Path | str) -> dict[str, str]:
    """Verify every entry in ``checksum_path`` against files under ``root``.

    Returns the parsed checksums on success and raises :class:`ChecksumError`
    on a missing file or a mismatch.
    """
    root = Path(root)
    checksums = read_checksums(checksum_path)
    for filename, expected in checksums.items():
        target = root / filename
        if not target.exists():
            raise ChecksumError(f"missing annotation file {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise ChecksumError(
                f"checksum mismatch for {filename}: expected {expected}, got {actual}"
            )
    return checksums


def _download(url: str, destination: Path) -> None:
    headers = {"User-Agent": "lppr-dag/0.1 (annotation ingestion)"}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out)


def fetch_source(
    spec: SourceSpec,
    raw_dir: Path | str,
    *,
    expected_sha256: str | None = None,
) -> Path:
    """Download ``spec`` into ``raw_dir`` unless present, verifying its checksum.

    The download goes to a ``.part`` file first so an interrupted or corrupt
    transfer never looks like a valid source.  An existing destination is
    verified but never overwritten.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    destination = raw_dir / spec.filename
    if destination.exists():
        if expected_sha256 is not None:
            actual = sha256_file(destination)
            if actual != expected_sha256:
                raise ChecksumError(
                    f"checksum mismatch for {spec.filename}: "
                    f"expected {expected_sha256}, got {actual}"
                )
        return destination

    partial = destination.with_name(destination.name + ".part")
    try:
        _download(spec.url, partial)
        if expected_sha256 is not None:
            actual = sha256_file(partial)
            if actual != expected_sha256:
                raise ChecksumError(
                    f"checksum mismatch for {spec.filename}: "
                    f"expected {expected_sha256}, got {actual}"
                )
        partial.replace(destination)
    finally:
        if partial.exists():
            partial.unlink()
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point used by ``scripts/fetch_annotations.sh``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=Path,
        default=_REPO_ROOT / "config" / "annotation-sources.json",
        help="source manifest (default: config/annotation-sources.json)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_REPO_ROOT / "data" / "annotations",
        help="annotation data root (default: data/annotations)",
    )
    parser.add_argument(
        "--checksums",
        type=Path,
        default=_REPO_ROOT / "config" / "annotation-checksums.sha256",
        help="checksum file (default: config/annotation-checksums.sha256)",
    )
    parser.add_argument(
        "--update-checksums",
        action="store_true",
        help="rewrite the checksum file from the downloaded files",
    )
    args = parser.parse_args(argv)

    try:
        specs = load_sources(args.sources)
        checksums = (
            read_checksums(args.checksums) if args.checksums.exists() else {}
        )
        raw_dir = args.data_dir / "raw"
        for spec in specs:
            path = fetch_source(
                spec,
                raw_dir,
                expected_sha256=checksums.get(spec.filename),
            )
            print(f"{spec.name}: {path}")
        if args.update_checksums:
            write_checksums(raw_dir, args.checksums, [spec.filename for spec in specs])
            print(f"wrote {args.checksums}")
        elif args.checksums.exists():
            verify_checksums(raw_dir, args.checksums)
            print("checksums verified")
        else:
            print(
                f"no checksum file at {args.checksums}; re-run with --update-checksums",
                file=sys.stderr,
            )
            return 1
    except (ChecksumError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

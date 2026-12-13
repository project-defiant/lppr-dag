"""Tests for the control-cell input verification.

The documented hashes in ``config/control-checksums.sha256`` must be enforced,
not merely recorded: a wrong checksum has to abort the preparation.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from lppr_dag.fetch import ChecksumError, read_checksums

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _import_script(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        return __import__(name)
    finally:
        sys.path.remove(str(SCRIPTS))


def _pinned(checksums: Path, name: str, payload: bytes) -> None:
    checksums.write_text(f"{hashlib.sha256(payload).hexdigest()}  {name}\n")


def test_verify_manifest_accepts_a_matching_input(tmp_path: Path) -> None:
    prepare_controls = _import_script("prepare_controls")
    raw = tmp_path / "raw"
    target = raw / "kang" / "GSE96583_genes.txt.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"gene ids")
    checksums = tmp_path / "control-checksums.sha256"
    _pinned(checksums, "kang/GSE96583_genes.txt.gz", b"gene ids")

    verified = prepare_controls.verify_manifest(
        {"kang/GSE96583_genes.txt.gz": target}, checksums
    )

    assert verified == {
        "kang/GSE96583_genes.txt.gz": hashlib.sha256(b"gene ids").hexdigest()
    }


def test_verify_manifest_rejects_a_wrong_checksum(tmp_path: Path) -> None:
    prepare_controls = _import_script("prepare_controls")
    target = tmp_path / "kang" / "GSE96583_genes.txt.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"tampered")
    checksums = tmp_path / "control-checksums.sha256"
    _pinned(checksums, "kang/GSE96583_genes.txt.gz", b"original")

    with pytest.raises(ChecksumError, match="GSE96583_genes.txt.gz"):
        prepare_controls.verify_manifest(
            {"kang/GSE96583_genes.txt.gz": target}, checksums
        )


def test_verify_manifest_rejects_an_unpinned_input(tmp_path: Path) -> None:
    prepare_controls = _import_script("prepare_controls")
    target = tmp_path / "kang" / "extra.txt.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"extra")
    checksums = tmp_path / "control-checksums.sha256"
    _pinned(checksums, "kang/GSE96583_genes.txt.gz", b"gene ids")

    with pytest.raises(ChecksumError, match="extra.txt.gz"):
        prepare_controls.verify_manifest({"kang/extra.txt.gz": target}, checksums)


def test_committed_manifest_pins_every_input_the_script_reads() -> None:
    prepare_controls = _import_script("prepare_controls")
    checksums = read_checksums(ROOT / "config" / "control-checksums.sha256")
    expected = {f"kang/{name}" for name in prepare_controls.KANG_FILES}
    expected.add(f"sciplex/{prepare_controls.SCIPLEX_FILE}")

    assert expected <= set(checksums)
    assert all(len(digest) == 64 for digest in checksums.values())

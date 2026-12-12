"""Tests for annotation download and checksum handling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from lppr_dag.fetch import (
    ChecksumError,
    SourceSpec,
    fetch_source,
    load_sources,
    main,
    read_checksums,
    sha256_file,
    verify_checksums,
    write_checksums,
)


def _spec(tmp_path: Path, content: bytes = b"gene\tterm\n") -> tuple[SourceSpec, Path]:
    source = tmp_path / "source.txt"
    source.write_bytes(content)
    spec = SourceSpec(
        name="reactome",
        url=source.as_uri(),
        filename="Ensembl2Reactome_All_Levels.txt",
        release="test release",
    )
    return spec, source


def test_sha256_file(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(b"abc")

    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_load_sources_validates_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "sources.json"
    manifest.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "name": "go",
                        "url": "https://example.org/go.obo",
                        "filename": "go-basic.obo",
                        "release": "2026-01-01",
                    }
                ]
            }
        )
    )

    sources = load_sources(manifest)

    assert sources == (
        SourceSpec(
            name="go",
            url="https://example.org/go.obo",
            filename="go-basic.obo",
            release="2026-01-01",
        ),
    )

    manifest.write_text(json.dumps({"sources": [{"name": "go"}]}))
    with pytest.raises(ValueError, match="url"):
        load_sources(manifest)


def test_fetch_source_downloads_and_verifies(tmp_path: Path) -> None:
    spec, source = _spec(tmp_path)
    expected = sha256_file(source)

    destination = fetch_source(spec, tmp_path / "raw", expected_sha256=expected)

    assert destination == tmp_path / "raw" / spec.filename
    assert destination.read_bytes() == source.read_bytes()


def test_fetch_source_rejects_bad_checksum(tmp_path: Path) -> None:
    spec, _ = _spec(tmp_path)

    with pytest.raises(ChecksumError, match="checksum"):
        fetch_source(spec, tmp_path / "raw", expected_sha256="0" * 64)

    assert not (tmp_path / "raw" / spec.filename).exists()


def test_checksum_file_roundtrip_and_mismatch(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("a")
    (raw / "b.txt").write_text("b")
    checksums = tmp_path / "checksums.sha256"

    write_checksums(raw, checksums, ["a.txt", "b.txt"])
    parsed = read_checksums(checksums)

    assert set(parsed) == {"a.txt", "b.txt"}
    assert verify_checksums(raw, checksums) == parsed

    (raw / "b.txt").write_text("changed")
    with pytest.raises(ChecksumError, match="b.txt"):
        verify_checksums(raw, checksums)


def test_main_downloads_and_can_update_checksums(tmp_path: Path) -> None:
    spec, _ = _spec(tmp_path)
    manifest = tmp_path / "sources.json"
    manifest.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "name": spec.name,
                        "url": spec.url,
                        "filename": spec.filename,
                        "release": spec.release,
                    }
                ]
            }
        )
    )
    data_dir = tmp_path / "data"
    checksums = tmp_path / "checksums.sha256"

    assert (
        main(
            [
                "--sources",
                str(manifest),
                "--data-dir",
                str(data_dir),
                "--checksums",
                str(checksums),
                "--update-checksums",
            ]
        )
        == 0
    )
    assert (data_dir / "raw" / spec.filename).exists()
    assert spec.filename in read_checksums(checksums)

    assert main(["--sources", str(manifest), "--data-dir", str(data_dir), "--checksums", str(checksums)]) == 0


def test_committed_manifest_and_checksums_agree() -> None:
    root = Path(__file__).resolve().parents[1]
    specs = load_sources(root / "config" / "annotation-sources.json")
    checksums = read_checksums(root / "config" / "annotation-checksums.sha256")

    assert {spec.filename for spec in specs} == set(checksums)
    assert all(len(digest) == 64 for digest in checksums.values())

"""Tests for the declarative ingest manifest parser and (later) the engine."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML

from okf_grid.ingest import (
    CopyAsIsAssembler,
    GitSparseSource,
    IngestError,
    LocalDirSource,
    MergeSubdirsToMdAssembler,
    load_ingest_spec,
)


def _dump(payload: object) -> str:
    yaml = YAML(typ="safe")
    stream = io.StringIO()
    yaml.dump(payload, stream)
    return stream.getvalue()


def _base_spec(**overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "version": 1,
        "project": "sample-project",
        "source": {"type": "local_dir", "path": "corpus"},
        "items": ["book-a"],
        "assembler": {"type": "merge_subdirs_to_md"},
    }
    spec.update(overrides)
    return spec


def _write_spec(tmp_path: Path, body: object) -> Path:
    text = body if isinstance(body, str) else _dump(body)
    path = tmp_path / "spec.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- valid specs
def test_load_git_sparse_spec_with_items_file_and_bom(tmp_path: Path) -> None:
    items_file = tmp_path / "items.txt"
    items_file.write_text(
        "\ufeff# leading comment\nBookA\n\nBookC\nBookA\nBookB\n", encoding="utf-8"
    )
    spec_path = _write_spec(
        tmp_path,
        _base_spec(
            source={
                "type": "git_sparse",
                "repo": "https://example.invalid/books.git",
                "ref": "v1",
                "root_path": "sources/books",
            },
            items=["BookC"],
            items_file="items.txt",
            indexing={"mode": "raw_fts", "batch_size": 7},
        ),
    )

    spec = load_ingest_spec(spec_path)

    assert spec.version == 1
    assert spec.project == "sample-project"
    assert spec.subdir is None
    assert isinstance(spec.source, GitSparseSource)
    assert spec.source.repo == "https://example.invalid/books.git"
    assert spec.source.ref == "v1"
    assert spec.source.root_path == "sources/books"
    assert spec.items == ("BookC", "BookA", "BookB")
    assert spec.exclude == ()
    assert spec.indexing.mode == "raw_fts"
    assert spec.indexing.batch_size == 7

    with_subdir = load_ingest_spec(
        _write_spec(
            tmp_path,
            _base_spec(subdir="full/editions", items_file="items.txt", items=["BookC"]),
        )
    )
    assert with_subdir.subdir == "full/editions"


def test_load_local_dir_copy_as_is_spec_normalizes_extensions(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    spec_path = _write_spec(
        nested,
        _base_spec(
            source={"type": "local_dir", "path": "../corpus"},
            assembler={
                "type": "copy_as_is",
                "extensions": ["MD", ".txt"],
                "preserve_tree": False,
                "ignore_files": [".DS_Store"],
            },
        ),
    )

    spec = load_ingest_spec(spec_path)

    assert isinstance(spec.source, LocalDirSource)
    assert spec.source.path == (tmp_path / "corpus").resolve()
    assert isinstance(spec.assembler, CopyAsIsAssembler)
    assert spec.assembler.extensions == (".md", ".txt")
    assert spec.assembler.preserve_tree is False
    assert spec.assembler.ignore_files == (".DS_Store",)
    assert spec.indexing.mode == "auto"
    assert spec.indexing.batch_size == 40


def test_load_merge_assembler_defaults(tmp_path: Path) -> None:
    spec = load_ingest_spec(_write_spec(tmp_path, _base_spec()))

    assert isinstance(spec.assembler, MergeSubdirsToMdAssembler)
    assert spec.assembler.file_pattern == "text.txt"
    assert spec.assembler.fallback_pattern == "*.txt"
    assert spec.assembler.ignore_files == ()
    assert spec.assembler.metadata_file is None
    assert spec.assembler.sort == "natural"
    assert spec.assembler.heading_level == 2
    assert spec.assembler.header_source_label is None


# -------------------------------------------------------------- invalid specs
@pytest.mark.parametrize(
    ("body", "match"),
    [
        (_base_spec(version=2), "version"),
        (_base_spec(version=True), "version"),
        (_base_spec(project="a/b"), "project"),
        (_base_spec(project=".hidden"), "project"),
        (_base_spec(project="manifest.json"), "project"),
        (_base_spec(subdir="../x"), "subdir"),
        (_base_spec(subdir="."), "subdir"),
        (_base_spec(subdir="./sub"), "subdir"),
        (_base_spec(subdir="a/./b"), "subdir"),
        (_base_spec(subdir="a/b/"), "subdir"),
        (_base_spec(subdir=".hidden"), "subdir"),
        (_base_spec(subdir="/abs"), "subdir"),
        (_base_spec(subdir=123), "subdir"),
        (_base_spec(source={"type": "git_sparse", "repo": "-repo"}), "repo"),
        (
            _base_spec(
                source={
                    "type": "git_sparse",
                    "repo": "https://example.invalid/r.git",
                    "ref": "-x",
                }
            ),
            "ref",
        ),
        (
            _base_spec(
                source={
                    "type": "git_sparse",
                    "repo": "https://example.invalid/r.git",
                    "root_path": "-x",
                }
            ),
            "root_path",
        ),
        (
            _base_spec(
                source={
                    "type": "git_sparse",
                    "repo": "https://example.invalid/r.git",
                    "root_path": "./books",
                }
            ),
            "root_path",
        ),
        (_base_spec(items=["a/b"]), "items"),
        (_base_spec(items=["-x"]), "items"),
        (_base_spec(items=[]), "at least one item"),
        (_base_spec(items=[], items_file="nope.txt"), "items_file"),
        (_base_spec(assembler={"type": "merge_subdirs_to_md", "heading_level": 0}), "heading_level"),
        (_base_spec(assembler={"type": "merge_subdirs_to_md", "heading_level": 7}), "heading_level"),
        (_base_spec(assembler={"type": "merge_subdirs_to_md", "heading_level": True}), "heading_level"),
        (_base_spec(assembler={"type": "copy_as_is", "extensions": ["."]}), "extensions"),
        (_base_spec(assembler={"type": "copy_as_is", "preserve_tree": "yes"}), "preserve_tree"),
        (_base_spec(indexing={"batch_size": 0}), "batch_size"),
        (_base_spec(indexing={"batch_size": True}), "batch_size"),
        (_base_spec(indexing={"mode": "invalid"}), "indexing.mode"),
        ("version: 1\nversion: 1\nproject: p\n", "Invalid YAML"),
        ("- a\n- b\n", "mapping"),
    ],
)
def test_load_ingest_spec_rejects_invalid_specs(
    tmp_path: Path, body: object, match: str
) -> None:
    spec_path = _write_spec(tmp_path, body)

    with pytest.raises(IngestError, match=match):
        load_ingest_spec(spec_path)


def test_load_ingest_spec_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="not found"):
        load_ingest_spec(tmp_path / "absent.yaml")

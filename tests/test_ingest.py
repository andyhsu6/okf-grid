"""Tests for the declarative ingest manifest parser and (later) the engine."""

from __future__ import annotations

import io
import json
import subprocess
from dataclasses import asdict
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
    run_ingest,
)
from okf_grid.server import VaultRuntime, build_vault_runtime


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
    path.parent.mkdir(parents=True, exist_ok=True)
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


# --------------------------------------------------------------- runtime helpers
def _make_vault(root: Path, config_text: str = "embedding_enabled: false\n") -> Path:
    (root / "wiki").mkdir(parents=True, exist_ok=True)
    (root / "wiki" / "index.md").write_text("# Vault\n", encoding="utf-8")
    (root / ".okf-grid.yaml").write_text(config_text, encoding="utf-8")
    return root


def _build_runtime(vault: Path) -> VaultRuntime:
    return build_vault_runtime(vault)


def _source_spec(tmp_path: Path, *, items: list[str], **overrides: Any) -> Path:
    body = _base_spec(
        source={"type": "local_dir", "path": "corpus"},
        items=items,
        **overrides,
    )
    return _write_spec(tmp_path, body)


# ------------------------------------------------------------------- ingest e2e
def test_ingest_local_dir_merge_subdirs_natural_sort_and_idempotent(
    tmp_path: Path,
) -> None:
    vault = _make_vault(tmp_path / "vault")
    book = tmp_path / "corpus" / "BookA"
    book.mkdir(parents=True)
    (book / "10_a.txt").write_text("num-first\n", encoding="utf-8")
    (book / "alpha.txt").write_text("alpha\n", encoding="utf-8")
    (book / "ch2.txt").write_text("\ufeff第二章\r\n\r\nline\r\n", encoding="utf-8")
    (book / "ch10.txt").write_text("第十章\n", encoding="utf-8")
    (book / "meta.txt").write_text("\nSource: Example corpus\r\n", encoding="utf-8")

    spec = load_ingest_spec(
        _source_spec(
            tmp_path,
            items=["BookA", "BookZ"],
            assembler={
                "type": "merge_subdirs_to_md",
                "metadata_file": "meta.txt",
                "header_source_label": "Example",
            },
        )
    )
    runtime = _build_runtime(vault)

    report = run_ingest(runtime, spec, no_reindex=True)

    assert report.files_created == 1
    assert report.items_matched == 1
    assert report.missing_items == ["BookZ"]
    assert report.target_dir == "sample-project"
    assert report.dry_run is False

    target = vault / "raw" / "sample-project" / "BookA.md"
    document = target.read_text(encoding="utf-8")
    assert document.startswith("# BookA\n")
    assert "- **Source**: Example" in document
    assert "- **Metadata**: Source: Example corpus" in document
    assert document.count("Source: Example corpus") == 1
    assert "\r" not in document
    assert "第二章\n\nline" in document
    assert (
        document.index("## 10_a")
        < document.index("## alpha")
        < document.index("## ch2")
        < document.index("## ch10")
    )
    assert report.total_chars == len(document)

    second = run_ingest(runtime, spec, no_reindex=True)
    assert second.files_created == 0
    assert second.files_skipped_existing == 1


def test_ingest_skips_path_already_registered_in_manifest_and_rejects_corrupt_manifest(
    tmp_path: Path,
) -> None:
    vault = _make_vault(tmp_path / "vault")
    book = tmp_path / "corpus" / "BookA"
    book.mkdir(parents=True)
    (book / "text.txt").write_text("registered elsewhere\n", encoding="utf-8")

    raw_dir = vault / "raw"
    raw_dir.mkdir(parents=True)
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "files": {"sample-project/BookA.md": {"sha256": "deadbeef"}},
            }
        ),
        encoding="utf-8",
    )

    spec = load_ingest_spec(_source_spec(tmp_path, items=["BookA"]))
    runtime = _build_runtime(vault)

    report = run_ingest(runtime, spec, no_reindex=True)
    assert report.files_created == 0
    assert report.files_skipped_existing == 1
    assert not (raw_dir / "sample-project" / "BookA.md").exists()

    manifest_path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(IngestError, match="manifest"):
        run_ingest(runtime, spec, no_reindex=True)

    manifest_path.write_text(json.dumps({"version": 1, "files": []}), encoding="utf-8")
    with pytest.raises(IngestError, match="files"):
        run_ingest(runtime, spec, no_reindex=True)


def test_ingest_dry_run_writes_nothing(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path / "vault")
    book = tmp_path / "corpus" / "BookA"
    book.mkdir(parents=True)
    (book / "text.txt").write_text("dry run body\n", encoding="utf-8")

    spec = load_ingest_spec(_source_spec(tmp_path, items=["BookA"]))
    runtime = _build_runtime(vault)

    report = run_ingest(runtime, spec, dry_run=True)

    assert report.dry_run is True
    assert report.files_created == 0
    assert report.items_matched == 1
    assert report.total_chars > 0
    assert report.indexing.mode == "none"
    assert not (vault / "raw").exists()


def test_ingest_copy_as_is_custom_raw_dir_and_disabled_onnx_graceful_degradation(
    tmp_path: Path,
) -> None:
    vault = _make_vault(
        tmp_path / "vault",
        "raw_dir: custom-raw\nembedding_enabled: false\n",
    )
    volume = tmp_path / "corpus" / "vol1"
    volume.mkdir(parents=True)
    (volume / "intro.md").write_text("Intro one\n", encoding="utf-8")
    (volume / "extra.txt").write_text("Extra\n", encoding="utf-8")

    spec = load_ingest_spec(
        _source_spec(
            tmp_path,
            items=["vol1"],
            assembler={"type": "copy_as_is", "preserve_tree": True},
            indexing={"mode": "auto", "batch_size": 1},
        )
    )
    runtime = _build_runtime(vault)

    report = run_ingest(runtime, spec)

    assert report.indexing.mode == "both"
    assert report.indexing.vec_skipped_disabled is True
    assert report.indexing.vec_indexed == 0
    assert report.indexing.fts_indexed == 2
    assert report.indexing.batches >= 2
    assert (
        vault / "custom-raw" / "sample-project" / "vol1" / "intro.md"
    ).is_file()

    fts_vault = _make_vault(
        tmp_path / "fts-vault",
        "embedding_enabled: false\nraw_index_mode:\n  sample-project: fts_only\n",
    )
    fts_report = run_ingest(
        _build_runtime(fts_vault),
        load_ingest_spec(
            _source_spec(
                tmp_path,
                items=["vol1"],
                assembler={"type": "copy_as_is"},
                indexing={"mode": "auto", "batch_size": 1},
            )
        ),
    )
    assert fts_report.indexing.mode == "raw_fts"
    assert fts_report.indexing.vec_skipped_disabled is False

    conflict_corpus = tmp_path / "conflict"
    for name in ("dirA", "dirB"):
        (conflict_corpus / name).mkdir(parents=True)
        (conflict_corpus / name / "intro.md").write_text(f"{name}\n", encoding="utf-8")
    conflict_spec = load_ingest_spec(
        _write_spec(
            tmp_path / "conflict-spec",
            _base_spec(
                source={"type": "local_dir", "path": str(conflict_corpus)},
                items=["dirA", "dirB"],
                assembler={"type": "copy_as_is", "preserve_tree": False},
            ),
        )
    )
    with pytest.raises(IngestError, match="conflicting target files"):
        run_ingest(_build_runtime(tmp_path / "conflict-vault"), conflict_spec)


def test_ingest_rejects_symlink_escape_source_and_target(tmp_path: Path) -> None:
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("outside\n", encoding="utf-8")
    outside_dir = tmp_path / "outside-dir"
    outside_dir.mkdir()
    (outside_dir / "leak.txt").write_text("leak\n", encoding="utf-8")

    book = tmp_path / "corpus" / "BookA"
    book.mkdir(parents=True)
    (book / "text.txt").write_text("safe\n", encoding="utf-8")
    (book / "evil.txt").symlink_to(outside_file)

    spec = load_ingest_spec(
        _source_spec(
            tmp_path,
            items=["BookA"],
            assembler={"type": "copy_as_is"},
        )
    )
    with pytest.raises(IngestError, match="escapes the source root"):
        run_ingest(_build_runtime(_make_vault(tmp_path / "vault-a")), spec)

    (book / "evil.txt").unlink()
    (book / "linked").symlink_to(outside_dir, target_is_directory=True)
    with pytest.raises(IngestError, match="escapes the source root"):
        run_ingest(_build_runtime(_make_vault(tmp_path / "vault-b")), spec)

    (book / "linked").unlink()

    # Target side: ``raw/<project>`` resolving outside the raw tree.
    target_vault = _make_vault(tmp_path / "vault-c")
    (target_vault / "raw").mkdir(parents=True)
    (target_vault / "raw" / "sample-project").symlink_to(
        outside_dir, target_is_directory=True
    )
    merge_spec = load_ingest_spec(_source_spec(tmp_path, items=["BookA"]))
    with pytest.raises(IngestError, match="symlink"):
        run_ingest(_build_runtime(target_vault), merge_spec, no_reindex=True)

    # Target side: dangling symlink where the document should land.
    dangling_vault = _make_vault(tmp_path / "vault-d")
    dangling_dir = dangling_vault / "raw" / "sample-project"
    dangling_dir.mkdir(parents=True)
    (dangling_dir / "BookA.md").symlink_to(tmp_path / "missing-target")
    with pytest.raises(IngestError, match="symlink"):
        run_ingest(_build_runtime(dangling_vault), merge_spec, no_reindex=True)


def _git(args: list[str], cwd: Path | None = None) -> None:
    completed = subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr


def _make_bare_repo(tmp_path: Path) -> str:
    work = tmp_path / "origin-work"
    work.mkdir()
    _git(["init", "-q", "-b", "main"], cwd=work)
    _git(["config", "user.email", "test@example.invalid"], cwd=work)
    _git(["config", "user.name", "Ingest Tests"], cwd=work)
    files = {
        "README.md": "root readme\n",
        "sources/BookA/text.txt": "Ancient text of BookA\n",
        "sources/BookB/text.txt": "Ancient text of BookB\n",
        "docs/guide.md": "Guide body\n",
    }
    for rel_path, content in files.items():
        path = work / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(["add", "-A"], cwd=work)
    _git(["commit", "-q", "-m", "seed"], cwd=work)
    bare = tmp_path / "origin.git"
    _git(["clone", "-q", "--bare", str(work), str(bare)])
    return f"file://{bare}"


def test_ingest_git_sparse_offline_bare_repo_subdirs_single_file_and_root_dot(
    tmp_path: Path,
) -> None:
    repo = _make_bare_repo(tmp_path)

    merge_vault = _make_vault(tmp_path / "merge-vault")
    merge_spec = load_ingest_spec(
        _write_spec(
            tmp_path,
            _base_spec(
                source={"type": "git_sparse", "repo": repo, "root_path": "sources"},
                items=["BookA", "MissingBook"],
                assembler={"type": "merge_subdirs_to_md"},
            ),
        )
    )
    runtime = _build_runtime(merge_vault)
    report = run_ingest(runtime, merge_spec)

    assert report.files_created == 1
    assert report.missing_items == ["MissingBook"]
    assert report.indexing.fts_indexed >= 1
    assert report.indexing.vec_skipped_disabled is True
    hits = runtime.raw_indexer.search_raw("Ancient", project="sample-project")
    assert hits["total"] >= 1
    assert "Ancient text of BookA" in hits["items"][0]["text"]

    single_vault = _make_vault(tmp_path / "single-vault")
    single_spec = load_ingest_spec(
        _write_spec(
            tmp_path / "single",
            _base_spec(
                source={"type": "git_sparse", "repo": repo, "root_path": "docs"},
                items=["guide.md"],
                assembler={"type": "copy_as_is"},
            ),
        )
    )
    single_report = run_ingest(_build_runtime(single_vault), single_spec, no_reindex=True)
    assert single_report.files_created == 1
    assert (single_vault / "raw" / "sample-project" / "guide.md").is_file()

    root_vault = _make_vault(tmp_path / "root-vault")
    root_spec = load_ingest_spec(
        _write_spec(
            tmp_path / "root",
            _base_spec(
                source={"type": "git_sparse", "repo": repo},
                items=["*"],
                assembler={"type": "copy_as_is"},
            ),
        )
    )
    root_report = run_ingest(_build_runtime(root_vault), root_spec, no_reindex=True)
    assert root_report.files_created == 4
    created = root_vault / "raw" / "sample-project"
    assert (created / "README.md").is_file()
    assert (created / "sources" / "BookA" / "text.txt").is_file()
    assert (created / "docs" / "guide.md").is_file()


def test_ingest_no_reindex_flag_skips_indexing(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path / "vault")
    book = tmp_path / "corpus" / "BookA"
    book.mkdir(parents=True)
    (book / "text.txt").write_text("chapter body\n", encoding="utf-8")

    spec_dir = vault / "corpora"
    spec_dir.mkdir()
    spec_path = spec_dir / "sample.yaml"
    spec_path.write_text(
        _dump(
            _base_spec(
                source={"type": "local_dir", "path": "../../corpus"},
                subdir="deep/editions",
                items=["BookA"],
            )
        ),
        encoding="utf-8",
    )
    spec = load_ingest_spec(spec_path)
    runtime = _build_runtime(vault)

    report = run_ingest(runtime, spec, no_reindex=True)

    assert report.spec_path == "corpora/sample.yaml"
    assert report.vault_root == str(vault.resolve())
    assert report.target_dir == "sample-project/deep/editions"
    assert report.indexing.mode == "none"
    assert report.indexing.fts_indexed == 0
    assert report.files_created == 1
    assert asdict(report)["target_dir"] == "sample-project/deep/editions"
    assert (
        vault / "raw" / "sample-project" / "deep" / "editions" / "BookA.md"
    ).is_file()


def test_ingest_batched_vec_stage_when_vectors_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault = _make_vault(tmp_path / "vault")
    book = tmp_path / "corpus" / "BookA"
    book.mkdir(parents=True)
    (book / "text.txt").write_text("vector body\n", encoding="utf-8")

    spec = load_ingest_spec(_source_spec(tmp_path, items=["BookA"]))
    runtime = _build_runtime(vault)
    runtime.embeddings.enabled = True
    runtime.store.vector_backend.enabled = True

    fts_batches = [
        {"manifest_registered": 2, "fts_indexed": 2},
        {"manifest_registered": 0, "fts_indexed": 0},
    ]
    vec_batches = [{"vec_indexed": 2}, {"vec_indexed": 1}, {"vec_indexed": 0}]
    calls: list[str] = []

    def fake_reindex(
        stage: str, full: bool = False, max_files: int | None = None
    ) -> dict[str, Any]:
        calls.append(stage)
        return (fts_batches if stage == "fts" else vec_batches).pop(0)

    monkeypatch.setattr(runtime.raw_indexer, "reindex_raw", fake_reindex)
    messages: list[str] = []

    report = run_ingest(runtime, spec, progress_cb=messages.append)

    assert report.indexing.mode == "both"
    assert report.indexing.vec_indexed == 3
    assert report.indexing.vec_skipped_disabled is False
    assert report.indexing.batches >= 3
    assert calls.count("vec") == 3
    assert any("vec batch" in message for message in messages)


def test_ingest_exclude_removes_matching_entries(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path / "vault")
    for name in ("vol1", "vol2", "vol3"):
        volume = tmp_path / "corpus" / name
        volume.mkdir(parents=True)
        (volume / "text.txt").write_text(f"{name} body\n", encoding="utf-8")

    spec = load_ingest_spec(
        _source_spec(
            tmp_path,
            items=["vol*"],
            exclude=["vol2"],
            assembler={"type": "merge_subdirs_to_md"},
        )
    )
    runtime = _build_runtime(vault)

    report = run_ingest(runtime, spec, no_reindex=True)

    assert report.items_matched == 2
    assert report.files_created == 2
    target = vault / "raw" / "sample-project"
    assert (target / "vol1.md").is_file()
    assert (target / "vol3.md").is_file()
    assert not (target / "vol2.md").exists()

    glob_spec = load_ingest_spec(
        _source_spec(
            tmp_path,
            items=["vol*"],
            exclude=["vol?"],
            assembler={"type": "merge_subdirs_to_md"},
        )
    )
    glob_report = run_ingest(runtime, glob_spec, no_reindex=True)

    assert glob_report.items_matched == 0
    assert glob_report.files_created == 0

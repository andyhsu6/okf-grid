"""Two-stage raw indexer and OKF v0.3 vault linter tests."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import numpy as np

from okf_grid.config import load_vault_config
from okf_grid.embeddings import NullEmbeddingAdapter
from okf_grid.lint import VaultLinter, lint_wiki_bundle
from okf_grid.lock import VaultLock
from okf_grid.raw_indexer import RawIndexer, chunk_text_with_lines
from okf_grid.schema_registry import SchemaRegistry
from okf_grid.store import IndexStore
from okf_grid.sync import SyncReport, SyncScheduler
from okf_grid.tokenizer import ThreadSafeTokenizer
from okf_grid.yaml_io import read_markdown


def _write(root: Path, rel_path: str, text: str) -> None:
    path = root / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _unit(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


class _FakeEmbeddings:
    enabled = True
    dim = 4
    model_id = "fake"
    model_sha256 = "fake-sha"

    def __init__(self, lock: VaultLock | None = None) -> None:
        self._lock = lock
        self.lock_states: list[bool] = []

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if self._lock is not None:
            self.lock_states.append(self._lock.is_locked)
        return np.asarray([_unit([1.0, 0.0, 0.0, 0.0]) for _ in texts], dtype=np.float32)


def _env(
    tmp_path: Path,
    *,
    vectors: bool = False,
    lock: VaultLock | None = None,
    embeddings: Any | None = None,
) -> tuple[Any, IndexStore, VaultLock, SyncScheduler, ThreadSafeTokenizer, Any]:
    config = load_vault_config(tmp_path)
    config.wiki_dir.mkdir(parents=True, exist_ok=True)
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    store = IndexStore(
        tmp_path / "index.db", vector_dim=4 if vectors else 0, enable_vectors=vectors
    )
    if vectors:
        store.init_schema("fake", 4, "fake-sha")
    else:
        store.init_schema("null", 0, "")
    lock = lock or VaultLock(config.lock_path)
    registry = SchemaRegistry(config.schemas_dir, config.strict_schema)
    tokenizer = ThreadSafeTokenizer()
    if embeddings is None:
        embeddings = _FakeEmbeddings(lock) if vectors else NullEmbeddingAdapter()
    scheduler = SyncScheduler(config, store, lock, registry, tokenizer, embeddings)
    return config, store, lock, scheduler, tokenizer, embeddings


def test_chunker_enforces_hard_max_on_unbroken_line_and_tracks_line_numbers() -> None:
    minified = json.dumps({"data": "x" * 1150})
    assert "\n" not in minified
    assert len(minified) > 1000

    chunks = chunk_text_with_lines(minified)
    assert chunks
    for chunk in chunks:
        assert len(chunk.text) <= 350
        assert chunk.start_line == 1
        assert chunk.end_line == 1

    lines = [f"paragraph {index} " + "y" * 80 for index in range(12)]
    text = "\n".join(lines)
    src = text.split("\n")
    multi = chunk_text_with_lines(text)
    assert len(multi) >= 2
    for chunk in multi:
        assert 1 <= chunk.start_line <= chunk.end_line <= len(src)
        assert chunk.text == "\n".join(src[chunk.start_line - 1 : chunk.end_line])
    assert multi[-1].end_line == len(src)


def test_manifest_append_only_skips_manifest_and_dotfiles_and_detects_drift(
    tmp_path: Path,
) -> None:
    config, store, lock, scheduler, tokenizer, embeddings = _env(tmp_path, vectors=True)
    raw = config.raw_dir

    _write(raw, "docs/a.md", "# Doc A\n\nhello world\n")
    _write(raw, "notes/b.txt", "battle history notes\n")
    _write(raw, "scenes/c.tres", "[gd_scene]\n")
    (raw / "bin").mkdir(parents=True, exist_ok=True)
    (raw / "bin" / "d.bin").write_bytes(b"\x00\x01\x02")
    (raw / ".DS_Store").write_bytes(b"junk")
    _write(raw, ".hidden/x.txt", "hidden\n")

    indexer = RawIndexer(config, store, lock, tokenizer, embeddings)
    indexer.reindex_raw(stage="both")

    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["files"]) == {
        "docs/a.md",
        "notes/b.txt",
        "scenes/c.tres",
        "bin/d.bin",
    }
    assert "manifest.json" not in manifest["files"]
    assert ".DS_Store" not in manifest["files"]
    assert ".hidden/x.txt" not in manifest["files"]
    hash_a = manifest["files"]["docs/a.md"]["sha256"]

    conn = store.connect()
    try:
        raw_files = {str(row[0]) for row in conn.execute("SELECT rel_path FROM raw_files")}
        chunk_ids = [
            int(row[0])
            for row in conn.execute(
                "SELECT chunk_id FROM raw_chunks WHERE rel_path = 'notes/b.txt'"
            )
        ]
    finally:
        conn.close()
    assert raw_files == {"docs/a.md", "notes/b.txt", "scenes/c.tres"}
    assert chunk_ids

    # Append-only: changing a registered file must not rewrite its manifest hash.
    _write(raw, "docs/a.md", "# Doc A\n\nhello world CHANGED\n")
    indexer.reindex_raw(stage="both")
    manifest_after = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_after["files"]["docs/a.md"]["sha256"] == hash_a

    linter = VaultLinter(config, store, lock, scheduler)
    report = linter.run()
    drift = [item for item in report["warnings"] if item["code"] == "raw_sha256_drift"]
    assert drift
    assert any(item["path"] == "docs/a.md" for item in drift)

    # Deleting a raw file removes its file/chunk/FTS/vector rows cleanly.
    (raw / "notes" / "b.txt").unlink()
    indexer.reindex_raw(stage="both")
    placeholders = ",".join("?" for _ in chunk_ids)
    conn = store.connect()
    try:
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM raw_files WHERE rel_path = 'notes/b.txt'"
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM raw_chunks WHERE rel_path = 'notes/b.txt'"
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                f"SELECT COUNT(*) FROM raw_fts WHERE rowid IN ({placeholders})",
                chunk_ids,
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                f"SELECT COUNT(*) FROM raw_vec WHERE chunk_id IN ({placeholders})",
                chunk_ids,
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_two_stage_resumable_and_fts_only_mode_no_starvation(tmp_path: Path) -> None:
    config, store, lock, _scheduler, tokenizer, _ = _env(
        tmp_path, vectors=True, embeddings=None
    )
    config.raw_index_mode = {"cold-books": "fts_only"}
    embeddings = _FakeEmbeddings(lock)

    _write(config.raw_dir, "cold-books/a.txt", "cold archive stale knowledge\n")
    _write(config.raw_dir, "shared-history/b.txt", "shared history battle chronicle\n")

    indexer = RawIndexer(config, store, lock, tokenizer, embeddings)
    fts = indexer.reindex_raw(stage="fts")
    assert fts["fts_indexed"] == 2

    hits = indexer.search_raw("battle")
    assert any(item["rel_path"] == "shared-history/b.txt" for item in hits["items"])

    def file_state() -> dict[str, tuple[int, int]]:
        conn = store.connect()
        try:
            return {
                str(row["rel_path"]): (int(row["fts_indexed"]), int(row["vec_indexed"]))
                for row in conn.execute(
                    "SELECT rel_path, fts_indexed, vec_indexed FROM raw_files"
                )
            }
        finally:
            conn.close()

    assert file_state()["shared-history/b.txt"] == (1, 0)
    assert file_state()["cold-books/a.txt"] == (1, 0)

    embeddings.lock_states.clear()
    vec = indexer.reindex_raw(stage="vec", max_files=1)
    assert vec["vec_indexed"] == 1
    assert embeddings.lock_states
    assert all(state is False for state in embeddings.lock_states)

    def vec_state() -> dict[str, int]:
        conn = store.connect()
        try:
            return {
                str(row["rel_path"]): int(row["vec_indexed"])
                for row in conn.execute("SELECT rel_path, vec_indexed FROM raw_files")
            }
        finally:
            conn.close()

    assert vec_state()["shared-history/b.txt"] == 1
    assert vec_state()["cold-books/a.txt"] == 0

    again = indexer.reindex_raw(stage="vec")
    assert again["vec_indexed"] == 0


def test_search_raw_path_prefix_oversampling_and_coverage(tmp_path: Path) -> None:
    config, store, lock, scheduler, tokenizer, embeddings = _env(tmp_path, vectors=True)
    raw = config.raw_dir

    _write(raw, "shared-history/sub/x.txt", "zebra\n")
    for index in range(8):
        _write(raw, f"other/pile/y{index}.txt", "zebra " * 20)
    (raw / ".DS_Store").write_bytes(b"junk")

    indexer = RawIndexer(config, store, lock, tokenizer, embeddings)
    indexer.reindex_raw(stage="fts")

    prefixed = indexer.search_raw("zebra", path_prefix="shared-history/sub/", top_k=3)
    assert prefixed["items"]
    assert all(
        item["rel_path"].startswith("shared-history/sub/")
        for item in prefixed["items"]
    )

    global_hits = indexer.search_raw("zebra", top_k=3)
    assert any(
        item["rel_path"].startswith("other/pile/") for item in global_hits["items"]
    )

    _write(
        config.wiki_dir,
        "proj/cite.md",
        "---\ntype: concept\ntitle: Cite\n---\nSee [raw](raw://shared-history/sub/x.txt)\n",
    )
    scheduler.ensure_synced(force=True)

    coverage = indexer.coverage()
    assert coverage["total_files"] == 9
    assert "shared-history/sub/x.txt" in coverage["cited_files"]
    assert "other/pile/y0.txt" in coverage["uncited_files"]
    assert coverage["cited_count"] == 1


class _RecordingLock(VaultLock):
    def __init__(self, lock_path: Path) -> None:
        super().__init__(lock_path)
        self.enter_count = 0

    def __enter__(self) -> Self:
        self.enter_count += 1
        super().__enter__()
        return self


class _SpySync(SyncScheduler):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.invalidated = False
        self.marker_seen: list[bool] = []

    def invalidate_ttl(self) -> None:
        self.invalidated = True
        super().invalidate_ttl()

    def ensure_synced(self, force: bool = False) -> SyncReport:
        self.marker_seen.append(self.config.dirty_marker_path.exists())
        return super().ensure_synced(force=force)


def test_lint_okf_codes_severities_fix_and_external_hook(tmp_path: Path) -> None:
    config = load_vault_config(tmp_path)
    wiki = config.wiki_dir
    wiki.mkdir(parents=True, exist_ok=True)
    config.raw_dir.mkdir(parents=True, exist_ok=True)

    _write(wiki, "index.md", "---\nokf_version: 0.3\ntitle: Root\n---\n# Root\n")
    _write(wiki, "log.md", "---\ntype: concept\n---\n# Log\n")
    _write(wiki, "sub/index.md", "---\ntitle: Sub\n---\n# Sub\n")
    _write(wiki, "card2.md", "---\ntype: concept\ntitle: Card Two\n---\n# Two\n")
    _write(
        wiki,
        "card.md",
        "---\n"
        "type: concept\n"
        "title: Card\n"
        "description: Desc\n"
        "status: stable\n"
        "superseded_by: /card2.md\n"
        "stale_after: 2020-01-01T00:00:00Z\n"
        "generated:\n"
        '  by: "agent:bot"\n'
        '  at: "2026-01-01T00:00:00Z"\n'
        "---\n"
        "# Card\n"
        "See [missing](nope.md) and [ok](card2.md).\n"
        "[src](repo://myrepo/missing.txt)\n",
    )
    _write(wiki, "broken.md", "---\ntype: [unterminated\n---\n# Broken\n")

    (config.raw_dir / "data.txt").write_text("hello", encoding="utf-8")
    manifest = {
        "version": 1,
        "files": {
            "data.txt": {
                "sha256": "deadbeef",
                "size_bytes": 5,
                "registered_at": "2026-01-01T00:00:00Z",
            }
        },
    }
    (config.raw_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    config.repo_roots = {"myrepo": tmp_path / "repo"}
    (tmp_path / "repo").mkdir()
    config.external_validator_cmd = [
        sys.executable,
        "-c",
        "import sys; print(sys.argv[1])",
    ]

    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")
    lock = _RecordingLock(config.lock_path)
    registry = SchemaRegistry(config.schemas_dir, config.strict_schema)
    tokenizer = ThreadSafeTokenizer()
    scheduler = _SpySync(
        config, store, lock, registry, tokenizer, NullEmbeddingAdapter()
    )
    linter = VaultLinter(config, store, lock, scheduler)

    now = datetime(2026, 12, 9, tzinfo=UTC)
    report = linter.run(now_utc=now, run_external=True)

    error_codes = {item["code"] for item in report["errors"]}
    warning_codes = {item["code"] for item in report["warnings"]}
    info_codes = {item["code"] for item in report["info"]}

    assert {"E004", "E006", "E002"}.issubset(error_codes)
    assert "sync_error" in error_codes
    assert {"W115", "W123"}.issubset(warning_codes)
    assert "I201" in info_codes
    assert "raw_sha256_drift" in warning_codes
    assert "repo_source_missing" in warning_codes
    assert "orphan_pages" in info_codes
    assert "orphan_pages" not in warning_codes

    external = report["external"]
    assert external is not None
    assert external["returncode"] == 0
    assert external["cmd"][-1] == str(wiki)
    assert str(wiki) in external["stdout"]

    fix_report = linter.run(now_utc=now, fix=True)
    assert "index.md" in fix_report["fixed_files"]
    assert lock.enter_count >= 1
    assert scheduler.invalidated is True
    assert scheduler.marker_seen[-1] is True

    fixed_doc = read_markdown(wiki / "index.md")
    assert fixed_doc.frontmatter["okf_version"] == "0.3"

    card_doc = read_markdown(wiki / "card.md")
    assert card_doc.frontmatter["generated"]["at"] == "2026-01-01T00:00:00Z"


def test_v02_missing_vs_fallback_superseded_by_path_resolution(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _write(wiki, "index.md", '---\nokf_version: "0.2"\ntitle: Root\n---\n# Root\n')
    _write(wiki, "target.md", "---\ntype: concept\ntitle: Target\n---\n# Target\n")

    def write_card(rel_path: str, superseded_by: str) -> None:
        _write(
            wiki,
            rel_path,
            "---\n"
            "type: concept\n"
            "title: Card\n"
            "status: deprecated\n"
            f"superseded_by: {superseded_by}\n"
            "---\n"
            "# Card\n",
        )

    write_card("card_missing.md", "gone.md")
    write_card("sub/card_fallback.md", "target.md")
    write_card("card_escape.md", "../escape.md")

    result = lint_wiki_bundle(wiki)
    warnings = result["warnings"]

    def codes_for(rel_path: str) -> set[str]:
        return {item["code"] for item in warnings if item["path"] == rel_path}

    assert "W116" in codes_for("card_missing.md")
    assert "W119" not in codes_for("card_missing.md")
    assert "W119" in codes_for("sub/card_fallback.md")
    assert "W116" not in codes_for("sub/card_fallback.md")
    assert not ({"W116", "W119"} & codes_for("card_escape.md"))


def test_thematic_break_is_not_frontmatter_for_reserved_files(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _write(wiki, "index.md", '---\nokf_version: "0.3"\n---\n# Root\n')
    _write(wiki, "sub/index.md", "----\n# Sub\n")
    _write(wiki, "log.md", "----\n# Log\n## 2026-12-09\n- entry\n")

    result = lint_wiki_bundle(wiki)
    codes = {item["code"] for item in result["errors"]}
    assert "E004" not in codes
    assert "E006" not in codes


def test_sources_entry_missing_resource_warns_w106_and_skips_id(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _write(wiki, "index.md", '---\nokf_version: "0.3"\n---\n# Root\n')
    _write(
        wiki,
        "card.md",
        "---\ntype: concept\ntitle: Card\nsources:\n  - id: s1\n---\n# Card\n[^s1]\n",
    )

    result = lint_wiki_bundle(wiki)
    codes = {item["code"] for item in result["warnings"]}
    assert "W106" in codes
    # The id of a source without a resource must not satisfy the footnote.
    assert "W108" in codes


def test_attested_computation_missing_runtime_and_block_w111_w112_i205(
    tmp_path: Path,
) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _write(wiki, "index.md", '---\nokf_version: "0.3"\n---\n# Root\n')
    _write(
        wiki,
        "card.md",
        "---\ntype: Attested Computation\ntitle: Card\n---\n# Card\n",
    )

    result = lint_wiki_bundle(wiki)
    codes = {item["code"] for item in result["warnings"]} | {
        item["code"] for item in result["info"]
    }
    assert {"W111", "W112", "I205"}.issubset(codes)


def test_fix_rewrites_card_title_and_preserves_generated_at(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    _write(wiki, "index.md", '---\nokf_version: "0.3"\n---\n# Root\n')
    _write(
        wiki,
        "card.md",
        "---\n"
        "type: concept\n"
        "title: 123\n"
        "generated:\n"
        '  by: "okf-grid/0.1.0"\n'
        '  at: "2026-01-01T00:00:00Z"\n'
        "---\n"
        "# Card\n",
    )

    result = lint_wiki_bundle(wiki, fix=True)
    assert "card.md" in result["fixed_files"]

    raw = (wiki / "card.md").read_text(encoding="utf-8")
    assert 'at: "2026-01-01T00:00:00Z"' in raw

    doc = read_markdown(wiki / "card.md")
    assert doc.frontmatter["title"] == "123"
    assert doc.frontmatter["generated"]["at"] == "2026-01-01T00:00:00Z"


def test_lint_reports_e002_on_non_utf8_markdown_and_rejects_manifest_escape(
    tmp_path: Path,
) -> None:
    config, store, lock, scheduler, _tokenizer, _embeddings = _env(tmp_path)
    wiki = config.wiki_dir
    _write(wiki, "index.md", '---\nokf_version: "0.3"\n---\n# Root\n')
    (wiki / "bad_bytes.md").write_bytes(b"\xff\xfe\x00invalid utf-8")

    # Place a real file outside raw_dir with a matching hash in manifest.json.
    outside = tmp_path / "secret.txt"
    outside.write_text("outside", encoding="utf-8")
    from okf_grid.yaml_io import file_sha256

    manifest = {
        "version": 1,
        "files": {
            "../secret.txt": {
                "sha256": file_sha256(outside),
                "size_bytes": outside.stat().st_size,
                "registered_at": "2026-01-01T00:00:00Z",
            }
        },
    }
    (config.raw_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    linter = VaultLinter(config, store, lock, scheduler)
    report = linter.run()
    e002_paths = {
        item["path"] for item in report["errors"] if item["code"] == "E002"
    }
    drift_paths = {
        item["path"]
        for item in report["warnings"]
        if item["code"] == "raw_sha256_drift"
    }
    assert "bad_bytes.md" in e002_paths
    assert "../secret.txt" in drift_paths

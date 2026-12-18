"""Full sync + hybrid search integration tests: TTL/dirty sentinels, isolation, RRF, supersede."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from okf_grid.config import load_vault_config
from okf_grid.embeddings import NullEmbeddingAdapter
from okf_grid.lock import VaultLock
from okf_grid.okf_adapters import OKFv03Adapter
from okf_grid.schema_registry import SchemaRegistry
from okf_grid.search import (
    RAW_VISUAL_ASSET_EXTENSIONS,
    HybridSearcher,
    is_stale_timestamp,
)
from okf_grid.store import IndexStore, PageRecord
from okf_grid.sync import SyncReport, SyncScheduler
from okf_grid.tokenizer import ThreadSafeTokenizer


def _write(wiki: Path, rel_path: str, text: str) -> None:
    path = wiki / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _sync_env(tmp_path: Path, ttl: float = 0.0) -> tuple[Any, IndexStore, SyncScheduler]:
    config = load_vault_config(tmp_path)
    config.sync_ttl_sec = ttl
    config.wiki_dir.mkdir(parents=True, exist_ok=True)
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")
    lock = VaultLock(config.lock_path)
    registry = SchemaRegistry(config.schemas_dir, config.strict_schema)
    tokenizer = ThreadSafeTokenizer()
    scheduler = SyncScheduler(
        config, store, lock, registry, tokenizer, NullEmbeddingAdapter()
    )
    return config, store, scheduler


def test_fresh_scheduler_syncs_when_monotonic_uptime_is_below_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("okf_grid.sync.time.monotonic", lambda: 1.0)
    config, _store, scheduler = _sync_env(tmp_path, ttl=60.0)
    _write(
        config.wiki_dir,
        "proj/first.md",
        "---\ntype: concept\ntitle: First\n---\n# First\n",
    )

    first = scheduler.ensure_synced(force=False)
    assert first.indexed == 1

    _write(
        config.wiki_dir,
        "proj/second.md",
        "---\ntype: concept\ntitle: Second\n---\n# Second\n",
    )
    scheduler.invalidate_ttl()
    second = scheduler.ensure_synced(force=False)
    assert second.indexed == 1

    def _unexpected_scan(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("TTL cache should skip scanning the wiki")

    monkeypatch.setattr("okf_grid.sync.read_bundle_adapter", _unexpected_scan)
    cached = scheduler.ensure_synced(force=False)
    assert cached.indexed == 0


def test_sync_skips_reserved_dotfiles_untyped_drafts_and_consumes_okf_scalars(
    tmp_path: Path,
) -> None:
    config, store, scheduler = _sync_env(tmp_path)
    wiki = config.wiki_dir

    _write(wiki, "index.md", '---\ntype: concept\nokf_version: "0.9"\n---\n# Index\n')
    _write(wiki, "log.md", "---\ntype: concept\n---\n# Log\n")
    _write(wiki, ".hidden/x.md", "---\ntype: concept\n---\n# Hidden\n")
    _write(wiki, "draft.md", "---\ntitle: Draft\n---\n# Draft without type\n")
    _write(
        wiki,
        "ranged.md",
        "---\n"
        "type: concept\n"
        "tags: ranged\n"
        "verified:\n"
        '  by: "human:alice"\n'
        '  at: "2026-01-01T00:00:00Z"\n'
        "sources:\n"
        '  resource: "raw://notes"\n'
        "---\n"
        "# Ranged\n",
    )

    report = scheduler.ensure_synced(force=True)

    assert any("0.9" in warning for warning in report.warnings)

    conn = store.connect()
    try:
        rows = {str(row["rel_path"]): dict(row) for row in conn.execute("SELECT * FROM pages")}
    finally:
        conn.close()

    assert set(rows) == {"ranged.md"}
    assert rows["ranged.md"]["trust_tier"] == "human-reviewed"
    assert json.loads(rows["ranged.md"]["tags_json"]) == ["ranged"]


def test_sync_isolates_broken_yaml_duplicate_id_and_duplicate_alias(tmp_path: Path) -> None:
    config, store, scheduler = _sync_env(tmp_path)
    wiki = config.wiki_dir

    _write(wiki, "good.md", "---\ntype: concept\ntitle: Good\n---\n# Good\n")
    _write(wiki, "broken.md", "---\ntype: concept\ntitle: [unterminated\n---\n# Broken\n")
    _write(wiki, "dup_a.md", "---\ntype: concept\nx-kb-id: same-id\n---\n# A\n")
    _write(wiki, "dup_b.md", "---\ntype: concept\nx-kb-id: same-id\n---\n# B\n")
    _write(wiki, "alias_a.md", "---\ntype: concept\nx-kb-aliases: [shared]\n---\n# AA\n")
    _write(wiki, "alias_b.md", "---\ntype: concept\nx-kb-aliases: [shared]\n---\n# AB\n")

    report = scheduler.ensure_synced(force=True)
    assert report.errors >= 3

    def error_kinds() -> dict[str, str]:
        conn = store.connect()
        try:
            return {
                str(row["rel_path"]): str(row["error_kind"])
                for row in conn.execute("SELECT * FROM sync_errors")
            }
        finally:
            conn.close()

    def page_paths() -> set[str]:
        conn = store.connect()
        try:
            return {str(row[0]) for row in conn.execute("SELECT rel_path FROM pages")}
        finally:
            conn.close()

    errors = error_kinds()
    assert errors.get("broken.md") == "yaml_error"
    assert errors.get("dup_b.md") == "duplicate_id"
    assert errors.get("alias_b.md") == "duplicate_alias"
    assert "good.md" in page_paths()

    # Fixing the malformed card and deleting a duplicate clears their rows.
    _write(wiki, "broken.md", "---\ntype: concept\ntitle: Fixed\n---\n# Fixed\n")
    (wiki / "dup_b.md").unlink()
    scheduler.ensure_synced(force=True)

    errors = error_kinds()
    assert "broken.md" not in errors
    assert "dup_b.md" not in errors
    assert "broken.md" in page_paths()


def test_sync_handles_rename_same_card_alias_dedup_and_deprecated_release(
    tmp_path: Path,
) -> None:
    config, store, scheduler = _sync_env(tmp_path)
    wiki = config.wiki_dir

    card = (
        "---\n"
        "type: person\n"
        "x-kb-id: cao-cao\n"
        "x-kb-aliases: [孟德]\n"
        "x-kb-attrs:\n"
        "  courtesy_name: 孟德\n"
        "---\n"
        "# 曹操\n"
    )
    _write(wiki, "proj/a-v1.md", card)
    first = scheduler.ensure_synced(force=True)
    assert first.errors == 0

    def alias_count() -> int:
        conn = store.connect()
        try:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM aliases WHERE page_id = 'cao-cao'"
                ).fetchone()[0]
            )
        finally:
            conn.close()

    assert alias_count() == 1

    (wiki / "proj/a-v1.md").unlink()
    _write(wiki, "proj/a-v2.md", card)
    renamed = scheduler.ensure_synced(force=True)
    assert renamed.errors == 0
    assert alias_count() == 1

    conn = store.connect()
    try:
        rel = conn.execute(
            "SELECT rel_path FROM pages WHERE id = 'cao-cao'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert rel == "proj/a-v2.md"

    deprecated = card.replace("type: person", "type: person\nstatus: deprecated")
    _write(wiki, "proj/a-v2.md", deprecated)
    scheduler.ensure_synced(force=True)
    assert alias_count() == 0


def test_sync_hydrates_rjieba_derives_defaults_and_preserves_concurrent_dirty_marker(
    tmp_path: Path,
) -> None:
    config, store, scheduler = _sync_env(tmp_path, ttl=60.0)
    wiki = config.wiki_dir

    _write(
        wiki,
        "card.md",
        "---\ntype: concept\ntitle: Root Card\nx-kb-aliases: [根卡]\n---\n# Root\n",
    )
    scheduler.ensure_synced(force=True)

    conn = store.connect()
    try:
        row = conn.execute(
            "SELECT id, project FROM pages WHERE rel_path = 'card.md'"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["id"] == "card"
    assert row["project"] == "_default"
    assert "根卡" in scheduler.tokenizer._added_words

    # A dirty marker bypasses the TTL fast path.
    _write(wiki, "card.md", "---\ntype: concept\ntitle: Renamed Root\n---\n# Root\n")
    os.utime(wiki / "card.md", None)
    config.dirty_marker_path.parent.mkdir(parents=True, exist_ok=True)
    config.dirty_marker_path.write_text("dirty", encoding="utf-8")

    report = scheduler.ensure_synced()
    assert report.indexed >= 1
    assert not config.dirty_marker_path.exists()

    conn = store.connect()
    try:
        title = conn.execute(
            "SELECT title FROM pages WHERE rel_path = 'card.md'"
        ).fetchone()[0]
    finally:
        conn.close()
    assert title == "Renamed Root"

    # If the sentinel is re-touched mid-scan, it must not be unlinked.
    _write(wiki, "new.md", "---\ntype: concept\ntitle: New\n---\n# New\n")
    config.dirty_marker_path.write_text("dirty", encoding="utf-8")

    class _RetouchScheduler(SyncScheduler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.retouched = False

        def _prepare_candidate(
            self,
            rel_posix: str,
            path: Path,
            mtime_ns: int,
            size_bytes: int,
            adapter: Any,
        ) -> Any:
            result = super()._prepare_candidate(
                rel_posix, path, mtime_ns, size_bytes, adapter
            )
            if not self.retouched:
                self.retouched = True
                marker = self.config.dirty_marker_path
                marker.unlink(missing_ok=True)
                marker.write_text("re-touched", encoding="utf-8")
                stat = marker.stat()
                os.utime(
                    marker,
                    ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000),
                )
            return result

    retouch = _RetouchScheduler(
        config,
        store,
        VaultLock(config.lock_path),
        SchemaRegistry(config.schemas_dir, config.strict_schema),
        scheduler.tokenizer,
        NullEmbeddingAdapter(),
    )
    retouch.ensure_synced()
    assert retouch.retouched is True
    assert config.dirty_marker_path.exists()


def _unit(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


class _FixedEmbeddings:
    enabled = True
    dim = 4
    model_id = "fake"
    model_sha256 = "fake-sha"

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return np.asarray(
            [_unit([1.0, 0.0, 0.0, 0.0]) for _ in texts], dtype=np.float32
        )


class _StubSync:
    def ensure_synced(self, force: bool = False) -> SyncReport:
        return SyncReport()


def _seed_page(
    store: IndexStore,
    conn: Any,
    *,
    page_id: str,
    rel_path: str,
    project: str,
    title: str,
    body: str,
    aliases: list[tuple[str, str]],
    embedding: np.ndarray,
    status: str = "stable",
    stale_after: str | None = None,
) -> None:
    record = PageRecord(
        id=page_id,
        rel_path=rel_path,
        sha256="a" * 64,
        mtime_ns=1,
        size_bytes=len(body),
        type="concept",
        title=title,
        description=f"{title} description",
        project=project,
        status=status,
        superseded_by=None,
        trust_tier="human-reviewed",
        generated_at=None,
        stale_after=stale_after,
        tags=["tag"],
        aliases=[alias for alias, _ in aliases],
        attrs={},
        body=body,
    )
    store.upsert_page_record(
        conn,
        record,
        aliases,
        [],
        (title, " ".join(alias for alias, _ in aliases), body),
        embedding,
    )


def test_hybrid_search_alias_pin_and_shared_projects_priority(tmp_path: Path) -> None:
    config = load_vault_config(tmp_path)
    config.shared_projects = ("demo-game", "shared-history")
    store = IndexStore(tmp_path / "index.db", vector_dim=4)
    store.init_schema("fake", 4, "fake-sha")

    conn = store.connect()
    try:
        _seed_page(
            store,
            conn,
            page_id="archer",
            rel_path="demo-game/archer.md",
            project="demo-game",
            title="Archer",
            body="archer unit tower defence",
            aliases=[("archer", "x-kb-aliases")],
            embedding=_unit([1.0, 0.0, 0.0, 0.0]),
        )
        _seed_page(
            store,
            conn,
            page_id="war",
            rel_path="shared-history/war.md",
            project="shared-history",
            title="Great War",
            body="archer archer shared history",
            aliases=[("cao", "x-kb-aliases")],
            embedding=_unit([0.0, 1.0, 0.0, 0.0]),
        )
        _seed_page(
            store,
            conn,
            page_id="other",
            rel_path="other-proj/x.md",
            project="other-proj",
            title="Other",
            body="unrelated other",
            aliases=[("other", "x-kb-aliases")],
            embedding=_unit([0.0, 0.0, 1.0, 0.0]),
        )
        conn.commit()
    finally:
        conn.close()

    searcher = HybridSearcher(
        config, store, _StubSync(), ThreadSafeTokenizer(), _FixedEmbeddings()
    )

    pinned = searcher.search_wiki("archer")
    assert pinned["items"][0]["id"] == "archer"
    assert "alias" in pinned["items"][0]["match_sources"]
    assert "body" not in pinned["items"][0]
    assert pinned["mode"] == "hybrid"

    scoped = searcher.search_wiki("archer", project="demo-game")
    projects = [item["project"] for item in scoped["items"]]
    assert projects[0] == "demo-game"
    assert "shared-history" in projects
    assert "other-proj" not in projects
    assert "vector" in scoped["items"][0]["match_sources"]
    assert scoped["mode"] == "hybrid"


def _add_page(
    store: IndexStore,
    conn: Any,
    page_id: str,
    rel_path: str,
    status: str,
    superseded_by: str | None = None,
    links: list[tuple[str, str]] | None = None,
) -> None:
    record = PageRecord(
        id=page_id,
        rel_path=rel_path,
        sha256=("f" + page_id).ljust(64, "e"),
        mtime_ns=1,
        size_bytes=1,
        type="concept",
        title=page_id,
        description=None,
        project="proj",
        status=status,
        superseded_by=superseded_by,
        trust_tier="human-reviewed",
        generated_at=None,
        stale_after=None,
        tags=[],
        aliases=[],
        attrs={},
        body="body",
    )
    store.upsert_page_record(
        conn, record, [], links or [], (page_id, "", "body"), None
    )


def test_get_page_follows_superseded_by_with_cycle_and_hop_guard(tmp_path: Path) -> None:
    config = load_vault_config(tmp_path)
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")

    conn = store.connect()
    try:
        _add_page(
            store, conn, "v1", "proj/v1.md", "deprecated", "v2.md",
            [("wiki:proj/v2.md", "superseded_by")],
        )
        _add_page(
            store, conn, "v2", "proj/v2.md", "deprecated", "v3.md",
            [("wiki:proj/v3.md", "superseded_by")],
        )
        _add_page(store, conn, "v3", "proj/v3.md", "stable")
        _add_page(
            store, conn, "cyc-a", "proj/cyc-a.md", "deprecated", "cyc-b.md",
            [("wiki:proj/cyc-b.md", "superseded_by")],
        )
        _add_page(
            store, conn, "cyc-b", "proj/cyc-b.md", "deprecated", "cyc-a.md",
            [("wiki:proj/cyc-a.md", "superseded_by")],
        )
        for index in range(1, 7):
            _add_page(
                store,
                conn,
                f"h{index}",
                f"proj/h{index}.md",
                "deprecated",
                f"h{index + 1}.md",
                [(f"wiki:proj/h{index + 1}.md", "superseded_by")],
            )
        _add_page(store, conn, "h7", "proj/h7.md", "stable")
        conn.commit()
    finally:
        conn.close()

    searcher = HybridSearcher(
        config, store, _StubSync(), ThreadSafeTokenizer(), NullEmbeddingAdapter()
    )

    two_hop = searcher.get_page(rel_path="proj/v1.md")
    assert two_hop["found"] is True
    assert two_hop["page"]["id"] == "v3"
    assert two_hop["superseded_chain"] == ["proj/v1.md", "proj/v2.md", "proj/v3.md"]
    assert two_hop["superseded_cycle"] is False
    assert two_hop["superseded_max_hops_reached"] is False
    assert two_hop["trust_tier"] == "human-reviewed"
    assert two_hop["sha256"] == "fv3".ljust(64, "e")
    assert isinstance(two_hop["forward_links"], list)
    assert two_hop["backlinks"]
    assert two_hop["backlinks"][0]["src_page_id"] == "v2"

    cycle = searcher.get_page(rel_path="proj/cyc-a.md")
    assert cycle["superseded_cycle"] is True
    assert cycle["superseded_max_hops_reached"] is False

    capped = searcher.get_page(rel_path="proj/h1.md")
    assert capped["superseded_max_hops_reached"] is True
    assert len(capped["superseded_chain"]) == 6
    assert capped["page"]["id"] == "h6"

    missing = searcher.get_page()
    assert missing["found"] is False
    assert "error" in missing
    assert searcher.get_page(rel_path="proj/nope.md")["found"] is False


def test_get_page_resolves_raw_assets_and_enforces_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert RAW_VISUAL_ASSET_EXTENSIONS == (
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".svg",
        ".gif",
    )
    config = load_vault_config(tmp_path)
    raw_demo = config.raw_dir / "demo"
    raw_demo.mkdir(parents=True, exist_ok=True)
    (raw_demo / "fig.png").write_bytes(b"png")
    (raw_demo / "UPPER.PNG").write_bytes(b"png")
    (raw_demo / "old.png").write_bytes(b"old")
    (raw_demo / "new.png").write_bytes(b"new")
    (raw_demo / "notes.md").write_text("notes\n", encoding="utf-8")
    (raw_demo / "folder.png").mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside")
    (raw_demo / "escape.png").symlink_to(outside)
    (raw_demo / "loop.png").symlink_to("loop.png")
    (raw_demo / "dangling.png").symlink_to("nowhere.png")
    (raw_demo / "permission.png").write_bytes(b"permission")

    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")
    conn = store.connect()
    try:
        _add_page(
            store,
            conn,
            "assets",
            "proj/assets.md",
            "stable",
            links=[
                ("raw:demo/fig.png", "source"),
                ("raw:demo/fig.png", "body_link"),
                ("raw:demo/UPPER.PNG", "body_link"),
                ("raw:demo/notes.md", "source"),
                ("raw:demo/missing.png", "source"),
                ("raw:demo/folder.png", "source"),
                ("raw:demo/escape.png", "source"),
                ("raw:demo/loop.png", "source"),
                ("raw:../outside.png", "source"),
                ("raw:/okf-grid-outside.png", "source"),
                ("raw:demo/dangling.png", "source"),
            ],
        )
        _add_page(
            store,
            conn,
            "text-only",
            "proj/text-only.md",
            "stable",
            links=[("raw:demo/notes.md", "source")],
        )
        _add_page(
            store,
            conn,
            "old",
            "proj/old.md",
            "deprecated",
            "new.md",
            links=[
                ("wiki:proj/new.md", "superseded_by"),
                ("raw:demo/old.png", "source"),
            ],
        )
        _add_page(
            store,
            conn,
            "new",
            "proj/new.md",
            "stable",
            links=[("raw:demo/new.png", "source")],
        )
        _add_page(
            store,
            conn,
            "permission",
            "proj/permission.md",
            "stable",
            links=[("raw:demo/permission.png", "source")],
        )
        conn.commit()
    finally:
        conn.close()

    searcher = HybridSearcher(
        config, store, _StubSync(), ThreadSafeTokenizer(), NullEmbeddingAdapter()
    )

    page = searcher.get_page(rel_path="proj/assets.md")
    assert page["found"] is True
    assert page["forward_links"] == [
        {"target": "raw:demo/fig.png", "kind": "source"},
        {"target": "raw:demo/fig.png", "kind": "body_link"},
        {"target": "raw:demo/UPPER.PNG", "kind": "body_link"},
        {"target": "raw:demo/notes.md", "kind": "source"},
        {"target": "raw:demo/missing.png", "kind": "source"},
        {"target": "raw:demo/folder.png", "kind": "source"},
        {"target": "raw:demo/escape.png", "kind": "source"},
        {"target": "raw:demo/loop.png", "kind": "source"},
        {"target": "raw:../outside.png", "kind": "source"},
        {"target": "raw:/okf-grid-outside.png", "kind": "source"},
        {"target": "raw:demo/dangling.png", "kind": "source"},
    ]
    assert page["raw_assets"] == [
        {
            "resource": "raw://demo/fig.png",
            "rel_path": "demo/fig.png",
            "local_path": str((raw_demo / "fig.png").resolve()),
            "kind": "image",
            "exists": True,
        },
        {
            "resource": "raw://demo/UPPER.PNG",
            "rel_path": "demo/UPPER.PNG",
            "local_path": str((raw_demo / "UPPER.PNG").resolve()),
            "kind": "image",
            "exists": True,
        },
        {
            "resource": "raw://demo/missing.png",
            "rel_path": "demo/missing.png",
            "local_path": str((raw_demo / "missing.png").resolve()),
            "kind": "image",
            "exists": False,
        },
        {
            "resource": "raw://demo/folder.png",
            "rel_path": "demo/folder.png",
            "local_path": str((raw_demo / "folder.png").resolve()),
            "kind": "image",
            "exists": False,
        },
        {
            "resource": "raw://demo/dangling.png",
            "rel_path": "demo/dangling.png",
            "local_path": str((raw_demo / "nowhere.png").resolve()),
            "kind": "image",
            "exists": False,
        },
    ]
    assert str(outside.resolve()) not in json.dumps(page)

    text_only = searcher.get_page(rel_path="proj/text-only.md")
    assert text_only["raw_assets"] == []

    unfollowed = searcher.get_page(rel_path="proj/old.md", follow_superseded=False)
    assert unfollowed["page"]["id"] == "old"
    assert [asset["rel_path"] for asset in unfollowed["raw_assets"]] == ["demo/old.png"]
    followed = searcher.get_page(rel_path="proj/old.md")
    assert followed["page"]["id"] == "new"
    assert followed["superseded_chain"] == ["proj/old.md", "proj/new.md"]
    assert [asset["rel_path"] for asset in followed["raw_assets"]] == ["demo/new.png"]

    assert "raw_assets" not in searcher.get_page()
    missing_page = searcher.get_page(rel_path="proj/nope.md")
    assert missing_page["found"] is False
    assert "raw_assets" not in missing_page

    # Python 3.12 raises RuntimeError (not OSError) from Path.resolve() on a symlink loop.
    real_resolve = Path.resolve

    def _raise_on_loop(self: Path, strict: bool = False) -> Path:
        if self.name == "loop.png":
            raise RuntimeError("Symlink loop")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _raise_on_loop)
    assert searcher.get_page(rel_path="proj/assets.md")["raw_assets"] == page["raw_assets"]

    permission_page = searcher.get_page(rel_path="proj/permission.md")
    assert permission_page["raw_assets"] == [
        {
            "resource": "raw://demo/permission.png",
            "rel_path": "demo/permission.png",
            "local_path": str((raw_demo / "permission.png").resolve()),
            "kind": "image",
            "exists": True,
        }
    ]

    # Python 3.12 Path.is_symlink() raises PermissionError on unreadable paths.
    real_is_symlink = Path.is_symlink

    def _raise_permission_denied(self: Path) -> bool:
        if self.name == "permission.png":
            raise PermissionError("Permission denied")
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _raise_permission_denied)
    permission_page = searcher.get_page(rel_path="proj/permission.md")
    assert permission_page["raw_assets"] == [
        {
            "resource": "raw://demo/permission.png",
            "rel_path": "demo/permission.png",
            "local_path": str((raw_demo / "permission.png").resolve()),
            "kind": "image",
            "exists": False,
        }
    ]

    no_raw_config = load_vault_config(tmp_path / "no-raw-vault")
    no_raw_store = IndexStore(no_raw_config.db_path, enable_vectors=False)
    no_raw_store.init_schema("null", 0, "")
    no_raw_conn = no_raw_store.connect()
    try:
        _add_page(
            no_raw_store,
            no_raw_conn,
            "ghost",
            "proj/ghost.md",
            "stable",
            links=[("raw:demo/ghost.png", "source")],
        )
        no_raw_conn.commit()
    finally:
        no_raw_conn.close()
    assert not no_raw_config.raw_dir.exists()
    no_raw_searcher = HybridSearcher(
        no_raw_config,
        no_raw_store,
        _StubSync(),
        ThreadSafeTokenizer(),
        NullEmbeddingAdapter(),
    )
    ghost = no_raw_searcher.get_page(rel_path="proj/ghost.md")
    assert ghost["raw_assets"] == [
        {
            "resource": "raw://demo/ghost.png",
            "rel_path": "demo/ghost.png",
            "local_path": str((no_raw_config.raw_dir / "demo" / "ghost.png").resolve()),
            "kind": "image",
            "exists": False,
        }
    ]


def test_sync_repopulates_pages_vec_after_vec0_rebuild(tmp_path: Path) -> None:
    config = load_vault_config(tmp_path)
    config.sync_ttl_sec = 60.0
    config.wiki_dir.mkdir(parents=True, exist_ok=True)
    embeddings = _FixedEmbeddings()
    store = IndexStore(tmp_path / "index.db", vector_dim=embeddings.dim)
    store.init_schema(embeddings.model_id, embeddings.dim, embeddings.model_sha256)
    lock = VaultLock(config.lock_path)
    registry = SchemaRegistry(config.schemas_dir, config.strict_schema)
    tokenizer = ThreadSafeTokenizer()
    scheduler = SyncScheduler(config, store, lock, registry, tokenizer, embeddings)
    searcher = HybridSearcher(config, store, scheduler, tokenizer, embeddings)

    _write(
        config.wiki_dir,
        "proj/card.md",
        "---\ntype: concept\ntitle: Vector Card\n---\n# Vector Card\n\nAlpha target.\n",
    )
    first = scheduler.ensure_synced(force=False)
    assert first.indexed == 1

    res_before = searcher.search_wiki("completely unrelated query")
    assert res_before["total"] == 1
    assert "vector" in res_before["items"][0]["match_sources"]

    # Model/hash change triggers vec0 rebuild -> pages_vec is empty and marked stale.
    rebuilt = store.init_schema(embeddings.model_id, embeddings.dim, "new-model-sha")
    assert rebuilt is True

    conn = store.connect()
    try:
        assert conn.execute("SELECT COUNT(*) FROM pages_vec").fetchone()[0] == 0
        assert store.get_meta(conn, "pages_vec_stale") == "1"
    finally:
        conn.close()

    # Even with force=False and active TTL, ensure_synced repopulates pages_vec.
    second = scheduler.ensure_synced(force=False)
    assert second.indexed == 1

    conn = store.connect()
    try:
        assert conn.execute("SELECT COUNT(*) FROM pages_vec").fetchone()[0] == 1
        assert store.get_meta(conn, "pages_vec_stale") == "0"
    finally:
        conn.close()

    res_after = searcher.search_wiki("completely unrelated query")
    assert res_after["total"] == 1
    assert "vector" in res_after["items"][0]["match_sources"]


def test_sync_integrity_error_removes_stale_page_and_heals_after_other_file_deleted(
    tmp_path: Path,
) -> None:
    config, store, scheduler = _sync_env(tmp_path, ttl=60.0)
    wiki = config.wiki_dir

    _write(wiki, "a.md", "---\ntype: concept\nx-kb-id: shared-1\ntitle: Alpha\n---\n# Alpha\n")
    _write(wiki, "b.md", "---\ntype: concept\nx-kb-id: unique-2\ntitle: Beta\n---\n# Beta\n")
    initial = scheduler.ensure_synced(force=False)
    assert initial.indexed == 2
    assert initial.errors == 0

    # Edit b.md to collide with a.md's x-kb-id.
    _write(wiki, "b.md", "---\ntype: concept\nx-kb-id: shared-1\ntitle: Beta Collide\n---\n# Beta\n")
    stat_b = (wiki / "b.md").stat()
    os.utime(wiki / "b.md", ns=(stat_b.st_atime_ns, stat_b.st_mtime_ns + 1_000_000_000))
    scheduler.invalidate_ttl()

    collision = scheduler.ensure_synced(force=False)
    assert collision.errors == 1

    conn = store.connect()
    try:
        page_paths = {str(row[0]) for row in conn.execute("SELECT rel_path FROM pages")}
        errors = {
            str(row["rel_path"]): str(row["error_kind"])
            for row in conn.execute("SELECT rel_path, error_kind FROM sync_errors")
        }
    finally:
        conn.close()

    assert page_paths == {"a.md"}
    assert errors == {"b.md": "duplicate_id"}

    # Delete a.md without touching b.md's mtime; next non-forced sync heals b.md.
    (wiki / "a.md").unlink()
    scheduler.invalidate_ttl()
    healed = scheduler.ensure_synced(force=False)
    assert healed.deleted == 1
    assert healed.indexed == 1
    assert healed.errors == 0

    conn = store.connect()
    try:
        page_rows = {
            str(row["rel_path"]): str(row["id"])
            for row in conn.execute("SELECT rel_path, id FROM pages")
        }
        error_rows = conn.execute("SELECT rel_path FROM sync_errors").fetchall()
    finally:
        conn.close()

    assert page_rows == {"b.md": "shared-1"}
    assert error_rows == []


def test_sync_skips_vanished_file_without_yaml_error_and_bumps_aliases_version_on_error_purge(
    tmp_path: Path,
) -> None:
    config, store, scheduler = _sync_env(tmp_path, ttl=0.0)
    wiki = config.wiki_dir

    # 1. File disappears between scan and read -> must not record yaml_error.
    _write(wiki, "vanish.md", "---\ntype: concept\ntitle: Vanish\n---\n# Vanish\n")

    class _VanishScheduler(SyncScheduler):
        def _prepare_candidate(
            self,
            rel_posix: str,
            path: Path,
            mtime_ns: int,
            size_bytes: int,
            adapter: Any,
        ) -> Any:
            if rel_posix == "vanish.md" and path.exists():
                path.unlink()
            return super()._prepare_candidate(
                rel_posix, path, mtime_ns, size_bytes, adapter
            )

    vanish_sync = _VanishScheduler(
        config,
        store,
        VaultLock(config.lock_path),
        SchemaRegistry(config.schemas_dir, config.strict_schema),
        scheduler.tokenizer,
        NullEmbeddingAdapter(),
    )
    vanish_report = vanish_sync.ensure_synced(force=True)
    assert vanish_report.errors == 0
    conn = store.connect()
    try:
        assert conn.execute("SELECT rel_path FROM sync_errors").fetchall() == []
    finally:
        conn.close()

    # 2. Breaking an already-indexed page purges it and increments aliases_version.
    _write(
        wiki,
        "good.md",
        "---\ntype: concept\ntitle: Good\nx-kb-aliases: [好卡]\n---\n# Good\n",
    )
    scheduler.ensure_synced(force=True)
    conn = store.connect()
    try:
        version_before = int(store.get_meta(conn, "aliases_version") or "0")
    finally:
        conn.close()

    _write(wiki, "good.md", "---\ntype: [broken\n---\n# Broken\n")
    stat = (wiki / "good.md").stat()
    os.utime(wiki / "good.md", ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    broken_report = scheduler.ensure_synced(force=False)
    assert broken_report.errors == 1

    conn = store.connect()
    try:
        version_after = int(store.get_meta(conn, "aliases_version") or "0")
    finally:
        conn.close()
    assert version_after > version_before


def test_is_stale_timestamp_boundaries_and_invalid_inputs() -> None:
    adapter = OKFv03Adapter()
    now = datetime(2026, 1, 1, tzinfo=UTC)

    assert is_stale_timestamp("2025-12-31T23:59:59Z", adapter, now) is True
    assert is_stale_timestamp("2026-01-01T00:00:00Z", adapter, now) is True
    assert is_stale_timestamp("2026-01-01T00:00:01Z", adapter, now) is False
    assert is_stale_timestamp("2020-02-29T00:00:00Z", adapter, now) is True

    plus_eight = now.astimezone(timezone(timedelta(hours=8)))
    assert is_stale_timestamp("2025-12-31T23:59:59Z", adapter, plus_eight) is True

    for invalid in (
        None,
        "",
        "bad-date",
        "1234567890123456789Z",
        "2020-02-30T00:00:00Z",
        "2020-13-01T00:00:00Z",
    ):
        assert is_stale_timestamp(invalid, adapter, now) is False

    naive = datetime(2026, 1, 1)
    with pytest.raises(ValueError):
        is_stale_timestamp("2025-01-01T00:00:00Z", adapter, naive)
    with pytest.raises(ValueError):
        is_stale_timestamp(None, adapter, naive)


def test_search_wiki_exclude_stale_pushdown_prevents_truncation(tmp_path: Path) -> None:
    config = load_vault_config(tmp_path)
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")

    conn = store.connect()
    try:
        for index in range(45):
            _seed_page(
                store,
                conn,
                page_id=f"expired-{index}",
                rel_path=f"demo/expired-{index}.md",
                project="demo",
                title=f"Expired {index}",
                body="needle",
                aliases=[],
                embedding=None,
                stale_after="2020-01-01T00:00:00Z",
            )
        filler = " ".join(f"filler{index}" for index in range(80))
        for index in range(2):
            _seed_page(
                store,
                conn,
                page_id=f"valid-{index}",
                rel_path=f"demo/valid-{index}.md",
                project="demo",
                title=f"Valid {index}",
                body=f"needle {filler}",
                aliases=[],
                embedding=None,
            )
        for index, bad_stale in enumerate(
            (
                "1234567890123456789Z",
                "2020-02-30T00:00:00Z",
                "2020-13-01T00:00:00Z",
            )
        ):
            _seed_page(
                store,
                conn,
                page_id=f"invalid-{index}",
                rel_path=f"demo/invalid-{index}.md",
                project="demo",
                title=f"Invalid {index}",
                body=f"needle {filler}",
                aliases=[],
                embedding=None,
                stale_after=bad_stale,
            )
        conn.commit()
    finally:
        conn.close()

    searcher = HybridSearcher(
        config, store, _StubSync(), ThreadSafeTokenizer(), NullEmbeddingAdapter()
    )

    result = searcher.search_wiki("needle", top_k=5, exclude_stale=True)
    ids = {item["id"] for item in result["items"]}
    assert result["total"] == 5
    assert ids == {
        "valid-0",
        "valid-1",
        "invalid-0",
        "invalid-1",
        "invalid-2",
    }
    assert all(item["is_stale"] is False for item in result["items"])


def test_search_wiki_stale_and_deprecated_single_demotion(tmp_path: Path) -> None:
    config = load_vault_config(tmp_path)
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")

    conn = store.connect()
    try:
        _seed_page(
            store,
            conn,
            page_id="fresh",
            rel_path="proj/fresh.md",
            project="proj",
            title="Fresh",
            body="uniquefresh",
            aliases=[],
            embedding=None,
        )
        _seed_page(
            store,
            conn,
            page_id="stale",
            rel_path="proj/stale.md",
            project="proj",
            title="Stale",
            body="uniquestale",
            aliases=[],
            embedding=None,
            stale_after="2020-01-01T00:00:00Z",
        )
        _seed_page(
            store,
            conn,
            page_id="dep-stale",
            rel_path="proj/dep-stale.md",
            project="proj",
            title="Deprecated Stale",
            body="uniquedep",
            aliases=[],
            embedding=None,
            status="deprecated",
            stale_after="2020-01-01T00:00:00Z",
        )
        _seed_page(
            store,
            conn,
            page_id="dep-fresh",
            rel_path="proj/dep-fresh.md",
            project="proj",
            title="Deprecated Fresh",
            body="sharedkw",
            aliases=[],
            embedding=None,
            status="deprecated",
        )
        _seed_page(
            store,
            conn,
            page_id="stable",
            rel_path="proj/stable.md",
            project="proj",
            title="Stable",
            body="sharedkw " + " ".join(f"filler{index}" for index in range(60)),
            aliases=[],
            embedding=None,
        )
        conn.commit()
    finally:
        conn.close()

    searcher = HybridSearcher(
        config, store, _StubSync(), ThreadSafeTokenizer(), NullEmbeddingAdapter()
    )

    fresh = searcher.search_wiki("uniquefresh")["items"][0]
    stale = searcher.search_wiki("uniquestale")["items"][0]
    dep_stale = searcher.search_wiki("uniquedep")["items"][0]
    assert stale["score"] == pytest.approx(fresh["score"] * 0.75)
    assert dep_stale["score"] == pytest.approx(stale["score"])

    ranked = searcher.search_wiki("sharedkw", exclude_stale=True)
    assert ranked["items"][0]["id"] == "stable"
    deprecated = next(item for item in ranked["items"] if item["id"] == "dep-fresh")
    assert deprecated["is_stale"] is False
    assert deprecated["score"] == pytest.approx(fresh["score"] * 0.75)


def test_search_wiki_exact_alias_with_exclude_stale_toggle(tmp_path: Path) -> None:
    config = load_vault_config(tmp_path)
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")

    conn = store.connect()
    try:
        _seed_page(
            store,
            conn,
            page_id="stale-alias",
            rel_path="proj/stale-alias.md",
            project="proj",
            title="Stale Alias",
            body="ordinary content",
            aliases=[("stalecmd", "x-kb-aliases")],
            embedding=None,
            stale_after="2020-01-01T00:00:00Z",
        )
        conn.commit()
    finally:
        conn.close()

    searcher = HybridSearcher(
        config, store, _StubSync(), ThreadSafeTokenizer(), NullEmbeddingAdapter()
    )

    included = searcher.search_wiki("stalecmd", exclude_stale=False)
    assert included["total"] == 1
    assert included["items"][0]["is_stale"] is True
    assert "alias" in included["items"][0]["match_sources"]

    excluded = searcher.search_wiki("stalecmd", exclude_stale=True)
    assert excluded["total"] == 0


def test_search_wiki_exclude_stale_filters_vector_hits_and_unnormalized_dates(
    tmp_path: Path,
) -> None:
    config = load_vault_config(tmp_path)
    embeddings = _FixedEmbeddings()
    store = IndexStore(tmp_path / "index.db", vector_dim=embeddings.dim)
    store.init_schema(embeddings.model_id, embeddings.dim, embeddings.model_sha256)

    conn = store.connect()
    try:
        _seed_page(
            store,
            conn,
            page_id="valid-vec",
            rel_path="demo/valid-vec.md",
            project="demo",
            title="Valid Vector",
            body="alpha valid",
            aliases=[],
            embedding=_unit([1.0, 0.0, 0.0, 0.0]),
        )
        _seed_page(
            store,
            conn,
            page_id="expired-vec",
            rel_path="demo/expired-vec.md",
            project="demo",
            title="Expired Vector",
            body="alpha expired",
            aliases=[],
            embedding=_unit([1.0, 0.0, 0.0, 0.0]),
            stale_after="2020-01-01T00:00:00Z",
        )
        _seed_page(
            store,
            conn,
            page_id="unnormalized-vec",
            rel_path="demo/unnormalized-vec.md",
            project="demo",
            title="Unnormalized Vector",
            body="alpha unnormalized",
            aliases=[],
            embedding=_unit([1.0, 0.0, 0.0, 0.0]),
            stale_after="2020-01-01",
        )
        conn.commit()
    finally:
        conn.close()

    searcher = HybridSearcher(
        config, store, _StubSync(), ThreadSafeTokenizer(), embeddings
    )

    everything = searcher.search_wiki("zzznomatch", exclude_stale=False)
    assert any(item["is_stale"] is True for item in everything["items"])

    filtered = searcher.search_wiki("zzznomatch", exclude_stale=True)
    assert filtered["total"] >= 1
    assert all(item["is_stale"] is False for item in filtered["items"])
    assert all(
        item["id"] not in {"expired-vec", "unnormalized-vec"}
        for item in filtered["items"]
    )

"""Write gate tests: OCC, schema fill, alias/source gates, and 3-store state machine."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import okf_grid.gate as gate_module
from okf_grid.config import load_vault_config
from okf_grid.embeddings import NullEmbeddingAdapter
from okf_grid.gate import UpsertRequest, WriteGate
from okf_grid.lock import VaultLock
from okf_grid.okf_adapters import format_utc_timestamp, parse_utc_timestamp
from okf_grid.schema_registry import SchemaRegistry
from okf_grid.store import IndexStore
from okf_grid.sync import _NEVER_SYNCED_MONOTONIC, SyncScheduler
from okf_grid.tokenizer import ThreadSafeTokenizer
from okf_grid.yaml_io import file_sha256, read_markdown


def _env(tmp_path: Path) -> tuple[Any, IndexStore, SyncScheduler, WriteGate]:
    config = load_vault_config(tmp_path)
    config.wiki_dir.mkdir(parents=True, exist_ok=True)
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("null", 0, "")
    lock = VaultLock(config.lock_path)
    registry = SchemaRegistry(config.schemas_dir, config.strict_schema)
    tokenizer = ThreadSafeTokenizer()
    embeddings = NullEmbeddingAdapter()
    sync = SyncScheduler(config, store, lock, registry, tokenizer, embeddings)
    gate = WriteGate(config, store, lock, registry, sync, tokenizer, embeddings)
    return config, store, sync, gate


def _write_card(wiki: Path, rel_path: str, frontmatter: str, body: str) -> Path:
    path = wiki / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{frontmatter}---\n{body}", encoding="utf-8")
    return path


def _page_count(store: IndexStore, rel_path: str) -> int:
    conn = store.connect()
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM pages WHERE rel_path = ?", (rel_path,)
            ).fetchone()[0]
        )
    finally:
        conn.close()


def _aliases_version(store: IndexStore) -> int:
    conn = store.connect()
    try:
        return int(store.get_meta(conn, "aliases_version") or "0")
    finally:
        conn.close()


def test_occ_conflict_blocks_stale_write(tmp_path: Path) -> None:
    config, _store, _sync, gate = _env(tmp_path)

    created = gate.upsert_page(
        UpsertRequest(rel_path="/demo-game/notes/card.md", card_type="concept", body="# Card\n")
    )
    assert created["ok"] is True
    assert created["rel_path"] == "demo-game/notes/card.md"
    path = config.wiki_dir / "demo-game/notes/card.md"
    assert path.is_file()

    stale = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/notes/card.md",
            expected_sha256="0" * 64,
            body="# Conflicting\n",
        )
    )
    assert stale["ok"] is False
    assert stale["error_code"] == "conflict"
    assert stale["current_sha256"] == created["sha256"]

    omitted = gate.upsert_page(
        UpsertRequest(rel_path="demo-game/notes/card.md", body="# Omitted\n")
    )
    assert omitted["ok"] is False
    assert omitted["error_code"] == "conflict"
    assert omitted["current_sha256"] == created["sha256"]

    fresh_but_expected = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/notes/new.md",
            card_type="concept",
            expected_sha256="a" * 64,
        )
    )
    assert fresh_but_expected["ok"] is False
    assert fresh_but_expected["error_code"] == "conflict"
    assert fresh_but_expected["current_sha256"] is None

    updated = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/notes/card.md",
            expected_sha256=created["sha256"],
            body="# Card v2\n",
        )
    )
    assert updated["ok"] is True
    assert updated["sha256"] == file_sha256(path)


def test_default_id_project_stale_after_and_replace_mode(tmp_path: Path) -> None:
    config, _store, _sync, gate = _env(tmp_path)

    created = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/archer.md",
            card_type="unit",
            title="Archer",
            stale_after="2027-01-02T03:04:05Z",
            body="# Archer\n",
        )
    )
    assert created["ok"] is True
    assert created["id"] == "demo-game-unit-archer"

    doc = read_markdown(config.wiki_dir / "demo-game/units/archer.md")
    assert doc.frontmatter["x-kb-project"] == "demo-game"
    assert doc.frontmatter["x-kb-id"] == "demo-game-unit-archer"
    assert doc.frontmatter["stale_after"] == "2027-01-02T03:04:05Z"

    collision = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/other.md",
            card_type="unit",
            x_kb_id="demo-game-unit-archer",
        )
    )
    assert collision["ok"] is False
    assert collision["error_code"] == "id_conflict"
    assert collision["conflicting_rel_path"] == "demo-game/units/archer.md"

    scout_path = _write_card(
        config.wiki_dir,
        "demo-game/units/scout.md",
        "type: unit\ntitle: Scout\nx-custom: keepme\n"
        'stale_after: "2026-05-05T00:00:00Z"\n',
        "# Scout\nold body\n",
    )
    replaced = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/scout.md",
            mode="replace",
            expected_sha256=file_sha256(scout_path),
            card_type="unit",
            title="Scout Mk2",
            tags=["recon"],
            body="# Scout Mk2\nnew body\n",
        )
    )
    assert replaced["ok"] is True
    assert replaced["id"] == "demo-game-unit-scout"

    replaced_doc = read_markdown(scout_path)
    assert replaced_doc.frontmatter["x-custom"] == "keepme"
    assert replaced_doc.frontmatter["title"] == "Scout Mk2"
    assert "stale_after" not in replaced_doc.frontmatter
    assert list(replaced_doc.frontmatter["tags"]) == ["recon"]
    assert replaced_doc.body.strip() == "# Scout Mk2\nnew body"


def test_canonical_auto_null_fill_and_patch_null_preservation(tmp_path: Path) -> None:
    config, store, _sync, gate = _env(tmp_path)
    rel = "shared-history/people/cao.md"

    created = gate.upsert_page(
        UpsertRequest(
            rel_path=rel,
            card_type="person",
            title="Cao Cao",
            attrs={"courtesy_name": "孟德"},
            body="# 曹操\n",
        )
    )
    assert created["ok"] is True

    doc = read_markdown(config.wiki_dir / rel)
    attrs = dict(doc.frontmatter["x-kb-attrs"])
    assert attrs["courtesy_name"] == "孟德"
    assert attrs["birth_year"] is None
    assert attrs["other_names"] is None
    assert attrs["ext"] is None

    conn = store.connect()
    try:
        aliases = [
            str(row[0])
            for row in conn.execute(
                "SELECT alias_norm FROM aliases WHERE page_id = ?", (created["id"],)
            )
        ]
    finally:
        conn.close()
    assert aliases == ["孟德"]

    patched = gate.upsert_page(
        UpsertRequest(
            rel_path=rel,
            expected_sha256=file_sha256(config.wiki_dir / rel),
            attrs={"courtesy_name": None},
        )
    )
    assert patched["ok"] is True

    doc = read_markdown(config.wiki_dir / rel)
    attrs = dict(doc.frontmatter["x-kb-attrs"])
    assert "courtesy_name" in attrs
    assert attrs["courtesy_name"] is None
    assert "birth_year" in attrs
    assert attrs["birth_year"] is None

    rejected = gate.upsert_page(
        UpsertRequest(
            rel_path="shared-history/people/typo.md",
            card_type="person",
            attrs={"typo_field": 1},
            body="# Typo\n",
        )
    )
    assert rejected["ok"] is False
    assert rejected["error_code"] == "schema_error"
    assert rejected["errors"]


def test_alias_dedup_within_project_cross_project_and_same_card(tmp_path: Path) -> None:
    config, store, _sync, gate = _env(tmp_path)

    first = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/people/cao.md",
            card_type="person",
            title="Cao",
            x_kb_aliases=["曹操"],
            body="# Cao\n",
        )
    )
    assert first["ok"] is True

    conflict = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/people/cao2.md",
            card_type="person",
            title="Cao2",
            x_kb_aliases=["曹操"],
            body="# Cao2\n",
        )
    )
    assert conflict["ok"] is False
    assert conflict["error_code"] == "alias_conflict"
    assert conflict["conflicts"][0]["alias_norm"] == "曹操"

    cross = gate.upsert_page(
        UpsertRequest(
            rel_path="shared-history/people/cao.md",
            card_type="person",
            title="Cao SH",
            x_kb_aliases=["曹操"],
            body="# Cao SH\n",
        )
    )
    assert cross["ok"] is True

    same_card = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/people/mengde.md",
            card_type="person",
            title="Mengde",
            x_kb_aliases=["孟德"],
            attrs={"courtesy_name": "孟德"},
            body="# Mengde\n",
        )
    )
    assert same_card["ok"] is True

    conn = store.connect()
    try:
        count = int(
            conn.execute(
                "SELECT COUNT(*) FROM aliases WHERE page_id = ?", (same_card["id"],)
            ).fetchone()[0]
        )
    finally:
        conn.close()
    assert count == 1

    deprecated = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/people/cao.md",
            expected_sha256=file_sha256(config.wiki_dir / "demo-game/people/cao.md"),
            status="deprecated",
        )
    )
    assert deprecated["ok"] is True

    reuse = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/people/cao3.md",
            card_type="person",
            title="Cao3",
            x_kb_aliases=["曹操"],
            body="# Cao3\n",
        )
    )
    assert reuse["ok"] is True


def test_dual_track_sources_gate_for_stable_and_draft(tmp_path: Path) -> None:
    config, _store, _sync, gate = _env(tmp_path)
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    (config.raw_dir / "exists.txt").write_text("hello", encoding="utf-8")

    empty = gate.upsert_page(
        UpsertRequest(rel_path="demo-game/units/s1.md", card_type="unit", status="stable")
    )
    assert empty["ok"] is False
    assert empty["error_code"] == "missing_sources"

    missing_raw = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/s2.md",
            card_type="unit",
            status="stable",
            sources=[{"resource": "raw://missing.txt"}],
        )
    )
    assert missing_raw["ok"] is False
    assert missing_raw["error_code"] == "missing_raw_source"

    traversal = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/s3.md",
            card_type="unit",
            status="stable",
            sources=[{"resource": "raw://../escape.txt"}],
        )
    )
    assert traversal["ok"] is False
    assert traversal["error_code"] == "invalid_source"

    accepted = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/s4.md",
            card_type="unit",
            status="stable",
            sources=[
                {"resource": "raw://exists.txt"},
                {"resource": "repo://demo/a.tres"},
                {"resource": "https://example.com/doc"},
            ],
        )
    )
    assert accepted["ok"] is True

    draft = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/s5.md",
            card_type="unit",
            status="draft",
            sources=[],
        )
    )
    assert draft["ok"] is True

    draft_bad = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/units/s6.md",
            card_type="unit",
            status="draft",
            sources=[{"resource": "raw://../escape.txt"}],
        )
    )
    assert draft_bad["ok"] is False
    assert draft_bad["error_code"] == "invalid_source"


def test_forbid_human_verified_same_second_demotion_and_length_drop(tmp_path: Path) -> None:
    config, _store, _sync, gate = _env(tmp_path)

    forbidden = gate.upsert_page(
        UpsertRequest(
            rel_path="shared-history/people/agent.md",
            card_type="concept",
            verified=[{"by": "Human:bob", "at": "2026-01-01T00:00:00Z"}],
            body="# Agent\n",
        )
    )
    assert forbidden["ok"] is False
    assert forbidden["error_code"] == "forbid_human_verified"

    human_path = _write_card(
        config.wiki_dir,
        "shared-history/people/human.md",
        "type: concept\ntitle: Human Card\n"
        'generated:\n  by: "human:bob"\n  at: "2026-01-01T00:00:00Z"\n'
        'verified:\n  by: "human:bob"\n  at: "2026-01-01T00:00:00Z"\n',
        "x" * 300 + "\n",
    )
    human_drop = gate.upsert_page(
        UpsertRequest(
            rel_path="shared-history/people/human.md",
            expected_sha256=file_sha256(human_path),
            body="short\n",
        )
    )
    assert human_drop["ok"] is False
    assert human_drop["error_code"] == "length_drop"
    assert human_drop["was_human_reviewed"] is True
    assert human_drop["old_length"] >= 200
    assert human_drop["new_length"] < human_drop["old_length"] * 0.5

    machine_path = _write_card(
        config.wiki_dir,
        "shared-history/people/machine.md",
        "type: concept\ntitle: Machine\n"
        'generated:\n  by: "process:bot"\n  at: "2026-01-01T00:00:00Z"\n',
        "y" * 300 + "\n",
    )
    machine_drop = gate.upsert_page(
        UpsertRequest(
            rel_path="shared-history/people/machine.md",
            expected_sha256=file_sha256(machine_path),
            body="tiny\n",
        )
    )
    assert machine_drop["ok"] is False
    assert machine_drop["error_code"] == "length_drop"
    assert machine_drop["was_human_reviewed"] is False

    preserved = gate.upsert_page(
        UpsertRequest(
            rel_path="shared-history/people/machine.md",
            expected_sha256=file_sha256(machine_path),
            title="Machine Renamed",
        )
    )
    assert preserved["ok"] is True
    preserved_doc = read_markdown(machine_path)
    assert preserved_doc.body.startswith("yyy")
    assert preserved_doc.frontmatter["title"] == "Machine Renamed"

    now = datetime.now(UTC).replace(microsecond=0)
    stamp = format_utc_timestamp(now)
    demo_path = _write_card(
        config.wiki_dir,
        "shared-history/people/demo.md",
        "type: concept\ntitle: Demoted\n"
        f'generated:\n  by: "process:bot"\n  at: "{stamp}"\n'
        f'verified:\n  by: "human:bob"\n  at: "{stamp}"\n',
        "# Demo\n",
    )
    demoted = gate.upsert_page(
        UpsertRequest(
            rel_path="shared-history/people/demo.md",
            expected_sha256=file_sha256(demo_path),
            title="Demoted Renamed",
        )
    )
    assert demoted["ok"] is True
    assert demoted["trust_tier"] == "unverified"
    demo_doc = read_markdown(demo_path)
    generated_at = parse_utc_timestamp(demo_doc.frontmatter["generated"]["at"])
    verified_at = parse_utc_timestamp(demo_doc.frontmatter["verified"]["at"])
    assert generated_at is not None and verified_at is not None
    assert generated_at > verified_at


def test_superseded_by_rules_and_un_deprecating_cleanup(tmp_path: Path) -> None:
    config, _store, _sync, gate = _env(tmp_path)
    rel_a = "demo-game/notes/a.md"
    path_a = config.wiki_dir / rel_a

    created_a = gate.upsert_page(
        UpsertRequest(rel_path=rel_a, card_type="concept", title="A", body="# A\n")
    )
    created_b = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/notes/b.md", card_type="concept", title="B", body="# B\n"
        )
    )
    assert created_a["ok"] is True and created_b["ok"] is True

    stable_with_pointer = gate.upsert_page(
        UpsertRequest(
            rel_path=rel_a,
            expected_sha256=file_sha256(path_a),
            status="stable",
            superseded_by="/demo-game/notes/b.md",
        )
    )
    assert stable_with_pointer["ok"] is False
    assert stable_with_pointer["error_code"] == "invalid_superseded_by"

    relative_pointer = gate.upsert_page(
        UpsertRequest(
            rel_path=rel_a,
            expected_sha256=file_sha256(path_a),
            status="deprecated",
            superseded_by="demo-game/notes/b.md",
        )
    )
    assert relative_pointer["ok"] is False
    assert relative_pointer["error_code"] == "invalid_superseded_by"

    deprecated = gate.upsert_page(
        UpsertRequest(
            rel_path=rel_a,
            expected_sha256=file_sha256(path_a),
            status="deprecated",
            superseded_by="/demo-game/notes/b.md",
        )
    )
    assert deprecated["ok"] is True
    doc = read_markdown(path_a)
    assert doc.frontmatter["superseded_by"] == "/demo-game/notes/b.md"

    restored = gate.upsert_page(
        UpsertRequest(
            rel_path=rel_a,
            expected_sha256=file_sha256(path_a),
            status="stable",
            sources=[{"resource": "https://example.com/a"}],
        )
    )
    assert restored["ok"] is True
    doc = read_markdown(path_a)
    assert "superseded_by" not in doc.frontmatter


def test_sqlite_failure_keeps_markdown_touches_dirty_and_returns_index_dirty(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config, store, sync, gate = _env(tmp_path)
    original = store.upsert_page_record

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("sqlite boom")

    sync._last_sync_monotonic = time.monotonic()
    monkeypatch.setattr(store, "upsert_page_record", _boom)

    result = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/notes/fail.md",
            card_type="concept",
            title="Fail",
            body="# Fail\n",
        )
    )
    assert result["ok"] is True
    assert result["index_dirty"] is True
    assert any("SQLite index update failed" in warning for warning in result["warnings"])

    path = config.wiki_dir / "demo-game/notes/fail.md"
    assert path.is_file()
    assert "# Fail" in path.read_text(encoding="utf-8")
    assert "demo-game/notes/fail.md" in (config.wiki_dir / "log.md").read_text(encoding="utf-8")
    assert config.dirty_marker_path.exists()
    assert sync._last_sync_monotonic == _NEVER_SYNCED_MONOTONIC

    conn = store.connect()
    try:
        rows = int(
            conn.execute(
                "SELECT COUNT(*) FROM pages WHERE rel_path = ?", ("demo-game/notes/fail.md",)
            ).fetchone()[0]
        )
    finally:
        conn.close()
    assert rows == 0

    monkeypatch.setattr(store, "upsert_page_record", original)
    report = sync.ensure_synced()
    assert report.indexed >= 1
    assert not config.dirty_marker_path.exists()

    conn = store.connect()
    try:
        healed = int(
            conn.execute(
                "SELECT COUNT(*) FROM pages WHERE rel_path = ?", ("demo-game/notes/fail.md",)
            ).fetchone()[0]
        )
    finally:
        conn.close()
    assert healed == 1


def test_begin_immediate_rolls_back_when_aliases_version_fails(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config, store, sync, gate = _env(tmp_path)
    rel = "demo-game/notes/atomic.md"

    def _boom(conn: Any) -> Any:
        raise RuntimeError("aliases version boom")

    sync._last_sync_monotonic = time.monotonic()
    monkeypatch.setattr(store, "increment_aliases_version", _boom)

    result = gate.upsert_page(
        UpsertRequest(rel_path=rel, card_type="concept", title="Atomic", body="# Atomic\n")
    )
    assert result["ok"] is True
    assert result["index_dirty"] is True
    assert any("SQLite index update failed" in warning for warning in result["warnings"])

    path = config.wiki_dir / rel
    assert path.is_file()
    assert "# Atomic" in path.read_text(encoding="utf-8")
    assert config.dirty_marker_path.exists()
    assert sync._last_sync_monotonic == _NEVER_SYNCED_MONOTONIC
    # BEGIN IMMEDIATE guarantees the partially written index is fully rolled back.
    assert _page_count(store, rel) == 0
    assert _aliases_version(store) == 0

    monkeypatch.undo()
    report = sync.ensure_synced()
    assert report.indexed >= 1
    assert _page_count(store, rel) == 1
    assert _aliases_version(store) == 1
    assert not config.dirty_marker_path.exists()


def test_page_record_failure_after_markdown_write_still_marks_dirty(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config, store, sync, gate = _env(tmp_path)
    rel = "demo-game/notes/rec.md"

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("record boom")

    monkeypatch.setattr(gate_module, "PageRecord", _boom)

    result = gate.upsert_page(
        UpsertRequest(rel_path=rel, card_type="concept", title="Rec", body="# Rec\n")
    )
    assert result["ok"] is True
    assert result["index_dirty"] is True
    assert (config.wiki_dir / rel).is_file()
    assert config.dirty_marker_path.exists()
    assert _page_count(store, rel) == 0

    monkeypatch.undo()
    report = sync.ensure_synced()
    assert report.indexed >= 1
    assert _page_count(store, rel) == 1


def test_log_append_failure_is_warning_and_write_succeeds(
    tmp_path: Path, monkeypatch: Any
) -> None:
    config, store, _sync, gate = _env(tmp_path)
    rel = "demo-game/notes/logfail.md"

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("log disk full")

    monkeypatch.setattr(gate_module, "prepend_log_entry", _boom)

    result = gate.upsert_page(
        UpsertRequest(rel_path=rel, card_type="concept", title="LogFail", body="# LogFail\n")
    )
    assert result["ok"] is True
    assert result["index_dirty"] is False
    assert any("Failed to append wiki/log.md" in warning for warning in result["warnings"])
    assert (config.wiki_dir / rel).is_file()
    assert _page_count(store, rel) == 1
    assert _aliases_version(store) == 1


def test_non_list_tags_and_aliases_rejected_as_invalid_field(tmp_path: Path) -> None:
    _config, _store, _sync, gate = _env(tmp_path)

    tags_result = gate.upsert_page(
        UpsertRequest(rel_path="demo-game/notes/tags.md", card_type="concept", tags="abc")
    )
    assert tags_result["ok"] is False
    assert tags_result["error_code"] == "invalid_field"

    aliases_result = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game/notes/aliases.md",
            card_type="concept",
            x_kb_aliases="曹操",
        )
    )
    assert aliases_result["ok"] is False
    assert aliases_result["error_code"] == "invalid_field"


def test_rel_path_normalizes_duplicate_slashes_and_rejects_dot_segments(
    tmp_path: Path,
) -> None:
    config, store, _sync, gate = _env(tmp_path)

    created = gate.upsert_page(
        UpsertRequest(
            rel_path="demo-game//notes///card.md",
            card_type="concept",
            title="Norm Card",
            body="# Norm\n",
        )
    )
    assert created["ok"] is True
    assert created["rel_path"] == "demo-game/notes/card.md"
    assert (config.wiki_dir / "demo-game/notes/card.md").is_file()
    assert _page_count(store, "demo-game/notes/card.md") == 1

    for bad_path in ("./demo-game/notes/a.md", "demo-game/./notes/a.md"):
        rejected = gate.upsert_page(
            UpsertRequest(rel_path=bad_path, card_type="concept", body="# Bad\n")
        )
        assert rejected["ok"] is False
        assert rejected["error_code"] == "invalid_path"

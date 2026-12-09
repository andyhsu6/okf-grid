"""Tests for the SQLite WAL index store, rowid-bound FTS5, vec0, and query DSL."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from okf_grid.store import IndexStore, PageRecord
from okf_grid.vector_backend import load_sqlite_vec


def _record(
    *,
    id: str,
    rel_path: str,
    title: str = "Title",
    project: str = "proj",
    status: str = "stable",
    type: str = "concept",
    description: str | None = None,
    superseded_by: str | None = None,
    trust_tier: str = "official",
    generated_at: str | None = None,
    stale_after: str | None = None,
    tags: list[str] | None = None,
    aliases: list[str] | None = None,
    attrs: dict[str, object] | None = None,
    body: str = "body",
) -> PageRecord:
    return PageRecord(
        id=id,
        rel_path=rel_path,
        sha256="0" * 64,
        mtime_ns=1,
        size_bytes=len(body.encode("utf-8")),
        type=type,
        title=title,
        description=description,
        project=project,
        status=status,
        superseded_by=superseded_by,
        trust_tier=trust_tier,
        generated_at=generated_at,
        stale_after=stale_after,
        tags=tags or [],
        aliases=aliases or [],
        attrs=attrs or {},
        body=body,
    )


def _unit(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_fts5_delete_uses_rowid_index_not_full_scan(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("m", 0, "sha")
    conn = store.connect()
    try:
        rowid_plan = [
            row[3]
            for row in conn.execute(
                "EXPLAIN QUERY PLAN DELETE FROM raw_fts WHERE rowid = ?", (1,)
            )
        ]
        path_plan = [
            row[3]
            for row in conn.execute(
                "EXPLAIN QUERY PLAN DELETE FROM raw_fts WHERE rel_path = ?", ("a.md",)
            )
        ]
    finally:
        conn.close()

    assert any("INDEX 0:=" in detail for detail in rowid_plan), rowid_plan
    assert all("INDEX 0:=" not in detail for detail in path_plan), path_plan


def test_vec0_multipartition_search_sorted_globally_by_distance(tmp_path: Path) -> None:
    store = IndexStore(tmp_path / "index.db", vector_dim=4)
    store.init_schema("model-a", 4, "sha-a")
    if not store.vector_backend.enabled:
        pytest.skip("sqlite-vec unavailable in this environment")

    conn = store.connect()
    try:
        assert load_sqlite_vec(conn)
        store.vector_backend.ensure_tables(conn)
        query = _unit([1.0, 0.0, 0.0, 0.0])
        td_game = _unit([1.0, 0.7, 0.0, 0.0])
        shared = _unit([1.0, 0.14, 0.0, 0.0])

        store.upsert_page_record(
            conn,
            _record(id="td", rel_path="demo-game/archer.md", project="demo-game"),
            [],
            [],
            ("archer", "", "archer body"),
            td_game,
        )
        store.upsert_page_record(
            conn,
            _record(id="hist", rel_path="shared-history/cao.md", project="shared-history"),
            [],
            [],
            ("cao", "", "cao body"),
            shared,
        )
        conn.commit()

        rows = store.vector_backend.search_pages(
            conn, query, ["demo-game", "shared-history"], 1
        )
        rows_two = store.vector_backend.search_pages(
            conn, query, ["demo-game", "shared-history"], 2
        )
    finally:
        conn.close()

    assert len(rows) == 1, rows
    assert rows[0][1] == "shared-history"
    assert rows[0][2] < 0.05
    assert len(rows_two) == 2, rows_two
    assert [row[1] for row in rows_two] == ["shared-history", "demo-game"]
    assert rows_two[0][2] < rows_two[1][2]


def test_model_dim_change_and_disabled_adapter_safety(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    store_a = IndexStore(db_path, vector_dim=4)
    store_a.init_schema("model-a", 4, "sha-a")
    if not store_a.vector_backend.enabled:
        pytest.skip("sqlite-vec unavailable in this environment")

    conn = store_a.connect()
    try:
        store_a.upsert_raw_file(conn, "doc.txt", "proj", "abc", 1, 1, 1)
        conn.commit()
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'pages_vec'"
        ).fetchone()[0]
        assert "float[4]" in sql
    finally:
        conn.close()

    store_b = IndexStore(db_path, vector_dim=8)
    changed = store_b.init_schema("model-a", 8, "sha-a")
    assert changed is True

    conn = store_b.connect()
    try:
        vec_indexed = conn.execute(
            "SELECT vec_indexed FROM raw_files WHERE rel_path = 'doc.txt'"
        ).fetchone()[0]
        assert vec_indexed == 0
        sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = 'pages_vec'"
        ).fetchone()[0]
        assert "float[8]" in sql
        conn.execute("UPDATE raw_files SET vec_indexed = 1 WHERE rel_path = 'doc.txt'")
        conn.commit()
    finally:
        conn.close()

    # Disabled adapters must never drop vec0 or reset vec_indexed/meta.
    for kwargs in ({"enable_vectors": False}, {"vector_dim": 0}):
        disabled = IndexStore(db_path, **kwargs)
        assert disabled.init_schema("model-a", 8, "sha-a") is False
        conn = disabled.connect()
        try:
            still_indexed = conn.execute(
                "SELECT vec_indexed FROM raw_files WHERE rel_path = 'doc.txt'"
            ).fetchone()[0]
            assert still_indexed == 1
            assert (
                conn.execute(
                    "SELECT name FROM sqlite_master WHERE name = 'pages_vec'"
                ).fetchone()
                is not None
            )
            meta_dim = disabled.get_meta(conn, "embedding_dim")
            assert meta_dim == "8"
        finally:
            conn.close()


def test_disabled_delete_then_reenable_rebuilds_stale_vectors(tmp_path: Path) -> None:
    db_path = tmp_path / "index.db"
    seed = IndexStore(db_path, vector_dim=4)
    seed.init_schema("model-a", 4, "sha-a")
    if not seed.vector_backend.enabled:
        pytest.skip("sqlite-vec unavailable in this environment")

    query = _unit([1.0, 0.0, 0.0, 0.0])
    conn = seed.connect()
    try:
        seed.vector_backend.ensure_tables(conn)
        old_rowid = seed.upsert_page_record(
            conn,
            _record(id="p1", rel_path="proj/a.md", project="proj"),
            [],
            [],
            ("a", "", "body a"),
            _unit([1.0, 0.0, 0.0, 0.0]),
        )
        conn.commit()
        assert seed.vector_backend.search_pages(conn, query, None, 5)
    finally:
        conn.close()

    disabled = IndexStore(db_path, enable_vectors=False)
    assert disabled.init_schema("model-a", 4, "sha-a") is False

    conn = disabled.connect()
    try:
        # Merely opening disabled must not mark vectors stale.
        assert disabled.get_meta(conn, "vec_stale") is None
        disabled.delete_page_by_rel_path(conn, "proj/a.md")
        new_rowid = disabled.upsert_page_record(
            conn,
            _record(id="p2", rel_path="proj/b.md", project="proj", title="B"),
            [],
            [],
            ("b", "", "body b"),
            None,
        )
        conn.commit()
        assert disabled.get_meta(conn, "vec_stale") == "1"
    finally:
        conn.close()
    assert new_rowid == old_rowid

    reenabled = IndexStore(db_path, vector_dim=4)
    assert reenabled.init_schema("model-a", 4, "sha-a") is True
    conn = reenabled.connect()
    try:
        assert reenabled.vector_backend.search_pages(conn, query, None, 5) == []
        assert reenabled.get_meta(conn, "vec_stale") == "0"
    finally:
        conn.close()


def test_upsert_page_preserves_rowid_and_rejects_duplicate_id_across_paths(
    tmp_path: Path,
) -> None:
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("m", 0, "sha")
    conn = store.connect()
    try:
        rowid_a = store.upsert_page_record(
            conn,
            _record(id="p1", rel_path="proj/a.md", title="A"),
            [("alpha", "aliases")],
            [("wiki:proj/x.md", "body_link")],
            ("a", "alpha", "body a"),
            None,
        )
        conn.commit()
        rowid_b = store.upsert_page_record(
            conn,
            _record(id="p1", rel_path="proj/a.md", title="A2"),
            [("alpha", "aliases")],
            [],
            ("a2", "alpha", "body a2"),
            None,
        )
        conn.commit()

        assert rowid_a == rowid_b
        assert conn.execute("SELECT COUNT(*) FROM pages_fts").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM pages WHERE id = 'p1'").fetchone()[0] == 1

        conflict = _record(id="p1", rel_path="proj/b.md", title="B")
        with pytest.raises(sqlite3.IntegrityError):
            store.upsert_page_record(conn, conflict, [], [], ("b", "", "body b"), None)
        conn.rollback()
    finally:
        conn.close()


def test_query_cards_dsl_chinese_array_contains_and_bad_path_rejected(
    tmp_path: Path,
) -> None:
    store = IndexStore(tmp_path / "index.db", enable_vectors=False)
    store.init_schema("m", 0, "sha")
    conn = store.connect()
    try:
        store.upsert_page_record(
            conn,
            _record(
                id="p1",
                rel_path="proj/cao.md",
                title="曹操",
                description="魏武帝",
                tags=["三国", "人物"],
                attrs={
                    "affiliations": ["曹魏", "东汉"],
                    "base_cost": 50,
                    "nickname": "孟德",
                },
            ),
            [],
            [],
            ("cao", "", "cao"),
            None,
        )
        store.upsert_page_record(
            conn,
            _record(
                id="p2",
                rel_path="proj/liu.md",
                title="刘备",
                status="draft",
                tags=["三国"],
                attrs={"affiliations": ["蜀汉"], "base_cost": 70, "nickname": "玄德"},
            ),
            [],
            [],
            ("liu", "", "liu"),
            None,
        )
        conn.commit()

        def run(**kwargs: object) -> dict[str, object]:
            return store.query_cards(conn, **kwargs)  # type: ignore[arg-type]

        def ids(result: dict[str, object]) -> set[str]:
            items = result["items"]
            assert isinstance(items, list)
            return {item["id"] for item in items}

        assert ids(run(filters=[{"field": "status", "op": "=", "value": "stable"}])) == {"p1"}
        assert ids(run(filters=[{"field": "status", "op": "!=", "value": "stable"}])) == {"p2"}
        assert ids(
            run(filters=[{"field": "attrs.base_cost", "op": "<", "value": 60}])
        ) == {"p1"}
        assert ids(
            run(filters=[{"field": "attrs.base_cost", "op": "<=", "value": 50}])
        ) == {"p1"}
        assert ids(
            run(filters=[{"field": "attrs.base_cost", "op": ">", "value": 60}])
        ) == {"p2"}
        assert ids(
            run(filters=[{"field": "attrs.base_cost", "op": ">=", "value": 70}])
        ) == {"p2"}
        assert ids(run(filters=[{"field": "id", "op": "in", "value": ["p1", "p2"]}])) == {
            "p1",
            "p2",
        }
        assert ids(run(filters=[{"field": "tags", "op": "contains", "value": "人物"}])) == {
            "p1"
        }
        assert ids(
            run(filters=[{"field": "attrs.affiliations", "op": "contains", "value": "曹魏"}])
        ) == {"p1"}
        assert ids(run(filters=[{"field": "title", "op": "contains", "value": "曹"}])) == {
            "p1"
        }
        assert ids(
            run(filters=[{"field": "attrs.nickname", "op": "contains", "value": "孟"}])
        ) == {"p1"}
        assert ids(run(filters=[{"field": "superseded_by", "op": "is_null"}])) == {
            "p1",
            "p2",
        }
        assert ids(run(filters=[{"field": "attrs.nickname", "op": "not_null"}])) == {
            "p1",
            "p2",
        }
        assert run(filters=[{"field": "id", "op": "in", "value": []}])["total"] == 0

        clamped = run(limit=100)
        assert clamped["limit"] == 50

        projected = run(fields=["id", "title"])
        for item in projected["items"]:
            assert set(item) == {"id", "title"}

        attr_projected = run(fields=["id", "attrs.base_cost"])
        by_id = {item["id"]: item for item in attr_projected["items"]}
        assert by_id["p1"]["attrs.base_cost"] == 50

        sorted_desc = run(sort_by="attrs.base_cost", sort_dir="desc")
        assert [item["id"] for item in sorted_desc["items"]] == ["p2", "p1"]

        with pytest.raises(ValueError):
            run(limit=0)
        with pytest.raises(ValueError):
            run(offset=-1)
        with pytest.raises(ValueError):
            run(filters=[{"field": "attrs.", "op": "=", "value": 1}])
        with pytest.raises(ValueError):
            run(filters=[{"field": "", "op": "=", "value": 1}])
        with pytest.raises(ValueError):
            run(filters=[{"field": "status", "op": "regex", "value": "stable"}])
        with pytest.raises(ValueError):
            run(filters=[{"field": "status", "op": ["="], "value": "stable"}])
        with pytest.raises(ValueError):
            run(filters=[{"field": "attrs", "op": "=", "value": 1}])
        with pytest.raises(ValueError):
            run(filters=[{"field": "id", "op": "in", "value": "p1"}])
        with pytest.raises(ValueError):
            run(sort_by="attrs.", sort_dir="asc")
        with pytest.raises(ValueError):
            run(sort_dir="sideways")
    finally:
        conn.close()

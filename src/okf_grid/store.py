"""SQLite WAL index store with rowid-bound FTS5 and a partitioned sqlite-vec backend."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from okf_grid.vector_backend import (
    NullVectorBackend,
    SqliteVecBackend,
    VectorBackend,
    load_sqlite_vec,
)

_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

_ALLOWED_OPS = frozenset(
    {"=", "!=", "<", "<=", ">", ">=", "in", "contains", "is_null", "not_null"}
)

_RESERVED_COLUMNS = frozenset(
    {
        "id",
        "rel_path",
        "type",
        "title",
        "description",
        "project",
        "status",
        "superseded_by",
        "trust_tier",
        "tags",
        "generated_at",
        "stale_after",
    }
)

_DDL: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    (
        "CREATE TABLE IF NOT EXISTS pages ("
        "id TEXT PRIMARY KEY NOT NULL, rel_path TEXT UNIQUE NOT NULL, sha256 TEXT NOT NULL, "
        "mtime_ns INTEGER NOT NULL, size_bytes INTEGER NOT NULL, type TEXT NOT NULL, "
        "title TEXT NOT NULL, description TEXT, project TEXT NOT NULL, status TEXT NOT NULL, "
        "superseded_by TEXT, trust_tier TEXT NOT NULL, generated_at TEXT, stale_after TEXT, "
        "tags_json TEXT NOT NULL, aliases_json TEXT NOT NULL, attrs_json TEXT NOT NULL, "
        "body TEXT NOT NULL)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_pages_project_type_status "
        "ON pages(project, type, status)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS aliases ("
        "project TEXT NOT NULL, alias_norm TEXT NOT NULL, page_id TEXT NOT NULL, "
        "source_field TEXT NOT NULL, PRIMARY KEY(project, alias_norm))"
    ),
    "CREATE INDEX IF NOT EXISTS idx_aliases_page_id ON aliases(page_id)",
    (
        "CREATE TABLE IF NOT EXISTS links ("
        "src_page_id TEXT NOT NULL, dst_target TEXT NOT NULL, kind TEXT NOT NULL)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_links_src ON links(src_page_id)",
    "CREATE INDEX IF NOT EXISTS idx_links_dst ON links(dst_target)",
    (
        "CREATE TABLE IF NOT EXISTS sync_errors ("
        "rel_path TEXT PRIMARY KEY, mtime_ns INTEGER NOT NULL, "
        "error_kind TEXT NOT NULL, error_msg TEXT NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS raw_files ("
        "rel_path TEXT PRIMARY KEY, project TEXT NOT NULL, sha256 TEXT NOT NULL, "
        "mtime_ns INTEGER NOT NULL, fts_indexed INTEGER NOT NULL DEFAULT 0, "
        "vec_indexed INTEGER NOT NULL DEFAULT 0)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_raw_files_project_vec "
        "ON raw_files(project, vec_indexed)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS raw_chunks ("
        "chunk_id INTEGER PRIMARY KEY AUTOINCREMENT, rel_path TEXT NOT NULL, "
        "project TEXT NOT NULL, start_line INTEGER NOT NULL, end_line INTEGER NOT NULL, "
        "text TEXT NOT NULL, "
        "FOREIGN KEY(rel_path) REFERENCES raw_files(rel_path) ON DELETE CASCADE)"
    ),
    "CREATE INDEX IF NOT EXISTS idx_raw_chunks_rel_path ON raw_chunks(rel_path)",
    "CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(title_tok, aliases_tok, body_tok)",
    (
        "CREATE VIRTUAL TABLE IF NOT EXISTS raw_fts "
        "USING fts5(project UNINDEXED, rel_path UNINDEXED, text_tok)"
    ),
)

_COMPACT_FIELDS = (
    "id",
    "rel_path",
    "type",
    "title",
    "description",
    "project",
    "status",
    "trust_tier",
    "tags",
    "generated_at",
    "stale_after",
    "attrs",
)


def _like_escape(value: str) -> str:
    """Escape LIKE wildcards so a literal query never expands to a pattern."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _nested_get(data: dict[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


@dataclass
class PageRecord:
    """Materialized wiki card ready to be indexed."""

    id: str
    rel_path: str
    sha256: str
    mtime_ns: int
    size_bytes: int
    type: str
    title: str
    description: str | None
    project: str
    status: str
    superseded_by: str | None
    trust_tier: str
    generated_at: str | None
    stale_after: str | None
    tags: list[str]
    aliases: list[str]
    attrs: dict[str, Any]
    body: str


class IndexStore:
    """Per-request SQLite connection factory and index mutation helpers."""

    def __init__(
        self,
        db_path: Path,
        vector_dim: int = 384,
        enable_vectors: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.enable_vectors = enable_vectors
        if enable_vectors and vector_dim > 0:
            self.vector_backend: VectorBackend = SqliteVecBackend(vector_dim)
        else:
            self.vector_backend = NullVectorBackend()

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA foreign_keys=ON")
        if self.enable_vectors and not load_sqlite_vec(conn):
            self.vector_backend = NullVectorBackend()
        return conn

    def init_schema(
        self,
        embedding_model_id: str,
        embedding_dim: int,
        embedding_model_sha256: str,
    ) -> bool:
        conn = self.connect()
        try:
            for statement in _DDL:
                conn.execute(statement)
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', '1')"
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('aliases_version', '0')"
            )

            if (
                not self.enable_vectors
                or embedding_dim <= 0
                or not self.vector_backend.enabled
            ):
                self.vector_backend = NullVectorBackend()
                conn.commit()
                return False

            prev_model_id = self.get_meta(conn, "embedding_model_id")
            prev_dim = self.get_meta(conn, "embedding_dim")
            prev_sha256 = self.get_meta(conn, "embedding_model_sha256")
            changed = prev_model_id is not None and (
                prev_model_id != embedding_model_id
                or prev_dim != str(embedding_dim)
                or prev_sha256 != embedding_model_sha256
            )

            vec_stale = self.get_meta(conn, "vec_stale") == "1"
            self.vector_backend = SqliteVecBackend(embedding_dim)
            if changed or vec_stale:
                self.vector_backend.rebuild_for_dim(conn, embedding_dim)
                conn.execute("UPDATE raw_files SET vec_indexed = 0")
                self.set_meta(conn, "vec_stale", "0")
                self.set_meta(conn, "pages_vec_stale", "1")
            else:
                self.vector_backend.ensure_tables(conn)

            self.set_meta(conn, "embedding_model_id", embedding_model_id)
            self.set_meta(conn, "embedding_dim", str(embedding_dim))
            self.set_meta(conn, "embedding_model_sha256", embedding_model_sha256)
            conn.commit()
            return changed or vec_stale
        finally:
            conn.close()

    def get_meta(self, conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def increment_aliases_version(self, conn: sqlite3.Connection) -> int:
        current = self.get_meta(conn, "aliases_version")
        new_value = int(current or "0") + 1
        self.set_meta(conn, "aliases_version", str(new_value))
        return new_value

    def upsert_page_record(
        self,
        conn: sqlite3.Connection,
        record: PageRecord,
        alias_entries: Sequence[tuple[str, str]],
        links: Sequence[tuple[str, str]],
        fts_tokens: tuple[str, str, str],
        embedding: np.ndarray | None,
    ) -> int:
        conn.execute("SAVEPOINT upsert_page")
        try:
            page_rowid = self._apply_page_record(
                conn, record, alias_entries, links, fts_tokens, embedding
            )
        except Exception:
            conn.execute("ROLLBACK TO SAVEPOINT upsert_page")
            conn.execute("RELEASE SAVEPOINT upsert_page")
            raise
        conn.execute("RELEASE SAVEPOINT upsert_page")
        return page_rowid

    def _apply_page_record(
        self,
        conn: sqlite3.Connection,
        record: PageRecord,
        alias_entries: Sequence[tuple[str, str]],
        links: Sequence[tuple[str, str]],
        fts_tokens: tuple[str, str, str],
        embedding: np.ndarray | None,
    ) -> int:
        tags_json = json.dumps(record.tags, ensure_ascii=False)
        aliases_json = json.dumps(record.aliases, ensure_ascii=False)
        attrs_json = json.dumps(record.attrs, ensure_ascii=False)

        existing = conn.execute(
            "SELECT rowid, id FROM pages WHERE rel_path = ?", (record.rel_path,)
        ).fetchone()
        if existing is not None:
            page_rowid = int(existing[0])
            existing_id = str(existing[1])
            conn.execute(
                "UPDATE pages SET id = ?, rel_path = ?, sha256 = ?, mtime_ns = ?, "
                "size_bytes = ?, type = ?, title = ?, description = ?, project = ?, "
                "status = ?, superseded_by = ?, trust_tier = ?, generated_at = ?, "
                "stale_after = ?, tags_json = ?, aliases_json = ?, attrs_json = ?, "
                "body = ? WHERE rowid = ?",
                (
                    record.id,
                    record.rel_path,
                    record.sha256,
                    record.mtime_ns,
                    record.size_bytes,
                    record.type,
                    record.title,
                    record.description,
                    record.project,
                    record.status,
                    record.superseded_by,
                    record.trust_tier,
                    record.generated_at,
                    record.stale_after,
                    tags_json,
                    aliases_json,
                    attrs_json,
                    record.body,
                    page_rowid,
                ),
            )
            conn.execute("DELETE FROM aliases WHERE page_id = ?", (existing_id,))
            conn.execute("DELETE FROM links WHERE src_page_id = ?", (existing_id,))
            if record.id != existing_id:
                conn.execute("DELETE FROM aliases WHERE page_id = ?", (record.id,))
                conn.execute("DELETE FROM links WHERE src_page_id = ?", (record.id,))
        else:
            cursor = conn.execute(
                "INSERT INTO pages (id, rel_path, sha256, mtime_ns, size_bytes, type, "
                "title, description, project, status, superseded_by, trust_tier, "
                "generated_at, stale_after, tags_json, aliases_json, attrs_json, body) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.rel_path,
                    record.sha256,
                    record.mtime_ns,
                    record.size_bytes,
                    record.type,
                    record.title,
                    record.description,
                    record.project,
                    record.status,
                    record.superseded_by,
                    record.trust_tier,
                    record.generated_at,
                    record.stale_after,
                    tags_json,
                    aliases_json,
                    attrs_json,
                    record.body,
                ),
            )
            page_rowid = int(cursor.lastrowid)

        if record.status != "deprecated":
            seen: set[str] = set()
            for alias_norm, source_field in alias_entries:
                if alias_norm in seen:
                    continue
                seen.add(alias_norm)
                conn.execute(
                    "INSERT INTO aliases(project, alias_norm, page_id, source_field) "
                    "VALUES (?, ?, ?, ?)",
                    (record.project, alias_norm, record.id, source_field),
                )

        for dst_target, kind in links:
            conn.execute(
                "INSERT INTO links(src_page_id, dst_target, kind) VALUES (?, ?, ?)",
                (record.id, dst_target, kind),
            )

        conn.execute("DELETE FROM pages_fts WHERE rowid = ?", (page_rowid,))
        conn.execute(
            "INSERT INTO pages_fts(rowid, title_tok, aliases_tok, body_tok) "
            "VALUES (?, ?, ?, ?)",
            (page_rowid, fts_tokens[0], fts_tokens[1], fts_tokens[2]),
        )

        if self.vector_backend.enabled:
            if embedding is not None:
                self.vector_backend.upsert_page_vec(
                    conn, page_rowid, record.project, embedding
                )
            else:
                self.vector_backend.delete_page_vec(conn, page_rowid)
        else:
            self.set_meta(conn, "vec_stale", "1")

        return page_rowid

    def delete_page_by_rel_path(self, conn: sqlite3.Connection, rel_path: str) -> None:
        existing = conn.execute(
            "SELECT rowid, id FROM pages WHERE rel_path = ?", (rel_path,)
        ).fetchone()
        if existing is None:
            return
        page_rowid = int(existing[0])
        page_id = str(existing[1])
        conn.execute("DELETE FROM aliases WHERE page_id = ?", (page_id,))
        conn.execute("DELETE FROM links WHERE src_page_id = ?", (page_id,))
        conn.execute("DELETE FROM pages_fts WHERE rowid = ?", (page_rowid,))
        self.vector_backend.delete_page_vec(conn, page_rowid)
        conn.execute("DELETE FROM pages WHERE rowid = ?", (page_rowid,))
        if not self.vector_backend.enabled:
            self.set_meta(conn, "vec_stale", "1")

    def find_alias_conflicts(
        self,
        conn: sqlite3.Connection,
        project: str,
        alias_norms: Sequence[str],
        exclude_page_id: str | None = None,
    ) -> list[tuple[str, str]]:
        if not alias_norms:
            return []
        placeholders = ",".join("?" for _ in alias_norms)
        sql = (
            "SELECT alias_norm, page_id FROM aliases "
            f"WHERE project = ? AND alias_norm IN ({placeholders})"
        )
        params: list[object] = [project, *alias_norms]
        if exclude_page_id is not None:
            sql += " AND page_id != ?"
            params.append(exclude_page_id)
        return [(str(row[0]), str(row[1])) for row in conn.execute(sql, params)]

    def get_all_aliases(self, conn: sqlite3.Connection) -> list[str]:
        aliases: list[str] = []
        for row in conn.execute(
            "SELECT DISTINCT value FROM pages, json_each(pages.aliases_json) "
            "WHERE pages.status != 'deprecated'"
        ):
            if row[0] is not None:
                aliases.append(str(row[0]))
        for row in conn.execute("SELECT DISTINCT alias_norm FROM aliases"):
            if row[0] is not None:
                aliases.append(str(row[0]))
        return list(dict.fromkeys(aliases))

    def get_page_by_id_or_path(
        self,
        conn: sqlite3.Connection,
        page_id: str | None = None,
        rel_path: str | None = None,
    ) -> dict[str, Any] | None:
        if page_id is not None:
            row = conn.execute(
                "SELECT rowid, * FROM pages WHERE id = ?", (page_id,)
            ).fetchone()
        elif rel_path is not None:
            normalized = rel_path.lstrip("/")
            row = conn.execute(
                "SELECT rowid, * FROM pages WHERE rel_path = ?", (normalized,)
            ).fetchone()
        else:
            return None
        if row is None:
            return None
        return self._row_to_mapping(row)

    def get_links_for_page(
        self, conn: sqlite3.Connection, page_id: str, rel_path: str
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        forward = [
            {"target": str(row[0]), "kind": str(row[1])}
            for row in conn.execute(
                "SELECT dst_target, kind FROM links WHERE src_page_id = ?", (page_id,)
            )
        ]
        backlinks = [
            {
                "src_page_id": str(row[0]),
                "src_rel_path": str(row[1]),
                "src_title": str(row[2]),
                "kind": str(row[3]),
            }
            for row in conn.execute(
                "SELECT links.src_page_id, pages.rel_path, pages.title, links.kind "
                "FROM links JOIN pages ON pages.id = links.src_page_id "
                "WHERE links.dst_target = ?",
                (f"wiki:{rel_path}",),
            )
        ]
        return forward, backlinks

    def record_sync_error(
        self,
        conn: sqlite3.Connection,
        rel_path: str,
        mtime_ns: int,
        error_kind: str,
        error_msg: str,
    ) -> None:
        conn.execute(
            "INSERT INTO sync_errors(rel_path, mtime_ns, error_kind, error_msg) "
            "VALUES (?, ?, ?, ?) "
            "ON CONFLICT(rel_path) DO UPDATE SET mtime_ns = excluded.mtime_ns, "
            "error_kind = excluded.error_kind, error_msg = excluded.error_msg",
            (rel_path, mtime_ns, error_kind, error_msg),
        )

    def clear_sync_error(self, conn: sqlite3.Connection, rel_path: str) -> None:
        conn.execute("DELETE FROM sync_errors WHERE rel_path = ?", (rel_path,))

    def list_sync_errors(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        return [
            {
                "rel_path": str(row["rel_path"]),
                "mtime_ns": int(row["mtime_ns"]),
                "error_kind": str(row["error_kind"]),
                "error_msg": str(row["error_msg"]),
            }
            for row in conn.execute("SELECT * FROM sync_errors ORDER BY rel_path")
        ]

    def reset_wiki_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute("DELETE FROM pages_fts")
        conn.execute("DELETE FROM aliases")
        conn.execute("DELETE FROM links")
        conn.execute("DELETE FROM sync_errors")
        if self.vector_backend.enabled:
            conn.execute("DELETE FROM pages_vec")
        conn.execute("DELETE FROM pages")
        if not self.vector_backend.enabled:
            self.set_meta(conn, "vec_stale", "1")

    def upsert_raw_file(
        self,
        conn: sqlite3.Connection,
        rel_path: str,
        project: str,
        sha256: str,
        mtime_ns: int,
        fts_indexed: int,
        vec_indexed: int,
    ) -> None:
        conn.execute(
            "INSERT INTO raw_files(rel_path, project, sha256, mtime_ns, "
            "fts_indexed, vec_indexed) VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(rel_path) DO UPDATE SET project = excluded.project, "
            "sha256 = excluded.sha256, mtime_ns = excluded.mtime_ns, "
            "fts_indexed = excluded.fts_indexed, vec_indexed = excluded.vec_indexed",
            (rel_path, project, sha256, mtime_ns, fts_indexed, vec_indexed),
        )

    def delete_raw_file(self, conn: sqlite3.Connection, rel_path: str) -> None:
        chunk_ids = [
            int(row[0])
            for row in conn.execute(
                "SELECT chunk_id FROM raw_chunks WHERE rel_path = ?", (rel_path,)
            )
        ]
        if chunk_ids:
            conn.executemany(
                "DELETE FROM raw_fts WHERE rowid = ?",
                [(chunk_id,) for chunk_id in chunk_ids],
            )
            self.vector_backend.delete_raw_vecs(conn, chunk_ids)
        conn.execute("DELETE FROM raw_chunks WHERE rel_path = ?", (rel_path,))
        conn.execute("DELETE FROM raw_files WHERE rel_path = ?", (rel_path,))
        if not self.vector_backend.enabled:
            self.set_meta(conn, "vec_stale", "1")

    def replace_raw_chunks(
        self,
        conn: sqlite3.Connection,
        rel_path: str,
        project: str,
        chunks: Sequence[tuple[int, int, str, str]],
    ) -> list[int]:
        existing = [
            int(row[0])
            for row in conn.execute(
                "SELECT chunk_id FROM raw_chunks WHERE rel_path = ?", (rel_path,)
            )
        ]
        if existing:
            conn.executemany(
                "DELETE FROM raw_fts WHERE rowid = ?",
                [(chunk_id,) for chunk_id in existing],
            )
            self.vector_backend.delete_raw_vecs(conn, existing)
            conn.execute("DELETE FROM raw_chunks WHERE rel_path = ?", (rel_path,))

        inserted: list[int] = []
        for start_line, end_line, text, text_tok in chunks:
            cursor = conn.execute(
                "INSERT INTO raw_chunks(rel_path, project, start_line, end_line, text) "
                "VALUES (?, ?, ?, ?, ?)",
                (rel_path, project, start_line, end_line, text),
            )
            chunk_id = int(cursor.lastrowid)
            conn.execute(
                "INSERT INTO raw_fts(rowid, project, rel_path, text_tok) "
                "VALUES (?, ?, ?, ?)",
                (chunk_id, project, rel_path, text_tok),
            )
            inserted.append(chunk_id)
        if not self.vector_backend.enabled:
            self.set_meta(conn, "vec_stale", "1")
        return inserted

    def list_pending_vec_raw_files(
        self,
        conn: sqlite3.Connection,
        exclude_projects: Sequence[str] = (),
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT rel_path, project, sha256, mtime_ns, fts_indexed, vec_indexed "
            "FROM raw_files WHERE fts_indexed = 1 AND vec_indexed = 0"
        )
        params: list[object] = []
        if exclude_projects:
            placeholders = ",".join("?" for _ in exclude_projects)
            sql += f" AND project NOT IN ({placeholders})"
            params.extend(exclude_projects)
        sql += " ORDER BY rel_path ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [dict(row) for row in conn.execute(sql, params)]

    def get_raw_chunks_for_file(
        self, conn: sqlite3.Connection, rel_path: str
    ) -> list[tuple[int, str, str]]:
        return [
            (int(row[0]), str(row[1]), str(row[2]))
            for row in conn.execute(
                "SELECT chunk_id, project, text FROM raw_chunks "
                "WHERE rel_path = ? ORDER BY chunk_id ASC",
                (rel_path,),
            )
        ]

    def mark_raw_vec_indexed(
        self, conn: sqlite3.Connection, rel_path: str, value: int = 1
    ) -> None:
        conn.execute(
            "UPDATE raw_files SET vec_indexed = ? WHERE rel_path = ?", (value, rel_path)
        )

    def reset_raw_tables(
        self, conn: sqlite3.Connection, stage: Literal["fts", "vec", "both"]
    ) -> None:
        if stage == "vec":
            if self.vector_backend.enabled:
                conn.execute("DELETE FROM raw_vec")
            conn.execute("UPDATE raw_files SET vec_indexed = 0")
            if not self.vector_backend.enabled:
                self.set_meta(conn, "vec_stale", "1")
            return
        if stage not in ("fts", "both"):
            raise ValueError(f"unknown stage: {stage!r}")
        conn.execute("DELETE FROM raw_fts")
        if self.vector_backend.enabled:
            conn.execute("DELETE FROM raw_vec")
        conn.execute("DELETE FROM raw_chunks")
        conn.execute("DELETE FROM raw_files")
        if not self.vector_backend.enabled:
            self.set_meta(conn, "vec_stale", "1")

    def query_cards(
        self,
        conn: sqlite3.Connection,
        filters: Sequence[dict[str, Any]] | None = None,
        fields: Sequence[str] | None = None,
        sort_by: str | None = None,
        sort_dir: Literal["asc", "desc"] = "asc",
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        if limit < 1:
            raise ValueError(f"limit must be >= 1, got {limit!r}")
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset!r}")
        effective_limit = min(limit, 50)

        direction = self._validate_direction(sort_dir)

        where_clauses: list[str] = []
        where_params: list[object] = []
        for entry in filters or []:
            clause, params = self._compile_filter(entry)
            where_clauses.append(clause)
            where_params.extend(params)
        where_sql = " AND ".join(where_clauses) if where_clauses else "1 = 1"

        sort_params: list[object] = []
        if sort_by is not None:
            sort_expr, sort_params = self._resolve_field_expr(sort_by)
        else:
            sort_expr = "pages.rel_path"
        order_sql = f"ORDER BY {sort_expr} {direction}"

        if fields is not None:
            for field in fields:
                if not isinstance(field, str) or not _FIELD_RE.fullmatch(field):
                    raise ValueError(f"invalid projection field: {field!r}")
                if field == "attrs":
                    raise ValueError("Use 'attrs.<key>' to query card attributes")

        total = int(
            conn.execute(
                f"SELECT COUNT(*) FROM pages WHERE {where_sql}", where_params
            ).fetchone()[0]
        )
        rows = conn.execute(
            f"SELECT pages.* FROM pages WHERE {where_sql} {order_sql} LIMIT ? OFFSET ?",
            [*where_params, *sort_params, effective_limit, offset],
        ).fetchall()

        items = [
            self._project_row(row, fields) if fields is not None else self._card(row)
            for row in rows
        ]
        return {
            "items": items,
            "total": total,
            "limit": effective_limit,
            "offset": offset,
        }

    def get_vault_overview(
        self,
        conn: sqlite3.Connection,
        shared_projects: Sequence[str],
        is_stale_fn: Callable[[Any], bool],
    ) -> list[dict[str, Any]]:
        shared_set = set(shared_projects)
        projects: dict[str, dict[str, Any]] = {}
        for row in conn.execute("SELECT project, type, stale_after FROM pages"):
            project = str(row["project"])
            entry = projects.setdefault(
                project,
                {
                    "project": project,
                    "is_shared": project in shared_set,
                    "page_count": 0,
                    "types": {},
                    "stale_count": 0,
                },
            )
            entry["page_count"] += 1
            type_name = str(row["type"])
            entry["types"][type_name] = entry["types"].get(type_name, 0) + 1
            if is_stale_fn(row["stale_after"]):
                entry["stale_count"] += 1

        overview: list[dict[str, Any]] = []
        for project in sorted(projects):
            entry = projects[project]
            entry["types"] = {
                type_name: entry["types"][type_name]
                for type_name in sorted(entry["types"])
            }
            overview.append(entry)
        return overview

    def _validate_direction(self, sort_dir: str) -> str:
        if not isinstance(sort_dir, str):
            raise ValueError(  # noqa: TRY004 - invalid input contract uses ValueError
                f"sort_dir must be a string, got {sort_dir!r}"
            )
        normalized = sort_dir.lower()
        if normalized not in ("asc", "desc"):
            raise ValueError(f"sort_dir must be 'asc' or 'desc', got {sort_dir!r}")
        return normalized.upper()

    def _resolve_field_expr(self, field: str) -> tuple[str, list[object]]:
        if not isinstance(field, str) or not _FIELD_RE.fullmatch(field):
            raise ValueError(f"invalid field name: {field!r}")
        if field == "attrs":
            raise ValueError("Use 'attrs.<key>' to query card attributes")
        if field == "tags":
            return "pages.tags_json", []
        if field in _RESERVED_COLUMNS:
            return f"pages.{field}", []
        path = field.removeprefix("attrs.")
        return "json_extract(pages.attrs_json, ?)", [f"$.{path}"]

    def _compile_filter(self, entry: dict[str, Any]) -> tuple[str, list[object]]:
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004 - DSL validation contract uses ValueError
                f"filter must be a mapping, got {type(entry)!r}"
            )
        field = entry.get("field")
        op = entry.get("op")
        if not isinstance(field, str) or not _FIELD_RE.fullmatch(field):
            raise ValueError(f"invalid field name: {field!r}")
        if not isinstance(op, str) or op not in _ALLOWED_OPS:
            raise ValueError(f"unsupported operator: {op!r}")

        expr, expr_params = self._resolve_field_expr(field)
        kind = self._field_kind(field)
        value = entry.get("value")

        if op == "is_null":
            return f"{expr} IS NULL", expr_params
        if op == "not_null":
            return f"{expr} IS NOT NULL", expr_params
        if op == "contains":
            return self._compile_contains(expr, expr_params, kind, value)
        if op == "in":
            if not isinstance(value, (list, tuple)):
                raise ValueError(
                    f"'in' requires a list or tuple, got {type(value)!r}"
                )
            if not value:
                return "1 = 0", []
            placeholders = ",".join("?" for _ in value)
            return f"{expr} IN ({placeholders})", [*expr_params, *value]
        return f"{expr} {op} ?", [*expr_params, value]

    @staticmethod
    def _field_kind(field: str) -> Literal["tags", "column", "json"]:
        if field == "tags":
            return "tags"
        if field in _RESERVED_COLUMNS:
            return "column"
        return "json"

    @staticmethod
    def _compile_contains(
        expr: str,
        expr_params: list[object],
        kind: Literal["tags", "column", "json"],
        value: object,
    ) -> tuple[str, list[object]]:
        if kind == "tags":
            return (
                "EXISTS (SELECT 1 FROM json_each(pages.tags_json) WHERE value = ?)",
                [value],
            )
        escaped = _like_escape(str(value))
        if kind == "json":
            path = expr_params[0]
            clause = (
                "((json_type(pages.attrs_json, ?) = 'array' AND EXISTS ("
                "SELECT 1 FROM json_each(pages.attrs_json, ?) WHERE value = ?)) "
                "OR (json_type(pages.attrs_json, ?) = 'text' AND CAST("
                "json_extract(pages.attrs_json, ?) AS TEXT) "
                "LIKE '%' || ? || '%' ESCAPE '\\'))"
            )
            return clause, [path, path, value, path, path, escaped]
        return f"{expr} LIKE '%' || ? || '%' ESCAPE '\\'", [escaped]

    @staticmethod
    def _row_to_mapping(row: sqlite3.Row) -> dict[str, Any]:
        keys = row.keys()
        data: dict[str, Any] = {key: row[key] for key in keys}
        for source, target in (
            ("tags_json", "tags"),
            ("aliases_json", "aliases"),
            ("attrs_json", "attrs"),
        ):
            raw = data.pop(source, None)
            data[target] = json.loads(raw) if raw else ({} if target == "attrs" else [])
        return data

    @staticmethod
    def _card(row: sqlite3.Row) -> dict[str, Any]:
        return {
            key: (
                json.loads(row["tags_json"])
                if key == "tags"
                else json.loads(row["attrs_json"])
                if key == "attrs"
                else row[key]
            )
            for key in _COMPACT_FIELDS
        }

    @staticmethod
    def _project_row(row: sqlite3.Row, fields: Sequence[str]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        attrs: dict[str, Any] | None = None
        for field in fields:
            if field == "tags":
                result[field] = json.loads(row["tags_json"])
            elif field in _RESERVED_COLUMNS:
                result[field] = row[field]
            else:
                if attrs is None:
                    attrs = json.loads(row["attrs_json"])
                path = field.removeprefix("attrs.")
                result[field] = _nested_get(attrs, path)
        return result

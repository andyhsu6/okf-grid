"""Vector storage backends: sqlite-vec accelerated search and an inert fallback."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

_MAX_SQL_VARS = 500


def load_sqlite_vec(conn: sqlite3.Connection) -> bool:
    """Best-effort load of the sqlite-vec extension; returns False when unavailable."""
    if not hasattr(conn, "enable_load_extension"):
        return False
    try:
        import sqlite_vec

        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        return True
    except Exception:  # noqa: BLE001 - ImportError/OperationalError/OSError all degrade
        return False


@runtime_checkable
class VectorBackend(Protocol):
    """Minimal contract every vector backend implements."""

    enabled: bool
    dim: int

    def ensure_tables(self, conn: sqlite3.Connection) -> None: ...

    def rebuild_for_dim(self, conn: sqlite3.Connection, new_dim: int) -> None: ...

    def upsert_page_vec(
        self, conn: sqlite3.Connection, page_rowid: int, project: str, vec: np.ndarray
    ) -> None: ...

    def delete_page_vec(self, conn: sqlite3.Connection, page_rowid: int) -> None: ...

    def upsert_raw_vecs(
        self, conn: sqlite3.Connection, items: Sequence[tuple[int, str, np.ndarray]]
    ) -> None: ...

    def delete_raw_vecs(self, conn: sqlite3.Connection, chunk_ids: Sequence[int]) -> None: ...

    def search_pages(
        self,
        conn: sqlite3.Connection,
        query_vec: np.ndarray,
        projects: Sequence[str] | None,
        k: int,
    ) -> list[tuple[int, str, float]]: ...

    def search_raw(
        self,
        conn: sqlite3.Connection,
        query_vec: np.ndarray,
        projects: Sequence[str] | None,
        k: int,
    ) -> list[tuple[int, str, float]]: ...


class NullVectorBackend:
    """Inert backend used when vector search is disabled or unavailable.

    Every mutation is a strict no-op so an existing ``vec0`` schema is never
    dropped; searches simply return nothing.
    """

    enabled: bool = False
    dim: int = 0

    def ensure_tables(self, conn: sqlite3.Connection) -> None:
        return None

    def rebuild_for_dim(self, conn: sqlite3.Connection, new_dim: int) -> None:
        return None

    def upsert_page_vec(
        self, conn: sqlite3.Connection, page_rowid: int, project: str, vec: np.ndarray
    ) -> None:
        return None

    def delete_page_vec(self, conn: sqlite3.Connection, page_rowid: int) -> None:
        return None

    def upsert_raw_vecs(
        self, conn: sqlite3.Connection, items: Sequence[tuple[int, str, np.ndarray]]
    ) -> None:
        return None

    def delete_raw_vecs(self, conn: sqlite3.Connection, chunk_ids: Sequence[int]) -> None:
        return None

    def search_pages(
        self,
        conn: sqlite3.Connection,
        query_vec: np.ndarray,
        projects: Sequence[str] | None,
        k: int,
    ) -> list[tuple[int, str, float]]:
        return []

    def search_raw(
        self,
        conn: sqlite3.Connection,
        query_vec: np.ndarray,
        projects: Sequence[str] | None,
        k: int,
    ) -> list[tuple[int, str, float]]:
        return []


class SqliteVecBackend:
    """sqlite-vec backed storage for page and raw-chunk embeddings."""

    def __init__(self, dim: int) -> None:
        if not _is_positive_int(dim):
            raise ValueError(f"dim must be a positive int, got {dim!r}")
        self.dim = dim
        self.enabled = True

    def _serialize_vec(self, vec: np.ndarray) -> bytes:
        arr = np.asarray(vec, dtype="<f4").ravel()
        if arr.shape != (self.dim,):
            raise ValueError(
                f"vector shape {arr.shape} does not match backend dim {self.dim}"
            )
        return arr.tobytes()

    def ensure_tables(self, conn: sqlite3.Connection) -> None:
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS pages_vec USING vec0("
            "page_rowid INTEGER PRIMARY KEY, project TEXT PARTITION KEY, "
            f"embedding float[{self.dim}] distance_metric=cosine)"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS raw_vec USING vec0("
            "chunk_id INTEGER PRIMARY KEY, project TEXT PARTITION KEY, "
            f"embedding float[{self.dim}] distance_metric=cosine)"
        )

    def rebuild_for_dim(self, conn: sqlite3.Connection, new_dim: int) -> None:
        if not _is_positive_int(new_dim):
            raise ValueError(f"new_dim must be a positive int, got {new_dim!r}")
        self.dim = new_dim
        conn.execute("DROP TABLE IF EXISTS pages_vec")
        conn.execute("DROP TABLE IF EXISTS raw_vec")
        self.ensure_tables(conn)

    def upsert_page_vec(
        self, conn: sqlite3.Connection, page_rowid: int, project: str, vec: np.ndarray
    ) -> None:
        conn.execute("DELETE FROM pages_vec WHERE page_rowid = ?", (int(page_rowid),))
        conn.execute(
            "INSERT INTO pages_vec(page_rowid, project, embedding) VALUES (?, ?, ?)",
            (int(page_rowid), project, self._serialize_vec(vec)),
        )

    def delete_page_vec(self, conn: sqlite3.Connection, page_rowid: int) -> None:
        conn.execute("DELETE FROM pages_vec WHERE page_rowid = ?", (int(page_rowid),))

    def upsert_raw_vecs(
        self, conn: sqlite3.Connection, items: Sequence[tuple[int, str, np.ndarray]]
    ) -> None:
        rows = [
            (int(chunk_id), project, self._serialize_vec(vec))
            for chunk_id, project, vec in items
        ]
        if not rows:
            return
        conn.executemany(
            "DELETE FROM raw_vec WHERE chunk_id = ?", [(row[0],) for row in rows]
        )
        conn.executemany(
            "INSERT INTO raw_vec(chunk_id, project, embedding) VALUES (?, ?, ?)", rows
        )

    def delete_raw_vecs(self, conn: sqlite3.Connection, chunk_ids: Sequence[int]) -> None:
        ids = [int(chunk_id) for chunk_id in chunk_ids]
        for start in range(0, len(ids), _MAX_SQL_VARS):
            batch = ids[start : start + _MAX_SQL_VARS]
            placeholders = ",".join("?" for _ in batch)
            conn.execute(
                f"DELETE FROM raw_vec WHERE chunk_id IN ({placeholders})", batch
            )

    def _search_table(
        self,
        conn: sqlite3.Connection,
        table: str,
        id_col: str,
        query_vec: np.ndarray,
        projects: Sequence[str] | None,
        k: int,
    ) -> list[tuple[int, str, float]]:
        if k <= 0:
            return []
        qbytes = self._serialize_vec(query_vec)
        if projects is not None:
            unique_projects = list(dict.fromkeys(projects))
            if not unique_projects:
                return []
            placeholders = ",".join("?" for _ in unique_projects)
            # MATERIALIZED is required: sqlite-vec 0.1.9 rejects a bare KNN query
            # that also carries a LIMIT unless it is isolated in its own CTE.
            sql = (
                "WITH knn AS MATERIALIZED (\n"
                f"    SELECT {id_col}, project, distance\n"
                f"    FROM {table}\n"
                f"    WHERE embedding MATCH ? AND project IN ({placeholders}) AND k = ?\n"
                ")\n"
                f"SELECT {id_col}, project, distance\n"
                "FROM knn\n"
                "ORDER BY distance\n"
                "LIMIT ?"
            )
            params: list[object] = [qbytes, *unique_projects, k, k]
        else:
            sql = (
                f"SELECT {id_col}, project, distance\n"
                f"FROM {table}\n"
                "WHERE embedding MATCH ? AND k = ?\n"
                "ORDER BY distance"
            )
            params = [qbytes, k]
        rows = conn.execute(sql, params).fetchall()
        return [(int(row[0]), str(row[1]), float(row[2])) for row in rows]

    def search_pages(
        self,
        conn: sqlite3.Connection,
        query_vec: np.ndarray,
        projects: Sequence[str] | None,
        k: int,
    ) -> list[tuple[int, str, float]]:
        return self._search_table(conn, "pages_vec", "page_rowid", query_vec, projects, k)

    def search_raw(
        self,
        conn: sqlite3.Connection,
        query_vec: np.ndarray,
        projects: Sequence[str] | None,
        k: int,
    ) -> list[tuple[int, str, float]]:
        return self._search_table(conn, "raw_vec", "chunk_id", query_vec, projects, k)


def _is_positive_int(value: object) -> bool:
    """True only for genuine ints > 0 (``bool`` is an ``int`` subclass)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0

"""Hybrid wiki search: exact-alias pin + rjieba FTS5 BM25 + partitioned vector RRF."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any

from okf_grid.config import VaultConfig
from okf_grid.embeddings import EmbeddingAdapter
from okf_grid.okf_adapters import OKFAdapter, read_bundle_adapter
from okf_grid.schema_registry import normalize_alias
from okf_grid.store import IndexStore
from okf_grid.sync import SyncScheduler
from okf_grid.tokenizer import ThreadSafeTokenizer

_PIN_PRIMARY = 10.0
_PIN_SHARED = 8.0
_RRF_K = 60.0
_PRIMARY_BOOST = 1.15
_STALE_OR_DEPRECATED_FACTOR = 0.75
_MAX_HOPS = 5

RAW_VISUAL_ASSET_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".svg",
    ".gif",
)


def _json_list(raw: Any) -> list[Any]:
    """Decode a stored JSON array (``None``/empty becomes an empty list)."""

    if not raw:
        return []
    return list(json.loads(raw))


def is_stale_timestamp(
    stale_after: Any, adapter: OKFAdapter, now_utc: datetime
) -> bool:
    """Return ``True`` when ``stale_after`` is a valid timestamp at or before ``now_utc``."""

    if now_utc.tzinfo is None:
        raise ValueError("now_utc must be timezone-aware")
    if stale_after is None or stale_after == "":
        return False
    moment = adapter.parse_utc_timestamp(stale_after)
    return moment is not None and now_utc.astimezone(UTC) >= moment


class HybridSearcher:
    """Three-way hybrid retrieval over the synced wiki index."""

    def __init__(
        self,
        config: VaultConfig,
        store: IndexStore,
        sync: SyncScheduler,
        tokenizer: ThreadSafeTokenizer,
        embeddings: EmbeddingAdapter,
    ) -> None:
        self.config = config
        self.store = store
        self.sync = sync
        self.tokenizer = tokenizer
        self.embeddings = embeddings

    def search_wiki(
        self,
        query: str,
        project: str | None = None,
        card_type: str | None = None,
        status: str | None = None,
        top_k: int = 10,
        exclude_stale: bool = False,
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        self.sync.ensure_synced()
        top_k = max(1, min(int(top_k), 50))

        if now_utc is None:
            now = datetime.now(UTC)
        elif now_utc.tzinfo is None:
            raise ValueError("now_utc must be timezone-aware")
        else:
            now = now_utc.astimezone(UTC)
        adapter, _, _ = read_bundle_adapter(self.config.wiki_dir)
        now_iso = adapter.format_utc_timestamp(now)

        projects_scope: list[str] | None = None
        if project is not None:
            projects_scope = list(
                dict.fromkeys([project, *self.config.shared_projects])
            )

        q_norm = normalize_alias(query)
        scan_limit = max(top_k * 4, 40)

        # Encode before opening the SQLite connection so no write lock is held.
        qvec = None
        if (
            self.embeddings.enabled
            and self.store.vector_backend.enabled
            and query.strip()
        ):
            encoded = self.embeddings.encode([query])
            if len(encoded) > 0:
                qvec = encoded[0]

        scores: dict[int, float] = {}
        sources: dict[int, set[str]] = {}

        def add_score(rowid: int, score: float, source: str) -> None:
            scores[rowid] = scores.get(rowid, 0.0) + score
            sources.setdefault(rowid, set()).add(source)

        vec_used = False
        conn = self.store.connect()
        try:
            scope_sql, scope_params = self._scope_sql(projects_scope)
            filter_sql, filter_params = self._filter_sql(
                card_type,
                status,
                exclude_stale=exclude_stale,
                now_iso=now_iso,
            )

            # 1. Exact-alias pin.
            alias_sql = (
                "SELECT pages.rowid AS rowid, pages.project AS project "
                "FROM aliases JOIN pages ON pages.id = aliases.page_id "
                "WHERE aliases.alias_norm = ?"
                + scope_sql
                + filter_sql
            )
            alias_params: list[object] = [q_norm, *scope_params, *filter_params]
            for row in conn.execute(alias_sql, alias_params):
                row_project = str(row["project"])
                if project is None or row_project == project:
                    pin = _PIN_PRIMARY
                elif row_project in self.config.shared_projects:
                    pin = _PIN_SHARED
                else:
                    pin = _PIN_PRIMARY
                add_score(int(row["rowid"]), pin, "alias")

            # 2. rjieba FTS5 BM25 (strict AND first, optional OR fallback).
            fts_queries = self.tokenizer.build_fts_queries(query)
            if fts_queries:
                fts_sql = (
                    "SELECT pages.rowid AS rowid, "
                    "bm25(pages_fts, 3.0, 4.0, 1.0) AS rank "
                    "FROM pages_fts JOIN pages ON pages.rowid = pages_fts.rowid "
                    "WHERE pages_fts MATCH ?"
                    + scope_sql
                    + filter_sql
                    + " ORDER BY rank ASC LIMIT ?"
                )
                strict_params: list[object] = [
                    fts_queries[0],
                    *scope_params,
                    *filter_params,
                    scan_limit,
                ]
                strict_rows = conn.execute(fts_sql, strict_params).fetchall()
                seen_fts: set[int] = set()
                for position, row in enumerate(strict_rows, start=1):
                    rowid = int(row["rowid"])
                    seen_fts.add(rowid)
                    add_score(rowid, 1.0 / (_RRF_K + position), "fts")

                if len(strict_rows) < top_k and len(fts_queries) > 1:
                    fallback_params: list[object] = [
                        fts_queries[1],
                        *scope_params,
                        *filter_params,
                        scan_limit,
                    ]
                    fallback_rows = conn.execute(fts_sql, fallback_params).fetchall()
                    for position, row in enumerate(fallback_rows, start=1):
                        rowid = int(row["rowid"])
                        if rowid in seen_fts:
                            continue
                        seen_fts.add(rowid)
                        add_score(rowid, 1.0 / (_RRF_K + position), "fts")

            # 3. Partitioned vector KNN (RRF), filtered after fetching rows.
            vector_hits: list[tuple[int, int]] = []
            if qvec is not None and self.store.vector_backend.enabled:
                vec_used = True
                vec_scan_limit = max(top_k * 6, 60) if exclude_stale else scan_limit
                raw_hits = self.store.vector_backend.search_pages(
                    conn, qvec, projects_scope, k=vec_scan_limit
                )
                vector_hits = [
                    (int(hit[0]), position)
                    for position, hit in enumerate(raw_hits, start=1)
                ]

            all_rowids = set(scores) | {rowid for rowid, _ in vector_hits}
            page_rows: dict[int, Any] = {}
            if all_rowids:
                placeholders = ",".join("?" for _ in all_rowids)
                for row in conn.execute(
                    f"SELECT rowid, * FROM pages WHERE rowid IN ({placeholders})",
                    list(all_rowids),
                ):
                    page_rows[int(row["rowid"])] = row

            for rowid, position in vector_hits:
                row = page_rows.get(rowid)
                if row is None:
                    continue
                if card_type is not None and str(row["type"]) != card_type:
                    continue
                if status is not None and str(row["status"]) != status:
                    continue
                if exclude_stale and is_stale_timestamp(
                    row["stale_after"], adapter, now
                ):
                    continue
                add_score(rowid, 1.0 / (_RRF_K + position), "vector")

            ranked: list[tuple[float, str, int, Any, bool]] = []
            for rowid, row in page_rows.items():
                if rowid not in scores:
                    continue
                row_is_stale = is_stale_timestamp(row["stale_after"], adapter, now)
                if exclude_stale and row_is_stale:
                    continue
                score = scores[rowid]
                if project is not None and str(row["project"]) == project:
                    score *= _PRIMARY_BOOST
                if row_is_stale or str(row["status"]) == "deprecated":
                    score *= _STALE_OR_DEPRECATED_FACTOR
                ranked.append((score, str(row["id"]), rowid, row, row_is_stale))
            ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

            items = [
                self._compact_item(
                    row, score, sources.get(rowid, set()), is_stale=row_is_stale
                )
                for score, _page_id, rowid, row, row_is_stale in ranked[:top_k]
            ]
        finally:
            conn.close()

        return {
            "items": items,
            "query": query,
            "total": len(items),
            "mode": "hybrid" if vec_used else "fts_only",
        }

    def _resolve_raw_assets(
        self, forward_links: list[dict[str, str]]
    ) -> list[dict[str, Any]]:
        """Resolve visual ``raw:`` links to safe local paths under ``raw_dir``."""

        try:
            raw_root = self.config.raw_dir.resolve()
        except (OSError, ValueError, RuntimeError):
            return []

        raw_assets: list[dict[str, Any]] = []
        seen: set[str] = set()
        for link in forward_links:
            target = link["target"]
            if not target.startswith("raw:"):
                continue
            rel_posix = target.removeprefix("raw:")
            if not rel_posix or rel_posix in seen:
                continue
            if PurePosixPath(rel_posix).suffix.lower() not in RAW_VISUAL_ASSET_EXTENSIONS:
                continue
            seen.add(rel_posix)
            try:
                candidate = (raw_root / rel_posix).resolve()
            except (OSError, ValueError, RuntimeError):
                # Python 3.12 raises RuntimeError for symlink loops.
                continue
            if not candidate.is_relative_to(raw_root):
                continue
            try:
                # A symlink still present after resolve() is a loop or unusable link.
                # is_symlink() may raise PermissionError on Python 3.12 for unreadable paths.
                if candidate.is_symlink():
                    continue
                exists = candidate.is_file()
            except OSError:
                exists = False
            raw_assets.append(
                {
                    "resource": f"raw://{rel_posix}",
                    "rel_path": rel_posix,
                    "local_path": str(candidate),
                    "kind": "image",
                    "exists": exists,
                }
            )
        return raw_assets

    def get_page(
        self,
        page_id: str | None = None,
        rel_path: str | None = None,
        follow_superseded: bool = True,
    ) -> dict[str, Any]:
        self.sync.ensure_synced()
        if page_id is None and rel_path is None:
            return {
                "found": False,
                "error": "Either page_id or rel_path must be provided",
            }

        conn = self.store.connect()
        try:
            current = self.store.get_page_by_id_or_path(
                conn, page_id=page_id, rel_path=rel_path
            )
            if current is None:
                return {"found": False}

            chain: list[str] = [current["rel_path"]]
            visited: set[str] = {current["rel_path"]}
            superseded_cycle = False
            max_hops_reached = False
            hops = 0

            if follow_superseded:
                adapter, _, _ = read_bundle_adapter(self.config.wiki_dir)
                while (
                    current["status"] == "deprecated"
                    and current.get("superseded_by")
                ):
                    if hops >= _MAX_HOPS:
                        max_hops_reached = True
                        break
                    target_norm, warn = adapter.normalize_target(
                        current["rel_path"],
                        str(current["superseded_by"]),
                        self.config.wiki_dir,
                    )
                    if warn is not None or not target_norm.startswith("wiki:"):
                        break
                    target_rel = target_norm.removeprefix("wiki:")
                    if target_rel in visited:
                        superseded_cycle = True
                        break
                    next_page = self.store.get_page_by_id_or_path(
                        conn, rel_path=target_rel
                    )
                    if next_page is None:
                        break
                    visited.add(target_rel)
                    chain.append(target_rel)
                    current = next_page
                    hops += 1

            forward_links, backlinks = self.store.get_links_for_page(
                conn, current["id"], current["rel_path"]
            )
            raw_assets = self._resolve_raw_assets(forward_links)
            return {
                "found": True,
                "page": current,
                "sha256": current["sha256"],
                "trust_tier": current["trust_tier"],
                "forward_links": forward_links,
                "raw_assets": raw_assets,
                "backlinks": backlinks,
                "superseded_chain": chain,
                "superseded_cycle": superseded_cycle,
                "superseded_max_hops_reached": max_hops_reached,
            }
        finally:
            conn.close()

    @staticmethod
    def _scope_sql(projects_scope: list[str] | None) -> tuple[str, list[object]]:
        if projects_scope is None:
            return "", []
        unique = list(dict.fromkeys(projects_scope))
        if not unique:
            return " AND 1 = 0", []
        placeholders = ",".join("?" for _ in unique)
        return f" AND pages.project IN ({placeholders})", list(unique)

    @staticmethod
    def _filter_sql(
        card_type: str | None,
        status: str | None,
        *,
        exclude_stale: bool = False,
        now_iso: str | None = None,
    ) -> tuple[str, list[object]]:
        sql = ""
        params: list[object] = []
        if card_type is not None:
            sql += " AND pages.type = ?"
            params.append(card_type)
        if status is not None:
            sql += " AND pages.status = ?"
            params.append(status)
        if exclude_stale:
            sql += (
                " AND NOT ("
                "pages.stale_after IS NOT NULL"
                " AND COALESCE("
                "strftime('%Y-%m-%dT%H:%M:%SZ', pages.stale_after)"
                " = pages.stale_after, 0)"
                " AND pages.stale_after >= '0001-01-01T00:00:00Z'"
                " AND pages.stale_after <= ?"
                ")"
            )
            params.append(now_iso)
        return sql, params

    @staticmethod
    def _compact_item(
        row: Any,
        score: float,
        source_set: set[str],
        *,
        is_stale: bool,
    ) -> dict[str, Any]:
        return {
            "id": row["id"],
            "rel_path": row["rel_path"],
            "type": row["type"],
            "title": row["title"],
            "description": row["description"],
            "project": row["project"],
            "status": row["status"],
            "trust_tier": row["trust_tier"],
            "tags": _json_list(row["tags_json"]),
            "aliases": _json_list(row["aliases_json"]),
            "stale_after": row["stale_after"],
            "is_stale": is_stale,
            "score": score,
            "match_sources": sorted(source_set),
        }

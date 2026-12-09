"""Hybrid wiki search: exact-alias pin + rjieba FTS5 BM25 + partitioned vector RRF."""

from __future__ import annotations

import json
from typing import Any

from okf_grid.config import VaultConfig
from okf_grid.embeddings import EmbeddingAdapter
from okf_grid.okf_adapters import read_bundle_adapter
from okf_grid.schema_registry import normalize_alias
from okf_grid.store import IndexStore
from okf_grid.sync import SyncScheduler
from okf_grid.tokenizer import ThreadSafeTokenizer

_PIN_PRIMARY = 10.0
_PIN_SHARED = 8.0
_RRF_K = 60.0
_PRIMARY_BOOST = 1.15
_MAX_HOPS = 5


def _json_list(raw: Any) -> list[Any]:
    """Decode a stored JSON array (``None``/empty becomes an empty list)."""

    if not raw:
        return []
    return list(json.loads(raw))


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
    ) -> dict[str, Any]:
        self.sync.ensure_synced()
        top_k = max(1, min(int(top_k), 50))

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
            filter_sql, filter_params = self._filter_sql(card_type, status)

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
                raw_hits = self.store.vector_backend.search_pages(
                    conn, qvec, projects_scope, k=scan_limit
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
                add_score(rowid, 1.0 / (_RRF_K + position), "vector")

            ranked: list[tuple[float, str, int, Any]] = []
            for rowid, row in page_rows.items():
                if rowid not in scores:
                    continue
                score = scores[rowid]
                if project is not None and str(row["project"]) == project:
                    score *= _PRIMARY_BOOST
                ranked.append((score, str(row["id"]), rowid, row))
            ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)

            items = [
                self._compact_item(row, score, sources.get(rowid, set()))
                for score, _page_id, rowid, row in ranked[:top_k]
            ]
        finally:
            conn.close()

        return {
            "items": items,
            "query": query,
            "total": len(items),
            "mode": "hybrid" if vec_used else "fts_only",
        }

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
            return {
                "found": True,
                "page": current,
                "sha256": current["sha256"],
                "trust_tier": current["trust_tier"],
                "forward_links": forward_links,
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
        card_type: str | None, status: str | None
    ) -> tuple[str, list[object]]:
        sql = ""
        params: list[object] = []
        if card_type is not None:
            sql += " AND pages.type = ?"
            params.append(card_type)
        if status is not None:
            sql += " AND pages.status = ?"
            params.append(status)
        return sql, params

    @staticmethod
    def _compact_item(
        row: Any, score: float, source_set: set[str]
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
            "score": score,
            "match_sources": sorted(source_set),
        }

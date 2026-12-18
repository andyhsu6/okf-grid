"""MCP server exposing okf-grid search, query, write, lint, and reindex tools."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from okf_grid.config import VaultConfig, load_vault_config
from okf_grid.embeddings import EmbeddingAdapter, create_embedding_adapter
from okf_grid.gate import UpsertRequest, WriteGate
from okf_grid.lint import VaultLinter
from okf_grid.lock import VaultLock
from okf_grid.okf_adapters import read_bundle_adapter
from okf_grid.raw_indexer import RawIndexer
from okf_grid.schema_registry import SchemaRegistry
from okf_grid.search import HybridSearcher, is_stale_timestamp
from okf_grid.store import IndexStore
from okf_grid.sync import SyncScheduler
from okf_grid.tokenizer import ThreadSafeTokenizer


@dataclass
class VaultRuntime:
    """Shared, long-lived runtime objects backing a single MCP server instance."""

    config: VaultConfig
    lock: VaultLock
    registry: SchemaRegistry
    tokenizer: ThreadSafeTokenizer
    embeddings: EmbeddingAdapter
    store: IndexStore
    sync: SyncScheduler
    searcher: HybridSearcher
    gate: WriteGate
    raw_indexer: RawIndexer
    linter: VaultLinter


def build_vault_runtime(vault_root: Path) -> VaultRuntime:
    """Wire every vault-scoped service around one store, embeddings, and sync."""

    config = load_vault_config(vault_root)
    lock = VaultLock(config.lock_path)
    registry = SchemaRegistry(config.schemas_dir, config.strict_schema)
    tokenizer = ThreadSafeTokenizer()
    embeddings = create_embedding_adapter(
        config.embedding_model_dir, enabled=config.embedding_enabled
    )
    store = IndexStore(
        config.db_path,
        vector_dim=embeddings.dim,
        enable_vectors=embeddings.enabled,
    )

    # Cold-start DDL/WAL must be serialised across processes to avoid races.
    with lock:
        store.init_schema(embeddings.model_id, embeddings.dim, embeddings.model_sha256)

    sync = SyncScheduler(config, store, lock, registry, tokenizer, embeddings)
    searcher = HybridSearcher(config, store, sync, tokenizer, embeddings)
    gate = WriteGate(config, store, lock, registry, sync, tokenizer, embeddings)
    raw_indexer = RawIndexer(config, store, lock, tokenizer, embeddings)
    linter = VaultLinter(config, store, lock, sync)

    return VaultRuntime(
        config=config,
        lock=lock,
        registry=registry,
        tokenizer=tokenizer,
        embeddings=embeddings,
        store=store,
        sync=sync,
        searcher=searcher,
        gate=gate,
        raw_indexer=raw_indexer,
        linter=linter,
    )


def create_mcp_server(
    vault_root: Path, runtime: VaultRuntime | None = None
) -> MCPServer:
    """Build an MCP server with the exact 8 tools, 2 static resources, and 2 resource templates."""

    runtime = runtime or build_vault_runtime(vault_root)
    server = MCPServer("okf-grid")

    @server.tool()
    def wiki_search(
        query: str,
        project: str | None = None,
        card_type: str | None = None,
        status: str | None = None,
        top_k: int = 10,
        exclude_stale: bool = False,
    ) -> dict[str, Any]:
        """Hybrid search (exact-alias pin + FTS5 + vector RRF) over synthesized wiki cards.

        Call before designing features, modifying finalized rules/specs, troubleshooting cross-session
        issues, or referencing domain facts. Scoping by project automatically includes configured
        shared_projects; set exclude_stale=True to omit cards past their stale_after timestamp.
        """
        return runtime.searcher.search_wiki(
            query,
            project=project,
            card_type=card_type,
            status=status,
            top_k=top_k,
            exclude_stale=exclude_stale,
        )

    @server.tool()
    def wiki_query_cards(
        filters: list[dict[str, Any]] | None = None,
        fields: list[str] | None = None,
        sort_by: str | None = None,
        sort_dir: Literal["asc", "desc"] = "asc",
        limit: int = 20,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Query structured wiki cards with filter DSL, projection, sorting, and pagination.

        Call when you need exact filtering or enumeration by card type, status, stale_after, or
        structured attrs.<key> fields. Supports {=, !=, <, <=, >, >=, in, contains, is_null, not_null}.
        """
        runtime.sync.ensure_synced()
        with closing(runtime.store.connect()) as conn:
            return runtime.store.query_cards(
                conn,
                filters=filters,
                fields=fields,
                sort_by=sort_by,
                sort_dir=sort_dir,
                limit=limit,
                offset=offset,
            )

    @server.tool()
    def wiki_get_page(
        page_id: str | None = None,
        rel_path: str | None = None,
        follow_superseded: bool = True,
    ) -> dict[str, Any]:
        """Fetch a single wiki page by page_id or rel_path, with links and SHA-256.

        When follow_superseded is True, follows deprecated superseded_by chains (max 5 hops).
        On a hit, raw_assets provides resolved local paths and existence flags for visual
        raw:// attachments (png/jpg/jpeg/webp/svg/gif) so they can be opened directly.
        """
        return runtime.searcher.get_page(
            page_id=page_id,
            rel_path=rel_path,
            follow_superseded=follow_superseded,
        )

    @server.tool()
    def wiki_search_raw(
        query: str,
        project: str | None = None,
        path_prefix: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Search line-bounded chunks from the read-only raw/ source corpus (FTS5 + vector RRF).

        Optionally filter by project or relative path_prefix; unlike wiki_search, searches raw source files rather than synthesized wiki cards.
        """
        return runtime.raw_indexer.search_raw(
            query,
            project=project,
            path_prefix=path_prefix,
            top_k=top_k,
        )

    @server.tool()
    def wiki_raw_coverage() -> dict[str, Any]:
        """Report raw/ source citation coverage across indexed projects and uncited files."""
        runtime.sync.ensure_synced()
        return runtime.raw_indexer.coverage()

    @server.tool()
    def wiki_upsert_page(
        rel_path: str,
        mode: Literal["patch", "replace"] = "patch",
        expected_sha256: str | None = None,
        card_type: str | None = None,
        title: str | None = None,
        description: str | None = None,
        project: str | None = None,
        status: str | None = None,
        superseded_by: str | None = None,
        stale_after: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        tags: list[str] | None = None,
        x_kb_id: str | None = None,
        x_kb_aliases: list[str] | None = None,
        x_kb_ref: str | None = None,
        attrs: dict[str, Any] | None = None,
        body: str | None = None,
        actor: str = "okf-grid/0.1.0",
        verified: list[dict[str, Any]] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Create or update a wiki card through schema, alias, and source verification gates.

        Use only for finalized rules, architecture decisions, or verified, source-backed long-term
        knowledge (never temporary drafts or unsourced guesses). Updating an existing page requires
        expected_sha256 from wiki_get_page for optimistic concurrency control.
        """
        request = UpsertRequest(
            rel_path=rel_path,
            mode=mode,
            expected_sha256=expected_sha256,
            card_type=card_type,
            title=title,
            description=description,
            project=project,
            status=status,
            superseded_by=superseded_by,
            stale_after=stale_after,
            sources=sources,
            tags=tags,
            x_kb_id=x_kb_id,
            x_kb_aliases=x_kb_aliases,
            x_kb_ref=x_kb_ref,
            attrs=attrs,
            body=body,
            actor=actor,
            verified=verified,
            force=force,
        )
        return runtime.gate.upsert_page(request)

    @server.tool()
    def wiki_lint(run_external: bool = False) -> dict[str, Any]:
        """Lint the vault for OKF conformance and index integrity issues.

        Set run_external=True to also run the configured external_validator_cmd hook.
        """
        return runtime.linter.run(run_external=run_external, fix=False)

    @server.tool()
    def wiki_reindex(
        scope: Literal["wiki", "raw_fts", "raw_vec", "all"] = "all",
        full: bool = False,
        max_files: int | None = None,
    ) -> dict[str, Any]:
        """Rebuild or incrementally update search index tables for the given scope.

        Supports scope in {"wiki", "raw_fts", "raw_vec", "all"}; set full=True to wipe and rebuild.
        """
        if scope == "wiki":
            report = (
                runtime.sync.rebuild_all()
                if full
                else runtime.sync.ensure_synced(force=True)
            )
            return {"scope": "wiki", "wiki": asdict(report)}
        if scope == "raw_fts":
            return {
                "scope": "raw_fts",
                "raw": runtime.raw_indexer.reindex_raw(
                    stage="fts", full=full, max_files=max_files
                ),
            }
        if scope == "raw_vec":
            return {
                "scope": "raw_vec",
                "raw": runtime.raw_indexer.reindex_raw(
                    stage="vec", full=full, max_files=max_files
                ),
            }
        if scope == "all":
            report = (
                runtime.sync.rebuild_all()
                if full
                else runtime.sync.ensure_synced(force=True)
            )
            return {
                "scope": "all",
                "wiki": asdict(report),
                "raw": runtime.raw_indexer.reindex_raw(
                    stage="both", full=full, max_files=max_files
                ),
            }
        raise ValueError(f"Unsupported reindex scope: {scope!r}")

    @server.resource("schema://list", mime_type="application/json")
    def schema_list_resource() -> str:
        """List all available canonical and domain JSON schema URIs in this vault."""
        return json.dumps(
            runtime.registry.get_resource("schema://list"), ensure_ascii=False
        )

    @server.resource("schema://canonical/{type_name}", mime_type="application/json")
    def schema_canonical_resource(type_name: str) -> str:
        """Return the resolved canonical JSON Schema for a card type."""
        return json.dumps(
            runtime.registry.get_resource(f"schema://canonical/{type_name}"),
            ensure_ascii=False,
        )

    @server.resource(
        "schema://domain/{project}/{type_name}", mime_type="application/json"
    )
    def schema_domain_resource(project: str, type_name: str) -> str:
        """Return the domain JSON Schema for a project and card type, merged with canonical."""
        return json.dumps(
            runtime.registry.get_resource(
                f"schema://domain/{project}/{type_name}"
            ),
            ensure_ascii=False,
        )

    @server.resource("vault://overview", mime_type="application/json")
    def vault_overview_resource() -> str:
        """Return a compact vault overview of projects, card types, shared namespaces, and stale counts."""
        runtime.sync.ensure_synced()
        adapter, _, _ = read_bundle_adapter(runtime.config.wiki_dir)
        now = datetime.now(UTC)
        with closing(runtime.store.connect()) as conn:
            projects = runtime.store.get_vault_overview(
                conn,
                runtime.config.shared_projects,
                lambda raw: is_stale_timestamp(raw, adapter, now),
            )
        return json.dumps(
            {
                "vault_layout_version": runtime.config.vault_layout_version,
                "shared_projects": list(runtime.config.shared_projects),
                "projects": projects,
            },
            ensure_ascii=False,
        )

    return server

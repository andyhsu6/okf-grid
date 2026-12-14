"""MCP server tests: exact tool/resource surface and end-to-end tool flows."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from okf_grid.server import build_vault_runtime, create_mcp_server

_EXPECTED_TOOLS = {
    "wiki_search",
    "wiki_query_cards",
    "wiki_get_page",
    "wiki_search_raw",
    "wiki_raw_coverage",
    "wiki_upsert_page",
    "wiki_lint",
    "wiki_reindex",
}


def _make_vault(tmp_path: Path) -> Path:
    """Create a minimal vault with embeddings disabled and no sync TTL delay."""

    (tmp_path / ".okf-grid.yaml").write_text(
        "embedding_enabled: false\nsync_ttl_sec: 0.0\n", encoding="utf-8"
    )
    (tmp_path / "wiki").mkdir(parents=True, exist_ok=True)
    (tmp_path / "raw").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _call(server: MCPServer, name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Invoke a tool and return its structured payload (parsing text when needed)."""

    result = asyncio.run(server.call_tool(name, arguments or {}))
    assert result.is_error is False, result.content
    if result.structured_content is not None:
        return result.structured_content
    assert result.content, "tool returned no content"
    first = result.content[0]
    text = getattr(first, "text", None)
    assert isinstance(text, str), f"unexpected content block: {first!r}"
    return json.loads(text)


def _resource_payload(server: MCPServer, uri: str) -> tuple[Any, str | None]:
    contents = asyncio.run(server.read_resource(uri))
    items = list(contents)
    assert len(items) == 1
    item = items[0]
    assert isinstance(item.content, str)
    return json.loads(item.content), item.mime_type


def test_mcp_server_exposes_exact_8_tools_and_json_schema_resources(tmp_path: Path) -> None:
    vault = _make_vault(tmp_path)
    schema_dir = vault / "schemas" / "domain" / "demo"
    schema_dir.mkdir(parents=True, exist_ok=True)
    (schema_dir / "unit.json").write_text(
        json.dumps({"title": "DemoUnit", "type": "object", "properties": {}}),
        encoding="utf-8",
    )

    server = create_mcp_server(vault)

    tools = asyncio.run(server.list_tools())
    assert {tool.name for tool in tools} == _EXPECTED_TOOLS

    listing, listing_mime = _resource_payload(server, "schema://list")
    assert listing_mime == "application/json"
    assert isinstance(listing, dict) and "resources" in listing

    canonical, canonical_mime = _resource_payload(server, "schema://canonical/person")
    assert canonical_mime == "application/json"
    assert isinstance(canonical, dict)

    domain, domain_mime = _resource_payload(server, "schema://domain/demo/unit")
    assert domain_mime == "application/json"
    assert domain.get("title") == "DemoUnit"


def test_mcp_server_tools_and_resources_have_non_empty_descriptions(
    tmp_path: Path,
) -> None:
    vault = _make_vault(tmp_path)
    server = create_mcp_server(vault)

    tools = asyncio.run(server.list_tools())
    assert len(tools) == len(_EXPECTED_TOOLS)
    for tool in tools:
        assert isinstance(tool.description, str) and tool.description.strip(), (
            f"tool {tool.name!r} has empty description"
        )

    resources = asyncio.run(server.list_resources())
    assert len(resources) >= 1
    for resource in resources:
        assert isinstance(resource.description, str) and resource.description.strip(), (
            f"resource {resource.uri!r} has empty description"
        )

    templates = asyncio.run(server.list_resource_templates())
    assert len(templates) == 2
    for template in templates:
        assert isinstance(template.description, str) and template.description.strip(), (
            f"resource template {template.uri_template!r} has empty description"
        )


def test_mcp_end_to_end_upsert_search_query_coverage_and_reindex_scopes(
    tmp_path: Path,
) -> None:
    vault = _make_vault(tmp_path)
    raw_dir = vault / "raw" / "demo"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "a.txt").write_text("alpha raw document content\n", encoding="utf-8")
    (raw_dir / "b.txt").write_text("beta raw document content\n", encoding="utf-8")

    runtime = build_vault_runtime(vault)
    server = create_mcp_server(vault, runtime)

    upserted = _call(
        server,
        "wiki_upsert_page",
        {
            "rel_path": "demo/cards/alpha.md",
            "card_type": "concept",
            "title": "Alpha Concept",
            "body": "# Alpha\n\nA distinctive alpha concept card.\n",
        },
    )
    assert upserted["ok"] is True

    search = _call(server, "wiki_search", {"query": "alpha"})
    assert search["total"] >= 1
    assert any(item["rel_path"] == "demo/cards/alpha.md" for item in search["items"])

    queried = _call(
        server,
        "wiki_query_cards",
        {"filters": [{"field": "type", "op": "=", "value": "concept"}]},
    )
    assert queried["total"] >= 1
    assert any(item["rel_path"] == "demo/cards/alpha.md" for item in queried["items"])

    page = _call(server, "wiki_get_page", {"rel_path": "demo/cards/alpha.md"})
    assert page["found"] is True
    assert page["page"]["rel_path"] == "demo/cards/alpha.md"

    coverage_before = _call(server, "wiki_raw_coverage")
    assert coverage_before["total_files"] == 2
    assert coverage_before["cited_count"] == 0

    lint = _call(server, "wiki_lint", {"run_external": False})
    assert "errors" in lint and "counts" in lint

    # External edit bypasses wiki_upsert_page and cites a raw file. Subsequent
    # tool calls must auto-sync (fresh TTL) and reflect the on-disk change.
    external = vault / "wiki" / "demo" / "cards" / "beta.md"
    external.parent.mkdir(parents=True, exist_ok=True)
    external.write_text(
        "---\n"
        "type: concept\n"
        "title: Beta Card\n"
        "sources:\n"
        '  - resource: "raw://demo/b.txt"\n'
        "---\n"
        "# Beta\n\nExternally authored beta card.\n",
        encoding="utf-8",
    )

    queried_after = _call(
        server,
        "wiki_query_cards",
        {"filters": [{"field": "type", "op": "=", "value": "concept"}]},
    )
    assert any(item["rel_path"] == "demo/cards/beta.md" for item in queried_after["items"])

    coverage_after = _call(server, "wiki_raw_coverage")
    assert coverage_after["cited_count"] >= 1
    assert "demo/b.txt" in coverage_after["cited_files"]

    reindexed_fts = _call(
        server, "wiki_reindex", {"scope": "raw_fts", "max_files": 1}
    )
    assert reindexed_fts["scope"] == "raw_fts"
    assert reindexed_fts["raw"]["stage"] == "fts"

    raw_search = _call(server, "wiki_search_raw", {"query": "alpha"})
    assert raw_search["total"] >= 1
    assert any(item["rel_path"] == "demo/a.txt" for item in raw_search["items"])

    reindexed_wiki = _call(server, "wiki_reindex", {"scope": "wiki", "full": True})
    assert reindexed_wiki["scope"] == "wiki"
    assert "wiki" in reindexed_wiki


def test_mcp_reindex_all_scopes_full_rebuild_and_invalid_scope(
    tmp_path: Path, monkeypatch: Any
) -> None:
    vault = _make_vault(tmp_path)
    raw_dir = vault / "raw" / "demo"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "doc.txt").write_text("reindex scope coverage test\n", encoding="utf-8")

    runtime = build_vault_runtime(vault)
    server = create_mcp_server(vault, runtime)

    rebuild_calls = 0
    original_rebuild = runtime.sync.rebuild_all

    def _spy_rebuild() -> Any:
        nonlocal rebuild_calls
        rebuild_calls += 1
        return original_rebuild()

    monkeypatch.setattr(runtime.sync, "rebuild_all", _spy_rebuild)

    wiki_full = _call(server, "wiki_reindex", {"scope": "wiki", "full": True})
    assert wiki_full["scope"] == "wiki"
    assert rebuild_calls == 1

    raw_vec = _call(server, "wiki_reindex", {"scope": "raw_vec"})
    assert raw_vec["scope"] == "raw_vec"
    assert raw_vec["raw"]["stage"] == "vec"

    all_inc = _call(server, "wiki_reindex", {"scope": "all", "full": False})
    assert all_inc["scope"] == "all"
    assert "wiki" in all_inc and "raw" in all_inc
    assert all_inc["raw"]["stage"] == "both"
    assert rebuild_calls == 1

    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("wiki_reindex", {"scope": "bogus"}))

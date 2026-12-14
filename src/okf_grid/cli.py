"""Command line interface for okf-grid (init / serve / service / sign / reindex ...)."""

from __future__ import annotations

import getpass
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click

from okf_grid import __version__
from okf_grid.config import (
    DEFAULT_VAULT_LAYOUT_VERSION,
    VaultNotFoundError,
    load_vault_config,
    resolve_vault_root,
)
from okf_grid.ingest import IngestError, load_ingest_spec, run_ingest
from okf_grid.lock import VaultLock
from okf_grid.migrate import check_upstream_spec, migrate_bundle, sign_page
from okf_grid.okf_adapters import generate_root_index, init_log_file
from okf_grid.server import build_vault_runtime, create_mcp_server
from okf_grid.service import (
    detect_service_manager,
    install_service,
    render_service_definition,
    service_status,
    uninstall_service,
)
from okf_grid.yaml_io import atomic_write_text

_MANIFEST_TEXT = '{"version": 1, "files": {}}\n'


def _kb_option[F: Callable[..., Any]](func: F) -> F:
    """Attach the shared ``--kb`` vault-root option to a command."""

    return click.option(
        "--kb",
        default=None,
        type=click.Path(path_type=Path),
        help="Vault root directory (auto-discovered if omitted).",
    )(func)  # type: ignore[return-value]


def _resolve_kb(kb: Path | None) -> Path:
    """Resolve the vault root, surfacing discovery failures as CLI errors."""

    try:
        return resolve_vault_root(kb)
    except (VaultNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc


def _echo_json(payload: Any, *, indent: int | None = None) -> None:
    click.echo(json.dumps(payload, indent=indent, ensure_ascii=False))


def _render_config_text(raw_dir_value: str | None) -> str:
    lines = [
        "# okf-grid vault configuration.",
        "# This file is safe to keep in version control; see the docs for all options.",
        "",
        f"vault_layout_version: {DEFAULT_VAULT_LAYOUT_VERSION}",
        "",
        "# Directory holding raw source documents.",
    ]
    if raw_dir_value is None:
        lines.append("# raw_dir: raw")
    else:
        lines.append(f"raw_dir: {json.dumps(raw_dir_value)}")
    lines.append("")
    return "\n".join(lines)


@click.group()
@click.version_option(__version__, prog_name="okf-grid")
def main() -> None:
    """Manage an OKF v0.3 knowledge base from the command line."""


@main.command()
@click.argument("vault_dir", type=click.Path(path_type=Path))
@click.option("--title", default=None, help="Root index title.")
@click.option("--description", default=None, help="Root index description.")
@click.option("--raw-dir", "raw_dir", default=None, type=click.Path(path_type=Path))
def init(
    vault_dir: Path,
    title: str | None,
    description: str | None,
    raw_dir: Path | None,
) -> None:
    """Create a new vault skeleton under VAULT_DIR."""

    root = Path(vault_dir).expanduser().resolve()
    wiki_dir = root / "wiki"
    schemas_dir = root / "schemas"
    wiki_dir.mkdir(parents=True, exist_ok=True)
    schemas_dir.mkdir(parents=True, exist_ok=True)

    raw_value: str | None = None
    if raw_dir is not None:
        expanded = Path(raw_dir).expanduser()
        raw_path = expanded if expanded.is_absolute() else (root / expanded)
        raw_value = str(expanded)
    else:
        raw_path = root / "raw"
    raw_path = raw_path.resolve()
    raw_path.mkdir(parents=True, exist_ok=True)

    config_path = root / ".okf-grid.yaml"
    if raw_value is not None or not config_path.exists():
        atomic_write_text(config_path, _render_config_text(raw_value))

    gitignore_path = root / ".gitignore"
    if gitignore_path.is_file():
        entries = gitignore_path.read_text(encoding="utf-8").splitlines()
    else:
        entries = []
    for entry in (".index/", "raw/"):
        if entry not in entries:
            entries.append(entry)
    atomic_write_text(gitignore_path, "\n".join(entries).rstrip("\n") + "\n")

    init_log_file(wiki_dir)
    index_path = generate_root_index(wiki_dir, title=title, description=description)

    manifest_path = raw_path / "manifest.json"
    if not manifest_path.exists():
        atomic_write_text(manifest_path, _MANIFEST_TEXT)

    _echo_json(
        {
            "vault_root": str(root),
            "wiki_dir": str(wiki_dir),
            "schemas_dir": str(schemas_dir),
            "raw_dir": str(raw_path),
            "index": str(index_path),
            "log": str(wiki_dir / "log.md"),
        },
        indent=2,
    )


@main.command()
@_kb_option
@click.option(
    "--transport",
    type=click.Choice(["streamable-http", "stdio"]),
    default="streamable-http",
)
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=18765, type=int)
@click.option("--stateless/--stateful", "stateless", default=True)
def serve(
    kb: Path | None, transport: str, host: str, port: int, stateless: bool
) -> None:
    """Run the MCP server for the vault at --kb."""

    server = create_mcp_server(_resolve_kb(kb))
    if transport == "streamable-http":
        server.run(
            transport="streamable-http",
            host=host,
            port=port,
            stateless_http=stateless,
        )
    else:
        server.run(transport="stdio")


@main.command()
@click.argument("action", type=click.Choice(["render", "install", "uninstall", "status"]))
@_kb_option
@click.option("--manager", type=click.Choice(["auto", "launchd", "systemd"]), default="auto")
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=18765, type=int)
def service(
    action: str, kb: Path | None, manager: str, host: str, port: int
) -> None:
    """Render, install, uninstall, or inspect the daemon service definition."""

    if action == "render":
        resolved = detect_service_manager(manager)  # type: ignore[arg-type]
        _, content = render_service_definition(
            resolved, _resolve_kb(kb), host=host, port=port
        )
        click.echo(content)
        return

    if action == "install":
        result = install_service(  # type: ignore[arg-type]
            manager, _resolve_kb(kb), host=host, port=port
        )
    elif action == "uninstall":
        result = uninstall_service(manager)  # type: ignore[arg-type]
    else:
        result = service_status(manager)  # type: ignore[arg-type]
    _echo_json(result)


@main.command()
@click.argument("target_path")
@_kb_option
@click.option("--signer", default=None, help="Signer identity (defaults to the OS user).")
def sign(target_path: str, kb: Path | None, signer: str | None) -> None:
    """Append a human verification event to a wiki page."""

    config = load_vault_config(_resolve_kb(kb))
    actor = signer if signer is not None else getpass.getuser()
    try:
        result = sign_page(config, VaultLock(config.lock_path), target_path, actor)
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    _echo_json(result)


def _run_reindex(
    runtime: Any, scope: str, full: bool, max_files: int | None
) -> dict[str, Any]:
    if scope == "wiki":
        report = runtime.sync.rebuild_all() if full else runtime.sync.ensure_synced(force=True)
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
    report = runtime.sync.rebuild_all() if full else runtime.sync.ensure_synced(force=True)
    return {
        "scope": "all",
        "wiki": asdict(report),
        "raw": runtime.raw_indexer.reindex_raw(
            stage="both", full=full, max_files=max_files
        ),
    }


@main.command()
@_kb_option
@click.option(
    "--scope",
    type=click.Choice(["wiki", "raw_fts", "raw_vec", "all"]),
    default="all",
)
@click.option("--full", is_flag=True)
@click.option("--max-files", "max_files", default=None, type=int)
@click.option("--update-index", "update_index", is_flag=True)
def reindex(
    kb: Path | None,
    scope: str,
    full: bool,
    max_files: int | None,
    update_index: bool,
) -> None:
    """Rebuild the SQLite search index for the vault."""

    runtime = build_vault_runtime(_resolve_kb(kb))
    result = _run_reindex(runtime, scope, full, max_files)
    if update_index:
        with runtime.lock:
            index_path = generate_root_index(runtime.config.wiki_dir)
        result["index"] = str(index_path)
    _echo_json(result)


@main.command(name="index-gen")
@_kb_option
def index_gen(kb: Path | None) -> None:
    """Regenerate the root wiki/index.md listing."""

    config = load_vault_config(_resolve_kb(kb))
    with VaultLock(config.lock_path):
        index_path = generate_root_index(config.wiki_dir)
    click.echo(str(index_path))


@main.command()
@_kb_option
@click.option("--strict", is_flag=True)
@click.option("--json", "json_output", is_flag=True)
@click.option("--external", is_flag=True)
@click.option("--fix", is_flag=True)
def lint(
    kb: Path | None,
    strict: bool,
    json_output: bool,
    external: bool,
    fix: bool,
) -> None:
    """Lint the vault bundle and report findings."""

    runtime = build_vault_runtime(_resolve_kb(kb))
    result = runtime.linter.run(run_external=external, fix=fix)

    if json_output:
        _echo_json(result, indent=2)
    else:
        for finding in result["errors"] + result["warnings"] + result["info"]:
            click.echo(
                f"{finding['level'].upper()} {finding['code']} "
                f"{finding['path']}: {finding['message']}"
            )
        counts = result["counts"]
        click.echo(
            f"errors={counts['error']} warnings={counts['warning']} info={counts['info']}"
        )

    external_failed = bool(
        external and result["external"] and result["external"]["returncode"] != 0
    )
    if (
        result["counts"]["error"] > 0
        or (strict and result["counts"]["warning"] > 0)
        or external_failed
    ):
        sys.exit(1)


@main.command(name="spec-check")
@_kb_option
@click.option("--json", "json_output", is_flag=True)
def spec_check(kb: Path | None, json_output: bool) -> None:
    """Compare the local bundle with the upstream OKF specification."""

    result = check_upstream_spec(_resolve_kb(kb))
    if json_output:
        _echo_json(result, indent=2)
        return

    click.echo(f"local version: {result['local_version']}")
    click.echo(f"upstream version: {result['upstream_version']}")
    click.echo(f"up to date: {result['up_to_date']}")
    if result["affected_files"]:
        click.echo("affected files:")
        for rel_path in result["affected_files"]:
            click.echo(f"  {rel_path}")
    for error in result["errors"]:
        click.echo(f"probe error: {error}")


@main.command()
@click.option("--to", "to_version", required=True, help="Target OKF version.")
@_kb_option
@click.option("--dry-run", "dry_run", is_flag=True)
def migrate(to_version: str, kb: Path | None, dry_run: bool) -> None:
    """Upgrade the vault bundle frontmatter to a newer OKF version."""

    config = load_vault_config(_resolve_kb(kb))
    try:
        result = migrate_bundle(
            config,
            VaultLock(config.lock_path),
            target_version=to_version,
            dry_run=dry_run,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    _echo_json(result)
    if not dry_run and not result["applied"]:
        sys.exit(1)


@main.command()
@click.argument("spec_path", type=click.Path(path_type=Path))
@_kb_option
@click.option("--dry-run", "dry_run", is_flag=True)
@click.option("--batch-size", "batch_size", type=click.IntRange(min=1), default=None)
@click.option("--no-reindex", "no_reindex", is_flag=True)
@click.option("--json", "json_output", is_flag=True)
def ingest(
    spec_path: Path,
    kb: Path | None,
    dry_run: bool,
    batch_size: int | None,
    no_reindex: bool,
    json_output: bool,
) -> None:
    """Import the corpus declared by SPEC_PATH into the raw store."""

    vault_root = _resolve_kb(kb)
    candidate = spec_path.expanduser()
    if candidate.is_file():
        resolved_spec_path = candidate.resolve()
    elif not candidate.is_absolute() and (vault_root / candidate).is_file():
        resolved_spec_path = (vault_root / candidate).resolve()
    else:
        raise click.ClickException(f"Ingest spec not found: {spec_path}")

    try:
        spec = load_ingest_spec(resolved_spec_path)
        runtime = build_vault_runtime(vault_root)
        report = run_ingest(
            runtime,
            spec,
            dry_run=dry_run,
            batch_size_override=batch_size,
            no_reindex=no_reindex,
            progress_cb=None if json_output else click.echo,
        )
    except IngestError as exc:
        raise click.ClickException(str(exc)) from exc

    if json_output:
        _echo_json(asdict(report), indent=2)
        return

    click.echo(f"spec: {report.spec_path}")
    click.echo(f"vault: {report.vault_root}")
    click.echo(f"target: {report.target_dir}")
    click.echo(
        f"items={report.items_matched} created={report.files_created} "
        f"skipped_existing={report.files_skipped_existing} "
        f"skipped_empty={report.files_skipped_empty} chars={report.total_chars}"
    )
    click.echo(
        f"indexing: mode={report.indexing.mode} batches={report.indexing.batches} "
        f"fts={report.indexing.fts_indexed} vec={report.indexing.vec_indexed} "
        f"vec_skipped_disabled={report.indexing.vec_skipped_disabled}"
    )
    if report.missing_items:
        click.echo(
            "WARNING missing items: " + ", ".join(report.missing_items), err=True
        )


__all__ = ["main"]

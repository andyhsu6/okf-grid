"""Tests for the okf-grid CLI, service rendering, signing, spec-check, and migration."""

from __future__ import annotations

import asyncio
import json
import plistlib
from pathlib import Path
from typing import Any, Self

import pytest
from click.testing import CliRunner

import okf_grid.cli as cli_module
from okf_grid.cli import main
from okf_grid.config import load_vault_config
from okf_grid.lint import lint_wiki_bundle
from okf_grid.migrate import check_upstream_spec
from okf_grid.server import create_mcp_server
from okf_grid.service import render_service_definition
from okf_grid.yaml_io import read_markdown

_SUBCOMMANDS = (
    "init",
    "serve",
    "service",
    "sign",
    "reindex",
    "index-gen",
    "lint",
    "spec-check",
    "migrate",
    "ingest",
)


class _FakeResponse:
    """Minimal ``urllib`` response context manager for mocked probes."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _fake_urlopen(request: Any, timeout: float | None = None) -> _FakeResponse:
    url = getattr(request, "full_url", str(request))
    payload = b"**Version 0.3**" if "SPEC.md" in url else b"[]"
    return _FakeResponse(payload)


def _cli_text(result: Any) -> str:
    text = result.output
    if result.exception is not None:
        text += f"\n{result.exception}"
    return text


def test_cli_init_creates_gitignored_raw_and_strict_valid_wiki_root(tmp_path: Path) -> None:
    runner = CliRunner()

    vault = tmp_path / "kb-default"
    result = runner.invoke(main, ["init", str(vault)])
    assert result.exit_code == 0, _cli_text(result)

    gitignore_lines = (vault / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".index/" in gitignore_lines
    assert "raw/" in gitignore_lines
    assert (vault / ".okf-grid.yaml").is_file()
    config_text = (vault / ".okf-grid.yaml").read_text(encoding="utf-8")
    assert "vault_layout_version: 1" in config_text

    config = load_vault_config(vault)
    assert config.raw_dir == (vault / "raw").resolve()
    assert config.vault_layout_version == 1

    index_text = (vault / "wiki" / "index.md").read_text(encoding="utf-8")
    assert 'okf_version: "0.3"' in index_text
    assert (vault / "wiki" / "log.md").read_text(encoding="utf-8") == "# Log\n"

    manifest = json.loads((vault / "raw" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == {"version": 1, "files": {}}

    lint = lint_wiki_bundle(vault / "wiki")
    assert lint["counts"]["error"] == 0
    assert lint["counts"]["warning"] == 0

    ext_raw = tmp_path / "external-raw"
    vault2 = tmp_path / "kb-external"
    result2 = runner.invoke(
        main,
        [
            "init",
            str(vault2),
            "--raw-dir",
            str(ext_raw),
            "--title",
            "My KB",
        ],
    )
    assert result2.exit_code == 0, _cli_text(result2)

    config2 = load_vault_config(vault2)
    assert config2.raw_dir == ext_raw.resolve()
    manifest2 = json.loads((ext_raw / "manifest.json").read_text(encoding="utf-8"))
    assert manifest2 == {"version": 1, "files": {}}
    index2 = (vault2 / "wiki" / "index.md").read_text(encoding="utf-8")
    assert 'okf_version: "0.3"' in index2
    assert "My KB" in index2
    lint2 = lint_wiki_bundle(vault2 / "wiki")
    assert lint2["counts"]["error"] == 0
    assert lint2["counts"]["warning"] == 0

    help_result = runner.invoke(main, ["--help"])
    assert help_result.exit_code == 0
    for name in _SUBCOMMANDS:
        assert name in help_result.output


def test_cli_sign_handles_dict_verified_bounds_dirty_marker_and_generated_at(
    tmp_path: Path,
) -> None:
    runner = CliRunner()
    vault = tmp_path / "vault"
    assert runner.invoke(main, ["init", str(vault)]).exit_code == 0

    proj = vault / "wiki" / "proj"
    proj.mkdir(parents=True)
    card_text = (
        "---\n"
        "type: Note\n"
        "title: Alpha\n"
        "generated:\n"
        "  by: machine:test\n"
        '  at: "2999-01-01T00:00:00Z"\n'
        "verified:\n"
        "  by: machine:test\n"
        '  at: "2020-01-01T00:00:00Z"\n'
        "---\n"
        "# Alpha\n"
    )
    card = proj / "a.md"
    card.write_text(card_text, encoding="utf-8")
    before = card.read_text(encoding="utf-8")

    result = runner.invoke(
        main, ["sign", "proj/a.md", "--kb", str(vault), "--signer", "alice"]
    )
    assert result.exit_code == 0, _cli_text(result)
    payload = json.loads(result.output)
    assert payload["signer"] == "human:alice"
    assert payload["verified_at"] == "2999-01-01T00:00:00Z"
    assert payload["rel_path"] == "proj/a.md"

    doc = read_markdown(card)
    verified = doc.frontmatter["verified"]
    assert isinstance(verified, list)
    assert len(verified) == 2
    assert verified[0]["by"] == "machine:test"
    assert verified[1]["by"] == "human:alice"
    assert str(verified[1]["at"]) == "2999-01-01T00:00:00Z"
    assert (vault / ".index" / "sync.dirty").is_file()

    after = card.read_text(encoding="utf-8")
    assert 'at: "2999-01-01T00:00:00Z"' in before
    assert 'at: "2999-01-01T00:00:00Z"' in after

    card_b = proj / "b.md"
    card_b.write_text(card_text.replace("Alpha", "Beta"), encoding="utf-8")
    result_b = runner.invoke(
        main, ["sign", "wiki/proj/b.md", "--kb", str(vault), "--signer", "bob"]
    )
    assert result_b.exit_code == 0, _cli_text(result_b)
    assert "human:bob" in result_b.output
    assert len(read_markdown(card_b).frontmatter["verified"]) == 2

    escaped = runner.invoke(
        main, ["sign", "../outside.md", "--kb", str(vault), "--signer", "alice"]
    )
    assert escaped.exit_code != 0
    assert "escapes" in _cli_text(escaped)

    for reserved in ("index.md", "log.md"):
        rejected = runner.invoke(
            main, ["sign", reserved, "--kb", str(vault), "--signer", "alice"]
        )
        assert rejected.exit_code != 0
        assert "reserved" in _cli_text(rejected).lower()

    bad_signer = runner.invoke(
        main,
        ["sign", "proj/a.md", "--kb", str(vault), "--signer", "bad signer with spaces"],
    )
    assert bad_signer.exit_code != 0
    assert "invalid signer" in _cli_text(bad_signer).lower()


def test_service_render_both_macos_launchd_and_linux_systemd(tmp_path: Path) -> None:
    runner = CliRunner()
    vault = tmp_path / "vault $ & test"
    root = vault.resolve()
    executable = "/opt/okf-grid/bin/okf-grid"

    target, content = render_service_definition(
        "launchd", vault, host="127.0.0.1", port=18765, executable=executable
    )
    assert target.name == "io.okf-grid.daemon.plist"
    payload = plistlib.loads(content.encode("utf-8"))
    assert payload["ProgramArguments"] == [
        executable,
        "serve",
        "--kb",
        str(root),
        "--transport",
        "streamable-http",
        "--host",
        "127.0.0.1",
        "--port",
        "18765",
        "--stateless",
    ]

    _, unit = render_service_definition(
        "systemd", vault, host="127.0.0.1", port=18765, executable=executable
    )
    for section in ("[Unit]", "[Service]", "[Install]"):
        assert section in unit
    assert f"WorkingDirectory={root}" in unit
    assert f'WorkingDirectory="{root}"' not in unit
    assert str(root).replace("$", "$$") in unit
    assert 'ExecStart="' in unit
    assert "Library" not in unit
    assert "LaunchAgents" not in unit
    assert "launchd" not in unit

    launchd_cli = runner.invoke(
        main, ["service", "render", "--manager", "launchd", "--kb", str(vault)]
    )
    assert launchd_cli.exit_code == 0, _cli_text(launchd_cli)
    assert "io.okf-grid.daemon" in launchd_cli.output

    systemd_cli = runner.invoke(
        main, ["service", "render", "--manager", "systemd", "--kb", str(vault)]
    )
    assert systemd_cli.exit_code == 0, _cli_text(systemd_cli)
    assert "[Service]" in systemd_cli.output
    assert "ExecStart=" in systemd_cli.output


def test_spec_check_parses_upstream_spec_md_and_migrate_v02_to_v03(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    runner = CliRunner()

    current = tmp_path / "current"
    assert runner.invoke(main, ["init", str(current)]).exit_code == 0
    spec = check_upstream_spec(current)
    assert spec["local_version"] == "0.3"
    assert spec["upstream_version"] == "0.3"
    assert spec["up_to_date"] is True
    assert spec["affected_files"] == []

    vault = tmp_path / "v02"
    wiki = vault / "wiki"
    (wiki / "sub").mkdir(parents=True)
    (wiki / "target").mkdir(parents=True)
    (vault / ".okf-grid.yaml").write_text("embedding_enabled: false\n", encoding="utf-8")
    (wiki / "index.md").write_text(
        "---\nokf_version: 0.2\ntitle: KB\n---\n\n# KB\n", encoding="utf-8"
    )
    old = wiki / "sub" / "old.md"
    old_text = (
        "---\n"
        "type: Note\n"
        "title: 42\n"
        "status: deprecated\n"
        "superseded_by: target/new.md\n"
        "sources:\n"
        "  - resource: sibling.md\n"
        "generated:\n"
        "  by: machine:test\n"
        '  at: "2026-01-01T00:00:00Z"\n'
        "---\n"
        "# Old\n"
    )
    old.write_text(old_text, encoding="utf-8")
    (wiki / "sub" / "sibling.md").write_text(
        "---\ntype: Note\ntitle: Sibling\n---\n\n# Sibling\n", encoding="utf-8"
    )
    (wiki / "target" / "new.md").write_text(
        "---\ntype: Note\ntitle: New\n---\n\n# New\n", encoding="utf-8"
    )

    spec2 = check_upstream_spec(vault)
    assert spec2["local_version"] == "0.2"
    assert spec2["up_to_date"] is False
    assert spec2["affected_files"]
    assert "sub/old.md" in spec2["affected_files"]

    cli_spec = runner.invoke(main, ["spec-check", "--kb", str(vault), "--json"])
    assert cli_spec.exit_code == 0, _cli_text(cli_spec)
    cli_payload = json.loads(cli_spec.output)
    assert cli_payload["up_to_date"] is False

    index_before = (wiki / "index.md").read_text(encoding="utf-8")
    dry = runner.invoke(main, ["migrate", "--to", "0.3", "--dry-run", "--kb", str(vault)])
    assert dry.exit_code == 0, _cli_text(dry)
    dry_payload = json.loads(dry.output)
    assert dry_payload["dry_run"] is True
    assert dry_payload["applied"] is False
    assert "sub/old.md" in dry_payload["affected_files"]
    assert (wiki / "index.md").read_text(encoding="utf-8") == index_before
    assert old.read_text(encoding="utf-8") == old_text

    applied = runner.invoke(main, ["migrate", "--to", "0.3", "--kb", str(vault)])
    assert applied.exit_code == 0, _cli_text(applied)
    applied_payload = json.loads(applied.output)
    assert applied_payload["applied"] is True

    doc = read_markdown(old)
    assert doc.frontmatter["superseded_by"] == "/target/new.md"
    assert doc.frontmatter["sources"][0]["resource"] == "sibling.md"
    assert doc.frontmatter["title"] == "42"
    assert 'at: "2026-01-01T00:00:00Z"' in old.read_text(encoding="utf-8")
    assert (wiki / "index.md").read_text(encoding="utf-8").count('okf_version: "0.3"') == 1

    lint = lint_wiki_bundle(wiki)
    assert lint["counts"]["error"] == 0

    again = runner.invoke(main, ["migrate", "--to", "0.3", "--kb", str(vault)])
    assert again.exit_code == 0, _cli_text(again)
    assert json.loads(again.output)["affected_files"] == []

    unsupported = runner.invoke(main, ["migrate", "--to", "0.4", "--kb", str(vault)])
    assert unsupported.exit_code == 1
    unsupported_text = _cli_text(unsupported)
    assert "Unsupported target OKF version" in unsupported_text
    assert "Traceback" not in unsupported_text


def test_sign_page_rounds_up_subsecond_generated_at(tmp_path: Path) -> None:
    runner = CliRunner()
    vault = tmp_path / "vault-subsec"
    assert runner.invoke(main, ["init", str(vault)]).exit_code == 0

    card = vault / "wiki" / "proj" / "subsec.md"
    card.parent.mkdir(parents=True)
    card.write_text(
        "---\n"
        "type: concept\n"
        "title: Subsec\n"
        "generated:\n"
        "  by: machine:test\n"
        '  at: "2999-01-01T00:00:00.500Z"\n'
        "---\n"
        "# Subsec\n",
        encoding="utf-8",
    )

    result = runner.invoke(
        main, ["sign", "proj/subsec.md", "--kb", str(vault), "--signer", "alice"]
    )
    assert result.exit_code == 0, _cli_text(result)
    payload = json.loads(result.output)
    assert payload["verified_at"] == "2999-01-01T00:00:01Z"
    assert payload["trust_tier"] == "human-reviewed"
    assert 'at: "2999-01-01T00:00:00.500Z"' in card.read_text(encoding="utf-8")


def test_migrate_v02_root_fallback_rejects_escaping_paths(tmp_path: Path) -> None:
    runner = CliRunner()
    vault = tmp_path / "vault-escape"
    wiki = vault / "wiki"
    (wiki / "sub").mkdir(parents=True)
    (vault / ".okf-grid.yaml").write_text("embedding_enabled: false\n", encoding="utf-8")
    (vault / "outside.md").write_text("# Outside\n", encoding="utf-8")
    (wiki / "index.md").write_text(
        "---\nokf_version: 0.2\ntitle: KB\n---\n# KB\n", encoding="utf-8"
    )
    (wiki / "sub" / "target.md").write_text("# Target\n", encoding="utf-8")
    (wiki / "sub" / "card.md").write_text(
        "---\n"
        "type: concept\n"
        "title: Esc\n"
        "status: deprecated\n"
        "superseded_by: ../outside.md\n"
        "sources:\n"
        "  - resource: ../wiki/sub/target.md\n"
        "---\n"
        "# Esc\n",
        encoding="utf-8",
    )

    dry = runner.invoke(main, ["migrate", "--to", "0.3", "--dry-run", "--kb", str(vault)])
    assert dry.exit_code == 0, _cli_text(dry)
    payload = json.loads(dry.output)
    assert "sub/card.md" not in payload["affected_files"]


# ------------------------------------------------------- vault auto-discovery
def _isolate_vault_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OKF_GRID_KB", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))


def _cli_vault(tmp_path: Path, name: str = "vault") -> Path:
    result = CliRunner().invoke(main, ["init", str(tmp_path / name)])
    assert result.exit_code == 0, _cli_text(result)
    vault = tmp_path / name
    config_path = vault / ".okf-grid.yaml"
    config_path.write_text(
        config_path.read_text(encoding="utf-8") + "embedding_enabled: false\n",
        encoding="utf-8",
    )
    return vault


def test_cli_auto_discovers_vault_from_nested_subdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_vault_env(monkeypatch, tmp_path)
    vault = _cli_vault(tmp_path)
    nested = vault / "wiki" / "sub"
    nested.mkdir()
    monkeypatch.chdir(nested)

    result = CliRunner().invoke(main, ["lint"])

    assert result.exit_code == 0, _cli_text(result)
    assert "errors=0" in result.output


def test_cli_service_status_and_uninstall_do_not_require_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_vault_env(monkeypatch, tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    monkeypatch.setattr(cli_module, "service_status", lambda manager: {"ok": True})
    monkeypatch.setattr(cli_module, "uninstall_service", lambda manager: {"ok": True})

    runner = CliRunner()
    status = runner.invoke(main, ["service", "status"])
    assert status.exit_code == 0, _cli_text(status)
    assert json.loads(status.output) == {"ok": True}

    uninstall = runner.invoke(main, ["service", "uninstall"])
    assert uninstall.exit_code == 0, _cli_text(uninstall)
    assert json.loads(uninstall.output) == {"ok": True}

    render = runner.invoke(main, ["service", "render"])
    assert render.exit_code != 0
    assert "No okf-grid vault found" in _cli_text(render)


def test_cli_ingest_resolves_spec_relative_to_vault_and_supports_dry_run_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_vault_env(monkeypatch, tmp_path)
    vault = _cli_vault(tmp_path)
    book = tmp_path / "corpus" / "BookA"
    book.mkdir(parents=True)
    (book / "text.txt").write_text("chapter body\n", encoding="utf-8")

    corpora = vault / "corpora"
    corpora.mkdir()
    (corpora / "sample.yaml").write_text(
        "version: 1\n"
        "project: sample-project\n"
        "source:\n"
        "  type: local_dir\n"
        "  path: ../../corpus\n"
        "items:\n"
        "  - BookA\n"
        "assembler:\n"
        "  type: merge_subdirs_to_md\n",
        encoding="utf-8",
    )
    nested = vault / "wiki" / "sub"
    nested.mkdir()
    monkeypatch.chdir(nested)
    runner = CliRunner()

    dry = runner.invoke(main, ["ingest", "corpora/sample.yaml", "--dry-run", "--json"])
    assert dry.exit_code == 0, _cli_text(dry)
    dry_payload = json.loads(dry.output)
    assert dry_payload["dry_run"] is True
    assert dry_payload["files_created"] == 0
    assert dry_payload["items_matched"] == 1
    assert dry_payload["spec_path"] == "corpora/sample.yaml"
    assert dry_payload["target_dir"] == "sample-project"
    assert dry_payload["indexing"]["mode"] == "none"

    real = runner.invoke(main, ["ingest", "corpora/sample.yaml", "--json"])
    assert real.exit_code == 0, _cli_text(real)
    real_payload = json.loads(real.output)
    assert real_payload["files_created"] == 1
    assert real_payload["indexing"]["mode"] in ("both", "raw_fts")
    assert real_payload["indexing"]["fts_indexed"] == 1

    missing = runner.invoke(main, ["ingest", "corpora/absent.yaml", "--json"])
    assert missing.exit_code != 0
    assert "Ingest spec not found" in _cli_text(missing)


def test_cli_ingest_is_not_exposed_as_mcp_tool(tmp_path: Path) -> None:
    vault = _cli_vault(tmp_path)
    server = create_mcp_server(vault)

    tools = asyncio.run(server.list_tools())
    names = {tool.name for tool in tools}

    assert len(names) == 8
    assert not any("ingest" in name for name in names)

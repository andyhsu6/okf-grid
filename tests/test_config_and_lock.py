"""Tests for vault configuration loading and cross-thread lock mutual exclusion."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from okf_grid.config import VaultConfig, load_vault_config
from okf_grid.lock import VaultLock

DEFAULT_EXTENSIONS = (".md", ".txt", ".tres", ".gd", ".json")


def test_load_defaults_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom_model = tmp_path / "custom-model"
    monkeypatch.setenv("OKF_GRID_EMBEDDING_MODEL_DIR", str(custom_model))

    cfg = load_vault_config(tmp_path)

    assert isinstance(cfg, VaultConfig)
    assert cfg.vault_root == tmp_path.resolve()
    assert cfg.wiki_dir == tmp_path.resolve() / "wiki"
    assert cfg.raw_dir == tmp_path.resolve() / "raw"
    assert cfg.schemas_dir == tmp_path.resolve() / "schemas"
    assert cfg.index_dir == tmp_path.resolve() / ".index"
    assert cfg.db_path == cfg.index_dir / "index.db"
    assert cfg.lock_path == cfg.index_dir / "write.lock"
    assert cfg.dirty_marker_path == cfg.index_dir / "sync.dirty"
    assert cfg.strict_schema is False
    assert cfg.shared_projects == ("shared-history",)
    assert cfg.embedding_enabled is True
    assert cfg.raw_text_extensions == DEFAULT_EXTENSIONS
    assert cfg.embedding_model_dir == custom_model.resolve()
    assert cfg.raw_index_mode == {}
    assert cfg.repo_roots == {}
    assert cfg.external_validator_cmd is None
    assert cfg.sync_ttl_sec == 2.0
    assert cfg.vault_layout_version == 1


def test_load_yaml_external_raw_dir_shared_projects_and_repo_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OKF_GRID_EMBEDDING_MODEL_DIR", raising=False)
    (tmp_path / ".okf-grid.yaml").write_text(
        "\n".join(
            [
                "raw_dir: external/raw",
                "strict_schema: true",
                "shared_projects:",
                "  - shared-lore",
                "raw_index_mode:",
                "  cold-books: fts_only",
                "repo_roots:",
                f'  demo: "{tmp_path}"',
                "",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_vault_config(tmp_path)

    assert cfg.raw_dir == (tmp_path / "external" / "raw").resolve()
    assert cfg.strict_schema is True
    assert cfg.shared_projects == ("shared-lore",)
    assert cfg.raw_index_mode == {"cold-books": "fts_only"}
    assert cfg.repo_roots == {"demo": tmp_path.resolve()}
    assert cfg.wiki_dir == tmp_path.resolve() / "wiki"


def test_load_yaml_normalizes_extensions_and_validator_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OKF_GRID_EMBEDDING_MODEL_DIR", raising=False)
    (tmp_path / ".okf-grid.yaml").write_text(
        "raw_text_extensions: [MD, .TXT]\n"
        "external_validator_cmd: [echo, check]\n"
        "embedding_enabled: false\n"
        "sync_ttl_sec: 0.5\n",
        encoding="utf-8",
    )

    cfg = load_vault_config(tmp_path)

    assert cfg.raw_text_extensions == (".md", ".txt")
    assert cfg.external_validator_cmd == ["echo", "check"]
    assert cfg.embedding_enabled is False
    assert cfg.sync_ttl_sec == 0.5


def test_load_yaml_rejects_non_mapping_and_bad_index_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OKF_GRID_EMBEDDING_MODEL_DIR", raising=False)
    config_path = tmp_path / ".okf-grid.yaml"

    config_path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_vault_config(tmp_path)

    config_path.write_text("raw_index_mode:\n  cold-books: vector\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_vault_config(tmp_path)


def test_load_yaml_rejects_non_bool_flags_and_negative_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OKF_GRID_EMBEDDING_MODEL_DIR", raising=False)
    config_path = tmp_path / ".okf-grid.yaml"

    for bad_bool_yaml in (
        'strict_schema: "false"\n',
        'embedding_enabled: "no"\n',
        "strict_schema: 1\n",
        "embedding_enabled: 0\n",
    ):
        config_path.write_text(bad_bool_yaml, encoding="utf-8")
        with pytest.raises(TypeError):
            load_vault_config(tmp_path)

    for bad_ttl_yaml in ("sync_ttl_sec: -0.5\n", "sync_ttl_sec: -10\n"):
        config_path.write_text(bad_ttl_yaml, encoding="utf-8")
        with pytest.raises(ValueError):
            load_vault_config(tmp_path)

    config_path.write_text("sync_ttl_sec: true\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_vault_config(tmp_path)


def test_vault_lock_excludes_concurrent_threads(tmp_path: Path) -> None:
    lock = VaultLock(tmp_path / ".index" / "write.lock", timeout=5.0)
    counter = 0
    in_critical = 0
    max_in_critical = 0
    iterations = 25

    def worker() -> None:
        nonlocal counter, in_critical, max_in_critical
        for _ in range(iterations):
            with lock:
                in_critical += 1
                max_in_critical = max(max_in_critical, in_critical)
                current = counter
                time.sleep(0.005)
                counter = current + 1
                in_critical -= 1

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not any(thread.is_alive() for thread in threads)
    assert max_in_critical == 1
    assert counter == 2 * iterations
    assert (tmp_path / ".index").is_dir()


def test_load_yaml_vault_layout_version_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OKF_GRID_EMBEDDING_MODEL_DIR", raising=False)
    config_path = tmp_path / ".okf-grid.yaml"

    # Missing key falls back to the default anchor.
    config_path.write_text("raw_dir: raw\n", encoding="utf-8")
    assert load_vault_config(tmp_path).vault_layout_version == 1

    # Explicit null also falls back to the default.
    config_path.write_text("vault_layout_version: null\n", encoding="utf-8")
    assert load_vault_config(tmp_path).vault_layout_version == 1

    config_path.write_text("vault_layout_version: 2\n", encoding="utf-8")
    assert load_vault_config(tmp_path).vault_layout_version == 2

    for bad_type_yaml in (
        "vault_layout_version: true\n",
        'vault_layout_version: "1"\n',
        "vault_layout_version: 1.5\n",
    ):
        config_path.write_text(bad_type_yaml, encoding="utf-8")
        with pytest.raises(TypeError):
            load_vault_config(tmp_path)

    for bad_value_yaml in ("vault_layout_version: 0\n", "vault_layout_version: -1\n"):
        config_path.write_text(bad_value_yaml, encoding="utf-8")
        with pytest.raises(ValueError):
            load_vault_config(tmp_path)

"""Tests for the 5-level vault root auto-discovery contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from okf_grid.config import VaultNotFoundError, resolve_vault_root


def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Detach host state: no env vault, an empty XDG config namespace."""

    monkeypatch.delenv("OKF_GRID_KB", raising=False)
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    return xdg


def _make_vault(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / ".okf-grid.yaml").write_text("# test vault\n", encoding="utf-8")
    return root.resolve()


def test_explicit_kb_takes_precedence_and_allows_nonexistent_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(monkeypatch, tmp_path)
    vault = _make_vault(tmp_path / "vault")
    monkeypatch.setenv("OKF_GRID_KB", str(vault))

    missing = tmp_path / "not-created" / "yet"
    resolved = resolve_vault_root(missing, cwd=vault)

    assert resolved == missing.expanduser().resolve()
    assert resolved == (tmp_path / "not-created" / "yet").resolve()
    assert not resolved.exists()


def test_env_var_overrides_cwd_and_user_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg = _isolate(monkeypatch, tmp_path)
    vault = _make_vault(tmp_path / "vault")
    env_vault = _make_vault(tmp_path / "env-vault")
    cfg_vault = _make_vault(tmp_path / "cfg-vault")

    user_cfg = tmp_path / "user-config.yaml"
    user_cfg.write_text(f"default_vault: {cfg_vault}\n", encoding="utf-8")
    assert xdg  # XDG namespace stays empty for this case

    monkeypatch.setenv("OKF_GRID_KB", str(env_vault))
    nested = vault / "wiki" / "sub"
    nested.mkdir(parents=True)
    assert resolve_vault_root(None, cwd=nested, user_config_path=user_cfg) == env_vault

    # Empty and whitespace-only values count as unset: fall through to upward
    # discovery (the nested directory) rather than resolving to ``Path(".")``.
    for blank in ("", "   "):
        monkeypatch.setenv("OKF_GRID_KB", blank)
        assert resolve_vault_root(None, cwd=nested, user_config_path=user_cfg) == vault


def test_upward_discovery_finds_config_or_minimal_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(monkeypatch, tmp_path)
    vault = _make_vault(tmp_path / "vault")
    deep = vault / "wiki" / "sub" / "deep"
    deep.mkdir(parents=True)
    assert resolve_vault_root(None, cwd=deep) == vault

    minimal = tmp_path / "minimal-vault"
    (minimal / "wiki").mkdir(parents=True)
    (minimal / "wiki" / "index.md").write_text("# Minimal\n", encoding="utf-8")
    minimal_deep = minimal / "wiki" / "sub"
    minimal_deep.mkdir(parents=True)
    assert resolve_vault_root(None, cwd=minimal_deep) == minimal.resolve()

    # A file path starts discovery from its parent directory.
    page = vault / "wiki" / "page.md"
    page.write_text("# Page\n", encoding="utf-8")
    assert resolve_vault_root(None, cwd=page) == vault


def test_user_config_default_vault_with_bom_and_xdg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xdg = _isolate(monkeypatch, tmp_path)
    vault = _make_vault(tmp_path / "vault")
    empty_cwd = tmp_path / "elsewhere"
    empty_cwd.mkdir()

    xdg_cfg_dir = xdg / "okf-grid"
    xdg_cfg_dir.mkdir(parents=True)
    (xdg_cfg_dir / "config.yaml").write_text(
        f"\ufeffdefault_vault: {vault}\n", encoding="utf-8"
    )
    assert resolve_vault_root(None, cwd=empty_cwd) == vault

    explicit = tmp_path / "explicit-config.yaml"
    explicit.write_text(f"\ufeffdefault_vault: {vault}\n", encoding="utf-8")
    assert resolve_vault_root(None, cwd=empty_cwd, user_config_path=explicit) == vault

    # Empty file / no ``default_vault`` key falls back to the final failure.
    for body in ("", "other_key: value\n", "default_vault:\n"):
        explicit.write_text(body, encoding="utf-8")
        with pytest.raises(VaultNotFoundError, match="No okf-grid vault found"):
            resolve_vault_root(None, cwd=empty_cwd, user_config_path=explicit)

    # A nonexistent user config also falls through to the final failure.
    with pytest.raises(VaultNotFoundError, match="No okf-grid vault found"):
        resolve_vault_root(
            None, cwd=empty_cwd, user_config_path=tmp_path / "absent.yaml"
        )


def test_user_config_rejects_duplicate_keys_non_mapping_and_missing_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(monkeypatch, tmp_path)
    vault = _make_vault(tmp_path / "vault")
    empty_cwd = tmp_path / "elsewhere"
    empty_cwd.mkdir()
    cfg = tmp_path / "user-config.yaml"

    cfg.write_text(
        f"default_vault: {vault}\ndefault_vault: {vault}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as dup_exc:
        resolve_vault_root(None, cwd=empty_cwd, user_config_path=cfg)
    assert not isinstance(dup_exc.value, VaultNotFoundError)
    assert "duplicate" in str(dup_exc.value).lower()

    cfg.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        resolve_vault_root(None, cwd=empty_cwd, user_config_path=cfg)

    for body in ("default_vault: 123\n", 'default_vault: "   "\n'):
        cfg.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match="default_vault"):
            resolve_vault_root(None, cwd=empty_cwd, user_config_path=cfg)

    missing_target = tmp_path / "no-such-vault"
    cfg.write_text(f"default_vault: {missing_target}\n", encoding="utf-8")
    with pytest.raises(VaultNotFoundError, match="does not exist"):
        resolve_vault_root(None, cwd=empty_cwd, user_config_path=cfg)


def test_missing_vault_raises_vault_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate(monkeypatch, tmp_path)
    empty_cwd = tmp_path / "empty" / "nested"
    empty_cwd.mkdir(parents=True)

    with pytest.raises(VaultNotFoundError) as excinfo:
        resolve_vault_root(None, cwd=empty_cwd)

    message = str(excinfo.value)
    assert "No okf-grid vault found" in message
    assert "OKF_GRID_KB" in message
    assert isinstance(excinfo.value, ValueError)

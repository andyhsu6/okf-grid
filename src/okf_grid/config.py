"""Vault configuration loading for okf-grid."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ruamel.yaml import YAML, YAMLError

DEFAULT_SHARED_PROJECTS: tuple[str, ...] = ("shared-history",)
DEFAULT_RAW_TEXT_EXTENSIONS: tuple[str, ...] = (".md", ".txt", ".tres", ".gd", ".json")
DEFAULT_EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_VAULT_LAYOUT_VERSION = 1

_INDEX_MODES = ("hybrid", "fts_only")

RawIndexMode = Literal["hybrid", "fts_only"]


@dataclass
class VaultConfig:
    """Resolved on-disk layout and runtime settings for a single vault."""

    vault_root: Path
    wiki_dir: Path
    raw_dir: Path
    schemas_dir: Path
    index_dir: Path
    db_path: Path
    lock_path: Path
    dirty_marker_path: Path
    strict_schema: bool = False
    shared_projects: tuple[str, ...] = DEFAULT_SHARED_PROJECTS
    embedding_model_dir: Path | None = None
    embedding_enabled: bool = True
    raw_text_extensions: tuple[str, ...] = DEFAULT_RAW_TEXT_EXTENSIONS
    raw_index_mode: dict[str, RawIndexMode] = field(default_factory=dict)
    repo_roots: dict[str, Path] = field(default_factory=dict)
    external_validator_cmd: list[str] | None = None
    sync_ttl_sec: float = 2.0
    vault_layout_version: int = DEFAULT_VAULT_LAYOUT_VERSION


def _read_raw_config(config_path: Path) -> dict[str, Any]:
    """Load ``.okf-grid.yaml`` as a plain mapping (``{}`` when absent/empty)."""

    if not config_path.is_file():
        return {}
    yaml = YAML(typ="safe")
    data = yaml.load(config_path)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004 - contract requires ValueError here
            f"vault config {config_path} must be a YAML mapping, got {type(data)!r}"
        )
    return dict(data)


def _resolve_path(value: str | os.PathLike[str], root: Path) -> Path:
    """Expand ``~`` and resolve relative paths against the vault root."""

    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _parse_raw_dir(raw_cfg: dict[str, Any], root: Path) -> Path:
    value = raw_cfg.get("raw_dir")
    if value is None or value == "":
        return root / "raw"
    if not isinstance(value, str):
        raise TypeError(f"raw_dir must be a string, got {type(value)!r}")
    return _resolve_path(value, root)


def _parse_shared_projects(raw_cfg: dict[str, Any]) -> tuple[str, ...]:
    value = raw_cfg.get("shared_projects")
    if "shared_projects" not in raw_cfg or value is None:
        return DEFAULT_SHARED_PROJECTS
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"shared_projects must be a list, got {type(value)!r}")
    return tuple(str(item) for item in value)


def _parse_embedding_model_dir(raw_cfg: dict[str, Any], root: Path) -> Path | None:
    env_value = os.environ.get("OKF_GRID_EMBEDDING_MODEL_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()

    if "embedding_model_dir" in raw_cfg:
        value = raw_cfg["embedding_model_dir"]
        if value is None or value == "":
            return None
        if not isinstance(value, str):
            raise TypeError(f"embedding_model_dir must be a string, got {type(value)!r}")
        return _resolve_path(value, root)

    cache_root = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")).expanduser()
    return (cache_root / "okf-grid" / "models" / DEFAULT_EMBEDDING_MODEL_NAME).resolve()


def _parse_raw_text_extensions(raw_cfg: dict[str, Any]) -> tuple[str, ...]:
    if "raw_text_extensions" not in raw_cfg or raw_cfg["raw_text_extensions"] is None:
        return DEFAULT_RAW_TEXT_EXTENSIONS
    value = raw_cfg["raw_text_extensions"]
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"raw_text_extensions must be a list, got {type(value)!r}")
    extensions: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"raw_text_extensions entries must be strings, got {type(item)!r}")
        extension = item.strip().lower()
        if not extension:
            continue
        if not extension.startswith("."):
            extension = f".{extension}"
        extensions.append(extension)
    return tuple(extensions)


def _parse_raw_index_mode(raw_cfg: dict[str, Any]) -> dict[str, RawIndexMode]:
    if "raw_index_mode" not in raw_cfg or raw_cfg["raw_index_mode"] is None:
        return {}
    value = raw_cfg["raw_index_mode"]
    if not isinstance(value, dict):
        raise TypeError(f"raw_index_mode must be a mapping, got {type(value)!r}")
    modes: dict[str, RawIndexMode] = {}
    for key, mode in value.items():
        if mode not in _INDEX_MODES:
            raise ValueError(f"raw_index_mode[{key!r}] must be one of {_INDEX_MODES}, got {mode!r}")
        modes[str(key)] = mode
    return modes


def _parse_repo_roots(raw_cfg: dict[str, Any], root: Path) -> dict[str, Path]:
    if "repo_roots" not in raw_cfg or raw_cfg["repo_roots"] is None:
        return {}
    value = raw_cfg["repo_roots"]
    if not isinstance(value, dict):
        raise TypeError(f"repo_roots must be a mapping, got {type(value)!r}")
    roots: dict[str, Path] = {}
    for key, path in value.items():
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError(f"repo_roots[{key!r}] must be a path string, got {type(path)!r}")
        roots[str(key)] = _resolve_path(path, root)
    return roots


def _parse_external_validator_cmd(raw_cfg: dict[str, Any]) -> list[str] | None:
    value = raw_cfg.get("external_validator_cmd")
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(  # noqa: TRY004 - contract requires ValueError here
            f"external_validator_cmd must be a list of strings, got {type(value)!r}"
        )
    return [str(item) for item in value]


def _parse_bool(raw_cfg: dict[str, Any], key: str, default: bool) -> bool:
    if key not in raw_cfg or raw_cfg[key] is None:
        return default
    value = raw_cfg[key]
    if not isinstance(value, bool):
        raise TypeError(f"{key} must be a boolean, got {type(value)!r}")
    return value


def _parse_sync_ttl_sec(raw_cfg: dict[str, Any], default: float = 2.0) -> float:
    if "sync_ttl_sec" not in raw_cfg or raw_cfg["sync_ttl_sec"] is None:
        return default
    value = raw_cfg["sync_ttl_sec"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"sync_ttl_sec must be a number, got {type(value)!r}")
    ttl = float(value)
    if not math.isfinite(ttl) or ttl < 0.0:
        raise ValueError(f"sync_ttl_sec must be finite and >= 0, got {ttl!r}")
    return ttl


def _parse_vault_layout_version(
    raw_cfg: dict[str, Any], default: int = DEFAULT_VAULT_LAYOUT_VERSION
) -> int:
    if "vault_layout_version" not in raw_cfg or raw_cfg["vault_layout_version"] is None:
        return default
    value = raw_cfg["vault_layout_version"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"vault_layout_version must be an integer, got {type(value)!r}"
        )
    if value < 1:
        raise ValueError(f"vault_layout_version must be >= 1, got {value!r}")
    return value


def load_vault_config(vault_root: Path) -> VaultConfig:
    """Load ``<vault_root>/.okf-grid.yaml`` and resolve the vault layout."""

    root = Path(vault_root).expanduser().resolve()
    raw_cfg = _read_raw_config(root / ".okf-grid.yaml")

    index_dir = root / ".index"

    return VaultConfig(
        vault_root=root,
        wiki_dir=root / "wiki",
        raw_dir=_parse_raw_dir(raw_cfg, root),
        schemas_dir=root / "schemas",
        index_dir=index_dir,
        db_path=index_dir / "index.db",
        lock_path=index_dir / "write.lock",
        dirty_marker_path=index_dir / "sync.dirty",
        strict_schema=_parse_bool(raw_cfg, "strict_schema", False),
        shared_projects=_parse_shared_projects(raw_cfg),
        embedding_model_dir=_parse_embedding_model_dir(raw_cfg, root),
        embedding_enabled=_parse_bool(raw_cfg, "embedding_enabled", True),
        raw_text_extensions=_parse_raw_text_extensions(raw_cfg),
        raw_index_mode=_parse_raw_index_mode(raw_cfg),
        repo_roots=_parse_repo_roots(raw_cfg, root),
        external_validator_cmd=_parse_external_validator_cmd(raw_cfg),
        sync_ttl_sec=_parse_sync_ttl_sec(raw_cfg, 2.0),
        vault_layout_version=_parse_vault_layout_version(raw_cfg),
    )


class VaultNotFoundError(ValueError):
    """Raised when no vault root can be resolved from any discovery level."""


def _default_user_config_path() -> Path:
    """Return the per-user ``config.yaml`` path honouring ``XDG_CONFIG_HOME``."""

    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "okf-grid" / "config.yaml"


def _read_user_default_vault(config_path: Path) -> Path | None:
    """Read ``default_vault`` from the user config, or ``None`` when unset."""

    if not config_path.is_file():
        return None
    try:
        raw_text = config_path.read_text(encoding="utf-8").removeprefix("\ufeff")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"cannot read okf-grid user config {config_path}: {exc}"
        ) from exc

    yaml = YAML(typ="safe")
    yaml.allow_duplicate_keys = False
    try:
        data = yaml.load(raw_text)
    except YAMLError as exc:
        raise ValueError(
            f"invalid YAML in okf-grid user config {config_path}: {exc}"
        ) from exc

    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004 - contract requires ValueError here
            f"okf-grid user config {config_path} must be a YAML mapping, "
            f"got {type(data)!r}"
        )
    if data.get("default_vault") is None:
        return None

    value = data["default_vault"]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"default_vault in {config_path} must be a non-empty string, "
            f"got {value!r}"
        )

    target = Path(value.strip()).expanduser().resolve()
    if target.is_dir():
        return target
    raise VaultNotFoundError(
        "Configured default_vault does not exist or is not a directory: "
        f"{target} (from {config_path})"
    )


def resolve_vault_root(
    explicit_kb: Path | None = None,
    *,
    cwd: Path | None = None,
    user_config_path: Path | None = None,
) -> Path:
    """Resolve a vault root via the documented 5-level discovery order.

    1. Explicit ``--kb`` (returned without an existence check).
    2. ``OKF_GRID_KB`` (blank values count as unset).
    3. Upward search for ``.okf-grid.yaml`` or ``wiki/index.md``.
    4. ``default_vault`` in the user-level ``config.yaml``.
    5. ``VaultNotFoundError``.
    """

    if explicit_kb is not None:
        return Path(explicit_kb).expanduser().resolve()

    env_val = os.environ.get("OKF_GRID_KB", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()

    start = (Path(cwd) if cwd is not None else Path.cwd()).expanduser().resolve()
    if start.is_file():
        start = start.parent
    for candidate in [start, *start.parents]:
        if (candidate / ".okf-grid.yaml").is_file() or (
            candidate / "wiki" / "index.md"
        ).is_file():
            return candidate

    cfg_path = (
        Path(user_config_path).expanduser()
        if user_config_path is not None
        else _default_user_config_path()
    )
    discovered = _read_user_default_vault(cfg_path)
    if discovered is not None:
        return discovered

    raise VaultNotFoundError(
        "No okf-grid vault found (checked --kb, OKF_GRID_KB, parent "
        f".okf-grid.yaml or wiki/index.md, and {cfg_path})."
    )

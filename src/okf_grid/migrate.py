"""OKF bundle migration, signing, and upstream-spec drift checks."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

from ruamel.yaml.comments import CommentedMap, CommentedSeq

from okf_grid.config import VaultConfig, load_vault_config
from okf_grid.lint import lint_wiki_bundle
from okf_grid.lock import VaultLock
from okf_grid.okf_adapters import (
    ACTOR_RE,
    as_list,
    blank,
    read_bundle_adapter,
)
from okf_grid.yaml_io import (
    ParsedDocument,
    YAMLFormatError,
    atomic_write_text,
    quote_str,
    read_markdown,
    render_markdown,
)

UPSTREAM_SPEC_URL = (
    "https://raw.githubusercontent.com/open-knowledge-format/open-knowledge-format/"
    "main/SPEC.md"
)
UPSTREAM_TAGS_URL = "https://api.github.com/repos/open-knowledge-format/open-knowledge-format/tags"

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_VERSION_TEXT_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)*$")
_SPEC_VERSION_PRIMARY_RE = re.compile(r"\*\*Version\s+([0-9]+(?:\.[0-9]+)*)\*\*")
_SPEC_VERSION_FALLBACK_RE = re.compile(r"Version\s+([0-9]+\.[0-9]+)")

_QUOTE_SCALAR_FIELDS = ("type", "title", "description", "status")
_PATH_FIELDS = ("superseded_by", "resource", "x-kb-ref")


def _version_tuple(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    text = value.strip()
    if _VERSION_TEXT_RE.fullmatch(text) is None:
        return None
    return tuple(int(part) for part in text.split("."))


def _touch_dirty_marker(marker: Path) -> None:
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def _strip_fragment_query(value: str) -> str:
    cut = len(value)
    for sep in ("#", "?"):
        idx = value.find(sep)
        if idx != -1 and idx < cut:
            cut = idx
    return value[:cut]


def _needs_root_prefix(value: str, source_path: Path, wiki_root: Path) -> bool:
    """Whether a bare path field must be rewritten as a root-relative ``/path``."""

    text = value.strip()
    if not text:
        return False
    if _SCHEME_RE.match(text) is not None:
        return False
    if text.startswith("/"):
        return False
    clean = urllib.parse.unquote(_strip_fragment_query(text))
    if not clean:
        return False
    try:
        wiki_resolved = wiki_root.resolve()
        local_candidate = (source_path.parent / clean).resolve()
        if local_candidate.is_relative_to(wiki_resolved) and local_candidate.exists():
            return False
        if ".." in PurePosixPath(clean).parts:
            return False
        root_candidate = (wiki_resolved / clean).resolve()
    except (OSError, ValueError):
        return False
    return root_candidate.is_relative_to(wiki_resolved) and root_candidate.exists()


def _normalize_concept(
    doc: ParsedDocument, source_path: Path, wiki_root: Path
) -> list[str]:
    """Apply the v0.2 -> v0.3 frontmatter rules; return human-readable changes."""

    frontmatter = doc.frontmatter
    changes: list[str] = []

    for field in _PATH_FIELDS:
        value = frontmatter.get(field)
        if isinstance(value, str) and _needs_root_prefix(value, source_path, wiki_root):
            new_value = f"/{value.strip()}"
            frontmatter[field] = new_value
            changes.append(f"{field}: {value!r} -> {new_value!r}")

    for item in as_list(frontmatter.get("sources")):
        if not isinstance(item, Mapping):
            continue
        resource = item.get("resource")
        if isinstance(resource, str) and _needs_root_prefix(resource, source_path, wiki_root):
            new_value = f"/{resource.strip()}"
            item["resource"] = new_value
            changes.append(f"sources[].resource: {resource!r} -> {new_value!r}")

    for field in _QUOTE_SCALAR_FIELDS:
        value = frontmatter.get(field)
        if value is None or isinstance(value, str):
            continue
        frontmatter[field] = quote_str(str(value))
        changes.append(f"{field}: non-string {value!r} -> quoted {str(value)!r}")

    return changes


def _resolve_target_path(config: VaultConfig, target_path: str) -> Path:
    """Resolve ``target_path`` to an existing file inside ``config.wiki_dir``."""

    wiki_root = config.wiki_dir.resolve()
    raw = str(target_path).strip()
    if not raw:
        raise ValueError("target_path must be a non-empty path")

    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        relative = raw
        relative = relative.removeprefix("wiki/")
        resolved = (config.wiki_dir / relative).resolve()

    if not resolved.is_relative_to(wiki_root):
        raise ValueError(f"Target path escapes wiki directory: {target_path!r}")

    adapter, _, _ = read_bundle_adapter(config.wiki_dir)
    rel_posix = resolved.relative_to(wiki_root).as_posix()
    if adapter.is_reserved_or_hidden(rel_posix):
        raise ValueError(f"Refusing to sign reserved or hidden path: {rel_posix!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Target page not found: {rel_posix}")
    return resolved


def sign_page(
    config: VaultConfig, lock: VaultLock, target_path: str, signer: str
) -> dict[str, Any]:
    """Append a ``human:`` verification event to a wiki page without touching generated.at."""

    signer_text = (signer or "").strip()
    if not signer_text:
        raise ValueError("signer must be a non-empty string")
    if signer_text.lower().startswith("human:"):
        actor = "human:" + signer_text.split(":", 1)[1]
    else:
        actor = f"human:{signer_text}"
    if ACTOR_RE.match(actor) is None:
        raise ValueError(f"Invalid signer actor: {actor!r}")

    adapter, _, _ = read_bundle_adapter(config.wiki_dir)
    resolved = _resolve_target_path(config, target_path)
    rel_posix = resolved.relative_to(config.wiki_dir.resolve()).as_posix()

    with lock:
        doc = read_markdown(resolved)
        if not doc.has_frontmatter:
            raise ValueError(f"{rel_posix} has no YAML frontmatter")

        now_sec = datetime.now(UTC).replace(microsecond=0)

        generated = doc.frontmatter.get("generated")
        gen_at = None
        if isinstance(generated, Mapping):
            gen_at = adapter.parse_utc_timestamp(generated.get("at"))

        if gen_at is not None:
            gen_floor = gen_at.replace(microsecond=0)
            gen_ceil = (
                gen_floor + timedelta(seconds=1) if gen_at.microsecond > 0 else gen_floor
            )
            verified_dt = max(now_sec, gen_ceil)
        else:
            verified_dt = now_sec

        existing = doc.frontmatter.get("verified")
        if blank(existing):
            verified_seq = CommentedSeq()
        elif isinstance(existing, CommentedSeq):
            verified_seq = existing
        elif isinstance(existing, (list, tuple)):
            verified_seq = CommentedSeq(list(existing))
        elif isinstance(existing, Mapping):
            verified_seq = CommentedSeq([existing])
        else:
            verified_seq = CommentedSeq([existing])

        verified_seq.append(
            CommentedMap(
                [
                    ("by", quote_str(actor)),
                    ("at", quote_str(adapter.format_utc_timestamp(verified_dt))),
                ]
            )
        )
        doc.frontmatter["verified"] = verified_seq

        new_sha256 = atomic_write_text(
            resolved, render_markdown(doc.frontmatter, doc.body)
        )
        _touch_dirty_marker(config.dirty_marker_path)

        return {
            "ok": True,
            "rel_path": rel_posix,
            "signer": actor,
            "verified_at": adapter.format_utc_timestamp(verified_dt),
            "sha256": new_sha256,
            "trust_tier": adapter.compute_trust_tier(doc.frontmatter),
        }


def migrate_bundle(
    config: VaultConfig,
    lock: VaultLock,
    target_version: str,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Upgrade a bundle's frontmatter from OKF v0.2 to v0.3."""

    if str(target_version).strip() != "0.3":
        raise ValueError(f"Unsupported target OKF version: {target_version!r}")

    wiki_dir = config.wiki_dir
    try:
        wiki_root = wiki_dir.resolve()
    except OSError:
        wiki_root = wiki_dir
    adapter, _, _ = read_bundle_adapter(wiki_dir)
    index_path = wiki_dir / "index.md"

    def scan() -> tuple[
        set[str],
        dict[str, list[str]],
        dict[Path, ParsedDocument],
        ParsedDocument | None,
        bool,
    ]:
        affected: set[str] = set()
        changes: dict[str, list[str]] = {}
        pending: dict[Path, ParsedDocument] = {}

        for path in sorted(wiki_dir.rglob("*.md")):
            rel_posix = path.relative_to(wiki_dir).as_posix()
            if any(part.startswith(".") for part in PurePosixPath(rel_posix).parts):
                continue
            if not path.is_file():
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(wiki_root):
                continue
            if path.name == "index.md" and path.parent == wiki_dir:
                continue
            if adapter.is_reserved_or_hidden(rel_posix):
                continue
            try:
                doc = read_markdown(path)
            except (YAMLFormatError, OSError):
                continue
            if not doc.has_frontmatter:
                continue

            file_changes = _normalize_concept(doc, path, wiki_root)
            if file_changes:
                affected.add(rel_posix)
                changes[rel_posix] = file_changes
                pending[path] = doc

        index_doc: ParsedDocument | None = None
        if index_path.is_file():
            try:
                if index_path.resolve().is_relative_to(wiki_root):
                    index_doc = read_markdown(index_path)
            except (YAMLFormatError, OSError):
                index_doc = None

        needs_index_update = False
        if index_doc is not None and index_doc.has_frontmatter:
            version_value = index_doc.frontmatter.get("okf_version")
            if not isinstance(version_value, str) or version_value != "0.3":
                needs_index_update = True
                affected.add("index.md")
                changes.setdefault("index.md", []).append(
                    f"okf_version: {version_value!r} -> {quote_str('0.3')!r}"
                )

        return affected, changes, pending, index_doc, needs_index_update

    if dry_run:
        affected, changes, _pending, _index_doc, _needs_index = scan()
        return {
            "target_version": target_version,
            "dry_run": True,
            "affected_files": sorted(affected),
            "changes": changes,
            "applied": False,
        }

    # Scan and rewrite under the lock so a concurrent writer cannot clobber a
    # pre-lock snapshot between discovery and the actual writes (TOCTOU).
    with lock:
        affected, changes, pending, index_doc, needs_index_update = scan()

        for path, doc in pending.items():
            atomic_write_text(path, render_markdown(doc.frontmatter, doc.body))

        lint_res = lint_wiki_bundle(wiki_dir, fix=False)

        if lint_res["counts"]["error"] > 0:
            if pending:
                _touch_dirty_marker(config.dirty_marker_path)
            return {
                "target_version": target_version,
                "dry_run": False,
                "affected_files": sorted(affected),
                "changes": changes,
                "applied": False,
                "lint": lint_res,
                "error": "Lint errors remain; okf_version not updated",
            }

        if needs_index_update and index_doc is not None:
            index_doc.frontmatter["okf_version"] = quote_str("0.3")
            atomic_write_text(
                index_path, render_markdown(index_doc.frontmatter, index_doc.body)
            )

        if pending or needs_index_update:
            _touch_dirty_marker(config.dirty_marker_path)

    return {
        "target_version": target_version,
        "dry_run": False,
        "affected_files": sorted(affected),
        "changes": changes,
        "applied": True,
        "lint": lint_res,
    }


def _fetch_text(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "okf-grid"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def check_upstream_spec(vault_root: Path, timeout: float = 10.0) -> dict[str, Any]:
    """Compare the local bundle version against the upstream OKF spec and tags."""

    config = load_vault_config(vault_root)
    _, local_version, _ = read_bundle_adapter(config.wiki_dir)

    errors: list[str] = []
    spec_md_version: str | None = None
    latest_tag: str | None = None

    try:
        text = _fetch_text(UPSTREAM_SPEC_URL, timeout)
        match = _SPEC_VERSION_PRIMARY_RE.search(text)
        if match is None:
            match = _SPEC_VERSION_FALLBACK_RE.search(text)
        if match is not None:
            spec_md_version = match.group(1)
    except Exception as exc:  # noqa: BLE001 - probe failures are reported, not raised
        errors.append(f"spec.md probe failed: {exc}")

    try:
        payload = json.loads(_fetch_text(UPSTREAM_TAGS_URL, timeout))
        tags: list[str] = []
        if isinstance(payload, list):
            for item in payload:
                if not isinstance(item, Mapping):
                    continue
                name = item.get("name")
                if not isinstance(name, str):
                    continue
                candidate = name.strip()
                if candidate[:1] in ("v", "V"):
                    candidate = candidate[1:]
                if _VERSION_TEXT_RE.fullmatch(candidate) is not None:
                    tags.append(candidate)
        if tags:
            latest_tag = max(tags, key=lambda value: _version_tuple(value) or ())
    except Exception as exc:  # noqa: BLE001 - probe failures are reported, not raised
        errors.append(f"tags probe failed: {exc}")

    candidates = [value for value in (spec_md_version, latest_tag) if value is not None]
    upstream_version: str | None = None
    if candidates:
        upstream_version = max(candidates, key=lambda value: _version_tuple(value) or ())

    local_tuple = _version_tuple(local_version)
    upstream_tuple = _version_tuple(upstream_version)
    if local_tuple is not None and upstream_tuple is not None:
        up_to_date = local_tuple >= upstream_tuple
    else:
        up_to_date = False

    affected_files: list[str] = []
    if not up_to_date and upstream_version == "0.3":
        dry = migrate_bundle(
            config, VaultLock(config.lock_path), upstream_version, dry_run=True
        )
        affected_files = list(dry["affected_files"])

    return {
        "local_version": local_version,
        "upstream_version": upstream_version,
        "spec_md_version": spec_md_version,
        "latest_tag": latest_tag,
        "up_to_date": up_to_date,
        "affected_files": affected_files,
        "errors": errors,
    }


__all__ = [
    "UPSTREAM_SPEC_URL",
    "UPSTREAM_TAGS_URL",
    "check_upstream_spec",
    "migrate_bundle",
    "sign_page",
]

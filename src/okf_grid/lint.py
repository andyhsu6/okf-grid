"""OKF v0.3 file-level linter plus the SQLite-backed vault lint orchestrator."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.parse
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from okf_grid.config import VaultConfig
from okf_grid.lock import VaultLock
from okf_grid.okf_adapters import (
    ACTOR_RE,
    OKFAdapter,
    as_list,
    blank,
    read_bundle_adapter,
)
from okf_grid.store import IndexStore
from okf_grid.sync import SyncScheduler
from okf_grid.yaml_io import (
    YAMLFormatError,
    atomic_write_text,
    file_sha256,
    quote_str,
    read_markdown,
    render_markdown,
)

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HEADING_RE = re.compile(r"^##\s+(.*\S)\s*$")
_ATX_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_FOOTNOTE_RE = re.compile(r"\[\^([^\]]+)\]")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_SPDX_RE = re.compile(r"^[A-Za-z0-9.+-]+( (AND|OR|WITH) [A-Za-z0-9.+-]+)*$")

KNOWN_KEYS = frozenset(
    {
        "type",
        "title",
        "description",
        "resource",
        "tags",
        "sources",
        "usage_window",
        "generated",
        "verified",
        "status",
        "superseded_by",
        "stale_after",
        "runtime",
        "parameters",
        "computation",
        "executor",
        "attester",
        "timestamp",
    }
)

_VALID_STATUSES = ("draft", "stable", "deprecated")

Finding = dict[str, Any]


def _emit(
    bucket: list[Finding],
    path: str,
    line: int | None,
    level: str,
    code: str,
    message: str,
) -> None:
    bucket.append(
        {"path": path, "line": line, "level": level, "code": code, "message": message}
    )


def _raw_text(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace").removeprefix("\ufeff")


def _version_tuple(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        return tuple(int(part) for part in str(value).strip().split("."))
    except (TypeError, ValueError):
        return None


def _is_date_only(value: Any) -> bool:
    if isinstance(value, datetime):
        return False
    if isinstance(value, date):
        return True
    if isinstance(value, str):
        return _DATE_RE.fullmatch(value.strip()) is not None
    return False


def _starts_with_frontmatter(text: str) -> bool:
    lines = text.splitlines()
    return bool(lines) and lines[0].rstrip("\r") == "---"


def _resolve_path(
    wiki_root: Path,
    source_rel: str,
    target: str,
    field: bool,
    root_fallback: bool,
) -> tuple[str, Path | None]:
    """Resolve a link or path field with the exact upstream 4-state rules."""

    if _SCHEME_RE.match(target) or target.startswith("//"):
        return "external", None
    clean = urllib.parse.unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not clean:
        return "found", wiki_root / source_rel
    if clean.startswith("/"):
        candidate = Path(os.path.normpath(wiki_root / clean.lstrip("/")))
    else:
        candidate = Path(os.path.normpath((wiki_root / source_rel).parent / clean))
    try:
        candidate.relative_to(wiki_root)
    except ValueError:
        return "external", None
    if candidate.exists():
        return "found", candidate
    if field and root_fallback and not clean.startswith("/"):
        alternative = Path(os.path.normpath(wiki_root / clean))
        try:
            alternative.relative_to(wiki_root)
        except ValueError:
            return "missing", None
        if alternative.exists():
            return "fallback", alternative
    return "missing", None


def _check_path_field(
    warnings: list[Finding],
    wiki_root: Path,
    source_rel: str,
    field: str,
    value: Any,
    root_fallback: bool,
) -> None:
    if not isinstance(value, str):
        return
    kind, _ = _resolve_path(wiki_root, source_rel, value, field=True, root_fallback=root_fallback)
    if kind == "missing":
        _emit(
            warnings,
            source_rel,
            None,
            "warning",
            "W116",
            f"{field} {value!r} does not resolve to a file in the bundle",
        )
    elif kind == "fallback":
        _emit(
            warnings,
            source_rel,
            None,
            "warning",
            "W119",
            f"{field} {value!r} resolves only from the bundle root; write it as /{value}",
        )


def _check_window(
    warnings: list[Finding],
    source_rel: str,
    field: str,
    window: Any,
    adapter: OKFAdapter,
) -> None:
    if (
        not isinstance(window, Mapping)
        or blank(window.get("from"))
        or blank(window.get("to"))
    ):
        _emit(
            warnings,
            source_rel,
            None,
            "warning",
            "W101",
            f"{field} is a {{ from, to }} mapping of timestamps",
        )
        return
    for key in ("from", "to"):
        if adapter.parse_utc_timestamp(window.get(key)) is None:
            _emit(
                warnings,
                source_rel,
                None,
                "warning",
                "W101",
                f"{field}.{key} is not a valid timestamp",
            )


def _computation_fences(body: str) -> int:
    """Count fenced code blocks inside the Computation section."""

    level: int | None = None
    count = 0
    fence: str | None = None
    for line in body.splitlines():
        stripped = line.lstrip()
        if fence is not None:
            if stripped.startswith(fence):
                fence = None
            continue
        if stripped.startswith(("```", "~~~")):
            fence = stripped[:3]
            if level is not None:
                count += 1
            continue
        match = _ATX_RE.match(line)
        if match:
            depth = len(match.group(1))
            if level is not None and depth <= level:
                break
            if level is None and match.group(2).strip().lower() == "computation":
                level = depth
    return count


def _check_computation(
    warnings: list[Finding],
    info: list[Finding],
    rel_posix: str,
    fm: Mapping[str, Any],
    body: str,
    adapter: OKFAdapter,
    wiki_root: Path,
    root_fallback: bool,
) -> None:
    if blank(fm.get("runtime")):
        _emit(
            warnings,
            rel_posix,
            None,
            "warning",
            "W111",
            "An Attested Computation needs runtime",
        )
    fences = _computation_fences(body)
    computation = fm.get("computation")
    if not blank(computation):
        _check_path_field(
            warnings, wiki_root, rel_posix, "computation", computation, root_fallback
        )
        if fences:
            _emit(
                warnings,
                rel_posix,
                None,
                "warning",
                "W112",
                "Do not also put a fenced block in the Computation section",
            )
    elif fences == 0:
        _emit(
            warnings,
            rel_posix,
            None,
            "warning",
            "W112",
            "No computation field and no fenced block in a Computation section",
        )
    elif fences > 1:
        _emit(
            warnings,
            rel_posix,
            None,
            "warning",
            "W126",
            "Put exactly one fenced block in the Computation section",
        )

    for index, entry in enumerate(as_list(fm.get("parameters"))):
        if (
            not isinstance(entry, Mapping)
            or blank(entry.get("name"))
            or blank(entry.get("type"))
        ):
            _emit(
                warnings,
                rel_posix,
                None,
                "warning",
                "W113",
                f"parameters[{index}] needs name and type",
            )

    for key in ("executor", "attester"):
        value = fm.get(key)
        if blank(value):
            continue
        if not isinstance(value, Mapping) or blank(value.get("resource")):
            _emit(
                warnings,
                rel_posix,
                None,
                "warning",
                "W114",
                f"{key} is a mapping with a resource field",
            )
            continue
        if key == "executor" and not isinstance(value.get("receipt"), list):
            _emit(
                warnings,
                rel_posix,
                None,
                "warning",
                "W114",
                "executor.receipt lists the fields that a run returns",
            )
        _check_path_field(
            warnings,
            wiki_root,
            rel_posix,
            f"{key}.resource",
            value.get("resource"),
            root_fallback,
        )

    if blank(fm.get("attester")):
        _emit(
            info,
            rel_posix,
            None,
            "info",
            "I205",
            "Without an attester, consumers cannot show values as attested",
        )


def _prose_lines(body: str) -> list[str]:
    """Return body lines with fenced/indented code blocks removed."""

    prose: list[str] = []
    fence_char: str | None = None
    for line in body.split("\n"):
        stripped = line.lstrip()
        if fence_char is not None:
            if stripped.startswith(fence_char * 3):
                fence_char = None
            continue
        if line.startswith(("    ", "\t")):
            continue
        if stripped.startswith("```"):
            fence_char = "`"
            continue
        if stripped.startswith("~~~"):
            fence_char = "~"
            continue
        prose.append(_INLINE_CODE_RE.sub("", line))
    return prose


def lint_wiki_bundle(
    wiki_dir: Path, now_utc: datetime | None = None, fix: bool = False
) -> dict[str, Any]:
    """Lint an OKF v0.3 bundle on disk without touching SQLite or ONNX."""

    wiki_dir = Path(wiki_dir)
    adapter: OKFAdapter
    adapter, declared_ver, _version_warn = read_bundle_adapter(wiki_dir)

    if now_utc is not None and now_utc.tzinfo is None:
        raise ValueError("now_utc must be a timezone-aware datetime")
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)

    parsed_version = _version_tuple(declared_ver)
    root_fallback = declared_ver is None or (
        parsed_version is not None and parsed_version <= (0, 2)
    )

    errors: list[Finding] = []
    warnings: list[Finding] = []
    info: list[Finding] = []
    fixed_files: list[str] = []

    wiki_root = wiki_dir.resolve()

    if not (wiki_dir / "index.md").is_file():
        _emit(warnings, "index.md", None, "warning", "W125", "Missing root index.md")

    for path in sorted(wiki_dir.rglob("*.md")):
        rel_posix = path.relative_to(wiki_dir).as_posix()
        if any(part.startswith(".") for part in PurePosixPath(rel_posix).parts):
            continue
        if not path.is_file():
            continue
        try:
            resolved_path = path.resolve()
        except OSError:
            continue
        if not resolved_path.is_relative_to(wiki_root):
            continue

        try:
            raw_text = _raw_text(path)
        except OSError as exc:
            _emit(errors, rel_posix, 1, "error", "E002", str(exc))
            continue
        is_root_index = path.name == "index.md" and path.parent == wiki_dir

        if path.name == "index.md" and not is_root_index:
            if _starts_with_frontmatter(raw_text):
                _emit(
                    errors,
                    rel_posix,
                    1,
                    "error",
                    "E004",
                    "Subdirectory index.md must not declare frontmatter",
                )
            continue

        if is_root_index:
            _lint_root_index(
                path,
                rel_posix,
                fix,
                wiki_root,
                root_fallback,
                errors,
                warnings,
                fixed_files,
            )
            continue

        if path.name == "log.md":
            _lint_log(rel_posix, raw_text, errors, warnings)
            continue

        _lint_regular(
            path,
            rel_posix,
            adapter,
            now,
            fix,
            wiki_root,
            root_fallback,
            errors,
            warnings,
            info,
            fixed_files,
        )

    return {
        "errors": errors,
        "warnings": warnings,
        "info": info,
        "counts": {
            "error": len(errors),
            "warning": len(warnings),
            "info": len(info),
        },
        "fixed_files": fixed_files,
    }


def _lint_root_index(
    path: Path,
    rel_posix: str,
    fix: bool,
    wiki_root: Path,
    root_fallback: bool,
    errors: list[Finding],
    warnings: list[Finding],
    fixed_files: list[str],
) -> None:
    try:
        doc = read_markdown(path)
    except YAMLFormatError as exc:
        if "duplicate" in str(exc).lower():
            _emit(errors, rel_posix, 1, "error", "E007", str(exc))
        else:
            _emit(errors, rel_posix, 1, "error", "E002", str(exc))
        return
    except (UnicodeDecodeError, OSError) as exc:
        _emit(errors, rel_posix, 1, "error", "E002", str(exc))
        return

    if not doc.has_frontmatter:
        _emit(warnings, rel_posix, None, "warning", "W125", "Root index.md has no frontmatter")
        return

    ver = doc.frontmatter.get("okf_version")
    if blank(ver):
        _emit(warnings, rel_posix, None, "warning", "W125", "Root index.md has no okf_version")
    elif not isinstance(ver, str):
        if fix:
            doc.frontmatter["okf_version"] = quote_str(str(ver))
            atomic_write_text(path, render_markdown(doc.frontmatter, doc.body))
            fixed_files.append(rel_posix)
        else:
            _emit(warnings, rel_posix, None, "warning", "W117", "okf_version must be a string")

    license_value = doc.frontmatter.get("license")
    if (
        isinstance(license_value, str)
        and not _SPDX_RE.match(license_value)
        and _resolve_path(
            wiki_root, rel_posix, license_value, field=True, root_fallback=root_fallback
        )[0]
        == "missing"
    ):
        _emit(
            warnings,
            rel_posix,
            None,
            "warning",
            "W116",
            f"license {license_value!r} is not an SPDX expression or a file in the bundle",
        )


def _lint_log(
    rel_posix: str,
    raw_text: str,
    errors: list[Finding],
    warnings: list[Finding],
) -> None:
    if _starts_with_frontmatter(raw_text):
        _emit(errors, rel_posix, 1, "error", "E006", "log.md must not declare frontmatter")

    lines = raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    last_valid: str | None = None
    for line_no, line in enumerate(lines, start=1):
        match = _HEADING_RE.match(line)
        if match is None:
            continue
        heading = match.group(1).strip()
        if _DATE_RE.fullmatch(heading) is None:
            _emit(errors, rel_posix, line_no, "error", "E005", f"Invalid date heading: {heading}")
            continue
        if last_valid is not None and heading > last_valid:
            _emit(
                warnings,
                rel_posix,
                line_no,
                "warning",
                "W118",
                "Log date headings must be newest first",
            )
        last_valid = heading


def _lint_regular(
    path: Path,
    rel_posix: str,
    adapter: OKFAdapter,
    now: datetime,
    fix: bool,
    wiki_root: Path,
    root_fallback: bool,
    errors: list[Finding],
    warnings: list[Finding],
    info: list[Finding],
    fixed_files: list[str],
) -> None:
    try:
        doc = read_markdown(path)
    except YAMLFormatError as exc:
        if "duplicate" in str(exc).lower():
            _emit(errors, rel_posix, 1, "error", "E007", str(exc))
        else:
            _emit(errors, rel_posix, 1, "error", "E002", str(exc))
        return
    except (UnicodeDecodeError, OSError) as exc:
        _emit(errors, rel_posix, 1, "error", "E002", str(exc))
        return

    fm = doc.frontmatter
    dirty = False
    source_ids: set[str] = set()
    concept_type: str | None = None

    if not doc.has_frontmatter:
        _emit(warnings, rel_posix, None, "warning", "W120", "Missing frontmatter or type")
        concept = False
    else:
        type_val = fm.get("type")
        if isinstance(type_val, str) and type_val.strip():
            concept = True
            concept_type = type_val
        elif type_val is None or blank(type_val):
            _emit(warnings, rel_posix, None, "warning", "W120", "Missing frontmatter or type")
            concept = False
        else:
            concept = True
            _emit(warnings, rel_posix, None, "warning", "W117", "Field 'type' must be a string")
            if fix:
                fm["type"] = quote_str(str(type_val))
                dirty = True

    if concept:
        for field in ("title", "description", "status"):
            value = fm.get(field)
            if value is None or isinstance(value, str):
                continue
            _emit(
                warnings, rel_posix, None, "warning", "W117", f"Field {field!r} must be a string"
            )
            if fix:
                fm[field] = quote_str(str(value))
                dirty = True

        status_val = fm.get("status")
        status_str = "" if blank(status_val) else str(status_val).strip()

        tags_val = fm.get("tags")
        if not blank(tags_val) and (isinstance(tags_val, str) or not isinstance(tags_val, list)):
            _emit(warnings, rel_posix, None, "warning", "W110", "tags must be a list")

        if status_str and status_str not in _VALID_STATUSES:
            _emit(
                warnings,
                rel_posix,
                None,
                "warning",
                "W105",
                f"Unknown status: {status_str}",
            )

        superseded = fm.get("superseded_by")
        if not blank(superseded):
            if status_str != "deprecated":
                _emit(
                    warnings,
                    rel_posix,
                    None,
                    "warning",
                    "W123",
                    "superseded_by is only valid when status is deprecated",
                )
            _check_path_field(
                warnings, wiki_root, rel_posix, "superseded_by", superseded, root_fallback
            )

        generated_at: datetime | None = None
        generated = fm.get("generated")
        if not blank(generated):
            if not isinstance(generated, Mapping) or blank(generated.get("by")):
                _emit(
                    warnings,
                    rel_posix,
                    None,
                    "warning",
                    "W102",
                    "generated requires a 'by' actor",
                )
            if isinstance(generated, Mapping):
                by = generated.get("by")
                if not blank(by):
                    _check_actor(by, rel_posix, warnings)
                at = generated.get("at")
                if not blank(at):
                    parsed_at = adapter.parse_utc_timestamp(at)
                    if parsed_at is None:
                        _emit(
                            warnings,
                            rel_posix,
                            None,
                            "warning",
                            "W101",
                            "generated.at is not a valid timestamp",
                        )
                    else:
                        generated_at = parsed_at
                        if _is_date_only(at):
                            _emit(
                                warnings,
                                rel_posix,
                                None,
                                "warning",
                                "W122",
                                "generated.at should be a full timestamp",
                            )

        valid_verified: list[datetime] = []
        for item in as_list(fm.get("verified")):
            if not isinstance(item, Mapping):
                _emit(warnings, rel_posix, None, "warning", "W104", "Invalid verified entry")
                continue
            item_ok = True
            by = item.get("by")
            if blank(by):
                _emit(warnings, rel_posix, None, "warning", "W104", "verified entry missing 'by'")
                item_ok = False
            else:
                _check_actor(by, rel_posix, warnings)
            at = item.get("at")
            if blank(at):
                _emit(warnings, rel_posix, None, "warning", "W104", "verified entry missing 'at'")
                item_ok = False
            else:
                parsed_at = adapter.parse_utc_timestamp(at)
                if parsed_at is None:
                    _emit(
                        warnings,
                        rel_posix,
                        None,
                        "warning",
                        "W101",
                        "verified.at is not a valid timestamp",
                    )
                    item_ok = False
                else:
                    if _is_date_only(at):
                        _emit(
                            warnings,
                            rel_posix,
                            None,
                            "warning",
                            "W122",
                            "verified.at should be a full timestamp",
                        )
                    if item_ok:
                        valid_verified.append(parsed_at)
        if (
            generated_at is not None
            and valid_verified
            and all(moment < generated_at for moment in valid_verified)
        ):
            _emit(
                info,
                rel_posix,
                None,
                "info",
                "I204",
                "All verified timestamps predate generated.at",
            )

        shared_window = fm.get("usage_window")
        if not blank(shared_window):
            _check_window(warnings, rel_posix, "usage_window", shared_window, adapter)

        seen_ids: set[str] = set()
        for item in as_list(fm.get("sources")):
            if not isinstance(item, Mapping) or blank(item.get("resource")):
                _emit(
                    warnings,
                    rel_posix,
                    None,
                    "warning",
                    "W106",
                    "Invalid source entry: missing resource",
                )
                continue
            sid = item.get("id")
            if not blank(sid):
                sid_str = str(sid).strip()
                if sid_str in seen_ids:
                    _emit(
                        warnings,
                        rel_posix,
                        None,
                        "warning",
                        "W107",
                        f"Duplicate source id: {sid_str}",
                    )
                seen_ids.add(sid_str)
                source_ids.add(sid_str)
            author = item.get("author")
            if not blank(author):
                _check_actor(author, rel_posix, warnings)
            last_modified = item.get("last_modified")
            if (
                not blank(last_modified)
                and adapter.parse_utc_timestamp(last_modified) is None
            ):
                _emit(
                    warnings,
                    rel_posix,
                    None,
                    "warning",
                    "W101",
                    "sources.last_modified is not a valid timestamp",
                )
            entry_window = item.get("usage_window")
            if not blank(entry_window):
                _check_window(
                    warnings, rel_posix, "sources[].usage_window", entry_window, adapter
                )
            if (
                not blank(item.get("usage_count"))
                and blank(shared_window)
                and blank(entry_window)
            ):
                _emit(
                    warnings,
                    rel_posix,
                    None,
                    "warning",
                    "W109",
                    "usage_count requires usage_window",
                )
            resource = item.get("resource")
            if isinstance(resource, str) and not re.search(r"\s", resource):
                _check_path_field(
                    warnings,
                    wiki_root,
                    rel_posix,
                    "sources[].resource",
                    resource,
                    root_fallback,
                )

        stale_after = fm.get("stale_after")
        if not blank(stale_after):
            moment = adapter.parse_utc_timestamp(stale_after)
            if moment is None:
                _emit(
                    warnings,
                    rel_posix,
                    None,
                    "warning",
                    "W101",
                    "stale_after is not a valid timestamp",
                )
            elif now >= moment:
                _emit(info, rel_posix, None, "info", "I201", "stale_after has passed")

        resource = fm.get("resource")
        if not blank(resource):
            _check_path_field(
                warnings, wiki_root, rel_posix, "resource", resource, root_fallback
            )

        if concept_type == "Attested Computation":
            _check_computation(
                warnings,
                info,
                rel_posix,
                fm,
                doc.body,
                adapter,
                wiki_root,
                root_fallback,
            )

        for key in fm:
            if not isinstance(key, str):
                continue
            if key in KNOWN_KEYS or key.startswith("x-"):
                continue
            _emit(info, rel_posix, None, "info", "I203", f"Unknown frontmatter key: {key}")

        if dirty and fix:
            atomic_write_text(path, render_markdown(fm, doc.body))
            fixed_files.append(rel_posix)

    # Body prose checks apply regardless of concept typing.
    reported_footnotes: set[str] = set()
    for line in _prose_lines(doc.body):
        for match in _FOOTNOTE_RE.finditer(line):
            label = match.group(1).strip()
            if not label or label in source_ids or label in reported_footnotes:
                continue
            reported_footnotes.add(label)
            _emit(
                warnings,
                rel_posix,
                None,
                "warning",
                "W108",
                f"Footnote {label!r} has no matching source id",
            )

    for target in adapter.extract_body_links(doc.body):
        if target.startswith("#"):
            continue
        kind, _ = _resolve_path(
            wiki_root, rel_posix, target, field=False, root_fallback=root_fallback
        )
        if kind == "missing":
            _emit(
                warnings,
                rel_posix,
                None,
                "warning",
                "W115",
                f"Body link target not found: {target}",
            )


def _check_actor(value: Any, rel_posix: str, warnings: list[Finding]) -> None:
    if isinstance(value, str) and ACTOR_RE.match(value.strip()) is not None:
        return
    _emit(warnings, rel_posix, None, "warning", "W103", f"Invalid actor: {value!r}")


class VaultLinter:
    """Run the file-level linter and add SQLite-backed `okf-grid` checks."""

    def __init__(
        self,
        config: VaultConfig,
        store: IndexStore,
        lock: VaultLock,
        sync: SyncScheduler,
    ) -> None:
        self.config = config
        self.store = store
        self.lock = lock
        self.sync = sync

    def run(
        self,
        now_utc: datetime | None = None,
        run_external: bool = False,
        fix: bool = False,
    ) -> dict[str, Any]:
        if fix:
            with self.lock:
                base = lint_wiki_bundle(self.config.wiki_dir, now_utc=now_utc, fix=True)
                if base["fixed_files"]:
                    marker = self.config.dirty_marker_path
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
                    self.sync.invalidate_ttl()
        else:
            base = lint_wiki_bundle(self.config.wiki_dir, now_utc=now_utc, fix=False)

        self.sync.ensure_synced()

        errors: list[Finding] = list(base["errors"])
        warnings: list[Finding] = list(base["warnings"])
        info: list[Finding] = list(base["info"])

        conn = self.store.connect()
        try:
            for row in self.store.list_sync_errors(conn):
                _emit(
                    errors,
                    str(row["rel_path"]),
                    None,
                    "error",
                    "sync_error",
                    f"{row['error_kind']}: {row['error_msg']}",
                )

            manifest_path = self.config.raw_dir / "manifest.json"
            if manifest_path.is_file():
                raw_root = self.config.raw_dir.resolve()
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    manifest = None
                if isinstance(manifest, dict):
                    files = manifest.get("files")
                    if isinstance(files, dict):
                        for rel_path, meta in files.items():
                            expected = (
                                meta.get("sha256") if isinstance(meta, dict) else None
                            )
                            try:
                                candidate = (self.config.raw_dir / rel_path).resolve()
                                inside = candidate.is_relative_to(raw_root)
                            except (OSError, ValueError):
                                inside = False
                                candidate = self.config.raw_dir
                            drifted = (not inside) or (not candidate.is_file())
                            if not drifted:
                                try:
                                    drifted = file_sha256(candidate) != expected
                                except OSError:
                                    drifted = True
                            if drifted:
                                _emit(
                                    warnings,
                                    str(rel_path),
                                    None,
                                    "warning",
                                    "raw_sha256_drift",
                                    "Raw file SHA-256 differs from manifest",
                                )

            for row in conn.execute(
                "SELECT pages.rel_path AS rel_path, links.dst_target AS dst_target "
                "FROM links JOIN pages ON pages.id = links.src_page_id "
                "WHERE links.dst_target LIKE 'repo:%'"
            ):
                target = str(row["dst_target"])
                repo_name, _, subpath = target[len("repo:") :].partition("/")
                root = self.config.repo_roots.get(repo_name)
                if root is None:
                    continue
                resolved_root = root.resolve()
                inside = False
                exists = False
                try:
                    candidate = (resolved_root / subpath).resolve()
                    inside = candidate.is_relative_to(resolved_root)
                    exists = candidate.exists()
                except (OSError, ValueError):
                    inside = False
                if not inside or not exists:
                    _emit(
                        warnings,
                        str(row["rel_path"]),
                        None,
                        "warning",
                        "repo_source_missing",
                        f"Repository source not found: {target}",
                    )

            linked = {str(row[0]) for row in conn.execute("SELECT dst_target FROM links")}
            for row in conn.execute(
                "SELECT rel_path FROM pages WHERE status != 'deprecated'"
            ):
                rel_path = str(row["rel_path"])
                if f"wiki:{rel_path}" not in linked:
                    _emit(
                        info,
                        rel_path,
                        None,
                        "info",
                        "orphan_pages",
                        "Page has no inbound links",
                    )
        finally:
            conn.close()

        external: dict[str, Any] | None = None
        if run_external and self.config.external_validator_cmd:
            command = self.config.external_validator_cmd
            if any("{wiki_dir}" in part for part in command):
                argv = [part.replace("{wiki_dir}", str(self.config.wiki_dir)) for part in command]
            else:
                argv = [*command, str(self.config.wiki_dir)]
            proc = subprocess.run(
                argv, shell=False, capture_output=True, text=True, check=False
            )
            external = {
                "cmd": argv,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }

        return {
            "errors": errors,
            "warnings": warnings,
            "info": info,
            "counts": {
                "error": len(errors),
                "warning": len(warnings),
                "info": len(info),
            },
            "external": external,
            "fixed_files": base["fixed_files"],
        }

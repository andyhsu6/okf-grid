"""OKF write gate: OCC, schema gates, and a three-store atomic commit."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from typing import Any, Literal

from ruamel.yaml.comments import CommentedMap

from okf_grid.config import VaultConfig
from okf_grid.embeddings import EmbeddingAdapter
from okf_grid.lock import VaultLock
from okf_grid.okf_adapters import (
    ACTOR_RE,
    OKFAdapter,
    as_list,
    blank,
    prepend_log_entry,
    read_bundle_adapter,
)
from okf_grid.schema_registry import SchemaGateError, SchemaRegistry, normalize_alias
from okf_grid.store import IndexStore, PageRecord
from okf_grid.sync import SyncScheduler
from okf_grid.tokenizer import ThreadSafeTokenizer
from okf_grid.yaml_io import (
    YAMLFormatError,
    atomic_write_text,
    file_sha256,
    quote_str,
    read_markdown,
    render_markdown,
)

__all__ = ["UpsertRequest", "WriteGate"]

_VALID_MODES: tuple[str, ...] = ("patch", "replace")
_VALID_STATUSES: tuple[str, ...] = ("draft", "stable", "deprecated")
_LENGTH_DROP_MIN = 200
_LENGTH_DROP_RATIO = 0.5


@dataclass
class UpsertRequest:
    """A single-page write request consumed by :class:`WriteGate`."""

    rel_path: str
    mode: Literal["patch", "replace"] = "patch"
    expected_sha256: str | None = None
    card_type: str | None = None
    title: str | None = None
    description: str | None = None
    project: str | None = None
    status: str | None = None
    superseded_by: str | None = None
    stale_after: str | None = None
    sources: list[dict[str, Any]] | None = None
    tags: list[str] | None = None
    x_kb_id: str | None = None
    x_kb_aliases: list[str] | None = None
    x_kb_ref: str | None = None
    attrs: dict[str, Any] | None = None
    body: str | None = None
    actor: str = "okf-grid/0.1.0"
    verified: list[dict[str, Any]] | None = None
    force: bool = False


def _reject(error_code: str, message: str, **extra: Any) -> dict[str, Any]:
    """Build a rejection envelope."""

    return {"ok": False, "error_code": error_code, "message": message, **extra}


class WriteGate:
    """Validated single-page writer with an OCC + schema + alias/source gate."""

    def __init__(
        self,
        config: VaultConfig,
        store: IndexStore,
        lock: VaultLock,
        registry: SchemaRegistry,
        sync: SyncScheduler,
        tokenizer: ThreadSafeTokenizer,
        embeddings: EmbeddingAdapter,
    ) -> None:
        self.config = config
        self.store = store
        self.lock = lock
        self.registry = registry
        self.sync = sync
        self.tokenizer = tokenizer
        self.embeddings = embeddings

    def upsert_page(self, req: UpsertRequest) -> dict[str, Any]:
        """Validate, prepare outside the lock, then commit Markdown + SQLite + log."""

        adapter, _declared, version_warn = read_bundle_adapter(self.config.wiki_dir)
        warnings: list[str] = []
        if version_warn:
            warnings.append(version_warn)

        # Phase 1.1 -- path validation.
        rel_path, error = self._validate_rel_path(req.rel_path, adapter)
        if error is not None:
            return error
        assert rel_path is not None
        rel_posix = rel_path
        target_path = self.config.wiki_dir / rel_posix

        # Phase 1.2 -- mode & actor.
        if req.mode not in _VALID_MODES:
            return _reject("invalid_mode", f"mode must be one of {_VALID_MODES}, got {req.mode!r}")
        if not isinstance(req.actor, str) or ACTOR_RE.match(req.actor) is None:
            return _reject("invalid_actor", f"actor {req.actor!r} does not match ACTOR_RE")
        if req.tags is not None and not isinstance(req.tags, list):
            return _reject("invalid_field", "tags must be a list of strings")
        if req.x_kb_aliases is not None and not isinstance(req.x_kb_aliases, list):
            return _reject("invalid_field", "x_kb_aliases must be a list of strings")

        # Phase 1.3 -- verified entries may never impersonate a human.
        verified_entries, error = self._validate_verified(req.verified, adapter)
        if error is not None:
            return error

        # Phase 1.4 -- read existing document & pre-lock OCC.
        existing_doc = None
        if target_path.is_file():
            try:
                existing_doc = read_markdown(target_path)
            except (YAMLFormatError, UnicodeDecodeError, OSError) as exc:
                return _reject(
                    "invalid_existing_yaml",
                    f"cannot parse existing frontmatter at {rel_posix}: {exc}",
                )
            if req.expected_sha256 is None or req.expected_sha256 != existing_doc.sha256:
                return _reject(
                    "conflict",
                    f"stale write to {rel_posix}: expected_sha256 does not match on-disk file",
                    current_sha256=existing_doc.sha256,
                )
        elif req.expected_sha256 is not None:
            return _reject(
                "conflict",
                f"expected_sha256 supplied but {rel_posix} does not exist",
                current_sha256=None,
            )

        existing_fm: CommentedMap = (
            existing_doc.frontmatter if existing_doc is not None else CommentedMap()
        )
        fm = existing_fm
        mode = req.mode

        # Phase 1.5a -- card type.
        if req.card_type is not None and not blank(req.card_type):
            card_type = str(req.card_type).strip()
        else:
            existing_type = existing_fm.get("type")
            card_type = str(existing_type).strip() if isinstance(existing_type, str) else ""
        if not card_type:
            return _reject("missing_type", f"{rel_posix} has no resolvable card type")

        # Phase 1.5b -- project derivation.
        existing_project = existing_fm.get("x-kb-project")
        if req.project is not None and not blank(req.project):
            project = str(req.project).strip()
        elif not blank(existing_project):
            project = str(existing_project).strip()
        elif "/" in rel_posix:
            project = rel_posix.split("/")[0]
        else:
            project = "_default"

        # Phase 1.5c -- page id derivation.
        existing_id = existing_fm.get("x-kb-id")
        if req.x_kb_id is not None and not blank(req.x_kb_id):
            page_id = str(req.x_kb_id).strip()
        elif not blank(existing_id):
            page_id = str(existing_id).strip()
        else:
            page_id = f"{project}-{card_type}-{PurePosixPath(rel_posix).stem}"

        # Phase 1.5d -- title & description.
        title_candidate = (
            req.title
            if req.title is not None
            else (existing_fm.get("title") if mode == "patch" else None)
        )
        title = (
            title_candidate
            if isinstance(title_candidate, str) and title_candidate.strip()
            else PurePosixPath(rel_posix).stem
        )
        if req.description is not None:
            description: Any = req.description
        elif mode == "patch":
            description = existing_fm.get("description")
        else:
            description = None

        # Phase 1.5e -- status.
        existing_status = existing_fm.get("status")
        if req.status is not None and not blank(req.status):
            status = str(req.status).strip()
        elif mode == "patch" and not blank(existing_status):
            status = str(existing_status).strip()
        else:
            status = "draft"
        if status not in _VALID_STATUSES:
            return _reject(
                "invalid_status",
                f"status must be one of {_VALID_STATUSES}, got {status!r}",
            )

        # Phase 1.5f -- superseded_by rules (never emit OKF W123).
        existing_superseded = existing_fm.get("superseded_by")
        if req.superseded_by is not None and status != "deprecated":
            return _reject(
                "invalid_superseded_by",
                "superseded_by is only permitted when status is 'deprecated'",
            )
        superseded_by: str | None = None
        if status != "deprecated":
            fm.pop("superseded_by", None)
        else:
            if req.superseded_by is not None:
                superseded_by = str(req.superseded_by).strip()
            elif mode == "patch" and not blank(existing_superseded):
                superseded_by = str(existing_superseded).strip()
            if superseded_by:
                if not superseded_by.startswith("/"):
                    return _reject(
                        "invalid_superseded_by",
                        f"superseded_by must be an absolute wiki path, got {superseded_by!r}",
                    )
                normalized, warn = adapter.normalize_target(
                    rel_posix, superseded_by, self.config.wiki_dir
                )
                if warn is not None or not normalized.startswith("wiki:"):
                    return _reject(
                        "invalid_superseded_by",
                        warn or f"superseded_by escapes the wiki bundle: {superseded_by!r}",
                    )
                fm["superseded_by"] = superseded_by
            else:
                fm.pop("superseded_by", None)

        # Phase 1.5g -- stale_after.
        if req.stale_after is not None:
            stale_dt = adapter.parse_utc_timestamp(req.stale_after)
            if stale_dt is None:
                return _reject(
                    "invalid_timestamp",
                    f"stale_after is not a valid OKF timestamp: {req.stale_after!r}",
                )
            fm["stale_after"] = quote_str(adapter.format_utc_timestamp(stale_dt))
        elif mode == "replace":
            fm.pop("stale_after", None)

        # Phase 1.5h -- tags.
        if req.tags is not None:
            tags = [str(tag).strip() for tag in req.tags if not blank(tag)]
        elif mode == "patch":
            tags = [str(tag).strip() for tag in as_list(existing_fm.get("tags")) if not blank(tag)]
        else:
            tags = []
        if req.tags is not None or mode == "replace":
            if tags:
                fm["tags"] = list(tags)
            else:
                fm.pop("tags", None)

        # Phase 1.5i -- dual-track sources gate.
        if req.sources is not None:
            sources = list(req.sources)
        elif mode == "patch":
            sources = as_list(existing_fm.get("sources"))
        else:
            sources = []
        source_targets: list[str] = []
        for entry in sources:
            if not isinstance(entry, Mapping):
                return _reject("invalid_source", f"source entries must be mappings, got {entry!r}")
            resource = entry.get("resource")
            if not isinstance(resource, str) or not resource.strip():
                return _reject("invalid_source", f"source entry has no resource string: {entry!r}")
            normalized, warn = adapter.normalize_target(
                rel_posix, resource, self.config.wiki_dir
            )
            if warn is not None:
                return _reject("invalid_source", warn)
            source_targets.append(normalized)
        if status == "stable":
            if not sources:
                return _reject(
                    "missing_sources", f"status 'stable' requires at least one source for {rel_posix}"
                )
            for normalized in source_targets:
                if not normalized.startswith("raw:"):
                    continue
                sub_path = normalized.removeprefix("raw:")
                if not (self.config.raw_dir / sub_path).is_file():
                    return _reject(
                        "missing_raw_source",
                        f"stable source raw:{sub_path} does not exist under {self.config.raw_dir}",
                    )
        if req.sources is not None or mode == "replace":
            if sources:
                fm["sources"] = [dict(entry) for entry in sources]
            else:
                fm.pop("sources", None)

        # Phase 1.5j -- x-kb-aliases & x-kb-ref.
        if req.x_kb_aliases is not None:
            alias_raw = [str(item).strip() for item in req.x_kb_aliases if not blank(item)]
        elif mode == "patch":
            alias_raw = [
                str(item).strip() for item in as_list(existing_fm.get("x-kb-aliases")) if not blank(item)
            ]
        else:
            alias_raw = []
        if req.x_kb_aliases is not None or mode == "replace":
            if alias_raw:
                fm["x-kb-aliases"] = list(alias_raw)
            else:
                fm.pop("x-kb-aliases", None)

        existing_ref = existing_fm.get("x-kb-ref")
        if req.x_kb_ref is not None and not blank(req.x_kb_ref):
            x_kb_ref: str | None = str(req.x_kb_ref).strip()
        elif mode == "patch" and not blank(existing_ref):
            x_kb_ref = str(existing_ref).strip()
        else:
            x_kb_ref = None
        if x_kb_ref is not None:
            if not x_kb_ref.startswith("/"):
                return _reject(
                    "invalid_ref",
                    f"x-kb-ref must be an absolute wiki path, got {x_kb_ref!r}",
                )
            normalized_ref, ref_warn = adapter.normalize_target(
                rel_posix, x_kb_ref, self.config.wiki_dir
            )
            if ref_warn is not None or not normalized_ref.startswith("wiki:"):
                return _reject("invalid_ref", ref_warn or f"x-kb-ref escapes the bundle: {x_kb_ref!r}")
        if req.x_kb_ref is not None or mode == "replace":
            if x_kb_ref:
                fm["x-kb-ref"] = x_kb_ref
            else:
                fm.pop("x-kb-ref", None)

        # Phase 1.5k -- canonical/domain schema validation & nullable fill.
        existing_attrs = (
            dict(existing_fm.get("x-kb-attrs"))
            if isinstance(existing_fm.get("x-kb-attrs"), Mapping)
            else {}
        )
        if mode == "patch":
            merged_attrs = dict(existing_attrs)
            if req.attrs is not None:
                merged_attrs.update(req.attrs)
        else:
            merged_attrs = dict(req.attrs) if req.attrs is not None else {}
        try:
            filled_attrs, schema_warnings = self.registry.validate_and_fill_attrs(
                project, card_type, merged_attrs
            )
        except SchemaGateError as exc:
            return _reject(
                "schema_error",
                str(exc),
                missing_fields=exc.missing_fields,
                errors=exc.errors,
            )
        warnings.extend(schema_warnings)
        if filled_attrs:
            fm["x-kb-attrs"] = filled_attrs
        else:
            fm.pop("x-kb-attrs", None)

        # Phase 1.5l -- body & length_drop guard.
        new_body = (
            req.body
            if req.body is not None
            else (existing_doc.body if (existing_doc is not None and mode == "patch") else "")
        )
        if existing_doc is not None and not req.force:
            old_len = len(existing_doc.body)
            new_len = len(new_body)
            if old_len >= _LENGTH_DROP_MIN and new_len < old_len * _LENGTH_DROP_RATIO:
                was_human = adapter.compute_trust_tier(existing_doc.frontmatter) == "human-reviewed"
                return _reject(
                    "length_drop",
                    (
                        f"{rel_posix} body would shrink from {old_len} to {new_len} characters; "
                        "pass force=True to confirm"
                    ),
                    old_length=old_len,
                    new_length=new_len,
                    was_human_reviewed=was_human,
                )

        # Phase 1.5m -- monotonic generated.at & verified merge.
        verified_times: list[datetime] = []
        for item in as_list(existing_fm.get("verified")):
            raw_at = item.get("at") if isinstance(item, Mapping) else item
            parsed = adapter.parse_utc_timestamp(raw_at)
            if parsed is not None:
                verified_times.append(parsed)
        now_sec = datetime.now(UTC).replace(microsecond=0)
        if verified_times:
            gen_dt = max(now_sec, max(verified_times).replace(microsecond=0) + timedelta(seconds=1))
        else:
            gen_dt = now_sec
        generated = CommentedMap()
        generated["by"] = req.actor
        generated["at"] = quote_str(adapter.format_utc_timestamp(gen_dt))
        fm["generated"] = generated

        if verified_entries:
            existing_verified = list(as_list(existing_fm.get("verified")))
            for entry in verified_entries:
                stamped = CommentedMap()
                stamped["by"] = entry["by"]
                stamped["at"] = quote_str(adapter.format_utc_timestamp(entry["at"]))
                existing_verified.append(stamped)
            fm["verified"] = existing_verified
        fm["type"] = card_type
        fm["x-kb-project"] = project
        fm["x-kb-id"] = page_id
        fm["title"] = title
        if description is not None:
            fm["description"] = description
        else:
            fm.pop("description", None)
        fm["status"] = status

        # Phase 1.5n -- aliases, links, FTS tokens, and the ONNX embedding (all lock-free).
        alias_sources: list[tuple[str, str]] = [(raw, "x-kb-aliases") for raw in alias_raw]
        alias_sources.extend(self.registry.extract_schema_aliases(project, card_type, filled_attrs))
        alias_entries: list[tuple[str, str]] = []
        raw_aliases: list[str] = []
        seen_norms: set[str] = set()
        for alias_value, source_field in alias_sources:
            norm = normalize_alias(alias_value)
            if not norm or norm in seen_norms:
                continue
            seen_norms.add(norm)
            alias_entries.append((norm, source_field))
            raw_aliases.append(alias_value)
        if status == "deprecated":
            alias_entries = []

        links: list[tuple[str, str]] = []
        seen_links: set[tuple[str, str]] = set()

        def add_link(raw_target: str, kind: str) -> None:
            norm_target, _warning = adapter.normalize_target(
                rel_posix, raw_target, self.config.wiki_dir
            )
            key = (norm_target, kind)
            if key in seen_links:
                return
            seen_links.add(key)
            links.append(key)

        for body_target in adapter.extract_body_links(new_body):
            add_link(body_target, "body_link")
        if x_kb_ref is not None:
            add_link(x_kb_ref, "x_kb_ref")
        if superseded_by is not None:
            add_link(superseded_by, "superseded_by")
        for source in sources:
            resource = source.get("resource")
            if isinstance(resource, str) and resource.strip():
                add_link(resource, "source")

        fts_tokens = (
            self.tokenizer.tokenize_for_fts(title),
            self.tokenizer.tokenize_for_fts(" ".join(raw_aliases)),
            self.tokenizer.tokenize_for_fts(new_body),
        )
        embedding = None
        if self.embeddings.enabled and self.store.vector_backend.enabled:
            embed_text = (
                f"{title}\n{' '.join(raw_aliases)}\n{description or ''}\n{new_body[:1000]}"
            )
            vectors = self.embeddings.encode([embed_text])
            if len(vectors):
                embedding = vectors[0]

        trust_tier = adapter.compute_trust_tier(fm)
        rendered_md = render_markdown(fm, new_body)

        # Phase 2 -- locked commit.
        index_dirty = False
        with self.lock:
            disk_sha: str | None = file_sha256(target_path) if target_path.is_file() else None
            if disk_sha != req.expected_sha256:
                return _reject(
                    "conflict",
                    f"stale write to {rel_posix}: on-disk file changed before commit",
                    current_sha256=disk_sha,
                )

            conn = self.store.connect()
            try:
                id_row = conn.execute(
                    "SELECT rel_path FROM pages WHERE id = ?", (page_id,)
                ).fetchone()
                if id_row is not None and str(id_row[0]) != rel_posix:
                    return _reject(
                        "id_conflict",
                        f"x-kb-id {page_id!r} is already owned by {id_row[0]!r}",
                        conflicting_rel_path=str(id_row[0]),
                    )

                db_row = conn.execute(
                    "SELECT id FROM pages WHERE rel_path = ?", (rel_posix,)
                ).fetchone()
                existing_db_id = str(db_row[0]) if db_row is not None else None

                if status != "deprecated":
                    allowed = {page_id, existing_db_id}
                    conflicts = self.store.find_alias_conflicts(
                        conn,
                        project,
                        [entry[0] for entry in alias_entries],
                        exclude_page_id=existing_db_id if existing_db_id is not None else page_id,
                    )
                    conflicts = [(alias, pid) for alias, pid in conflicts if pid not in allowed]
                    if conflicts:
                        return _reject(
                            "alias_conflict",
                            f"aliases already in use within project {project!r}",
                            conflicts=[
                                {"alias_norm": alias, "page_id": pid}
                                for alias, pid in conflicts
                            ],
                        )

                new_sha256 = atomic_write_text(target_path, rendered_md)
                try:
                    stat = target_path.stat()
                    stale_raw = fm.get("stale_after")
                    if blank(stale_raw):
                        stale_after: str | None = None
                    else:
                        stale_parsed = adapter.parse_utc_timestamp(stale_raw)
                        stale_after = (
                            adapter.format_utc_timestamp(stale_parsed)
                            if stale_parsed is not None
                            else str(stale_raw)
                        )
                    record = PageRecord(
                        id=page_id,
                        rel_path=rel_posix,
                        sha256=new_sha256,
                        mtime_ns=int(stat.st_mtime_ns),
                        size_bytes=int(stat.st_size),
                        type=card_type,
                        title=title,
                        description=None if blank(description) else str(description),
                        project=project,
                        status=status,
                        superseded_by=superseded_by,
                        trust_tier=trust_tier,
                        generated_at=adapter.format_utc_timestamp(gen_dt),
                        stale_after=stale_after,
                        tags=list(tags),
                        aliases=list(raw_aliases),
                        attrs=dict(filled_attrs),
                        body=new_body,
                    )
                    conn.execute("BEGIN IMMEDIATE")
                    self.store.upsert_page_record(
                        conn, record, alias_entries, links, fts_tokens, embedding
                    )
                    self.store.clear_sync_error(conn, rel_posix)
                    self.store.increment_aliases_version(conn)
                    conn.commit()
                    self.tokenizer.add_words(raw_aliases)
                except Exception as exc:  # noqa: BLE001 - markdown must survive any index failure
                    with contextlib.suppress(Exception):
                        if conn.in_transaction:
                            conn.rollback()
                    index_dirty = True
                    warnings.append(
                        "SQLite index update failed (markdown preserved; dirty marker "
                        f"touched): {exc}"
                    )
                    self._touch_dirty_marker()
                    self.sync.invalidate_ttl()
            finally:
                conn.close()

            action = "create" if existing_doc is None else "update"
            try:
                prepend_log_entry(
                    self.config.wiki_dir,
                    f"{action} `{rel_posix}` (`{page_id}`) by `{req.actor}`",
                    now_utc=gen_dt,
                )
            except Exception as exc:  # noqa: BLE001 - the write already committed
                warnings.append(f"Failed to append wiki/log.md: {exc}")

        return {
            "ok": True,
            "rel_path": rel_posix,
            "id": page_id,
            "sha256": new_sha256,
            "trust_tier": trust_tier,
            "index_dirty": index_dirty,
            "warnings": warnings,
        }

    def _validate_rel_path(
        self, raw_path: str, adapter: OKFAdapter
    ) -> tuple[str | None, dict[str, Any] | None]:
        """Validate ``raw_path`` and return the normalized POSIX path."""

        if not isinstance(raw_path, str):
            return None, _reject("invalid_path", "rel_path must be a string")
        stripped = raw_path.lstrip("/")
        if not stripped:
            return None, _reject("invalid_path", "rel_path must not be empty")
        if "\\" in stripped:
            return None, _reject("invalid_path", f"rel_path must not contain backslashes: {raw_path!r}")
        raw_segments = stripped.split("/")
        if "." in raw_segments or ".." in raw_segments:
            return None, _reject("invalid_path", f"rel_path must not contain '.' or '..' segments: {raw_path!r}")
        rel_posix = PurePosixPath(stripped).as_posix()
        if not rel_posix or rel_posix == ".":
            return None, _reject("invalid_path", "rel_path must not be empty")
        if PurePosixPath(rel_posix).suffix.lower() != ".md":
            return None, _reject("invalid_path", f"rel_path must end with .md: {raw_path!r}")
        if adapter.is_reserved_or_hidden(rel_posix):
            return None, _reject(
                "invalid_path", f"rel_path is reserved or hidden: {raw_path!r}"
            )
        wiki_root = self.config.wiki_dir.resolve()
        try:
            resolved = (self.config.wiki_dir / rel_posix).resolve()
        except (OSError, ValueError) as exc:
            return None, _reject("invalid_path", f"rel_path cannot be resolved: {exc}")
        if not resolved.is_relative_to(wiki_root):
            return None, _reject("invalid_path", f"rel_path escapes the wiki bundle: {raw_path!r}")
        return rel_posix, None

    def _validate_verified(
        self, entries: list[dict[str, Any]] | None, adapter: OKFAdapter
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Validate request ``verified`` entries and reject ``human:`` impersonation."""

        validated: list[dict[str, Any]] = []
        if entries is None:
            return validated, None
        if not isinstance(entries, list):
            return [], _reject("invalid_verified", "verified must be a list of entries")
        for item in entries:
            if not isinstance(item, Mapping):
                return [], _reject("invalid_verified", f"verified entry must be a mapping: {item!r}")
            by = item.get("by")
            at = item.get("at")
            if not isinstance(by, str) or ACTOR_RE.match(by) is None:
                return [], _reject("invalid_verified", f"verified entry has invalid by: {by!r}")
            parsed_at = adapter.parse_utc_timestamp(at)
            if parsed_at is None:
                return [], _reject("invalid_verified", f"verified entry has invalid at: {at!r}")
            if by.strip().lower().startswith("human:"):
                return [], _reject(
                    "forbid_human_verified",
                    "agents may not write human: verified entries",
                )
            validated.append({"by": by.strip(), "at": parsed_at})
        return validated, None

    def _touch_dirty_marker(self) -> None:
        """Create or bump ``.index/sync.dirty`` so cross-process sync self-heals."""

        marker = self.config.dirty_marker_path
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("dirty", encoding="utf-8")

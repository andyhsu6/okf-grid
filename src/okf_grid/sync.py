"""Incremental wiki sync engine with TTL caching, dirty sentinels, and ONNX batching."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from okf_grid.config import VaultConfig
from okf_grid.embeddings import EmbeddingAdapter
from okf_grid.lock import VaultLock
from okf_grid.okf_adapters import (
    OKFAdapter,
    as_list,
    blank,
    read_bundle_adapter,
)
from okf_grid.schema_registry import SchemaRegistry, normalize_alias
from okf_grid.store import IndexStore, PageRecord
from okf_grid.tokenizer import ThreadSafeTokenizer
from okf_grid.yaml_io import YAMLFormatError, read_markdown

# Monotonic clocks start at boot; a freshly booted host can have an uptime
# below sync_ttl_sec, so 0.0 cannot mean "never synced".
_NEVER_SYNCED_MONOTONIC = float("-inf")


@dataclass
class SyncReport:
    """Summary of a single sync pass."""

    indexed: int = 0
    deleted: int = 0
    errors: int = 0
    skipped: int = 0
    warnings: list[str] = field(default_factory=list)
    duration_ms: float = 0.0


@dataclass
class _Prepared:
    """A parsed candidate card ready for the write phase."""

    record: PageRecord
    alias_entries: list[tuple[str, str]]
    links: list[tuple[str, str]]
    fts_tokens: tuple[str, str, str]
    embed_text: str


@dataclass
class _CandidateParse:
    """Outcome of parsing one candidate file."""

    kind: Literal["ok", "error", "untyped", "missing"]
    prepared: _Prepared | None = None
    error: tuple[str, int, str, str] | None = None


class SyncScheduler:
    """Reconcile the wiki directory against the SQLite index on a TTL budget."""

    def __init__(
        self,
        config: VaultConfig,
        store: IndexStore,
        lock: VaultLock,
        registry: SchemaRegistry,
        tokenizer: ThreadSafeTokenizer,
        embeddings: EmbeddingAdapter,
    ) -> None:
        self.config = config
        self.store = store
        self.lock = lock
        self.registry = registry
        self.tokenizer = tokenizer
        self.embeddings = embeddings
        self._last_sync_monotonic: float = _NEVER_SYNCED_MONOTONIC
        self._hydrated_aliases_version: str | None = None

    def invalidate_ttl(self) -> None:
        """Force the next :meth:`ensure_synced` call to re-scan the vault."""

        self._last_sync_monotonic = _NEVER_SYNCED_MONOTONIC

    def _dirty_snapshot(self) -> tuple[int, int] | None:
        """Return ``(st_mtime_ns, st_ino)`` for the dirty marker, or ``None``."""

        try:
            stat = self.config.dirty_marker_path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_ino)

    def _hydrate_tokenizer_if_needed(self, conn: sqlite3.Connection) -> None:
        """Add the current alias set to the tokenizer when the store version changes."""

        version = self.store.get_meta(conn, "aliases_version")
        if version == self._hydrated_aliases_version:
            return
        self.tokenizer.add_words(self.store.get_all_aliases(conn))
        self._hydrated_aliases_version = version

    def _purge(self, conn: sqlite3.Connection, rel_path: str) -> bool:
        """Delete any tracked page and sync error for ``rel_path``; report if a page existed."""

        had_page = (
            conn.execute(
                "SELECT 1 FROM pages WHERE rel_path = ?", (rel_path,)
            ).fetchone()
            is not None
        )
        self.store.delete_page_by_rel_path(conn, rel_path)
        self.store.clear_sync_error(conn, rel_path)
        return had_page

    def _prepare_candidate(
        self,
        rel_posix: str,
        path: Path,
        mtime_ns: int,
        size_bytes: int,
        adapter: OKFAdapter,
    ) -> _CandidateParse:
        """Parse and materialize one on-disk card without touching the store."""

        try:
            doc = read_markdown(path)
        except FileNotFoundError:
            return _CandidateParse(kind="missing")
        except (YAMLFormatError, UnicodeDecodeError, OSError) as exc:
            return _CandidateParse(
                kind="error",
                error=(rel_posix, mtime_ns, "yaml_error", str(exc)),
            )

        if not doc.has_frontmatter:
            return _CandidateParse(kind="untyped")

        fm = doc.frontmatter
        card_type = fm.get("type")
        if not isinstance(card_type, str) or not card_type.strip():
            return _CandidateParse(kind="untyped")
        card_type = card_type.strip()

        project_raw = fm.get("x-kb-project")
        if not blank(project_raw):
            project = str(project_raw).strip()
        elif "/" in rel_posix:
            project = rel_posix.split("/")[0]
        else:
            project = "_default"

        page_id_raw = fm.get("x-kb-id")
        if not blank(page_id_raw):
            page_id = str(page_id_raw).strip()
        elif rel_posix.endswith(".md"):
            page_id = rel_posix[:-3]
        else:
            page_id = rel_posix

        title_raw = fm.get("title")
        if not blank(title_raw):
            title = str(title_raw).strip()
        else:
            title = PurePosixPath(rel_posix).stem

        description_raw = fm.get("description")
        description = None if blank(description_raw) else str(description_raw)

        status_raw = fm.get("status")
        status = str(status_raw).strip() if not blank(status_raw) else "draft"

        superseded_raw = fm.get("superseded_by")
        superseded_by = (
            str(superseded_raw).strip() if not blank(superseded_raw) else None
        )

        trust_tier = adapter.compute_trust_tier(fm)

        generated_at: str | None = None
        generated = fm.get("generated")
        if isinstance(generated, Mapping) and not blank(generated.get("at")):
            raw_at = generated.get("at")
            parsed_at = adapter.parse_utc_timestamp(raw_at)
            generated_at = (
                adapter.format_utc_timestamp(parsed_at)
                if parsed_at is not None
                else str(raw_at)
            )

        stale_after: str | None = None
        stale_raw = fm.get("stale_after")
        if not blank(stale_raw):
            parsed_stale = adapter.parse_utc_timestamp(stale_raw)
            stale_after = (
                adapter.format_utc_timestamp(parsed_stale)
                if parsed_stale is not None
                else str(stale_raw)
            )

        tags = [str(tag).strip() for tag in as_list(fm.get("tags")) if not blank(tag)]

        attrs_raw = fm.get("x-kb-attrs")
        attrs: dict[str, Any] = (
            dict(attrs_raw) if isinstance(attrs_raw, Mapping) else {}
        )

        alias_sources: list[tuple[str, str]] = [
            (str(item).strip(), "x-kb-aliases")
            for item in as_list(fm.get("x-kb-aliases"))
            if not blank(item)
        ]
        alias_sources.extend(
            self.registry.extract_schema_aliases(project, card_type, attrs)
        )

        alias_entries: list[tuple[str, str]] = []
        raw_aliases: list[str] = []
        seen_norms: set[str] = set()
        for alias_raw, source_field in alias_sources:
            norm = normalize_alias(alias_raw)
            if not norm or norm in seen_norms:
                continue
            seen_norms.add(norm)
            alias_entries.append((norm, source_field))
            raw_aliases.append(alias_raw)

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

        for body_target in adapter.extract_body_links(doc.body):
            add_link(body_target, "body_link")
        for ref in as_list(fm.get("x-kb-ref")):
            if blank(ref):
                continue
            add_link(str(ref), "x_kb_ref")
        if superseded_by is not None:
            add_link(superseded_by, "superseded_by")
        for source in as_list(fm.get("sources")):
            if not isinstance(source, Mapping):
                continue
            resource = source.get("resource")
            if blank(resource):
                continue
            add_link(str(resource), "source")

        fts_tokens = (
            self.tokenizer.tokenize_for_fts(title),
            self.tokenizer.tokenize_for_fts(" ".join(raw_aliases)),
            self.tokenizer.tokenize_for_fts(doc.body),
        )
        embed_text = (
            f"{title}\n{' '.join(raw_aliases)}\n{description or ''}\n{doc.body[:1000]}"
        )

        record = PageRecord(
            id=page_id,
            rel_path=rel_posix,
            sha256=doc.sha256,
            mtime_ns=mtime_ns,
            size_bytes=size_bytes,
            type=card_type,
            title=title,
            description=description,
            project=project,
            status=status,
            superseded_by=superseded_by,
            trust_tier=trust_tier,
            generated_at=generated_at,
            stale_after=stale_after,
            tags=tags,
            aliases=raw_aliases,
            attrs=attrs,
            body=doc.body,
        )
        return _CandidateParse(
            kind="ok",
            prepared=_Prepared(
                record=record,
                alias_entries=alias_entries,
                links=links,
                fts_tokens=fts_tokens,
                embed_text=embed_text,
            ),
        )

    def _is_pages_vec_stale(self, conn: sqlite3.Connection) -> bool:
        return (
            self.embeddings.enabled
            and self.store.vector_backend.enabled
            and self.store.get_meta(conn, "pages_vec_stale") == "1"
        )

    def ensure_synced(self, force: bool = False) -> SyncReport:
        """Bring the index up to date, honouring the TTL/dirty fast path unless forced."""

        started = time.monotonic()
        report = SyncReport()

        dirty_before = self._dirty_snapshot()
        if (
            not force
            and dirty_before is None
            and (time.monotonic() - self._last_sync_monotonic) < self.config.sync_ttl_sec
        ):
            conn = self.store.connect()
            try:
                self._hydrate_tokenizer_if_needed(conn)
                pages_vec_stale = self._is_pages_vec_stale(conn)
            finally:
                conn.close()
            if not pages_vec_stale:
                return SyncReport()

        adapter, _declared, version_warn = read_bundle_adapter(self.config.wiki_dir)
        if version_warn:
            report.warnings.append(version_warn)

        wiki_dir = self.config.wiki_dir
        disk_files: dict[str, tuple[Path, int, int]] = {}
        if wiki_dir.is_dir():
            wiki_root = wiki_dir.resolve()
            for path in sorted(wiki_dir.rglob("*.md")):
                rel_posix = path.relative_to(wiki_dir).as_posix()
                if adapter.is_reserved_or_hidden(rel_posix):
                    continue
                if not path.is_file():
                    continue
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if not resolved.is_relative_to(wiki_root):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                disk_files[rel_posix] = (path, stat.st_mtime_ns, stat.st_size)

        snapshot_conn = self.store.connect()
        try:
            pages_vec_stale = self._is_pages_vec_stale(snapshot_conn)
            db_pages: dict[str, tuple[int, int]] = {
                str(row[0]): (int(row[1]), int(row[2]))
                for row in snapshot_conn.execute(
                    "SELECT rel_path, mtime_ns, size_bytes FROM pages"
                )
            }
            db_errors: dict[str, tuple[int, str]] = {
                str(row[0]): (int(row[1]), str(row[2]))
                for row in snapshot_conn.execute(
                    "SELECT rel_path, mtime_ns, error_kind FROM sync_errors"
                )
            }
        finally:
            snapshot_conn.close()

        missing_paths = (set(db_pages) | set(db_errors)) - set(disk_files)
        normal_candidates: list[str] = []
        changed_non_error_files: list[str] = []
        relational_error_candidates: list[str] = []

        for rel_posix, (_path, mtime_ns, size_bytes) in disk_files.items():
            if rel_posix in db_pages:
                if db_pages[rel_posix] != (mtime_ns, size_bytes):
                    normal_candidates.append(rel_posix)
                    changed_non_error_files.append(rel_posix)
                elif pages_vec_stale:
                    normal_candidates.append(rel_posix)
            elif rel_posix in db_errors:
                err_mtime, err_kind = db_errors[rel_posix]
                if err_mtime != mtime_ns:
                    normal_candidates.append(rel_posix)
                    changed_non_error_files.append(rel_posix)
                elif force or err_kind != "yaml_error":
                    relational_error_candidates.append(rel_posix)
            else:
                normal_candidates.append(rel_posix)
                changed_non_error_files.append(rel_posix)

        has_other_activity = bool(missing_paths or changed_non_error_files)
        candidates = list(normal_candidates)
        if force or has_other_activity:
            candidates.extend(relational_error_candidates)

        prepared_list: list[_Prepared] = []
        untyped_skips: set[str] = set()
        vanished_paths: set[str] = set()
        pending_errors: list[tuple[str, int, str, str]] = []
        for rel_posix in candidates:
            path, mtime_ns, size_bytes = disk_files[rel_posix]
            result = self._prepare_candidate(
                rel_posix, path, mtime_ns, size_bytes, adapter
            )
            if result.kind == "ok" and result.prepared is not None:
                prepared_list.append(result.prepared)
            elif result.kind == "error" and result.error is not None:
                pending_errors.append(result.error)
            elif result.kind == "missing":
                vanished_paths.add(rel_posix)
            else:
                untyped_skips.add(rel_posix)
                report.skipped += 1

        vectors = None
        if (
            prepared_list
            and self.embeddings.enabled
            and self.store.vector_backend.enabled
        ):
            vectors = self.embeddings.encode(
                [item.embed_text for item in prepared_list]
            )

        with self.lock:
            if (
                not force
                and not pages_vec_stale
                and dirty_before is None
                and self._dirty_snapshot() is None
                and (time.monotonic() - self._last_sync_monotonic)
                < self.config.sync_ttl_sec
            ):
                return SyncReport()

            conn = self.store.connect()
            try:
                current_db_paths = {
                    str(row[0]) for row in conn.execute("SELECT rel_path FROM pages")
                } | {
                    str(row[0])
                    for row in conn.execute("SELECT rel_path FROM sync_errors")
                }
                missing_on_disk = {
                    rel_path
                    for rel_path in (current_db_paths - set(disk_files))
                    if not (self.config.wiki_dir / rel_path).is_file()
                }
                confirmed_vanished = {
                    rel_path
                    for rel_path in vanished_paths
                    if not (self.config.wiki_dir / rel_path).is_file()
                }
                deleted_paths = missing_on_disk | untyped_skips | confirmed_vanished
                for rel_path in sorted(deleted_paths):
                    if self._purge(conn, rel_path):
                        report.deleted += 1

                purged_for_error = False
                for error in pending_errors:
                    if self._purge(conn, error[0]):
                        purged_for_error = True
                    self.store.record_sync_error(conn, *error)
                    report.errors += 1

                for index, prepared in enumerate(prepared_list):
                    rel_path = prepared.record.rel_path
                    path = disk_files[rel_path][0]
                    embedding = vectors[index] if vectors is not None else None
                    try:
                        stat = path.stat()
                    except FileNotFoundError:
                        if self._purge(conn, rel_path):
                            report.deleted += 1
                        continue
                    except OSError:
                        continue
                    if (
                        stat.st_mtime_ns != prepared.record.mtime_ns
                        or stat.st_size != prepared.record.size_bytes
                    ):
                        reparsed = self._prepare_candidate(
                            rel_path,
                            path,
                            stat.st_mtime_ns,
                            stat.st_size,
                            adapter,
                        )
                        if reparsed.kind == "error" and reparsed.error is not None:
                            if self._purge(conn, rel_path):
                                purged_for_error = True
                            self.store.record_sync_error(conn, *reparsed.error)
                            report.errors += 1
                            continue
                        if reparsed.kind == "missing":
                            if self._purge(conn, rel_path):
                                report.deleted += 1
                            continue
                        if reparsed.kind == "untyped" or reparsed.prepared is None:
                            if self._purge(conn, rel_path):
                                report.deleted += 1
                            report.skipped += 1
                            continue
                        prepared = reparsed.prepared
                        if vectors is not None:
                            single = self.embeddings.encode([prepared.embed_text])
                            embedding = single[0] if len(single) else None

                    try:
                        self.store.upsert_page_record(
                            conn,
                            prepared.record,
                            prepared.alias_entries,
                            prepared.links,
                            prepared.fts_tokens,
                            embedding,
                        )
                        self.store.clear_sync_error(conn, rel_path)
                        report.indexed += 1
                    except sqlite3.IntegrityError as exc:
                        message = str(exc)
                        if "aliases" in message:
                            err_kind = "duplicate_alias"
                        elif "pages.id" in message:
                            err_kind = "duplicate_id"
                        else:
                            err_kind = "integrity_error"
                        if self._purge(conn, rel_path):
                            purged_for_error = True
                        self.store.record_sync_error(
                            conn,
                            rel_path,
                            prepared.record.mtime_ns,
                            err_kind,
                            message,
                        )
                        report.errors += 1

                if report.indexed > 0 or report.deleted > 0 or purged_for_error:
                    self.store.increment_aliases_version(conn)
                if pages_vec_stale:
                    self.store.set_meta(conn, "pages_vec_stale", "0")
                self.store.set_meta(conn, "last_sync_ts", str(time.time()))
                conn.commit()
                self._hydrate_tokenizer_if_needed(conn)
                if vanished_paths - confirmed_vanished:
                    self._last_sync_monotonic = _NEVER_SYNCED_MONOTONIC
                else:
                    self._last_sync_monotonic = time.monotonic()

                if (
                    dirty_before is not None
                    and self._dirty_snapshot() == dirty_before
                ):
                    self.config.dirty_marker_path.unlink(missing_ok=True)
            finally:
                conn.close()

        report.duration_ms = (time.monotonic() - started) * 1000.0
        return report

    def rebuild_all(self) -> SyncReport:
        """Wipe wiki-derived index tables and rebuild them from disk."""

        with self.lock:
            conn = self.store.connect()
            try:
                self.store.reset_wiki_tables(conn)
                self.store.increment_aliases_version(conn)
                conn.commit()
            finally:
                conn.close()
        self.invalidate_ttl()
        return self.ensure_synced(force=True)

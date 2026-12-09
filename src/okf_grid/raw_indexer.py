"""Two-stage resumable indexer for the ``raw/`` corpus.

Stage 1 builds FTS5 rows and appends to the append-only ``raw/manifest.json``.
Stage 2 encodes chunk embeddings strictly outside the vault write lock and then
persists them under it. Search fuses the FTS and vector channels with RRF.
"""

from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from okf_grid.config import VaultConfig
from okf_grid.embeddings import EmbeddingAdapter
from okf_grid.lock import VaultLock
from okf_grid.store import IndexStore
from okf_grid.tokenizer import ThreadSafeTokenizer
from okf_grid.yaml_io import atomic_write_text, file_sha256

_RRF_K = 60.0
_PRIMARY_BOOST = 1.15
_MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class RawChunk:
    """A contiguous span of raw lines (1-based, inclusive)."""

    start_line: int
    end_line: int
    text: str


def _utc_iso_z() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_break_char(char: str) -> bool:
    """True for whitespace or any Unicode punctuation character."""

    return char.isspace() or unicodedata.category(char).startswith("P")


def _joined_length(lines: list[tuple[int, str]]) -> int:
    if not lines:
        return 0
    return sum(len(text) for _, text in lines) + (len(lines) - 1)


def _slice_long_line(line: str, target_chars: int, overlap_chars: int, hard_max_chars: int) -> list[str]:
    """Slice one over-long line into overlapping segments <= ``hard_max_chars``."""

    segments: list[str] = []
    total = len(line)
    lower = int(target_chars * 0.6)
    pos = 0
    while pos < total:
        remaining = total - pos
        if remaining <= hard_max_chars:
            end = total
        else:
            end = -1
            for length in range(hard_max_chars, lower - 1, -1):
                if _is_break_char(line[pos + length - 1]):
                    end = pos + length
                    break
            if end < 0:
                end = pos + target_chars
        segments.append(line[pos:end])
        if end >= total:
            break
        pos += max(1, (end - pos) - overlap_chars)
    return segments


def chunk_text_with_lines(
    text: str,
    target_chars: int = 240,
    overlap_chars: int = 40,
    hard_max_chars: int = 350,
) -> list[RawChunk]:
    """Split ``text`` into line-accurate chunks bounded by ``hard_max_chars``."""

    if not (0 <= overlap_chars < target_chars <= hard_max_chars):
        raise ValueError(
            "require 0 <= overlap_chars < target_chars <= hard_max_chars, got "
            f"overlap_chars={overlap_chars!r}, target_chars={target_chars!r}, "
            f"hard_max_chars={hard_max_chars!r}"
        )

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized.strip() == "":
        return []

    lines = list(enumerate(normalized.split("\n"), start=1))
    chunks: list[RawChunk] = []
    current: list[tuple[int, str]] = []

    def flush() -> list[tuple[int, str]]:
        if current:
            chunks.append(
                RawChunk(
                    start_line=current[0][0],
                    end_line=current[-1][0],
                    text="\n".join(entry[1] for entry in current),
                )
            )
        return list(current)

    def carry_overlap(flushed: list[tuple[int, str]]) -> list[tuple[int, str]]:
        selected: list[tuple[int, str]] = []
        total = 0
        for line_no, line_text in reversed(flushed):
            extra = len(line_text) + (1 if selected else 0)
            if total + extra <= overlap_chars:
                selected.insert(0, (line_no, line_text))
                total += extra
            else:
                break
        return selected

    for line_no, line_text in lines:
        if len(line_text) > hard_max_chars:
            flush()
            current = []
            for segment in _slice_long_line(
                line_text, target_chars, overlap_chars, hard_max_chars
            ):
                chunks.append(RawChunk(start_line=line_no, end_line=line_no, text=segment))
            continue

        if not current and line_text == "":
            continue

        prospective = current + [(line_no, line_text)]
        if current and (
            _joined_length(current) >= target_chars
            or _joined_length(prospective) > hard_max_chars
        ):
            flushed = flush()
            current = carry_overlap(flushed)
            while current and _joined_length(current + [(line_no, line_text)]) > hard_max_chars:
                current.pop(0)
            current.append((line_no, line_text))
        else:
            current = prospective

    flush()
    return chunks


def is_excluded_raw_path(rel_posix: str) -> bool:
    """True when a raw path is the manifest or lives under a dot-segment."""

    if rel_posix == _MANIFEST_NAME:
        return True
    return any(part.startswith(".") for part in PurePosixPath(rel_posix).parts)


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _scope_clause(projects: list[str] | None) -> tuple[str, list[object]]:
    if projects is None:
        return "", []
    unique = list(dict.fromkeys(projects))
    if not unique:
        return " AND 1 = 0", []
    placeholders = ",".join("?" for _ in unique)
    return f" AND raw_chunks.project IN ({placeholders})", list(unique)


def _prefix_clause(prefix: str | None) -> tuple[str, list[object]]:
    if prefix is None:
        return "", []
    return (
        " AND raw_chunks.rel_path LIKE ? ESCAPE '\\'",
        [_escape_like(prefix) + "%"],
    )


class RawIndexer:
    """Two-stage, resumable indexer plus raw-corpus hybrid search."""

    def __init__(
        self,
        config: VaultConfig,
        store: IndexStore,
        lock: VaultLock,
        tokenizer: ThreadSafeTokenizer,
        embeddings: EmbeddingAdapter,
    ) -> None:
        self.config = config
        self.store = store
        self.lock = lock
        self.tokenizer = tokenizer
        self.embeddings = embeddings

    # ------------------------------------------------------------------ walk
    def _scan_raw_dir(self) -> list[tuple[str, Path, int, int]]:
        """Return sorted ``(rel_posix, path, mtime_ns, size_bytes)`` rows."""

        raw_dir = self.config.raw_dir
        raw_root = raw_dir.resolve()
        discovered: list[tuple[str, Path, int, int]] = []
        if not raw_dir.is_dir():
            return discovered
        for path in raw_dir.rglob("*"):
            if not path.is_file():
                continue
            try:
                rel_posix = path.relative_to(raw_dir).as_posix()
            except ValueError:
                continue
            if is_excluded_raw_path(rel_posix):
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if not resolved.is_relative_to(raw_root):
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            discovered.append((rel_posix, path, stat.st_mtime_ns, stat.st_size))
        discovered.sort(key=lambda entry: entry[0])
        return discovered

    def _is_text_path(self, rel_posix: str) -> bool:
        suffix = PurePosixPath(rel_posix).suffix.lower()
        return suffix in set(self.config.raw_text_extensions)

    # --------------------------------------------------------------- manifest
    def _read_manifest(self, manifest_path: Path) -> dict[str, Any]:
        if manifest_path.is_file():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                loaded = None
            manifest = loaded if isinstance(loaded, dict) else {"version": 1, "files": {}}
        else:
            manifest = {"version": 1, "files": {}}
        manifest.setdefault("version", 1)
        if not isinstance(manifest.get("files"), dict):
            manifest["files"] = {}
        return manifest

    def _register_manifest(
        self, discovered: list[tuple[str, Path, int, int]]
    ) -> int:
        manifest_path = self.config.raw_dir / _MANIFEST_NAME
        snapshot_files = self._read_manifest(manifest_path)["files"]

        # Hash new files outside the lock so the critical section stays tiny.
        precomputed: dict[str, dict[str, Any]] = {}
        for rel_posix, path, _mtime_ns, size_bytes in discovered:
            if rel_posix in snapshot_files:
                continue
            try:
                sha256 = file_sha256(path)
            except OSError:
                continue
            precomputed[rel_posix] = {
                "sha256": sha256,
                "size_bytes": size_bytes,
                "registered_at": _utc_iso_z(),
            }
        if not precomputed:
            return 0

        added = 0
        with self.lock:
            manifest = self._read_manifest(manifest_path)
            files = manifest["files"]
            for rel_posix, entry in precomputed.items():
                if rel_posix in files:
                    continue
                files[rel_posix] = entry
                added += 1
            if added:
                payload = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
                atomic_write_text(manifest_path, payload)
        return added

    # ----------------------------------------------------------------- stage 1
    def _index_fts_stage(self, max_files: int | None) -> tuple[int, int, int]:
        discovered = self._scan_raw_dir()
        manifest_added = self._register_manifest(discovered)

        text_files = [entry for entry in discovered if self._is_text_path(entry[0])]
        present_text = {entry[0] for entry in text_files}

        conn = self.store.connect()
        try:
            db_rows = {
                str(row["rel_path"]): {
                    "sha256": str(row["sha256"]),
                    "mtime_ns": int(row["mtime_ns"]),
                    "fts_indexed": int(row["fts_indexed"]),
                }
                for row in conn.execute(
                    "SELECT rel_path, sha256, mtime_ns, fts_indexed FROM raw_files"
                )
            }
        finally:
            conn.close()

        vanished = sorted(set(db_rows) - present_text)
        fts_deleted = 0
        if vanished:
            with self.lock:
                conn = self.store.connect()
                try:
                    for rel_posix in vanished:
                        self.store.delete_raw_file(conn, rel_posix)
                    conn.commit()
                finally:
                    conn.close()
            fts_deleted = len(vanished)
            for rel_posix in vanished:
                db_rows.pop(rel_posix, None)

        candidates: list[tuple[str, Path, int, int]] = []
        for rel_posix, path, mtime_ns, size_bytes in text_files:
            row = db_rows.get(rel_posix)
            if row is None or row["mtime_ns"] != mtime_ns or row["fts_indexed"] == 0:
                candidates.append((rel_posix, path, mtime_ns, size_bytes))
                continue
            try:
                if file_sha256(path) != row["sha256"]:
                    candidates.append((rel_posix, path, mtime_ns, size_bytes))
            except OSError:
                continue
        if max_files is not None:
            candidates = candidates[:max_files]

        prepared: list[tuple[str, str, str, int, list[tuple[int, int, str, str]]]] = []
        for rel_posix, path, mtime_ns, _size_bytes in candidates:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                sha256 = file_sha256(path)
            except OSError:
                continue
            project = rel_posix.split("/", 1)[0] if "/" in rel_posix else "_default"
            chunks = chunk_text_with_lines(text)
            toks = [
                (
                    chunk.start_line,
                    chunk.end_line,
                    chunk.text,
                    self.tokenizer.tokenize_for_fts(chunk.text),
                )
                for chunk in chunks
            ]
            prepared.append((rel_posix, project, sha256, mtime_ns, toks))

        fts_count = 0
        if prepared:
            with self.lock:
                conn = self.store.connect()
                try:
                    for rel_posix, project, sha256, mtime_ns, toks in prepared:
                        self.store.upsert_raw_file(
                            conn,
                            rel_posix,
                            project,
                            sha256,
                            mtime_ns,
                            fts_indexed=1,
                            vec_indexed=0,
                        )
                        self.store.replace_raw_chunks(conn, rel_posix, project, toks)
                    conn.commit()
                finally:
                    conn.close()
            fts_count = len(prepared)

        return manifest_added, fts_count, fts_deleted

    # ----------------------------------------------------------------- stage 2
    def _index_vec_stage(self, max_files: int | None) -> int:
        fts_only_projects = sorted(
            project
            for project, mode in self.config.raw_index_mode.items()
            if mode == "fts_only"
        )

        conn = self.store.connect()
        try:
            pending = self.store.list_pending_vec_raw_files(
                conn, exclude_projects=fts_only_projects, limit=max_files
            )
        finally:
            conn.close()

        vec_count = 0
        for item in pending:
            rel_path = str(item["rel_path"])
            project = str(item["project"])

            conn = self.store.connect()
            try:
                chunks = self.store.get_raw_chunks_for_file(conn, rel_path)
            finally:
                conn.close()
            chunk_ids = [chunk[0] for chunk in chunks]
            vecs = (
                self.embeddings.encode([chunk[2] for chunk in chunks]) if chunks else None
            )

            with self.lock:
                conn = self.store.connect()
                try:
                    still_present = conn.execute(
                        "SELECT 1 FROM raw_files WHERE rel_path = ?", (rel_path,)
                    ).fetchone()
                    if still_present is None:
                        continue
                    current = self.store.get_raw_chunks_for_file(conn, rel_path)
                    if [chunk[0] for chunk in current] != chunk_ids:
                        continue
                    if chunks and vecs is not None:
                        self.store.vector_backend.upsert_raw_vecs(
                            conn,
                            [
                                (chunk_id, project, vec)
                                for chunk_id, vec in zip(chunk_ids, vecs, strict=True)
                            ],
                        )
                    self.store.mark_raw_vec_indexed(conn, rel_path, 1)
                    conn.commit()
                finally:
                    conn.close()
            vec_count += 1
        return vec_count

    # ------------------------------------------------------------------- entry
    def reindex_raw(
        self,
        stage: Literal["fts", "vec", "both"] = "both",
        full: bool = False,
        max_files: int | None = None,
    ) -> dict[str, Any]:
        if stage not in ("fts", "vec", "both"):
            raise ValueError(f"stage must be one of ('fts', 'vec', 'both'), got {stage!r}")

        if full:
            with self.lock:
                conn = self.store.connect()
                try:
                    self.store.reset_raw_tables(conn, stage=stage)
                    conn.commit()
                finally:
                    conn.close()

        manifest_added = 0
        fts_count = 0
        fts_deleted = 0
        vec_count = 0

        if stage in ("fts", "both"):
            manifest_added, fts_count, fts_deleted = self._index_fts_stage(max_files)

        vec_skipped_disabled = not (
            self.embeddings.enabled and self.store.vector_backend.enabled
        )
        if stage in ("vec", "both") and not vec_skipped_disabled:
            vec_count = self._index_vec_stage(max_files)

        return {
            "stage": stage,
            "manifest_registered": manifest_added,
            "fts_indexed": fts_count,
            "fts_deleted": fts_deleted,
            "vec_indexed": vec_count,
            "vec_skipped_disabled": vec_skipped_disabled,
        }

    # ------------------------------------------------------------------ search
    def search_raw(
        self,
        query: str,
        project: str | None = None,
        path_prefix: str | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        top_k = max(1, min(int(top_k), 50))
        prefix = path_prefix.lstrip("/") if path_prefix else None
        projects_scope = (
            list(dict.fromkeys([project, *self.config.shared_projects]))
            if project is not None
            else None
        )
        oversample_k = max(top_k * 6, 30) if prefix else max(top_k * 3, 20)

        scores: dict[int, float] = {}
        sources: dict[int, set[str]] = {}

        def add_score(chunk_id: int, score: float, source: str) -> None:
            scores[chunk_id] = scores.get(chunk_id, 0.0) + score
            sources.setdefault(chunk_id, set()).add(source)

        qvec = None
        if (
            self.embeddings.enabled
            and self.store.vector_backend.enabled
            and query.strip()
        ):
            encoded = self.embeddings.encode([query])
            if len(encoded) > 0:
                qvec = encoded[0]

        vec_used = False
        conn = self.store.connect()
        try:
            fts_queries = self.tokenizer.build_fts_queries(query)
            if fts_queries:
                scope_sql, scope_params = _scope_clause(projects_scope)
                prefix_sql, prefix_params = _prefix_clause(prefix)
                fts_sql = (
                    "SELECT raw_fts.rowid AS chunk_id "
                    "FROM raw_fts JOIN raw_chunks ON raw_chunks.chunk_id = raw_fts.rowid "
                    "WHERE raw_fts MATCH ?"
                    + scope_sql
                    + prefix_sql
                    + " ORDER BY bm25(raw_fts) ASC LIMIT ?"
                )
                strict_rows = conn.execute(
                    fts_sql,
                    [fts_queries[0], *scope_params, *prefix_params, oversample_k],
                ).fetchall()
                seen_fts: set[int] = set()
                for position, row in enumerate(strict_rows, start=1):
                    chunk_id = int(row["chunk_id"])
                    seen_fts.add(chunk_id)
                    add_score(chunk_id, 1.0 / (_RRF_K + position), "fts")

                if len(strict_rows) < top_k and len(fts_queries) > 1:
                    fallback_rows = conn.execute(
                        fts_sql,
                        [fts_queries[1], *scope_params, *prefix_params, oversample_k],
                    ).fetchall()
                    for position, row in enumerate(fallback_rows, start=1):
                        chunk_id = int(row["chunk_id"])
                        if chunk_id in seen_fts:
                            continue
                        seen_fts.add(chunk_id)
                        add_score(chunk_id, 1.0 / (_RRF_K + position), "fts")

            if qvec is not None and self.store.vector_backend.enabled:
                vec_used = True
                raw_hits = self.store.vector_backend.search_raw(
                    conn, qvec, projects_scope, k=oversample_k
                )
                hit_ids = [int(hit[0]) for hit in raw_hits]
                hit_rows: dict[int, Any] = {}
                if hit_ids:
                    placeholders = ",".join("?" for _ in hit_ids)
                    for row in conn.execute(
                        "SELECT chunk_id, rel_path, project FROM raw_chunks "
                        f"WHERE chunk_id IN ({placeholders})",
                        hit_ids,
                    ):
                        hit_rows[int(row["chunk_id"])] = row
                rank = 0
                for chunk_id in hit_ids:
                    row = hit_rows.get(chunk_id)
                    if row is None:
                        continue
                    if prefix is not None and not str(row["rel_path"]).startswith(prefix):
                        continue
                    rank += 1
                    add_score(chunk_id, 1.0 / (_RRF_K + rank), "vector")

            all_ids = set(scores)
            rows: dict[int, Any] = {}
            if all_ids:
                placeholders = ",".join("?" for _ in all_ids)
                for row in conn.execute(
                    "SELECT chunk_id, rel_path, project, start_line, end_line, text "
                    f"FROM raw_chunks WHERE chunk_id IN ({placeholders})",
                    list(all_ids),
                ):
                    rows[int(row["chunk_id"])] = row
        finally:
            conn.close()

        items: list[dict[str, Any]] = []
        for chunk_id, row in rows.items():
            score = scores[chunk_id]
            if project is not None and str(row["project"]) == project:
                score *= _PRIMARY_BOOST
            items.append(
                {
                    "chunk_id": chunk_id,
                    "rel_path": str(row["rel_path"]),
                    "project": str(row["project"]),
                    "start_line": int(row["start_line"]),
                    "end_line": int(row["end_line"]),
                    "text": str(row["text"]),
                    "score": score,
                    "match_sources": sorted(sources.get(chunk_id, set())),
                }
            )
        items.sort(key=lambda item: (item["score"], -item["chunk_id"]), reverse=True)
        items = items[:top_k]

        return {
            "items": items,
            "query": query,
            "total": len(items),
            "mode": "hybrid" if vec_used else "fts_only",
        }

    # ---------------------------------------------------------------- coverage
    def coverage(self) -> dict[str, Any]:
        raw_dir = self.config.raw_dir
        raw_root = raw_dir.resolve()
        discovered: list[str] = []
        if raw_dir.is_dir():
            for path in raw_dir.rglob("*"):
                if not path.is_file():
                    continue
                try:
                    rel_posix = path.relative_to(raw_dir).as_posix()
                except ValueError:
                    continue
                if is_excluded_raw_path(rel_posix):
                    continue
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if not resolved.is_relative_to(raw_root):
                    continue
                discovered.append(rel_posix)
        all_raw = sorted(set(discovered))

        cited_raw_targets: set[str] = set()
        conn = self.store.connect()
        try:
            for row in conn.execute(
                "SELECT DISTINCT dst_target FROM links WHERE dst_target LIKE 'raw:%'"
            ):
                target = str(row[0])
                if target.startswith("raw:"):
                    cited_raw_targets.add(target[len("raw:") :])
        finally:
            conn.close()

        cited_files = [path for path in all_raw if path in cited_raw_targets]
        uncited_files = [path for path in all_raw if path not in cited_raw_targets]
        coverage_ratio = (len(cited_files) / len(all_raw)) if all_raw else 1.0

        return {
            "total_files": len(all_raw),
            "cited_count": len(cited_files),
            "uncited_count": len(uncited_files),
            "coverage_ratio": coverage_ratio,
            "cited_files": cited_files,
            "uncited_files": uncited_files,
        }

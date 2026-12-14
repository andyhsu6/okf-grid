"""Declarative corpus ingest for the ``raw/`` tree (CLI only).

The manifest describes where material comes from (``git_sparse`` / ``local_dir``),
how it is assembled into ``raw/`` documents, and how the index is (re)built.
Parsing is strict: anything ambiguous is rejected before touching the vault.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal

from ruamel.yaml import YAML, YAMLError

from okf_grid.yaml_io import atomic_write_text

if TYPE_CHECKING:
    from okf_grid.server import VaultRuntime

_INDEX_MODES: tuple[str, ...] = ("auto", "raw_fts", "both", "none")
_SORT_MODES: tuple[str, ...] = ("natural", "lexicographic")
_RESERVED_NAMES = frozenset({"manifest.json"})
_BAD_NAME_CHARS = ("/", "\\", "\x00")
_MAX_INDEX_BATCHES = 10_000
_GLOB_CHARS = "*?["
_NATURAL_SPLIT = re.compile(r"(\d+)")


class IngestError(ValueError):
    """Raised for any invalid ingest manifest or unsafe ingest operation."""


@dataclass(frozen=True)
class GitSparseSource:
    """Shallow, sparse clone of a Git repository."""

    repo: str
    ref: str | None = None
    root_path: str = "."


@dataclass(frozen=True)
class LocalDirSource:
    """An existing directory on the local filesystem."""

    path: Path


@dataclass(frozen=True)
class MergeSubdirsToMdAssembler:
    """Merge the text files of each item directory into one Markdown file."""

    file_pattern: str = "text.txt"
    fallback_pattern: str | None = "*.txt"
    ignore_files: tuple[str, ...] = ()
    metadata_file: str | None = None
    sort: Literal["natural", "lexicographic"] = "natural"
    heading_level: int = 2
    header_source_label: str | None = None


@dataclass(frozen=True)
class CopyAsIsAssembler:
    """Copy matching files into ``raw/`` without modification."""

    extensions: tuple[str, ...] = (".md", ".txt")
    preserve_tree: bool = True
    ignore_files: tuple[str, ...] = ()


@dataclass(frozen=True)
class IndexingConfig:
    """How (and whether) the new raw documents get indexed."""

    mode: Literal["auto", "raw_fts", "both", "none"] = "auto"
    batch_size: int = 40


@dataclass(frozen=True)
class IngestSpec:
    """A fully validated ingest manifest."""

    spec_path: Path
    version: int
    project: str
    subdir: str | None
    source: GitSparseSource | LocalDirSource
    items: tuple[str, ...]
    exclude: tuple[str, ...]
    assembler: MergeSubdirsToMdAssembler | CopyAsIsAssembler
    indexing: IndexingConfig


# --------------------------------------------------------------------- helpers
def _require_mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise IngestError(
            f"{label} must be a YAML mapping, got {type(value).__name__}"
        )
    return value


def _require_nonempty_str(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IngestError(f"{label} must be a non-empty string, got {value!r}")
    return value.strip()


def _optional_nonempty_str(value: object, label: str) -> str | None:
    if value is None or value == "":
        return None
    return _require_nonempty_str(value, label)


def _optional_str_tuple(value: object, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise IngestError(f"{label} must be a list of strings, got {value!r}")
    collected: list[str] = []
    for item in value:
        collected.append(_require_nonempty_str(item, f"{label} entry"))
    return tuple(dict.fromkeys(collected))


def _split_posix_segments(value: str, label: str) -> list[str]:
    """Validate a relative POSIX path by splitting the *raw* string on ``/``."""

    if "\\" in value or "\x00" in value:
        raise IngestError(f"{label} must not contain backslashes or NUL bytes")
    segments = value.split("/")
    for segment in segments:
        if not segment:
            raise IngestError(f"{label} must not contain empty path segments: {value!r}")
        if segment in (".", "..") or segment.startswith("."):
            raise IngestError(f"{label} must not contain {segment!r}: {value!r}")
    return segments


def _validate_subdir(raw_subdir: object) -> str | None:
    if raw_subdir is None or raw_subdir == "":
        return None
    if not isinstance(raw_subdir, str):
        raise IngestError(f"subdir must be a string, got {raw_subdir!r}")
    segments = _split_posix_segments(raw_subdir, "subdir")
    return PurePosixPath(*segments).as_posix()


def _validate_project(raw_project: object) -> str:
    project = _require_nonempty_str(raw_project, "project")
    if any(char in project for char in _BAD_NAME_CHARS):
        raise IngestError(
            f"project must be a single path segment without slashes: {project!r}"
        )
    if project in (".", "..", *_RESERVED_NAMES) or project.startswith("."):
        raise IngestError(f"project is a reserved or hidden name: {project!r}")
    return project


def _validate_git_repo_path(raw_root: object) -> str:
    if raw_root is None or raw_root == "":
        return "."
    root_path = _require_nonempty_str(raw_root, "source.root_path")
    if root_path.startswith("-"):
        raise IngestError(f"source.root_path must not start with '-': {root_path!r}")
    segments = _split_posix_segments(root_path, "source.root_path")
    return PurePosixPath(*segments).as_posix()


def _validate_git_arg(value: object, label: str) -> str:
    text = _require_nonempty_str(value, label)
    if text.startswith("-"):
        raise IngestError(f"{label} must not start with '-': {text!r}")
    return text


def _validate_item(item: str) -> str:
    if item.startswith("-"):
        raise IngestError(f"items entry must not start with '-': {item!r}")
    if any(char in item for char in _BAD_NAME_CHARS):
        raise IngestError(f"items entry must be a single name: {item!r}")
    if item in (".", ".."):
        raise IngestError(f"items entry is a reserved name: {item!r}")
    return item


def _load_yaml_mapping(spec_path: Path) -> dict[str, object]:
    try:
        raw_text = spec_path.read_text(encoding="utf-8").removeprefix("\ufeff")
    except (OSError, UnicodeDecodeError) as exc:
        raise IngestError(f"Cannot read ingest spec {spec_path}: {exc}") from exc

    yaml = YAML(typ="safe")
    yaml.allow_duplicate_keys = False
    try:
        data = yaml.load(raw_text)
    except YAMLError as exc:
        raise IngestError(f"Invalid YAML in ingest spec {spec_path}: {exc}") from exc
    return _require_mapping(data, f"ingest spec {spec_path}")


def _parse_source(raw_source: object, spec_dir: Path) -> GitSparseSource | LocalDirSource:
    source = _require_mapping(raw_source, "source")
    source_type = source.get("type")
    if source_type == "git_sparse":
        repo = _validate_git_arg(source.get("repo"), "source.repo")
        raw_ref = source.get("ref")
        ref = None if raw_ref is None else _validate_git_arg(raw_ref, "source.ref")
        root_path = _validate_git_repo_path(source.get("root_path"))
        return GitSparseSource(repo=repo, ref=ref, root_path=root_path)

    if source_type == "local_dir":
        raw_path = _require_nonempty_str(source.get("path"), "source.path")
        candidate = Path(raw_path).expanduser()
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (spec_dir / candidate).resolve()
        )
        return LocalDirSource(path=resolved)

    raise IngestError(
        "source.type must be 'git_sparse' or 'local_dir', "
        f"got {source_type!r}"
    )


def _read_items_file(items_path: Path) -> list[str]:
    if not items_path.is_file():
        raise IngestError(f"items_file not found or not a file: {items_path}")
    try:
        raw_text = items_path.read_text(encoding="utf-8").removeprefix("\ufeff")
    except (OSError, UnicodeDecodeError) as exc:
        raise IngestError(f"Cannot read items_file {items_path}: {exc}") from exc
    entries: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entries.append(stripped)
    return entries


def _parse_items(
    data: dict[str, object], spec_dir: Path
) -> tuple[str, ...]:
    raw_items = data.get("items")
    if raw_items is None:
        collected: list[str] = []
    else:
        if not isinstance(raw_items, list):
            raise IngestError(f"items must be a list, got {raw_items!r}")
        collected = [_require_nonempty_str(item, "items entry") for item in raw_items]

    raw_items_file = data.get("items_file")
    if raw_items_file is not None:
        items_file = _require_nonempty_str(raw_items_file, "items_file")
        candidate = Path(items_file).expanduser()
        items_path = (
            candidate if candidate.is_absolute() else (spec_dir / candidate)
        )
        collected.extend(_read_items_file(items_path))

    items = tuple(dict.fromkeys(collected))
    if not items:
        raise IngestError("ingest spec must declare at least one item")
    return tuple(_validate_item(item) for item in items)


def _parse_exclude(data: dict[str, object]) -> tuple[str, ...]:
    return _optional_str_tuple(data.get("exclude"), "exclude")


def _parse_merge_assembler(
    assembler: dict[str, object]
) -> MergeSubdirsToMdAssembler:
    file_pattern = _require_nonempty_str(
        assembler.get("file_pattern", "text.txt"), "assembler.file_pattern"
    )
    fallback_pattern = _optional_nonempty_str(
        assembler.get("fallback_pattern", "*.txt"), "assembler.fallback_pattern"
    )
    ignore_files = _optional_str_tuple(
        assembler.get("ignore_files"), "assembler.ignore_files"
    )
    metadata_file = _optional_nonempty_str(
        assembler.get("metadata_file"), "assembler.metadata_file"
    )
    if metadata_file is not None and (
        "/" in metadata_file or "\\" in metadata_file or ".." in metadata_file
    ):
        raise IngestError(
            f"assembler.metadata_file must be a bare file name: {metadata_file!r}"
        )

    sort_mode = assembler.get("sort", "natural")
    if sort_mode not in _SORT_MODES:
        raise IngestError(
            f"assembler.sort must be one of {_SORT_MODES}, got {sort_mode!r}"
        )

    heading_level = assembler.get("heading_level", 2)
    if (
        isinstance(heading_level, bool)
        or not isinstance(heading_level, int)
        or not 1 <= heading_level <= 6
    ):
        raise IngestError(
            f"assembler.heading_level must be an integer 1-6, got {heading_level!r}"
        )

    header_source_label = _optional_nonempty_str(
        assembler.get("header_source_label"), "assembler.header_source_label"
    )

    return MergeSubdirsToMdAssembler(
        file_pattern=file_pattern,
        fallback_pattern=fallback_pattern,
        ignore_files=ignore_files,
        metadata_file=metadata_file,
        sort=sort_mode,
        heading_level=heading_level,
        header_source_label=header_source_label,
    )


def _parse_copy_assembler(assembler: dict[str, object]) -> CopyAsIsAssembler:
    raw_extensions = assembler.get("extensions")
    if raw_extensions is None:
        extensions: tuple[str, ...] = (".md", ".txt")
    else:
        if not isinstance(raw_extensions, list) or not raw_extensions:
            raise IngestError(
                f"assembler.extensions must be a non-empty list, got {raw_extensions!r}"
            )
        normalized: list[str] = []
        for item in raw_extensions:
            if not isinstance(item, str):
                raise IngestError(
                    f"assembler.extensions entries must be strings, got {item!r}"
                )
            extension = item.strip().lower()
            if not extension or extension == ".":
                raise IngestError(
                    f"assembler.extensions entry must be a real suffix, got {item!r}"
                )
            if not extension.startswith("."):
                extension = f".{extension}"
            normalized.append(extension)
        extensions = tuple(dict.fromkeys(normalized))

    preserve_tree = assembler.get("preserve_tree", True)
    if not isinstance(preserve_tree, bool):
        raise IngestError(
            f"assembler.preserve_tree must be a boolean, got {preserve_tree!r}"
        )

    ignore_files = _optional_str_tuple(
        assembler.get("ignore_files"), "assembler.ignore_files"
    )
    return CopyAsIsAssembler(
        extensions=extensions,
        preserve_tree=preserve_tree,
        ignore_files=ignore_files,
    )


def _parse_assembler(
    raw_assembler: object,
) -> MergeSubdirsToMdAssembler | CopyAsIsAssembler:
    assembler = _require_mapping(raw_assembler, "assembler")
    assembler_type = assembler.get("type")
    if assembler_type == "merge_subdirs_to_md":
        return _parse_merge_assembler(assembler)
    if assembler_type == "copy_as_is":
        return _parse_copy_assembler(assembler)
    raise IngestError(
        "assembler.type must be 'merge_subdirs_to_md' or 'copy_as_is', "
        f"got {assembler_type!r}"
    )


def _parse_indexing(raw_indexing: object) -> IndexingConfig:
    if raw_indexing is None:
        return IndexingConfig()
    indexing = _require_mapping(raw_indexing, "indexing")

    mode = indexing.get("mode", "auto")
    if mode not in _INDEX_MODES:
        raise IngestError(f"indexing.mode must be one of {_INDEX_MODES}, got {mode!r}")

    batch_size = indexing.get("batch_size", 40)
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise IngestError(
            f"indexing.batch_size must be an integer >= 1, got {batch_size!r}"
        )
    return IndexingConfig(mode=mode, batch_size=batch_size)


def _parse_version(raw_version: object) -> int:
    if (
        isinstance(raw_version, bool)
        or not isinstance(raw_version, int)
        or raw_version != 1
    ):
        raise IngestError(f"version must be the integer 1, got {raw_version!r}")
    return raw_version


# ---------------------------------------------------------------------- public
def load_ingest_spec(spec_path: Path) -> IngestSpec:
    """Parse and validate an ingest manifest, raising ``IngestError`` on any defect."""

    path = Path(spec_path).expanduser()
    if not path.is_file():
        raise IngestError(f"Ingest spec not found or not a file: {path}")
    resolved_spec = path.resolve()
    data = _load_yaml_mapping(resolved_spec)
    spec_dir = resolved_spec.parent

    return IngestSpec(
        spec_path=resolved_spec,
        version=_parse_version(data.get("version")),
        project=_validate_project(data.get("project")),
        subdir=_validate_subdir(data.get("subdir")),
        source=_parse_source(data.get("source"), spec_dir),
        items=_parse_items(data, spec_dir),
        exclude=_parse_exclude(data),
        assembler=_parse_assembler(data.get("assembler")),
        indexing=_parse_indexing(data.get("indexing")),
    )


@dataclass(frozen=True)
class IndexingSummary:
    """Outcome of the two-stage indexing pass."""

    mode: Literal["raw_fts", "both", "none"]
    batches: int
    manifest_registered: int
    fts_indexed: int
    vec_indexed: int
    vec_skipped_disabled: bool


@dataclass(frozen=True)
class IngestReport:
    """Machine-readable summary of one ingest run (``dataclasses.asdict``-safe)."""

    spec_path: str
    vault_root: str
    target_dir: str
    dry_run: bool
    items_matched: int
    files_created: int
    files_skipped_existing: int
    files_skipped_empty: int
    missing_items: list[str]
    total_chars: int
    indexing: IndexingSummary


@dataclass
class _Counters:
    files_created: int = 0
    files_skipped_existing: int = 0
    files_skipped_empty: int = 0
    total_chars: int = 0


# ------------------------------------------------------------- path safety
def _assert_within(path: Path, root_resolved: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise IngestError(f"{label} escapes the source root: {path}")
    return resolved


def _assert_safe_target(target_path: Path, raw_dir: Path) -> None:
    """Reject symlinked targets and any ancestor escaping ``raw_dir``."""

    raw_resolved = raw_dir.resolve()
    if target_path.is_symlink():
        raise IngestError(f"refusing to write through symlink: {target_path}")

    current = raw_dir
    for part in target_path.relative_to(raw_dir).parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise IngestError(f"target directory is a symlink: {current}")
        if current.exists() and not current.resolve().is_relative_to(raw_resolved):
            raise IngestError(f"target directory escapes the raw directory: {current}")

    if not target_path.resolve().is_relative_to(raw_resolved):
        raise IngestError(f"target path escapes the raw directory: {target_path}")


def _validate_output_name(name: str) -> None:
    if (
        not name
        or name in (".", "..")
        or name.startswith(".")
        or any(char in name for char in _BAD_NAME_CHARS)
    ):
        raise IngestError(f"unsafe output name derived from source entry: {name!r}")


# --------------------------------------------------------------- scanning
def _natural_sort_key(rel_posix: str) -> tuple[tuple[tuple[int, object], ...], ...]:
    """Type-tagged natural key: digits sort as ``(0, int)``, text as ``(1, str)``."""

    key: list[tuple[tuple[int, object], ...]] = []
    for segment in rel_posix.split("/"):
        tokens = _NATURAL_SPLIT.split(segment)
        key.append(
            tuple((0, int(token)) if token.isdigit() else (1, token) for token in tokens)
        )
    return tuple(key)


def _is_excluded(name: str, patterns: tuple[str, ...]) -> bool:
    return any(
        name == pattern or fnmatch.fnmatch(name, pattern) for pattern in patterns
    )


def _iter_first_level(scan_root: Path) -> list[Path]:
    root_resolved = scan_root.resolve()
    entries: list[Path] = []
    for entry in sorted(scan_root.iterdir(), key=lambda item: item.name):
        if entry.name.startswith("."):
            continue
        _assert_within(entry, root_resolved, f"source entry {entry.name!r}")
        entries.append(entry)
    return entries


def _match_entries(
    spec: IngestSpec, scan_root: Path
) -> tuple[list[Path], list[str]]:
    entries = _iter_first_level(scan_root)
    wants_dirs = isinstance(spec.assembler, MergeSubdirsToMdAssembler)
    matched: list[Path] = []
    missing: list[str] = []

    for pattern in spec.items:
        if any(char in pattern for char in _GLOB_CHARS):
            for entry in entries:
                if fnmatch.fnmatch(entry.name, pattern) and (
                    not wants_dirs or entry.is_dir()
                ):
                    matched.append(entry)
            continue
        hit = next(
            (
                entry
                for entry in entries
                if entry.name == pattern and (not wants_dirs or entry.is_dir())
            ),
            None,
        )
        if hit is None:
            missing.append(pattern)
        else:
            matched.append(hit)

    selected: list[Path] = []
    seen: set[str] = set()
    for entry in matched:
        if entry.name in seen or _is_excluded(entry.name, spec.exclude):
            continue
        seen.add(entry.name)
        selected.append(entry)
    return selected, list(dict.fromkeys(missing))


def _read_text(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise IngestError(f"cannot read {path}: {exc}") from exc
    return raw.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _first_nonempty_line(path: Path) -> str | None:
    for line in _read_text(path).split("\n"):
        if line.strip():
            return line.strip()
    return None


def _chapter_title(rel_posix: str, file_pattern: str) -> str:
    pieces = list(PurePosixPath(rel_posix).parts)
    if not pieces:
        return rel_posix
    if (
        len(pieces) > 1
        and not any(char in file_pattern for char in _GLOB_CHARS)
        and pieces[-1] == file_pattern
    ):
        pieces = pieces[:-1]
    else:
        pieces[-1] = PurePosixPath(pieces[-1]).stem
    return " / ".join(pieces)


def _walk_files(
    entry: Path, root_resolved: Path
) -> Iterator[tuple[str, Path]]:
    """Yield ``(rel_posix, path)`` for non-hidden files below ``entry``."""

    if entry.is_file():
        _assert_within(entry, root_resolved, f"source file {entry.name!r}")
        yield entry.name, entry
        return

    for dirpath, dirnames, filenames in os.walk(entry, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for dirname in dirnames:
            _assert_within(
                Path(dirpath) / dirname,
                root_resolved,
                f"source directory {dirname!r}",
            )
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            path = Path(dirpath) / filename
            _assert_within(path, root_resolved, f"source file {filename!r}")
            yield path.relative_to(entry).as_posix(), path


# --------------------------------------------------------------- assemblers
def _merge_entry(
    entry: Path,
    *,
    spec: IngestSpec,
    assembler: MergeSubdirsToMdAssembler,
    raw_dir: Path,
    target_dir: Path,
    scan_root_resolved: Path,
    manifest_files: set[str],
    counters: _Counters,
    dry_run: bool,
) -> None:
    _validate_output_name(entry.name)
    target_path = target_dir / f"{entry.name}.md"
    _assert_safe_target(target_path, raw_dir)
    if target_path.exists() or target_path.relative_to(raw_dir).as_posix() in manifest_files:
        counters.files_skipped_existing += 1
        return

    candidates: list[tuple[str, Path]] = []
    for rel_posix, path in _walk_files(entry, scan_root_resolved):
        if any(fnmatch.fnmatch(path.name, pat) for pat in assembler.ignore_files):
            continue
        if assembler.metadata_file is not None and path.name == assembler.metadata_file:
            continue
        candidates.append((rel_posix, path))

    selected = [
        item for item in candidates if fnmatch.fnmatch(item[1].name, assembler.file_pattern)
    ]
    if not selected and assembler.fallback_pattern is not None:
        selected = [
            item
            for item in candidates
            if fnmatch.fnmatch(item[1].name, assembler.fallback_pattern)
        ]

    if assembler.sort == "natural":
        selected.sort(key=lambda item: _natural_sort_key(item[0]))
    else:
        selected.sort(key=lambda item: item[0])

    header: list[str] = [f"# {entry.name}"]
    if assembler.header_source_label:
        header.append(f"- **Source**: {assembler.header_source_label}")
    if assembler.metadata_file is not None:
        metadata_path = entry / assembler.metadata_file
        if metadata_path.is_file():
            _assert_within(
                metadata_path, scan_root_resolved, "metadata file"
            )
            first_line = _first_nonempty_line(metadata_path)
            if first_line:
                header.append(f"- **Metadata**: {first_line}")

    chapters: list[tuple[str, str]] = []
    for rel_posix, path in selected:
        text = _read_text(path)
        if not text.strip():
            continue
        chapters.append((_chapter_title(rel_posix, assembler.file_pattern), text.strip()))

    if not chapters:
        counters.files_skipped_empty += 1
        return

    blocks = ["\n".join(header)]
    heading = "#" * assembler.heading_level
    for title, text in chapters:
        blocks.append(f"{heading} {title}\n\n{text}")
    document = "\n\n".join(blocks) + "\n"

    counters.total_chars += len(document)
    if dry_run:
        return
    atomic_write_text(target_path, document)
    counters.files_created += 1


def _copy_eligible(path: Path, assembler: CopyAsIsAssembler) -> bool:
    if any(fnmatch.fnmatch(path.name, pat) for pat in assembler.ignore_files):
        return False
    return path.suffix.lower() in assembler.extensions


def _collect_copy_pairs(
    entry: Path, assembler: CopyAsIsAssembler, root_resolved: Path
) -> list[tuple[Path, str]]:
    if entry.is_file():
        return [(entry, entry.name)] if _copy_eligible(entry, assembler) else []

    pairs: list[tuple[Path, str]] = []
    for rel_posix, path in _walk_files(entry, root_resolved):
        if not _copy_eligible(path, assembler):
            continue
        if assembler.preserve_tree:
            pairs.append((path, f"{entry.name}/{rel_posix}"))
        else:
            pairs.append((path, path.name))
    pairs.sort(key=lambda item: item[1])
    return pairs


def _copy_entry(
    entry: Path,
    pairs: list[tuple[Path, str]],
    *,
    raw_dir: Path,
    target_dir: Path,
    manifest_files: set[str],
    counters: _Counters,
    dry_run: bool,
) -> None:
    for source_path, out_rel in pairs:
        target_path = target_dir.joinpath(*PurePosixPath(out_rel).parts)
        _assert_safe_target(target_path, raw_dir)
        if (
            target_path.exists()
            or target_path.relative_to(raw_dir).as_posix() in manifest_files
        ):
            counters.files_skipped_existing += 1
            continue
        text = _read_text(source_path)
        if not text.strip():
            counters.files_skipped_empty += 1
            continue
        counters.total_chars += len(text)
        if dry_run:
            continue
        atomic_write_text(target_path, text)
        counters.files_created += 1


# ------------------------------------------------------------------ sources
def _git(args: list[str], *, label: str) -> None:
    completed = subprocess.run(args, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()[:500]
        raise IngestError(
            f"{label} failed (exit {completed.returncode}): {detail}"
        )


def _clone_sparse(source: GitSparseSource, spec: IngestSpec, tmp_repo: Path) -> None:
    if shutil.which("git") is None:
        raise IngestError("git executable not found on PATH")

    has_glob = any(any(char in pat for char in _GLOB_CHARS) for pat in spec.items)
    narrow_to_subdirs = (
        isinstance(spec.assembler, MergeSubdirsToMdAssembler) and not has_glob
    )
    # Cone-mode sparse checkout rejects single files and mangles ``.``; only use
    # it when we genuinely narrow the tree to directories.
    use_sparse = narrow_to_subdirs or source.root_path != "."

    clone_args = ["git", "clone", "--depth", "1", "--filter=blob:none"]
    if use_sparse:
        clone_args.append("--sparse")
    if source.ref is not None:
        clone_args.extend(["--branch", source.ref])
    clone_args.extend(["--", source.repo, str(tmp_repo)])
    _git(clone_args, label="git clone")

    if not use_sparse:
        return

    if narrow_to_subdirs:
        sparse_paths = [
            item if source.root_path == "." else f"{source.root_path}/{item}"
            for item in spec.items
        ]
    else:
        sparse_paths = [source.root_path]
    _git(
        ["git", "-C", str(tmp_repo), "sparse-checkout", "set", "--", *sparse_paths],
        label="git sparse-checkout",
    )


@contextmanager
def _open_scan_root(spec: IngestSpec) -> Iterator[Path]:
    if isinstance(spec.source, LocalDirSource):
        if not spec.source.path.is_dir():
            raise IngestError(
                f"source.path is not a directory: {spec.source.path}"
            )
        yield spec.source.path.resolve()
        return

    source = spec.source
    with tempfile.TemporaryDirectory(prefix="okf-grid-ingest-") as tmp:
        tmp_repo = Path(tmp) / "repo"
        _clone_sparse(source, spec, tmp_repo)
        scan_root = tmp_repo if source.root_path == "." else tmp_repo / source.root_path
        if not scan_root.is_dir() or not scan_root.resolve().is_relative_to(
            tmp_repo.resolve()
        ):
            raise IngestError(f"source.root_path is outside the clone: {source.root_path}")
        yield scan_root.resolve()


# ----------------------------------------------------------------- manifest
def _read_manifest_files(manifest_path: Path) -> set[str]:
    if not manifest_path.exists():
        return set()
    try:
        raw_text = manifest_path.read_text(encoding="utf-8").removeprefix("\ufeff")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IngestError(
            f"Cannot parse raw manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(data, dict):
        raise IngestError(f"raw manifest {manifest_path} must be a JSON object")
    files = data.get("files")
    if files is not None and not isinstance(files, dict):
        raise IngestError(
            f"raw manifest {manifest_path} 'files' must be a JSON object"
        )
    return set((files or {}).keys())


# ----------------------------------------------------------------- indexing
def _effective_mode(runtime: VaultRuntime, spec: IngestSpec) -> str:
    if spec.indexing.mode != "auto":
        return spec.indexing.mode
    if runtime.config.raw_index_mode.get(spec.project, "hybrid") == "fts_only":
        return "raw_fts"
    return "both"


def _index_new_documents(
    runtime: VaultRuntime,
    spec: IngestSpec,
    *,
    batch_size: int,
    progress_cb: Callable[[str], None] | None,
) -> IndexingSummary:
    mode = _effective_mode(runtime, spec)
    batches = 0
    manifest_registered = 0
    fts_indexed = 0
    vec_indexed = 0

    stage = 0
    while True:
        stage += 1
        if stage > _MAX_INDEX_BATCHES:
            raise IngestError("exceeded the maximum number of FTS indexing batches")
        result = runtime.raw_indexer.reindex_raw(stage="fts", max_files=batch_size)
        batch_manifest = int(result.get("manifest_registered", 0))
        batch_fts = int(result.get("fts_indexed", 0))
        manifest_registered += batch_manifest
        fts_indexed += batch_fts
        if batch_fts > 0 or batch_manifest > 0:
            batches += 1
            if progress_cb is not None:
                progress_cb(
                    f"fts batch {batches}: indexed={batch_fts} "
                    f"registered={batch_manifest} total={fts_indexed}"
                )
        if batch_fts == 0:
            break

    if mode == "both":
        if not (runtime.embeddings.enabled and runtime.store.vector_backend.enabled):
            return IndexingSummary(
                mode="both",
                batches=batches,
                manifest_registered=manifest_registered,
                fts_indexed=fts_indexed,
                vec_indexed=0,
                vec_skipped_disabled=True,
            )
        stage = 0
        while True:
            stage += 1
            if stage > _MAX_INDEX_BATCHES:
                raise IngestError("exceeded the maximum number of vector indexing batches")
            result = runtime.raw_indexer.reindex_raw(stage="vec", max_files=batch_size)
            batch_vec = int(result.get("vec_indexed", 0))
            vec_indexed += batch_vec
            if batch_vec > 0:
                batches += 1
                if progress_cb is not None:
                    progress_cb(f"vec batch {batches}: indexed={batch_vec} total={vec_indexed}")
            if batch_vec == 0:
                break

    return IndexingSummary(
        mode=mode,
        batches=batches,
        manifest_registered=manifest_registered,
        fts_indexed=fts_indexed,
        vec_indexed=vec_indexed,
        vec_skipped_disabled=False,
    )


def _format_spec_path(spec: IngestSpec, vault_root: Path) -> str:
    resolved = spec.spec_path.resolve()
    root = Path(vault_root).resolve()
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    return str(spec.spec_path)


# --------------------------------------------------------------------- entry
def run_ingest(
    runtime: VaultRuntime,
    spec: IngestSpec,
    *,
    dry_run: bool = False,
    batch_size_override: int | None = None,
    no_reindex: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> IngestReport:
    """Materialise ``spec`` into ``config.raw_dir`` and optionally index it."""

    batch_size = (
        spec.indexing.batch_size if batch_size_override is None else batch_size_override
    )
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise IngestError(f"batch_size must be an integer >= 1, got {batch_size!r}")

    raw_dir = runtime.config.raw_dir
    manifest_files = _read_manifest_files(raw_dir / "manifest.json")
    target_rel_dir = (
        PurePosixPath(spec.project).as_posix()
        if spec.subdir is None
        else PurePosixPath(spec.project, spec.subdir).as_posix()
    )
    target_dir = raw_dir.joinpath(*PurePosixPath(target_rel_dir).parts)
    counters = _Counters()

    with _open_scan_root(spec) as scan_root:
        scan_root_resolved = scan_root.resolve()
        matched, missing = _match_entries(spec, scan_root)

        if isinstance(spec.assembler, MergeSubdirsToMdAssembler):
            for entry in matched:
                _merge_entry(
                    entry,
                    spec=spec,
                    assembler=spec.assembler,
                    raw_dir=raw_dir,
                    target_dir=target_dir,
                    scan_root_resolved=scan_root_resolved,
                    manifest_files=manifest_files,
                    counters=counters,
                    dry_run=dry_run,
                )
        else:
            assembler = spec.assembler
            collected: list[tuple[Path, list[tuple[Path, str]]]] = [
                (entry, _collect_copy_pairs(entry, assembler, scan_root_resolved))
                for entry in matched
            ]
            out_rels = [out for _, pairs in collected for _, out in pairs]
            duplicates = sorted({out for out in out_rels if out_rels.count(out) > 1})
            if duplicates:
                raise IngestError(
                    "copy_as_is produced conflicting target files: "
                    + ", ".join(duplicates)
                )
            for entry, pairs in collected:
                _copy_entry(
                    entry,
                    pairs,
                    raw_dir=raw_dir,
                    target_dir=target_dir,
                    manifest_files=manifest_files,
                    counters=counters,
                    dry_run=dry_run,
                )

    if dry_run or no_reindex or spec.indexing.mode == "none":
        indexing = IndexingSummary(
            mode="none",
            batches=0,
            manifest_registered=0,
            fts_indexed=0,
            vec_indexed=0,
            vec_skipped_disabled=False,
        )
    else:
        indexing = _index_new_documents(
            runtime,
            spec,
            batch_size=batch_size,
            progress_cb=progress_cb,
        )

    return IngestReport(
        spec_path=_format_spec_path(spec, runtime.config.vault_root),
        vault_root=str(runtime.config.vault_root),
        target_dir=target_rel_dir,
        dry_run=dry_run,
        items_matched=len(matched),
        files_created=counters.files_created,
        files_skipped_existing=counters.files_skipped_existing,
        files_skipped_empty=counters.files_skipped_empty,
        missing_items=missing,
        total_chars=counters.total_chars,
        indexing=indexing,
    )

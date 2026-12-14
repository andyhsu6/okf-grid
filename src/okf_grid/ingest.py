"""Declarative corpus ingest for the ``raw/`` tree (CLI only).

The manifest describes where material comes from (``git_sparse`` / ``local_dir``),
how it is assembled into ``raw/`` documents, and how the index is (re)built.
Parsing is strict: anything ambiguous is rejected before touching the vault.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from ruamel.yaml import YAML, YAMLError

_INDEX_MODES: tuple[str, ...] = ("auto", "raw_fts", "both", "none")
_SORT_MODES: tuple[str, ...] = ("natural", "lexicographic")
_RESERVED_NAMES = frozenset({"manifest.json"})
_BAD_NAME_CHARS = ("/", "\\", "\x00")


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

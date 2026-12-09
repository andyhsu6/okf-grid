"""OKF v0.3 adapter: timestamps, trust tiers, path canonicalization, log/index helpers."""

from __future__ import annotations

import re
import urllib.parse
from collections.abc import Mapping
from datetime import UTC, date, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from ruamel.yaml.comments import CommentedMap

from okf_grid.okf_adapters.base import (
    ACTOR_RE,
    RESERVED_FILENAMES,
    OKFAdapter,
    TrustTier,
    as_list,
    blank,
)
from okf_grid.yaml_io import (
    YAMLFormatError,
    atomic_write_text,
    quote_str,
    read_markdown,
    render_markdown,
)

DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$"
)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LINK_RE = re.compile(r"(?<!!)\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
IMAGE_RE = re.compile(
    r"!\[[^\]]*\]\(\s*<?[^)\s>]+>?(?:\s+\"[^\"]*\")?\s*\)"
)
INLINE_CODE_RE = re.compile(r"`[^`]*`")
SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):(.*)$")

_DATE_HEADER_RE = re.compile(r"^##\s+(\d{4}-\d{2}-\d{2})\s*$")


def _strip_fragment_query(value: str) -> str:
    """Drop ``#fragment`` and ``?query`` suffixes from a link target."""

    cut = len(value)
    for sep in ("#", "?"):
        idx = value.find(sep)
        if idx != -1 and idx < cut:
            cut = idx
    return value[:cut]


def _resolve_segments(base: list[str], segments: list[str]) -> list[str] | None:
    """Resolve POSIX segments against ``base``; return ``None`` on traversal escape."""

    stack = list(base)
    for segment in segments:
        if segment in ("", "."):
            continue
        if segment == "..":
            if not stack:
                return None
            stack.pop()
        else:
            stack.append(segment)
    return stack


class OKFv03Adapter(OKFAdapter):
    """OKF v0.3 behaviour required by the grid engine."""

    version: str = "0.3"

    def is_reserved_or_hidden(self, rel_posix: str) -> bool:
        parts = PurePosixPath(rel_posix).parts
        if not parts:
            return True
        if any(part.startswith(".") for part in parts):
            return True
        return parts[-1] in RESERVED_FILENAMES

    def read_bundle_version(self, wiki_dir: Path) -> str | None:
        index_path = wiki_dir / "index.md"
        if not index_path.is_file():
            return None
        try:
            doc = read_markdown(index_path)
        except (YAMLFormatError, OSError):
            return None
        value = doc.frontmatter.get("okf_version")
        if blank(value):
            return None
        return str(value)

    def parse_utc_timestamp(self, value: Any) -> datetime | None:
        if isinstance(value, datetime):
            if value.tzinfo is None:
                return None
            return value.astimezone(UTC)
        if isinstance(value, date):
            return datetime(value.year, value.month, value.day, tzinfo=UTC)
        if isinstance(value, str):
            text = value.strip()
            try:
                if DATE_RE.match(text):
                    return datetime.fromisoformat(text + "T00:00:00+00:00")
                if DATETIME_RE.match(text):
                    normalized = text.replace("Z", "+00:00").replace("z", "+00:00")
                    return datetime.fromisoformat(normalized).astimezone(UTC)
            except ValueError:
                return None
        return None

    def format_utc_timestamp(self, dt: datetime) -> str:
        if dt.tzinfo is None:
            raise ValueError("Naive datetime cannot be formatted as UTC RFC 3339")
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def compute_trust_tier(self, meta: Mapping[str, Any]) -> TrustTier:
        gen_at: datetime | None = None
        generated = meta.get("generated")
        if isinstance(generated, Mapping):
            gen_at = self.parse_utc_timestamp(generated.get("at"))

        has_current = False
        has_human = False
        for event in as_list(meta.get("verified")):
            if not isinstance(event, Mapping):
                continue
            by = event.get("by")
            if not isinstance(by, str) or ACTOR_RE.match(by) is None:
                continue
            event_at = self.parse_utc_timestamp(event.get("at"))
            if event_at is None:
                continue
            if gen_at is not None and event_at < gen_at:
                continue
            has_current = True
            if by.strip().lower().startswith("human:"):
                has_human = True

        if has_human:
            return "human-reviewed"
        if has_current:
            return "machine-confirmed"
        return "unverified"

    def normalize_target(
        self, source_rel_posix: str, raw_target: str, wiki_root: Path
    ) -> tuple[str, str | None]:
        target = raw_target.strip()

        if target.startswith("raw://"):
            raw_path = urllib.parse.unquote(
                _strip_fragment_query(target[len("raw://") :])
            )
            if "\\" in raw_path:
                return (
                    f"external:{raw_target}",
                    f"Backslash path traversal blocked in target: {raw_target}",
                )
            resolved = _resolve_segments([], raw_path.split("/"))
            if raw_path.startswith("/") or not resolved:
                return (
                    f"external:{target}",
                    f"Path traversal blocked in raw target: {target}",
                )
            return f"raw:{'/'.join(resolved)}", None

        if target.startswith("repo://"):
            repo_path = urllib.parse.unquote(
                _strip_fragment_query(target[len("repo://") :])
            )
            if "\\" in repo_path:
                return (
                    f"external:{raw_target}",
                    f"Backslash path traversal blocked in target: {raw_target}",
                )
            segments = repo_path.split("/")
            repo = segments[0] if segments else ""
            sub_segments = segments[1:]
            resolved = None
            if repo not in ("", ".", ".."):
                resolved = _resolve_segments([], sub_segments)
            if not resolved:
                return (
                    f"external:{target}",
                    f"Path traversal blocked in repo target: {target}",
                )
            return f"repo:{repo}/{'/'.join(resolved)}", None

        lowered = target.lower()
        if lowered.startswith(("http://", "https://")):
            return f"url:{target}", None

        if SCHEME_RE.match(target) or target.startswith("//"):
            return f"external:{target}", None

        wiki_path = urllib.parse.unquote(_strip_fragment_query(target))
        if "\\" in wiki_path:
            return (
                f"external:{raw_target}",
                f"Backslash path traversal blocked in target: {raw_target}",
            )
        if not wiki_path:
            source_posix = PurePosixPath(source_rel_posix).as_posix()
            return f"wiki:{source_posix}", None

        if wiki_path.startswith("/"):
            base: list[str] = []
            segments = wiki_path.split("/")[1:]
        else:
            base = list(PurePosixPath(source_rel_posix).parent.parts)
            segments = wiki_path.split("/")

        resolved = _resolve_segments(base, segments)
        if not resolved:
            return (
                f"external:{target}",
                f"Path traversal blocked in wiki target: {target}",
            )

        norm_posix = "/".join(resolved)
        root = Path(wiki_root).resolve()
        try:
            escaped = not (root / norm_posix).resolve().is_relative_to(root)
        except (OSError, ValueError):
            escaped = False
        if escaped:
            return (
                f"external:{target}",
                f"Path traversal blocked in wiki target: {target}",
            )
        return f"wiki:{norm_posix}", None

    def extract_body_links(self, body: str) -> list[str]:
        targets: list[str] = []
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
            cleaned = INLINE_CODE_RE.sub("", line)
            cleaned = IMAGE_RE.sub("", cleaned)
            for match in LINK_RE.finditer(cleaned):
                target = match.group(1)
                if target.startswith("#"):
                    continue
                targets.append(target)
        return targets


_DEFAULT_ADAPTER = OKFv03Adapter()


def is_reserved_or_hidden(rel_posix: str) -> bool:
    return _DEFAULT_ADAPTER.is_reserved_or_hidden(rel_posix)


def parse_utc_timestamp(value: Any) -> datetime | None:
    return _DEFAULT_ADAPTER.parse_utc_timestamp(value)


def format_utc_timestamp(dt: datetime) -> str:
    return _DEFAULT_ADAPTER.format_utc_timestamp(dt)


def compute_trust_tier(meta: Mapping[str, Any]) -> TrustTier:
    return _DEFAULT_ADAPTER.compute_trust_tier(meta)


def normalize_target(
    source_rel_posix: str, raw_target: str, wiki_root: Path
) -> tuple[str, str | None]:
    return _DEFAULT_ADAPTER.normalize_target(source_rel_posix, raw_target, wiki_root)


def extract_body_links(body: str) -> list[str]:
    return _DEFAULT_ADAPTER.extract_body_links(body)


def init_log_file(wiki_dir: Path) -> Path:
    path = wiki_dir / "log.md"
    if not path.exists():
        atomic_write_text(path, "# Log\n")
    return path


def _parse_log(text: str) -> tuple[list[str], dict[str, list[str]]]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    first_header: int | None = None
    for idx, line in enumerate(lines):
        if _DATE_HEADER_RE.match(line):
            first_header = idx
            break

    if first_header is None:
        preamble = list(lines)
        while preamble and not preamble[-1].strip():
            preamble.pop()
        return preamble, {}

    preamble = lines[:first_header]
    while preamble and not preamble[-1].strip():
        preamble.pop()

    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in lines[first_header:]:
        header_match = _DATE_HEADER_RE.match(line)
        if header_match:
            current = header_match.group(1)
            sections.setdefault(current, [])
            continue
        if current is not None and line.strip():
            sections[current].append(line.rstrip())

    return preamble, sections


def prepend_log_entry(
    wiki_dir: Path, entry_line: str, now_utc: datetime | None = None
) -> Path:
    if now_utc is not None and now_utc.tzinfo is None:
        raise ValueError("Naive datetime cannot be used in prepend_log_entry")

    path = wiki_dir / "log.md"
    if path.is_file():
        text = path.read_text(encoding="utf-8")
    else:
        text = "# Log\n"

    preamble, sections = _parse_log(text)
    if not preamble:
        preamble = ["# Log"]

    now = now_utc or datetime.now(UTC)
    date_str = now.astimezone(UTC).strftime("%Y-%m-%d")

    entry = " ".join(part.strip() for part in entry_line.splitlines() if part.strip())
    if not entry.startswith("- "):
        entry = f"- {entry}"

    sections.setdefault(date_str, [])
    sections[date_str].insert(0, entry)

    parts = list(preamble)
    for day in sorted(sections, reverse=True):
        parts.append("")
        parts.append(f"## {day}")
        parts.extend(sections[day])

    output = "\n".join(parts).rstrip("\n") + "\n"
    atomic_write_text(path, output)
    return path


def generate_root_index(
    wiki_dir: Path, title: str | None = None, description: str | None = None
) -> Path:
    wiki_dir = Path(wiki_dir)
    index_path = wiki_dir / "index.md"

    if index_path.is_file():
        try:
            existing = read_markdown(index_path)
            frontmatter = existing.frontmatter
        except (YAMLFormatError, OSError):
            frontmatter = CommentedMap()
    else:
        frontmatter = CommentedMap()

    if blank(frontmatter.get("okf_version")):
        frontmatter["okf_version"] = quote_str("0.3")

    if title is not None:
        frontmatter["title"] = title
    elif "title" not in frontmatter:
        frontmatter["title"] = "Knowledge Base"

    if description is not None:
        frontmatter["description"] = description

    entries: list[str] = []
    for md_path in sorted(wiki_dir.rglob("*.md")):
        rel_posix = md_path.relative_to(wiki_dir).as_posix()
        if is_reserved_or_hidden(rel_posix):
            continue
        try:
            card = read_markdown(md_path)
            card_meta: Mapping[str, Any] = card.frontmatter
        except (YAMLFormatError, OSError):
            card_meta = {}

        card_title = card_meta.get("title")
        if not isinstance(card_title, str) or not card_title.strip():
            card_title = md_path.stem
        card_type = card_meta.get("type")

        line = f"- [{card_title}]({rel_posix})"
        if isinstance(card_type, str) and card_type.strip():
            line += f" ({card_type.strip()})"
        entries.append(line)

    heading = frontmatter.get("title")
    body_lines = [f"# {heading}", ""]
    body_lines.extend(entries)
    body = "\n".join(body_lines).rstrip("\n") + "\n"

    atomic_write_text(index_path, render_markdown(frontmatter, body))
    return index_path

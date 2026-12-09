"""Lossless Markdown + YAML frontmatter IO for okf-grid."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.constructor import DuplicateKeyError
from ruamel.yaml.scalarstring import DoubleQuotedScalarString


class YAMLFormatError(ValueError):
    """Raised when YAML frontmatter is invalid or malformed."""


@dataclass
class ParsedDocument:
    """Result of parsing a Markdown file with optional YAML frontmatter."""

    frontmatter: CommentedMap
    body: str
    raw_text: str
    sha256: str
    has_frontmatter: bool


def create_rt_yaml() -> YAML:
    """Return a round-trip ``YAML`` instance tuned for frontmatter fidelity."""

    yaml = YAML(typ="rt")
    yaml.preserve_quotes = True
    yaml.allow_duplicate_keys = False
    yaml.width = 4096
    return yaml


def quote_str(value: str) -> DoubleQuotedScalarString:
    """Wrap ``value`` so it always renders as a double-quoted YAML scalar."""

    return DoubleQuotedScalarString(value)


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of the raw bytes on disk."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_markdown(path: Path) -> ParsedDocument:
    """Parse a Markdown file into frontmatter, body, and integrity metadata."""

    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw_text = raw_bytes.decode("utf-8").removeprefix("\ufeff")

    text_lf = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text_lf.split("\n")

    if not lines or lines[0] != "---":
        return ParsedDocument(
            frontmatter=CommentedMap(),
            body=text_lf,
            raw_text=raw_text,
            sha256=sha256,
            has_frontmatter=False,
        )

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx] == "---":
            closing_idx = idx
            break
    if closing_idx is None:
        raise YAMLFormatError("Missing closing frontmatter delimiter '---'")

    block = "\n".join(lines[1:closing_idx])
    yaml = create_rt_yaml()
    try:
        loaded = yaml.load(block)
    except DuplicateKeyError as exc:
        raise YAMLFormatError(f"Duplicate key in YAML frontmatter: {exc}") from exc
    except YAMLError as exc:
        raise YAMLFormatError(f"Invalid YAML frontmatter: {exc}") from exc

    if loaded is None:
        frontmatter = CommentedMap()
    elif isinstance(loaded, CommentedMap):
        frontmatter = loaded
    elif isinstance(loaded, Mapping):
        frontmatter = CommentedMap(loaded)
    else:
        raise YAMLFormatError("Frontmatter must be a YAML mapping")

    body = "\n".join(lines[closing_idx + 1 :])
    return ParsedDocument(
        frontmatter=frontmatter,
        body=body,
        raw_text=raw_text,
        sha256=sha256,
        has_frontmatter=True,
    )


def render_markdown(frontmatter: CommentedMap, body: str) -> str:
    """Render frontmatter and body back into a Markdown document."""

    body_norm = body.replace("\r\n", "\n").replace("\r", "\n")

    if len(frontmatter) == 0:
        header = "---\n---\n"
    else:
        yaml = create_rt_yaml()
        buf = io.StringIO()
        yaml.dump(frontmatter, buf)
        yaml_out = buf.getvalue()
        if not yaml_out.endswith("\n"):
            yaml_out += "\n"
        header = f"---\n{yaml_out}---\n"

    if body_norm and not body_norm.endswith("\n"):
        body_norm += "\n"
    return header + body_norm


def atomic_write_text(path: Path, text: str) -> str:
    """Atomically write ``text`` to ``path`` and return its SHA-256 digest."""

    path.parent.mkdir(parents=True, exist_ok=True)
    data = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")

    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return hashlib.sha256(data).hexdigest()

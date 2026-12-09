"""Abstract OKF adapter protocol shared across OKF versions."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

ACTOR_RE: re.Pattern[str] = re.compile(r"^([^\s/:]+/\S+|[A-Za-z][A-Za-z0-9+.-]*:\S+)$")
RESERVED_FILENAMES: frozenset[str] = frozenset({"index.md", "log.md"})

TrustTier = Literal["unverified", "machine-confirmed", "human-reviewed"]


def blank(value: Any) -> bool:
    """Return ``True`` when ``value`` is one of the OKF §11.2 empty forms."""

    return value is None or value == "" or value == []


def as_list(value: Any) -> list[Any]:
    """Coerce a possibly-scalar value into a list per OKF §11.2 tolerance."""

    if blank(value):
        return []
    if isinstance(value, list):
        return list(value)
    return [value]


class OKFAdapter(ABC):
    """Version-specific OKF behaviour required by the grid engine."""

    version: str

    @abstractmethod
    def is_reserved_or_hidden(self, rel_posix: str) -> bool:
        """Return ``True`` for reserved filenames or hidden paths."""

    @abstractmethod
    def read_bundle_version(self, wiki_dir: Path) -> str | None:
        """Read the bundle's declared OKF version, if any."""

    @abstractmethod
    def parse_utc_timestamp(self, value: Any) -> datetime | None:
        """Parse an OKF timestamp value into an aware UTC datetime."""

    @abstractmethod
    def format_utc_timestamp(self, dt: datetime) -> str:
        """Format an aware datetime as an OKF UTC timestamp string."""

    @abstractmethod
    def compute_trust_tier(self, meta: Mapping[str, Any]) -> TrustTier:
        """Derive the trust tier from a document's frontmatter mapping."""

    @abstractmethod
    def normalize_target(
        self, source_rel_posix: str, raw_target: str, wiki_root: Path
    ) -> tuple[str, str | None]:
        """Resolve a raw link target to (normalized_target, warning_or_none)."""

    @abstractmethod
    def extract_body_links(self, body: str) -> list[str]:
        """Extract raw link targets from a Markdown body."""

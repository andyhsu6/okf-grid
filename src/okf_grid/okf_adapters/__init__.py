"""OKF version adapters."""

from __future__ import annotations

from pathlib import Path

from okf_grid.okf_adapters.base import (
    ACTOR_RE,
    RESERVED_FILENAMES,
    OKFAdapter,
    TrustTier,
    as_list,
    blank,
)
from okf_grid.okf_adapters.v0_3 import (
    OKFv03Adapter,
    compute_trust_tier,
    extract_body_links,
    format_utc_timestamp,
    generate_root_index,
    init_log_file,
    is_reserved_or_hidden,
    normalize_target,
    parse_utc_timestamp,
    prepend_log_entry,
)

__all__ = [
    "ACTOR_RE",
    "RESERVED_FILENAMES",
    "OKFAdapter",
    "OKFv03Adapter",
    "TrustTier",
    "as_list",
    "blank",
    "compute_trust_tier",
    "extract_body_links",
    "format_utc_timestamp",
    "generate_root_index",
    "get_adapter",
    "init_log_file",
    "is_reserved_or_hidden",
    "normalize_target",
    "parse_utc_timestamp",
    "prepend_log_entry",
    "read_bundle_adapter",
]


def get_adapter(okf_version: str | None) -> tuple[OKFAdapter, str | None]:
    """Return the adapter for ``okf_version`` plus an optional best-effort warning."""

    if okf_version is None or okf_version == "0.3":
        return OKFv03Adapter(), None
    suffix = "using OKF v0.3 adapter in best-effort mode"
    return OKFv03Adapter(), f"Bundle okf_version {okf_version!r} is not 0.3; {suffix}"


def read_bundle_adapter(wiki_dir: Path) -> tuple[OKFAdapter, str | None, str | None]:
    """Read the bundle's declared version and return its adapter and warning."""

    declared = OKFv03Adapter().read_bundle_version(wiki_dir)
    adapter, warning = get_adapter(declared)
    return adapter, declared, warning

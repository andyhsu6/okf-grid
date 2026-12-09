"""Tests for OKF v0.3 adapter helpers and lossless Markdown/YAML IO."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from okf_grid.okf_adapters import (
    OKFv03Adapter,
    compute_trust_tier,
    extract_body_links,
    generate_root_index,
    get_adapter,
    init_log_file,
    is_reserved_or_hidden,
    normalize_target,
    parse_utc_timestamp,
    prepend_log_entry,
)
from okf_grid.yaml_io import (
    YAMLFormatError,
    file_sha256,
    read_markdown,
    render_markdown,
)


def test_roundtrip_preserves_unknown_keys_comments_and_bom_crlf_sha256(
    tmp_path: Path,
) -> None:
    path = tmp_path / "card.md"
    path.write_text(
        "---\n"
        'title: "Old"  # keep this comment\n'
        'okf_version: "0.3"\n'
        "x-other-tool:\n"
        "  enabled: true\n"
        "---\n"
        "Body text\n",
        encoding="utf-8",
    )

    doc = read_markdown(path)
    assert doc.frontmatter["title"] == "Old"
    assert doc.frontmatter["x-other-tool"]["enabled"] is True

    doc.frontmatter["title"] = "New"
    rendered = render_markdown(doc.frontmatter, doc.body)

    assert "x-other-tool" in rendered
    assert "enabled: true" in rendered
    assert "# keep this comment" in rendered

    bom_crlf = tmp_path / "bom.md"
    raw = "\ufeff---\r\ntitle: \"Bom\"\r\nokf_version: \"0.3\"\r\n---\r\nHello\r\n"
    bom_crlf.write_bytes(raw.encode("utf-8"))

    parsed = read_markdown(bom_crlf)
    assert parsed.frontmatter["title"] == "Bom"
    assert parsed.body == "Hello\n"
    assert parsed.sha256 == file_sha256(bom_crlf)


def test_duplicate_yaml_keys_raise_error(tmp_path: Path) -> None:
    path = tmp_path / "dup.md"
    path.write_text(
        "---\n"
        'title: "First"\n'
        'title: "Second"\n'
        "---\n"
        "Body\n",
        encoding="utf-8",
    )

    with pytest.raises(YAMLFormatError):
        read_markdown(path)


def test_timestamp_accepts_str_datetime_and_date(tmp_path: Path) -> None:
    expected = datetime(2026, 12, 9, 10, 0, 0, tzinfo=UTC)

    assert parse_utc_timestamp("2026-12-09T10:00:00Z") == expected
    assert parse_utc_timestamp("2026-12-09") == datetime(
        2026, 12, 9, 0, 0, 0, tzinfo=UTC
    )
    assert parse_utc_timestamp(datetime(2026, 12, 9, 10, 0, 0, tzinfo=UTC)) == expected
    assert parse_utc_timestamp(date(2026, 12, 9)) == datetime(
        2026, 12, 9, 0, 0, 0, tzinfo=UTC
    )

    assert parse_utc_timestamp(datetime(2026, 12, 9, 10, 0, 0)) is None

    native = tmp_path / "native.md"
    native.write_text("---\nts: 2026-12-09T10:00:00Z\n---\n", encoding="utf-8")
    native_value = read_markdown(native).frontmatter["ts"]
    parsed_native = parse_utc_timestamp(native_value)
    assert parsed_native is not None
    assert parsed_native.astimezone(UTC) == expected


def test_trust_tier_rules_and_version_adapter_routing() -> None:
    generated = {"at": "2026-12-09T00:00:00Z"}

    assert (
        compute_trust_tier(
            {
                "generated": generated,
                "verified": {"by": "human:alice", "at": "2026-12-09T01:00:00Z"},
            }
        )
        == "human-reviewed"
    )
    assert (
        compute_trust_tier(
            {
                "generated": generated,
                "verified": {"by": "human:alice", "at": "2026-12-08T00:00:00Z"},
            }
        )
        == "unverified"
    )
    assert (
        compute_trust_tier({"verified": {"by": "team:qa", "at": "2026-12-09T00:00:00Z"}})
        == "machine-confirmed"
    )
    assert (
        compute_trust_tier({"verified": {"by": "process:ci", "at": "2026-12-09T00:00:00Z"}})
        == "machine-confirmed"
    )
    assert compute_trust_tier({}) == "unverified"
    assert (
        compute_trust_tier({"verified": {"by": "human:bob", "at": "2026-12-09T00:00:00Z"}})
        == "human-reviewed"
    )

    adapter, warning = get_adapter("0.3")
    assert isinstance(adapter, OKFv03Adapter)
    assert warning is None

    adapter_none, warning_none = get_adapter(None)
    assert isinstance(adapter_none, OKFv03Adapter)
    assert warning_none is None

    adapter_high, warning_high = get_adapter("0.4")
    assert isinstance(adapter_high, OKFv03Adapter)
    assert warning_high is not None


def test_normalize_target_namespaces_fragments_and_traversal_block(tmp_path: Path) -> None:
    wiki_root = tmp_path / "wiki"
    wiki_root.mkdir()

    assert normalize_target("td/u.md", "../shared/a.md#sec", wiki_root) == (
        "wiki:shared/a.md",
        None,
    )
    assert normalize_target("td/u.md", "/td/u%202.md", wiki_root) == (
        "wiki:td/u 2.md",
        None,
    )
    assert normalize_target("td/u.md", "raw://hist/s.txt", wiki_root) == (
        "raw:hist/s.txt",
        None,
    )
    assert normalize_target("td/u.md", "repo://td/a.tres", wiki_root) == (
        "repo:td/a.tres",
        None,
    )
    assert normalize_target("td/u.md", "https://example.com/a", wiki_root) == (
        "url:https://example.com/a",
        None,
    )

    for source, raw in (
        ("u.md", "../../../etc/passwd"),
        ("u.md", "raw://../secret.txt"),
        ("u.md", "repo://td/../../etc/passwd"),
        ("u.md", "raw://hist/%5C..%5Csecret.txt"),
        ("u.md", "repo://td/%5C..%5Cescape.md"),
        ("u.md", "%5C..%5Cescape.md"),
    ):
        target, warning = normalize_target(source, raw, wiki_root)
        assert target.startswith("external:"), (source, raw, target)
        assert warning is not None, (source, raw)


def test_prepend_log_entry_newest_date_first(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()

    log_path = init_log_file(wiki)
    assert log_path == wiki / "log.md"

    prepend_log_entry(wiki, "first entry", now_utc=datetime(2026, 12, 8, 12, tzinfo=UTC))
    prepend_log_entry(wiki, "second entry", now_utc=datetime(2026, 12, 9, 12, tzinfo=UTC))

    text = (wiki / "log.md").read_text(encoding="utf-8")
    assert not text.startswith("---")
    assert "## 2026-12-09" in text
    assert "## 2026-12-08" in text
    assert text.index("## 2026-12-09") < text.index("## 2026-12-08")
    assert "- second entry" in text
    assert "- first entry" in text

    prepend_log_entry(wiki, "third entry", now_utc=datetime(2026, 12, 9, 13, tzinfo=UTC))
    text2 = (wiki / "log.md").read_text(encoding="utf-8")
    assert text2.index("- third entry") < text2.index("- second entry")
    assert text2.index("- second entry") < text2.index("## 2026-12-08")

    prepend_log_entry(
        wiki,
        "multi\nline\nentry",
        now_utc=datetime(2026, 12, 9, 14, tzinfo=UTC),
    )
    text3 = (wiki / "log.md").read_text(encoding="utf-8")
    assert "- multi line entry" in text3
    assert "\nline\n" not in text3

    with pytest.raises(ValueError):
        prepend_log_entry(wiki, "naive", now_utc=datetime(2026, 12, 9, 15))


def test_generate_root_index_preserves_frontmatter(tmp_path: Path) -> None:
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    (wiki / "docs").mkdir()
    (wiki / "docs" / "a.md").write_text(
        "---\ntitle: Alpha\ntype: concept\n---\nBody\n",
        encoding="utf-8",
    )
    (wiki / "index.md").write_text(
        "---\n"
        'okf_version: "0.3"\n'
        'title: "My Wiki"\n'
        'description: "Desc"\n'
        "x-bundle-meta:\n"
        "  owner: team\n"
        "---\n"
        "# My Wiki\n",
        encoding="utf-8",
    )

    index_path = generate_root_index(wiki)
    assert index_path == wiki / "index.md"

    doc = read_markdown(index_path)
    assert doc.frontmatter["okf_version"] == "0.3"
    assert doc.frontmatter["title"] == "My Wiki"
    assert doc.frontmatter["description"] == "Desc"
    assert doc.frontmatter["x-bundle-meta"]["owner"] == "team"
    assert "docs/a.md" in doc.body
    assert "Alpha" in doc.body


def test_is_reserved_or_hidden_rules() -> None:
    assert is_reserved_or_hidden("index.md") is True
    assert is_reserved_or_hidden("log.md") is True
    assert is_reserved_or_hidden(".hidden/card.md") is True
    assert is_reserved_or_hidden("") is True
    assert is_reserved_or_hidden("td/card.md") is False


def test_extract_body_links_skips_code_and_anchors() -> None:
    lines = [
        "[ok](a.md) and [anchor](#frag)",
        "```",
        "[in code](ignored.md)",
        "```",
        "    [indented](also-ignored.md)",
        "inline `[code span](span.md)` here",
        "![image](img.png)",
        '![badge](badge.svg "title")',
    ]
    body = "\n".join(lines)
    links = extract_body_links(body)
    assert links == ["a.md"]


def test_extract_body_links_handles_wrapped_images_and_indented_fence() -> None:
    assert extract_body_links("[![alt](img.png)](page.md)") == ["page.md"]
    assert extract_body_links("![alt](img.png)") == []

    lines = [
        "    ```",
        "    [in indented fence](in.md)",
        "    ```",
        "[ok](out.md)",
    ]
    body = "\n".join(lines)
    assert extract_body_links(body) == ["out.md"]

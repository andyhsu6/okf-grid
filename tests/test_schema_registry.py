"""Tests for the layered schema registry, null auto-fill, and alias extraction."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from okf_grid.schema_registry import (
    CANONICAL_TYPES,
    SchemaGateError,
    SchemaRegistry,
    normalize_alias,
)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_all_six_builtin_canonical_schemas_load_and_roundtrip_nulls() -> None:
    registry = SchemaRegistry(vault_schemas_dir=None)

    assert len(CANONICAL_TYPES) == 6

    for card_type in CANONICAL_TYPES:
        match = registry.resolve("any-project", card_type)
        assert match is not None
        assert match.layer == "canonical"
        assert match.uri == f"schema://canonical/{card_type}"

        properties = match.schema["properties"]
        filled, warnings = registry.validate_and_fill_attrs("any-project", card_type, {})

        assert warnings == []
        assert list(filled.keys()) == list(properties.keys())
        assert all(value is None for value in filled.values())

        validator = Draft202012Validator(match.schema)
        assert list(validator.iter_errors(filled)) == []

        refilled, rewarnings = registry.validate_and_fill_attrs(
            "any-project", card_type, filled
        )
        assert rewarnings == []
        assert refilled == filled


def test_additional_properties_rejected_outside_ext() -> None:
    registry = SchemaRegistry(vault_schemas_dir=None)

    with pytest.raises(SchemaGateError) as excinfo:
        registry.validate_and_fill_attrs("proj", "person", {"typo_field": 1})

    assert excinfo.value.errors
    assert "Additional properties are not allowed" in "; ".join(excinfo.value.errors)

    filled, warnings = registry.validate_and_fill_attrs(
        "proj", "person", {"ext": {"custom_note": "ok"}}
    )
    assert warnings == []
    assert filled["ext"] == {"custom_note": "ok"}


def test_domain_overrides_canonical_required_and_non_nullable_optional(
    tmp_path: Path,
) -> None:
    domain_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Domain Thing",
        "type": "object",
        "properties": {
            "base_cost": {"type": "integer"},
            "tier": {"type": "string"},
        },
        "required": ["base_cost"],
        "additionalProperties": False,
    }
    _write_json(tmp_path / "domain" / "proj_a" / "thing.json", domain_schema)

    registry = SchemaRegistry(vault_schemas_dir=tmp_path)

    match = registry.resolve("proj_a", "thing")
    assert match is not None
    assert match.layer == "domain"
    assert match.uri == "schema://domain/proj_a/thing"

    with pytest.raises(SchemaGateError) as excinfo:
        registry.validate_and_fill_attrs("proj_a", "thing", {})
    assert "base_cost" in excinfo.value.missing_fields

    filled, warnings = registry.validate_and_fill_attrs(
        "proj_a", "thing", {"base_cost": 50}
    )
    assert warnings == []
    assert filled == {"base_cost": 50}
    assert "tier" not in filled

    assert registry.resolve("proj_b", "thing") is None


def test_unregistered_type_warns_or_blocks_when_strict() -> None:
    lenient = SchemaRegistry(vault_schemas_dir=None)
    attrs = {"anything": 1}

    filled, warnings = lenient.validate_and_fill_attrs("proj", "ghost", attrs)
    assert filled == attrs
    assert warnings and "No schema registered" in warnings[0]
    assert filled is not attrs

    strict = SchemaRegistry(vault_schemas_dir=None, strict_schema=True)
    with pytest.raises(SchemaGateError) as excinfo:
        strict.validate_and_fill_attrs("proj", "ghost", attrs)
    assert excinfo.value.errors
    assert "Unregistered schema" in str(excinfo.value)


def test_alias_source_extraction_and_nfkc_norm() -> None:
    registry = SchemaRegistry(vault_schemas_dir=None)

    attrs = {"courtesy_name": "孟德", "other_names": ["阿瞒", "Ｗｅｉ"]}
    aliases = registry.extract_schema_aliases("proj", "person", attrs)

    assert ("孟德", "courtesy_name") in aliases
    assert ("阿瞒", "other_names") in aliases
    assert ("Ｗｅｉ", "other_names") in aliases

    assert normalize_alias(" Ｗｅｉ ") == "wei"

    resources = registry.list_resources()
    uris = {resource["uri"] for resource in resources}
    assert "schema://canonical/person" in uris
    person_resource = next(
        resource for resource in resources if resource["uri"] == "schema://canonical/person"
    )
    assert person_resource["layer"] == "canonical"
    assert person_resource["name"] == "person"
    assert person_resource["title"] == "Person"

    listed = registry.get_resource("schema://list")
    assert listed == {"resources": resources}

    person_schema = registry.get_resource("schema://canonical/person")
    assert person_schema["title"] == "Person"

    with pytest.raises(KeyError):
        registry.get_resource("schema://canonical/does-not-exist")


def test_builtin_schema_mutation_is_isolated() -> None:
    registry = SchemaRegistry(vault_schemas_dir=None)

    resolved = registry.resolve("proj", "person")
    assert resolved is not None
    resolved.schema["properties"]["evil_field"] = {"type": "string"}
    resolved.schema["title"] = "Hacked"

    again = registry.resolve("proj", "person")
    assert again is not None
    assert "evil_field" not in again.schema["properties"]
    assert again.schema["title"] == "Person"

    resource = registry.get_resource("schema://canonical/person")
    resource["title"] = "Hacked"
    resource["properties"]["evil_field"] = {"type": "string"}

    fresh = registry.get_resource("schema://canonical/person")
    assert fresh["title"] == "Person"
    assert "evil_field" not in fresh["properties"]


def test_three_tier_precedence_domain_then_vault_canonical_then_builtin(
    tmp_path: Path,
) -> None:
    vault_person = {
        "title": "Vault Person",
        "type": "object",
        "properties": {"vault_only": {"type": ["string", "null"]}},
        "required": [],
        "additionalProperties": False,
    }
    _write_json(tmp_path / "canonical" / "person.json", vault_person)

    registry = SchemaRegistry(vault_schemas_dir=tmp_path)

    canonical_match = registry.resolve("proj_a", "person")
    assert canonical_match is not None
    assert canonical_match.layer == "canonical"
    assert canonical_match.uri == "schema://canonical/person"
    assert canonical_match.schema["title"] == "Vault Person"

    builtin_match = registry.resolve("proj_b", "event")
    assert builtin_match is not None
    assert builtin_match.layer == "canonical"
    assert builtin_match.schema["title"] == "Event"

    domain_person = {
        "title": "Domain Person",
        "type": "object",
        "properties": {"domain_only": {"type": ["string", "null"]}},
        "required": [],
        "additionalProperties": False,
    }
    _write_json(tmp_path / "domain" / "proj_a" / "person.json", domain_person)

    domain_match = registry.resolve("proj_a", "person")
    assert domain_match is not None
    assert domain_match.layer == "domain"
    assert domain_match.uri == "schema://domain/proj_a/person"
    assert domain_match.schema["title"] == "Domain Person"


def test_get_resource_rejects_traversal_uris() -> None:
    registry = SchemaRegistry(vault_schemas_dir=None)

    for uri in (
        "schema://canonical/../canonical/person",
        "schema://domain/../../etc/person",
        "schema://canonical/..",
    ):
        with pytest.raises(KeyError):
            registry.get_resource(uri)


def test_nested_required_fields_not_surfaced_as_top_level_missing(tmp_path: Path) -> None:
    schema = {
        "title": "Gadget",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "meta": {
                "type": "object",
                "properties": {"inner": {"type": "string"}},
                "required": ["inner"],
                "additionalProperties": False,
            },
        },
        "required": ["name"],
        "additionalProperties": False,
    }
    _write_json(tmp_path / "canonical" / "gadget.json", schema)

    registry = SchemaRegistry(vault_schemas_dir=tmp_path)

    with pytest.raises(SchemaGateError) as nested_only:
        registry.validate_and_fill_attrs("proj", "gadget", {"name": "x", "meta": {}})
    assert "inner" not in nested_only.value.missing_fields

    with pytest.raises(SchemaGateError) as both:
        registry.validate_and_fill_attrs("proj", "gadget", {"meta": {}})
    assert both.value.missing_fields == ["name"]
    assert "inner" not in both.value.missing_fields

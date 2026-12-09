"""Layered schema registry with domain/canonical precedence and null auto-fill."""

from __future__ import annotations

import copy
import json
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator

CANONICAL_TYPES: tuple[str, ...] = (
    "person",
    "event",
    "organization",
    "place",
    "artifact",
    "concept",
)

_CANONICAL_PACKAGE = "okf_grid.schemas.canonical"


class SchemaGateError(ValueError):
    """Raised when an attribute payload fails schema validation."""

    def __init__(
        self,
        message: str,
        *,
        missing_fields: list[str] | None = None,
        errors: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_fields: list[str] = missing_fields or []
        self.errors: list[str] = errors or []


def normalize_alias(value: str) -> str:
    """Normalize an alias for stable comparison (NFKC, strip, casefold)."""

    return unicodedata.normalize("NFKC", value).strip().casefold()


def _safe_segment(value: str) -> str | None:
    """Return ``value`` when it is a safe single path segment, else ``None``."""

    if not isinstance(value, str) or not value:
        return None
    if "/" in value or "\\" in value or ".." in value:
        return None
    return value


def _property_allows_null(prop_schema: Mapping[str, Any]) -> bool:
    """True when the property schema permits a JSON ``null`` value."""

    type_spec = prop_schema.get("type")
    if type_spec == "null":
        return True
    if isinstance(type_spec, list) and "null" in type_spec:
        return True
    for combinator in ("anyOf", "oneOf"):
        variants = prop_schema.get(combinator)
        if isinstance(variants, list) and any(
            isinstance(variant, Mapping) and variant.get("type") == "null"
            for variant in variants
        ):
            return True
    return False


@dataclass(frozen=True)
class SchemaMatch:
    """A resolved schema together with its precedence layer and canonical URI."""

    layer: Literal["domain", "canonical"]
    uri: str
    schema: dict[str, Any]


def _load_builtin_canonical(card_type: str) -> dict[str, Any]:
    """Load a packaged canonical schema by type name."""

    package = resources.files(_CANONICAL_PACKAGE)
    text = package.joinpath(f"{card_type}.json").read_text(encoding="utf-8")
    return json.loads(text)


def _read_schema_file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


class SchemaRegistry:
    """Resolve schemas across domain, vault-canonical, and built-in canonical tiers."""

    def __init__(
        self,
        vault_schemas_dir: Path | None,
        strict_schema: bool = False,
    ) -> None:
        self.vault_schemas_dir = vault_schemas_dir
        self.strict_schema = strict_schema
        self._builtin: dict[str, dict[str, Any]] = {
            card_type: _load_builtin_canonical(card_type) for card_type in CANONICAL_TYPES
        }

    def _vault_domain_path(self, project: str, card_type: str) -> Path | None:
        if self.vault_schemas_dir is None:
            return None
        if _safe_segment(project) is None or _safe_segment(card_type) is None:
            return None
        return self.vault_schemas_dir / "domain" / project / f"{card_type}.json"

    def _vault_canonical_path(self, card_type: str) -> Path | None:
        if self.vault_schemas_dir is None:
            return None
        if _safe_segment(card_type) is None:
            return None
        return self.vault_schemas_dir / "canonical" / f"{card_type}.json"

    def resolve(self, project: str, card_type: str) -> SchemaMatch | None:
        domain_path = self._vault_domain_path(project, card_type)
        if domain_path is not None and domain_path.is_file():
            return SchemaMatch(
                layer="domain",
                uri=f"schema://domain/{project}/{card_type}",
                schema=_read_schema_file(domain_path),
            )

        canonical_path = self._vault_canonical_path(card_type)
        if canonical_path is not None and canonical_path.is_file():
            return SchemaMatch(
                layer="canonical",
                uri=f"schema://canonical/{card_type}",
                schema=_read_schema_file(canonical_path),
            )

        builtin = self._builtin.get(card_type)
        if builtin is not None:
            return SchemaMatch(
                layer="canonical",
                uri=f"schema://canonical/{card_type}",
                schema=copy.deepcopy(builtin),
            )
        return None

    def list_resources(self) -> list[dict[str, str]]:
        """List all built-in, vault-canonical, and vault-domain schema resources."""

        resources_by_uri: dict[str, dict[str, str]] = {}

        for card_type, schema in self._builtin.items():
            uri = f"schema://canonical/{card_type}"
            resources_by_uri[uri] = {
                "uri": uri,
                "layer": "canonical",
                "name": card_type,
                "title": str(schema.get("title", card_type)),
            }

        if self.vault_schemas_dir is not None:
            vault_canonical_dir = self.vault_schemas_dir / "canonical"
            if vault_canonical_dir.is_dir():
                for path in sorted(vault_canonical_dir.glob("*.json")):
                    card_type = path.stem
                    uri = f"schema://canonical/{card_type}"
                    try:
                        schema = _read_schema_file(path)
                    except (OSError, json.JSONDecodeError):
                        schema = {}
                    resources_by_uri[uri] = {
                        "uri": uri,
                        "layer": "canonical",
                        "name": card_type,
                        "title": str(schema.get("title", card_type)),
                    }

            vault_domain_dir = self.vault_schemas_dir / "domain"
            if vault_domain_dir.is_dir():
                for path in sorted(vault_domain_dir.glob("*/*.json")):
                    project = path.parent.name
                    card_type = path.stem
                    if _safe_segment(project) is None or _safe_segment(card_type) is None:
                        continue
                    uri = f"schema://domain/{project}/{card_type}"
                    try:
                        schema = _read_schema_file(path)
                    except (OSError, json.JSONDecodeError):
                        schema = {}
                    resources_by_uri[uri] = {
                        "uri": uri,
                        "layer": "domain",
                        "name": card_type,
                        "title": str(schema.get("title", card_type)),
                    }

        return [resources_by_uri[uri] for uri in sorted(resources_by_uri)]

    def get_resource(self, uri: str) -> dict[str, Any]:
        """Return the schema (or resource listing) addressed by a ``schema://`` URI."""

        if uri == "schema://list":
            return {"resources": self.list_resources()}

        unknown = KeyError(f"Unknown schema resource: {uri}")

        prefix = "schema://"
        if not uri.startswith(prefix):
            raise unknown
        remainder = uri[len(prefix) :]
        parts = remainder.split("/")

        if len(parts) == 2 and parts[0] == "canonical":
            card_type = _safe_segment(parts[1])
            if card_type is None:
                raise unknown
            canonical_path = self._vault_canonical_path(card_type)
            if canonical_path is not None and canonical_path.is_file():
                return _read_schema_file(canonical_path)
            builtin = self._builtin.get(card_type)
            if builtin is not None:
                return copy.deepcopy(builtin)
            raise unknown

        if len(parts) == 3 and parts[0] == "domain":
            project = _safe_segment(parts[1])
            card_type = _safe_segment(parts[2])
            if project is None or card_type is None:
                raise unknown
            domain_path = self._vault_domain_path(project, card_type)
            if domain_path is not None and domain_path.is_file():
                return _read_schema_file(domain_path)
            raise unknown

        raise unknown

    def validate_and_fill_attrs(
        self,
        project: str,
        card_type: str,
        attrs: dict[str, Any],
    ) -> tuple[dict[str, Any], list[str]]:
        """Validate ``attrs`` against the resolved schema and auto-fill null defaults."""

        match = self.resolve(project, card_type)
        if match is None:
            message = (
                f"Unregistered schema for project={project!r}, type={card_type!r}"
            )
            if self.strict_schema:
                raise SchemaGateError(message, errors=[message])
            return (
                dict(attrs),
                [
                    (
                        f"No schema registered for project={project!r}, "
                        f"type={card_type!r}; passing through without schema validation"
                    )
                ],
            )

        validator = Draft202012Validator(match.schema)
        schema_required = list(match.schema.get("required", []))
        required_set = set(schema_required)

        errors: list[str] = []
        missing_fields: list[str] = []
        for err in validator.iter_errors(attrs):
            errors.append(err.message)
            if err.validator == "required":
                if len(err.absolute_path) != 0:
                    continue
                if isinstance(err.validator_value, list):
                    absent = [field for field in err.validator_value if field not in attrs]
                else:
                    absent = [field for field in schema_required if field not in attrs]
                for field in absent:
                    if field not in missing_fields:
                        missing_fields.append(field)

        if errors:
            raise SchemaGateError(
                f"Schema validation failed for {match.uri}: {'; '.join(errors)}",
                missing_fields=missing_fields,
                errors=errors,
            )

        properties: Mapping[str, Any] = match.schema.get("properties", {})
        filled: dict[str, Any] = {}
        for key, prop_schema in properties.items():
            if key in attrs:
                filled[key] = attrs[key]
            elif key not in required_set and _property_allows_null(prop_schema):
                filled[key] = None
        for key, value in attrs.items():
            if key not in properties:
                filled[key] = value

        residual = list(validator.iter_errors(filled))
        if residual:
            residual_errors = [err.message for err in residual]
            raise SchemaGateError(
                f"Schema validation failed for {match.uri} after fill: "
                f"{'; '.join(residual_errors)}",
                errors=residual_errors,
            )

        return filled, []

    def extract_schema_aliases(
        self,
        project: str,
        card_type: str,
        attrs: Mapping[str, Any],
    ) -> list[tuple[str, str]]:
        """Return ``(alias_raw, source_field)`` pairs declared via ``x-alias-source``."""

        if not attrs:
            return []
        match = self.resolve(project, card_type)
        if match is None:
            return []

        aliases: list[tuple[str, str]] = []
        for prop_name, prop_schema in match.schema.get("properties", {}).items():
            if prop_schema.get("x-alias-source") is not True:
                continue
            value = attrs.get(prop_name)
            if isinstance(value, str):
                if value.strip():
                    aliases.append((value.strip(), prop_name))
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and item.strip():
                        aliases.append((item.strip(), prop_name))
        return aliases

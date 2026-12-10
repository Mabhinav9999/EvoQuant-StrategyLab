
"""Versioned JSON serialization for EvoQuant strategies."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import ValidationError

from .models.strategy import Strategy


class SerializationError(Exception):
    pass


class StrategySerializer:
    SCHEMA_VERSION = "1.0.0"

    @classmethod
    def serialize(cls, strategy: Strategy) -> str:
        strategy_data = strategy.model_dump(
            mode="json",
            exclude_unset=True,
        )

        strategy_data["identity"]["created_at"] = (
            strategy.identity.created_at.isoformat()
        )

        payload = {
            "schema_version": cls.SCHEMA_VERSION,
            "strategy": strategy_data,
        }

        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    @classmethod
    def deserialize(cls, payload: str | bytes) -> Strategy:
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
            raise SerializationError("Invalid JSON payload") from exc

        if not isinstance(data, dict):
            raise SerializationError("Payload must be a JSON object")

        if data.get("schema_version") != cls.SCHEMA_VERSION:
            raise SerializationError(
                f"Unsupported schema version: {data.get('schema_version')}"
            )

        if set(data) != {"schema_version", "strategy"}:
            raise SerializationError("Invalid serialization envelope")

        strategy_data = data["strategy"]

        if not isinstance(strategy_data, dict):
            raise SerializationError("Strategy payload must be an object")

        if not isinstance(strategy_data.get("identity"), dict):
            raise SerializationError("Strategy identity must be an object")

        try:
            return Strategy.model_validate(strategy_data)
        except ValidationError as exc:
            raise SerializationError(
                f"Strategy payload failed model validation: {exc}"
            ) from exc

    @classmethod
    def content_hash(cls, strategy: Strategy) -> str:
        canonical_json = cls.serialize(strategy)
        return hashlib.sha256(
            canonical_json.encode("utf-8")
        ).hexdigest()

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "EvoQuant StrategyLab Strategy Contract",
            "type": "object",
            "additionalProperties": False,
            "required": ["schema_version", "strategy"],
            "properties": {
                "schema_version": {
                    "type": "string",
                    "const": cls.SCHEMA_VERSION,
                },
                "strategy": Strategy.model_json_schema(),
            },
        }

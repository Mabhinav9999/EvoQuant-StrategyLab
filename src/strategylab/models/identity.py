
"""Strategy identity and version reference models."""

from __future__ import annotations

from datetime import datetime, timezone
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class StrategyRef(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_id: str = Field(pattern=r"^STR-\d{3,}$")
    version: int = Field(ge=1)

    def __str__(self) -> str:
        return f"{self.strategy_id}@v{self.version}"


class StrategyIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_id: str = Field(pattern=r"^STR-\d{3,}$")
    version: int = Field(default=1, ge=1)
    parents: tuple[StrategyRef, ...] = ()
    name: str | None = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    tags: tuple[str, ...] = ()

    @field_validator("created_at")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_parents(self) -> StrategyIdentity:
        if len(self.parents) != len(set(self.parents)):
            raise ValueError("Duplicate parent references are not allowed")

        for parent in self.parents:
            if (
                parent.strategy_id == self.strategy_id
                and parent.version >= self.version
            ):
                raise ValueError(
                    "A parent must be an earlier version of this strategy"
                )

        return self

    @property
    def is_root(self) -> bool:
        return not self.parents

    @property
    def reference(self) -> StrategyRef:
        return StrategyRef(
            strategy_id=self.strategy_id,
            version=self.version,
        )

    def with_version(self, version: int) -> StrategyIdentity:
        if version != self.version + 1:
            raise ValueError(
                "An ordinary revision must increment the version by one"
            )

        return StrategyIdentity(
            strategy_id=self.strategy_id,
            version=version,
            parents=(self.reference,),
            name=self.name,
            created_at=datetime.now(timezone.utc),
            tags=self.tags,
        )

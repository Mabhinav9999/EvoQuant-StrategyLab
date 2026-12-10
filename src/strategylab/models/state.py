
"""Position state and fill event models for StrategyLab."""

from datetime import datetime
from decimal import Decimal
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class PositionState(str, Enum):
    FLAT = "FLAT"
    LONG = "LONG"


class FillEventType(str, Enum):
    ENTRY_FILLED = "ENTRY_FILLED"
    EXIT_FILLED = "EXIT_FILLED"


class FillEvent(BaseModel):
    """A confirmed execution fill supplied by the execution layer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_type: FillEventType
    fill_price: Decimal = Field(gt=0, allow_inf_nan=False)
    timestamp: datetime

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        if value.utcoffset() is None:
            raise ValueError("Fill timestamp must be timezone-aware")
        return value


class StrategyState(BaseModel):
    """Minimal active position state for one strategy instance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    position: PositionState = PositionState.FLAT
    entry_fill_price: Decimal | None = None
    entry_timestamp: datetime | None = None

    @field_validator("entry_fill_price")
    @classmethod
    def validate_entry_price(
        cls, value: Decimal | None
    ) -> Decimal | None:
        if value is not None and (
            not value.is_finite() or value <= 0
        ):
            raise ValueError("Entry fill price must be finite and positive")
        return value

    @field_validator("entry_timestamp")
    @classmethod
    def validate_entry_timestamp(
        cls, value: datetime | None
    ) -> datetime | None:
        if value is not None and value.utcoffset() is None:
            raise ValueError("Entry timestamp must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_position_invariants(self) -> "StrategyState":
        if self.position == PositionState.FLAT:
            if (
                self.entry_fill_price is not None
                or self.entry_timestamp is not None
            ):
                raise ValueError(
                    "FLAT state cannot contain entry information"
                )

        elif (
            self.entry_fill_price is None
            or self.entry_timestamp is None
        ):
            raise ValueError(
                "LONG state requires entry fill price and timestamp"
            )

        return self

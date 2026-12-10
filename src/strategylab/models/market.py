
from datetime import time
from enum import Enum
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .features import TimeframeSpec


class AssetType(str, Enum):
    EQUITY = "EQUITY"
    ETF = "ETF"
    FX = "FX"
    CRYPTO = "CRYPTO"
    COMMODITY = "COMMODITY"
    INDEX = "INDEX"
    FUTURE = "FUTURE"
    OPTION = "OPTION"


class DataField(str, Enum):
    OPEN = "OPEN"
    HIGH = "HIGH"
    LOW = "LOW"
    CLOSE = "CLOSE"
    VOLUME = "VOLUME"
    OPEN_INTEREST = "OPEN_INTEREST"
    BID = "BID"
    ASK = "ASK"


class TimestampConvention(str, Enum):
    CANDLE_OPEN = "CANDLE_OPEN"
    CANDLE_CLOSE = "CANDLE_CLOSE"


class AdjustmentPolicy(str, Enum):
    RAW = "RAW"
    SPLIT_ADJUSTED = "SPLIT_ADJUSTED"
    TOTAL_RETURN = "TOTAL_RETURN"


class RelationshipType(str, Enum):
    CORRELATED_WITH = "CORRELATED_WITH"
    HEDGE_FOR = "HEDGE_FOR"
    BENCHMARK_FOR = "BENCHMARK_FOR"
    COMPONENT_OF = "COMPONENT_OF"


class MarketVenue(BaseModel):
    model_config = ConfigDict(frozen=True)

    venue_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    name: str = Field(min_length=1, max_length=100)
    timezone: str

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Invalid IANA timezone")
        return value


class AssetSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    asset_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    symbol: str = Field(min_length=1, max_length=30)
    asset_type: AssetType
    venue_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    quote_currency: str = Field(pattern=r"^[A-Z]{3}$")
    base_currency: str | None = Field(
        default=None, pattern=r"^[A-Z]{3}$"
    )

    @model_validator(mode="after")
    def validate_asset(self):
        if self.asset_type == AssetType.FX and self.base_currency is None:
            raise ValueError("FX assets require a base currency")
        if self.base_currency == self.quote_currency:
            raise ValueError("Base and quote currencies must differ")
        return self


class TradingSession(BaseModel):
    model_config = ConfigDict(frozen=True)

    timezone: str
    open_time: time
    close_time: time
    weekdays: tuple[int, ...] = (0, 1, 2, 3, 4)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Invalid IANA timezone")
        return value

    @field_validator("weekdays")
    @classmethod
    def validate_weekdays(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or any(day not in range(7) for day in value):
            raise ValueError("Weekdays must contain values from 0 to 6")
        if len(set(value)) != len(value):
            raise ValueError("Weekdays cannot contain duplicates")
        return value


class AssetRelationship(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_asset: str = Field(min_length=1)
    target_asset: str = Field(min_length=1)
    relationship: RelationshipType

    @model_validator(mode="after")
    def validate_distinct_assets(self):
        if self.source_asset == self.target_asset:
            raise ValueError("An asset cannot relate to itself")
        return self


class DataSpecification(BaseModel):
    model_config = ConfigDict(frozen=True)

    fields: tuple[DataField, ...] = (
        DataField.OPEN,
        DataField.HIGH,
        DataField.LOW,
        DataField.CLOSE,
        DataField.VOLUME,
    )
    timestamp_convention: TimestampConvention
    adjustment_policy: AdjustmentPolicy = AdjustmentPolicy.RAW

    @field_validator("fields")
    @classmethod
    def validate_fields(cls, value: tuple[DataField, ...]):
        if not value:
            raise ValueError("At least one data field is required")
        if len(set(value)) != len(value):
            raise ValueError("Data fields cannot contain duplicates")
        return value


class MarketConfiguration(BaseModel):
    model_config = ConfigDict(frozen=True)

    assets: tuple[AssetSpec, ...] = Field(min_length=1)
    venues: tuple[MarketVenue, ...] = Field(min_length=1)
    timeframe: TimeframeSpec
    base_currency: str = Field(pattern=r"^[A-Z]{3}$")
    session: TradingSession
    data_spec: DataSpecification
    relationships: tuple[AssetRelationship, ...] = ()

    @model_validator(mode="after")
    def validate_configuration(self):
        asset_ids = [asset.asset_id for asset in self.assets]
        venue_ids = [venue.venue_id for venue in self.venues]

        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError("Asset IDs must be unique")

        if len(venue_ids) != len(set(venue_ids)):
            raise ValueError("Venue IDs must be unique")

        venue_map = {venue.venue_id: venue for venue in self.venues}

        for asset in self.assets:
            if asset.venue_id not in venue_map:
                raise ValueError(
                    f"Unknown venue for asset {asset.asset_id}"
                )
            if venue_map[asset.venue_id].timezone != self.session.timezone:
                raise ValueError(
                    "All asset venues must match the configured session timezone"
                )

        known_assets = set(asset_ids)
        for relation in self.relationships:
            if (
                relation.source_asset not in known_assets
                or relation.target_asset not in known_assets
            ):
                raise ValueError("Relationship references an unknown asset")

        if len(self.assets) > 1:
            related_assets = {
                asset_id
                for relation in self.relationships
                for asset_id in (
                    relation.source_asset,
                    relation.target_asset,
                )
            }
            if related_assets != known_assets:
                raise ValueError(
                    "Every asset in a multi-asset strategy must have "
                    "at least one explicit relationship"
                )

        return self

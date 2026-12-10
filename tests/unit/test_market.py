
import pytest
from pydantic import ValidationError

from strategylab.models.features import TimeframeSpec
from strategylab.models.market import (
    AdjustmentPolicy,
    AssetRelationship,
    AssetSpec,
    AssetType,
    DataField,
    DataSpecification,
    MarketConfiguration,
    MarketVenue,
    RelationshipType,
    TimestampConvention,
    TradingSession,
)


@pytest.fixture
def venue():
    return MarketVenue(
        venue_id="NSE",
        name="National Stock Exchange",
        timezone="Asia/Kolkata",
    )


@pytest.fixture
def asset():
    return AssetSpec(
        asset_id="NIFTY",
        symbol="NIFTY",
        asset_type=AssetType.INDEX,
        venue_id="NSE",
        quote_currency="INR",
    )


@pytest.fixture
def session():
    return TradingSession(
        timezone="Asia/Kolkata",
        open_time="09:15:00",
        close_time="15:30:00",
    )


@pytest.fixture
def data_spec():
    return DataSpecification(
        timestamp_convention=TimestampConvention.CANDLE_CLOSE,
    )


@pytest.fixture
def config(venue, asset, session, data_spec):
    return MarketConfiguration(
        assets=(asset,),
        venues=(venue,),
        timeframe=TimeframeSpec(interval="1h"),
        base_currency="INR",
        session=session,
        data_spec=data_spec,
    )


def test_valid_market_configuration(config):
    assert len(config.assets) == 1
    assert config.base_currency == "INR"


def test_market_configuration_is_frozen(config):
    with pytest.raises(ValidationError):
        config.base_currency = "USD"


def test_empty_assets_rejected(venue, session, data_spec):
    with pytest.raises(ValidationError):
        MarketConfiguration(
            assets=(),
            venues=(venue,),
            timeframe=TimeframeSpec(interval="1h"),
            base_currency="INR",
            session=session,
            data_spec=data_spec,
        )


def test_invalid_currency_rejected():
    with pytest.raises(ValidationError):
        AssetSpec(
            asset_id="NIFTY",
            symbol="NIFTY",
            asset_type=AssetType.INDEX,
            venue_id="NSE",
            quote_currency="IN",
        )


def test_fx_requires_base_currency():
    with pytest.raises(ValidationError):
        AssetSpec(
            asset_id="EURUSD",
            symbol="EURUSD",
            asset_type=AssetType.FX,
            venue_id="FX",
            quote_currency="USD",
        )


def test_same_base_and_quote_currency_rejected():
    with pytest.raises(ValidationError):
        AssetSpec(
            asset_id="EURUSD",
            symbol="EURUSD",
            asset_type=AssetType.FX,
            venue_id="FX",
            base_currency="USD",
            quote_currency="USD",
        )


def test_invalid_timezone_rejected():
    with pytest.raises(ValidationError):
        MarketVenue(
            venue_id="X",
            name="Test",
            timezone="Invalid/Timezone",
        )


def test_invalid_weekday_rejected():
    with pytest.raises(ValidationError):
        TradingSession(
            timezone="Asia/Kolkata",
            open_time="09:00:00",
            close_time="15:00:00",
            weekdays=(0, 1, 7),
        )


def test_duplicate_weekdays_rejected():
    with pytest.raises(ValidationError):
        TradingSession(
            timezone="Asia/Kolkata",
            open_time="09:00:00",
            close_time="15:00:00",
            weekdays=(0, 1, 1),
        )


def test_empty_data_fields_rejected():
    with pytest.raises(ValidationError):
        DataSpecification(
            fields=(),
            timestamp_convention=TimestampConvention.CANDLE_CLOSE,
        )


def test_duplicate_data_fields_rejected():
    with pytest.raises(ValidationError):
        DataSpecification(
            fields=(DataField.OPEN, DataField.OPEN),
            timestamp_convention=TimestampConvention.CANDLE_CLOSE,
        )


def test_unknown_asset_venue_rejected(asset, session, data_spec):
    with pytest.raises(ValidationError):
        MarketConfiguration(
            assets=(asset,),
            venues=(),
            timeframe=TimeframeSpec(interval="1h"),
            base_currency="INR",
            session=session,
            data_spec=data_spec,
        )


def test_duplicate_asset_ids_rejected(asset, venue, session, data_spec):
    second = asset.model_copy(update={"symbol": "BANKNIFTY"})

    with pytest.raises(ValidationError):
        MarketConfiguration(
            assets=(asset, second),
            venues=(venue,),
            timeframe=TimeframeSpec(interval="1h"),
            base_currency="INR",
            session=session,
            data_spec=data_spec,
        )


def test_venue_timezone_must_match_session(session, data_spec):
    asset = AssetSpec(
        asset_id="NIFTY",
        symbol="NIFTY",
        asset_type=AssetType.INDEX,
        venue_id="NYSE",
        quote_currency="INR",
    )
    venue = MarketVenue(
        venue_id="NYSE",
        name="New York Stock Exchange",
        timezone="America/New_York",
    )

    with pytest.raises(ValidationError):
        MarketConfiguration(
            assets=(asset,),
            venues=(venue,),
            timeframe=TimeframeSpec(interval="1h"),
            base_currency="INR",
            session=session,
            data_spec=data_spec,
        )


def test_multi_asset_requires_relationship(
    asset, venue, session, data_spec
):
    second = AssetSpec(
        asset_id="BANKNIFTY",
        symbol="BANKNIFTY",
        asset_type=AssetType.INDEX,
        venue_id="NSE",
        quote_currency="INR",
    )

    with pytest.raises(ValidationError):
        MarketConfiguration(
            assets=(asset, second),
            venues=(venue,),
            timeframe=TimeframeSpec(interval="1h"),
            base_currency="INR",
            session=session,
            data_spec=data_spec,
        )


def test_valid_multi_asset_relationship(
    asset, venue, session, data_spec
):
    second = AssetSpec(
        asset_id="BANKNIFTY",
        symbol="BANKNIFTY",
        asset_type=AssetType.INDEX,
        venue_id="NSE",
        quote_currency="INR",
    )

    relation = AssetRelationship(
        source_asset="NIFTY",
        target_asset="BANKNIFTY",
        relationship=RelationshipType.CORRELATED_WITH,
    )

    result = MarketConfiguration(
        assets=(asset, second),
        venues=(venue,),
        timeframe=TimeframeSpec(interval="1h"),
        base_currency="INR",
        session=session,
        data_spec=data_spec,
        relationships=(relation,),
    )

    assert len(result.relationships) == 1


def test_relationship_with_unknown_asset_rejected(
    asset, venue, session, data_spec
):
    relation = AssetRelationship(
        source_asset="NIFTY",
        target_asset="UNKNOWN",
        relationship=RelationshipType.HEDGE_FOR,
    )

    with pytest.raises(ValidationError):
        MarketConfiguration(
            assets=(asset,),
            venues=(venue,),
            timeframe=TimeframeSpec(interval="1h"),
            base_currency="INR",
            session=session,
            data_spec=data_spec,
            relationships=(relation,),
        )


def test_self_relationship_rejected():
    with pytest.raises(ValidationError):
        AssetRelationship(
            source_asset="NIFTY",
            target_asset="NIFTY",
            relationship=RelationshipType.CORRELATED_WITH,
        )

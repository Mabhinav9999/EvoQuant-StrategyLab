
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from strategylab.engines.market_data import OHLCVBar, resample_bars
from strategylab.models.features import TimeframeSpec


UTC = timezone.utc
ANCHOR = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)


def make_bar(hour, open_price, high, low, close, volume):
    start = ANCHOR + timedelta(hours=hour)
    end = start + timedelta(hours=1)

    return OHLCVBar(
        instrument_id="NIFTY",
        timeframe=TimeframeSpec(interval="1h"),
        open_time=start,
        close_time=end,
        available_at=end,
        open_price=Decimal(str(open_price)),
        high_price=Decimal(str(high)),
        low_price=Decimal(str(low)),
        close_price=Decimal(str(close)),
        volume=Decimal(str(volume)),
    )


@pytest.fixture
def bars():
    return (
        make_bar(0, 100, 110, 95, 105, 1000),
        make_bar(1, 105, 115, 100, 112, 1500),
    )


def test_valid_ohlcv_bar(bars):
    assert bars[0].instrument_id == "NIFTY"
    assert bars[0].close_price == Decimal("105")


def test_naive_timestamp_rejected():
    with pytest.raises(ValidationError):
        OHLCVBar(
            instrument_id="NIFTY",
            timeframe=TimeframeSpec(interval="1h"),
            open_time=datetime(2026, 12, 11, 9),
            close_time=datetime(2026, 12, 11, 10, tzinfo=UTC),
            available_at=datetime(2026, 12, 11, 10, tzinfo=UTC),
            open_price=100,
            high_price=110,
            low_price=90,
            close_price=105,
            volume=1000,
        )


def test_candle_duration_must_match_timeframe():
    with pytest.raises(ValidationError):
        OHLCVBar(
            instrument_id="NIFTY",
            timeframe=TimeframeSpec(interval="1h"),
            open_time=ANCHOR,
            close_time=ANCHOR + timedelta(minutes=30),
            available_at=ANCHOR + timedelta(minutes=30),
            open_price=100,
            high_price=110,
            low_price=90,
            close_price=105,
            volume=1000,
        )


def test_future_availability_before_close_rejected():
    with pytest.raises(ValidationError):
        OHLCVBar(
            instrument_id="NIFTY",
            timeframe=TimeframeSpec(interval="1h"),
            open_time=ANCHOR,
            close_time=ANCHOR + timedelta(hours=1),
            available_at=ANCHOR + timedelta(minutes=30),
            open_price=100,
            high_price=110,
            low_price=90,
            close_price=105,
            volume=1000,
        )


def test_invalid_high_low_rejected():
    with pytest.raises(ValidationError):
        OHLCVBar(
            instrument_id="NIFTY",
            timeframe=TimeframeSpec(interval="1h"),
            open_time=ANCHOR,
            close_time=ANCHOR + timedelta(hours=1),
            available_at=ANCHOR + timedelta(hours=1),
            open_price=100,
            high_price=95,
            low_price=90,
            close_price=105,
            volume=1000,
        )


def test_negative_volume_rejected():
    with pytest.raises(ValidationError):
        OHLCVBar(
            instrument_id="NIFTY",
            timeframe=TimeframeSpec(interval="1h"),
            open_time=ANCHOR,
            close_time=ANCHOR + timedelta(hours=1),
            available_at=ANCHOR + timedelta(hours=1),
            open_price=100,
            high_price=110,
            low_price=90,
            close_price=105,
            volume=-1,
        )


def test_resample_two_hour_candle(bars):
    result = resample_bars(
        bars,
        TimeframeSpec(interval="2h"),
        anchor=ANCHOR,
    )

    assert len(result) == 1
    candle = result[0]

    assert candle.open_price == Decimal("100")
    assert candle.high_price == Decimal("115")
    assert candle.low_price == Decimal("95")
    assert candle.close_price == Decimal("112")
    assert candle.volume == Decimal("2500")


def test_resample_preserves_latest_availability(bars):
    result = resample_bars(
        bars,
        TimeframeSpec(interval="2h"),
        anchor=ANCHOR,
    )

    assert result[0].available_at == bars[-1].available_at


def test_incomplete_bucket_rejected(bars):
    with pytest.raises(ValueError, match="Incomplete"):
        resample_bars(
            bars[:1],
            TimeframeSpec(interval="2h"),
            anchor=ANCHOR,
        )


def test_non_integer_timeframe_ratio_rejected(bars):
    with pytest.raises(ValueError) as exc:
        resample_bars(
            bars,
            TimeframeSpec(interval="90m"),
            anchor=ANCHOR,
        )

    print(repr(str(exc.value)))


def test_unsorted_bars_rejected(bars):
    with pytest.raises(ValueError, match="strictly ordered"):
        resample_bars(
            bars[::-1],
            TimeframeSpec(interval="2h"),
            anchor=ANCHOR,
        )


def test_multiple_instruments_rejected(bars):
    second = bars[1].model_copy(
        update={"instrument_id": "BANKNIFTY"}
    )

    with pytest.raises(ValueError, match="multiple instruments"):
        resample_bars(
            (bars[0], second),
            TimeframeSpec(interval="2h"),
            anchor=ANCHOR,
        )


def test_session_gap_between_buckets_allowed():
    session_bars = (
        make_bar(0, 100, 110, 95, 105, 1000),
        make_bar(1, 105, 115, 100, 112, 1500),
        make_bar(4, 112, 120, 108, 118, 1200),
        make_bar(5, 118, 125, 115, 123, 1300),
    )

    result = resample_bars(
        session_bars,
        TimeframeSpec(interval="2h"),
        anchor=ANCHOR,
    )

    assert len(result) == 2
    assert result[1].open_time == ANCHOR + timedelta(hours=4)


def test_empty_input_returns_empty_tuple():
    assert resample_bars(
        (),
        TimeframeSpec(interval="2h"),
        anchor=ANCHOR,
    ) == ()


from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from strategylab.engines.alignment import (
    AlignmentError,
    align_feature_series,
    latest_completed,
)
from strategylab.engines.market_data import OHLCVBar
from strategylab.models.features import TimeframeSpec


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_bar(offset, available_offset=0, instrument="BTC"):
    open_time = T0 + timedelta(minutes=offset)
    close_time = open_time + timedelta(minutes=5)

    return OHLCVBar(
        instrument_id=instrument,
        timeframe=TimeframeSpec(interval="5m"),
        open_time=open_time,
        close_time=close_time,
        available_at=close_time + timedelta(minutes=available_offset),
        open_price=Decimal("100"),
        high_price=Decimal("110"),
        low_price=Decimal("90"),
        close_price=Decimal("105"),
        volume=Decimal("10"),
    )


def test_latest_completed_returns_latest_available_bar():
    bars = [make_bar(0), make_bar(5)]

    assert latest_completed(bars, T0 + timedelta(minutes=10)) == bars[1]


def test_latest_completed_excludes_future_bar():
    bars = [make_bar(0), make_bar(5)]

    assert latest_completed(bars, T0 + timedelta(minutes=9)) == bars[0]


def test_latest_completed_returns_none_when_empty():
    assert latest_completed([], T0) is None


def test_alignment_returns_one_point_per_index_timestamp():
    bars = [make_bar(0), make_bar(5)]
    index = [T0 + timedelta(minutes=5), T0 + timedelta(minutes=10)]

    result = align_feature_series({"BTC": bars}, index)

    assert len(result["BTC"]) == 2


def test_alignment_selects_latest_available_bar():
    bars = [make_bar(0), make_bar(5)]

    result = align_feature_series(
        {"BTC": bars},
        [T0 + timedelta(minutes=10)],
    )

    assert result["BTC"][0].close_price == Decimal("105")
    assert result["BTC"][0].source_available_at == bars[1].available_at


def test_alignment_marks_unavailable_before_first_bar():
    result = align_feature_series(
        {"BTC": [make_bar(5)]},
        [T0 + timedelta(minutes=4)],
    )

    assert result["BTC"][0].available is False


def test_alignment_supports_multiple_instruments():
    series = {
        "BTC": [make_bar(0, instrument="BTC")],
        "ETH": [make_bar(0, instrument="ETH")],
    }

    result = align_feature_series(
        series,
        [T0 + timedelta(minutes=5)],
    )

    assert set(result) == {"BTC", "ETH"}


def test_alignment_rejects_naive_index_timestamp():
    with pytest.raises(AlignmentError):
        align_feature_series(
            {"BTC": []},
            [datetime(2026, 1, 1)],
        )


def test_latest_completed_rejects_naive_as_of():
    with pytest.raises(AlignmentError):
        latest_completed([], datetime(2026, 1, 1))


def test_alignment_does_not_use_late_available_bar():
    bar = make_bar(0, available_offset=2)

    result = align_feature_series(
        {"BTC": [bar]},
        [T0 + timedelta(minutes=5)],
    )

    assert result["BTC"][0].available is False

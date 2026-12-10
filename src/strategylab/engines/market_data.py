
"""Provider-independent market data contracts and OHLCV resampling."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..models.features import TimeframeSpec


_ALLOWED_RESAMPLE_RATIOS = {
    2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60
}


class OHLCVBar(BaseModel):
    """One completed OHLCV candle with explicit availability time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_id: str = Field(min_length=1)
    timeframe: TimeframeSpec

    open_time: datetime
    close_time: datetime
    available_at: datetime

    open_price: Decimal = Field(gt=0)
    high_price: Decimal = Field(gt=0)
    low_price: Decimal = Field(gt=0)
    close_price: Decimal = Field(gt=0)
    volume: Decimal = Field(ge=0)

    @field_validator(
        "open_time",
        "close_time",
        "available_at",
    )
    @classmethod
    def validate_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Market timestamps must be timezone-aware")
        return value

    @field_validator(
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "volume",
    )
    @classmethod
    def validate_finite(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("OHLCV values must be finite")
        return value

    @model_validator(mode="after")
    def validate_bar(self) -> "OHLCVBar":
        if self.close_time <= self.open_time:
            raise ValueError("Candle close must be after candle open")

        expected_duration = timedelta(seconds=self.timeframe.seconds)
        if self.close_time - self.open_time != expected_duration:
            raise ValueError("Candle duration does not match its timeframe")

        if self.available_at < self.close_time:
            raise ValueError("Candle cannot be available before it closes")

        if self.high_price < max(self.open_price, self.close_price):
            raise ValueError("High must be at least the open and close")

        if self.low_price > min(self.open_price, self.close_price):
            raise ValueError("Low must be at most the open and close")

        if self.high_price < self.low_price:
            raise ValueError("High cannot be below low")

        return self


def resample_bars(
    bars: Sequence[OHLCVBar],
    target_timeframe: TimeframeSpec,
    *,
    anchor: datetime,
) -> tuple[OHLCVBar, ...]:
    """Aggregate complete, contiguous candles into a higher timeframe.

    `anchor` defines the target candle boundaries, for example the
    exchange session open. Incomplete target candles are rejected.
    """
    if anchor.tzinfo is None or anchor.utcoffset() is None:
        raise ValueError("Resampling anchor must be timezone-aware")

    if not bars:
        return ()

    source_timeframe = bars[0].timeframe
    instrument_id = bars[0].instrument_id

    if target_timeframe.seconds <= source_timeframe.seconds:
        raise ValueError("Target timeframe must be higher than source")

    if target_timeframe.seconds % source_timeframe.seconds:
        raise ValueError("Target timeframe must be an integer multiple")

    ratio = target_timeframe.seconds // source_timeframe.seconds
    if ratio not in _ALLOWED_RESAMPLE_RATIOS:
        raise ValueError("Unsupported resampling ratio")

    ordered = tuple(bars)

    for index, bar in enumerate(ordered):
        if bar.instrument_id != instrument_id:
            raise ValueError("Cannot resample multiple instruments together")

        if bar.timeframe != source_timeframe:
            raise ValueError("All source candles must share one timeframe")

        if index:
            previous = ordered[index - 1]

            if bar.open_time <= previous.open_time:
                raise ValueError("Source candles must be strictly ordered")

    target_seconds = target_timeframe.seconds
    target_duration = timedelta(seconds=target_seconds)
    source_duration = timedelta(seconds=source_timeframe.seconds)

    buckets: dict[datetime, list[OHLCVBar]] = {}

    for bar in ordered:
        elapsed = (bar.open_time - anchor).total_seconds()
        bucket_index = int(elapsed // target_seconds)
        bucket_start = anchor + bucket_index * target_duration
        buckets.setdefault(bucket_start, []).append(bar)

    result: list[OHLCVBar] = []

    for bucket_start, group in sorted(buckets.items()):
        bucket_end = bucket_start + target_duration

        if len(group) != ratio:
            raise ValueError(
                f"Incomplete resampling bucket at {bucket_start.isoformat()}"
            )

        for index, bar in enumerate(group):
            expected_open = bucket_start + index * source_duration

            if bar.open_time != expected_open:
                raise ValueError(
                    f"Missing or misaligned source candle at "
                    f"{expected_open.isoformat()}"
                )

        if group[-1].close_time != bucket_end:
            raise ValueError("Source candles do not fill the target candle")

        result.append(
            OHLCVBar(
                instrument_id=instrument_id,
                timeframe=target_timeframe,
                open_time=bucket_start,
                close_time=bucket_end,
                available_at=max(bar.available_at for bar in group),
                open_price=group[0].open_price,
                high_price=max(bar.high_price for bar in group),
                low_price=min(bar.low_price for bar in group),
                close_price=group[-1].close_price,
                volume=sum(
                    (bar.volume for bar in group),
                    Decimal("0"),
                ),
            )
        )

    return tuple(result)

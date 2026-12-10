"""Feature-series timestamp alignment for market data.

Aligns multiple OHLCV bar series onto a common evaluation-time index,
respecting data availability so that no future information leaks into an
aligned feature point.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .market_data import OHLCVBar


class AlignmentError(Exception):
    """Raised when an alignment operation cannot be completed."""


class AlignedFeaturePoint(BaseModel):
    """One market-data value aligned to a single evaluation timestamp."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_id: str = Field(min_length=1)
    timestamp: datetime
    available: bool
    open_price: Decimal | None = None
    high_price: Decimal | None = None
    low_price: Decimal | None = None
    close_price: Decimal | None = None
    volume: Decimal | None = None
    source_available_at: datetime | None = None

    @model_validator(mode="after")
    def _validate_timestamps(self) -> "AlignedFeaturePoint":
        for field in ("timestamp", "source_available_at"):
            value = getattr(self, field)
            if value is not None and value.utcoffset() is None:
                raise ValueError(f"{field} must be timezone-aware")
        return self


def latest_completed(
    bars: Sequence[OHLCVBar],
    as_of: datetime,
) -> OHLCVBar | None:
    """Return the latest bar available at or before ``as_of``.

    Returns ``None`` when no bar has become available by ``as_of``, for
    example during warmup or when the series is empty.
    """
    if as_of.utcoffset() is None:
        raise AlignmentError("Evaluation timestamp must be timezone-aware")

    eligible = [bar for bar in bars if bar.available_at <= as_of]
    if not eligible:
        return None

    return max(eligible, key=lambda bar: (bar.available_at, bar.open_time))


def align_feature_series(
    series: Mapping[str, Sequence[OHLCVBar]],
    index: Sequence[datetime],
) -> Mapping[str, tuple[AlignedFeaturePoint, ...]]:
    """Align every series to the given evaluation-time index.

    For each index timestamp, the aligned point is the most recent bar
    whose ``available_at`` is at or before the timestamp. Bars that have
    not yet become available are reported as unavailable.
    """
    ordered_index = tuple(index)
    for timestamp in ordered_index:
        if timestamp.utcoffset() is None:
            raise AlignmentError(
                "Alignment index timestamps must be timezone-aware"
            )

    results: dict[str, tuple[AlignedFeaturePoint, ...]] = {}
    for instrument_id, bars in series.items():
        ordered_bars = tuple(sorted(bars, key=lambda bar: bar.open_time))
        points: list[AlignedFeaturePoint] = []
        for timestamp in ordered_index:
            bar = latest_completed(ordered_bars, timestamp)
            if bar is None:
                points.append(
                    AlignedFeaturePoint(
                        instrument_id=instrument_id,
                        timestamp=timestamp,
                        available=False,
                    )
                )
                continue

            points.append(
                AlignedFeaturePoint(
                    instrument_id=instrument_id,
                    timestamp=timestamp,
                    available=True,
                    open_price=bar.open_price,
                    high_price=bar.high_price,
                    low_price=bar.low_price,
                    close_price=bar.close_price,
                    volume=bar.volume,
                    source_available_at=bar.available_at,
                )
            )

        results[instrument_id] = tuple(points)

    return results

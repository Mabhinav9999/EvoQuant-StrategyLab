
from datetime import datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from strategylab.models.state import (
    FillEvent,
    FillEventType,
    PositionState,
    StrategyState,
)


TIMESTAMP = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)


def test_default_state_is_flat():
    state = StrategyState()

    assert state.position == PositionState.FLAT
    assert state.entry_fill_price is None
    assert state.entry_timestamp is None


def test_valid_long_state():
    state = StrategyState(
        position=PositionState.LONG,
        entry_fill_price=Decimal("100.50"),
        entry_timestamp=TIMESTAMP,
    )

    assert state.position == PositionState.LONG
    assert state.entry_fill_price == Decimal("100.50")
    assert state.entry_timestamp == TIMESTAMP


def test_flat_state_rejects_entry_price():
    with pytest.raises(ValidationError):
        StrategyState(entry_fill_price=Decimal("100"))


def test_flat_state_rejects_entry_timestamp():
    with pytest.raises(ValidationError):
        StrategyState(entry_timestamp=TIMESTAMP)


def test_long_state_requires_entry_price():
    with pytest.raises(ValidationError):
        StrategyState(
            position=PositionState.LONG,
            entry_timestamp=TIMESTAMP,
        )


def test_long_state_requires_entry_timestamp():
    with pytest.raises(ValidationError):
        StrategyState(
            position=PositionState.LONG,
            entry_fill_price=Decimal("100"),
        )


def test_non_positive_entry_price_rejected():
    with pytest.raises(ValidationError):
        StrategyState(
            position=PositionState.LONG,
            entry_fill_price=Decimal("0"),
            entry_timestamp=TIMESTAMP,
        )


def test_naive_entry_timestamp_rejected():
    with pytest.raises(ValidationError):
        StrategyState(
            position=PositionState.LONG,
            entry_fill_price=Decimal("100"),
            entry_timestamp=datetime(2026, 12, 11),
        )


def test_valid_entry_fill_event():
    event = FillEvent(
        event_type=FillEventType.ENTRY_FILLED,
        fill_price=Decimal("100.25"),
        timestamp=TIMESTAMP,
    )

    assert event.event_type == FillEventType.ENTRY_FILLED
    assert event.fill_price == Decimal("100.25")


def test_valid_exit_fill_event():
    event = FillEvent(
        event_type=FillEventType.EXIT_FILLED,
        fill_price=Decimal("105.75"),
        timestamp=TIMESTAMP,
    )

    assert event.event_type == FillEventType.EXIT_FILLED


def test_invalid_fill_price_rejected():
    with pytest.raises(ValidationError):
        FillEvent(
            event_type=FillEventType.ENTRY_FILLED,
            fill_price=Decimal("-1"),
            timestamp=TIMESTAMP,
        )


def test_naive_fill_timestamp_rejected():
    with pytest.raises(ValidationError):
        FillEvent(
            event_type=FillEventType.ENTRY_FILLED,
            fill_price=Decimal("100"),
            timestamp=datetime(2026, 12, 11),
        )


def test_state_is_frozen():
    state = StrategyState()

    with pytest.raises(ValidationError):
        state.position = PositionState.LONG


def test_fill_event_is_frozen():
    event = FillEvent(
        event_type=FillEventType.ENTRY_FILLED,
        fill_price=Decimal("100"),
        timestamp=TIMESTAMP,
    )

    with pytest.raises(ValidationError):
        event.fill_price = Decimal("200")


def test_unknown_state_field_rejected():
    with pytest.raises(ValidationError):
        StrategyState(account_balance=10000)

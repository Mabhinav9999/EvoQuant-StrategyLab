
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from strategylab.engines.state_manager import (
    StateManager,
    StateTransitionError,
)
from strategylab.models.state import (
    FillEvent,
    FillEventType,
    PositionState,
    StrategyState,
)


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def event(event_type, price="100", timestamp=T0):
    return FillEvent(
        event_type=event_type,
        fill_price=Decimal(price),
        timestamp=timestamp,
    )


def test_entry_fill_changes_flat_to_long():
    result = StateManager.apply_fill(
        StrategyState(),
        event(FillEventType.ENTRY_FILLED),
    )

    assert result.position == PositionState.LONG
    assert result.entry_fill_price == Decimal("100")
    assert result.entry_timestamp == T0


def test_exit_fill_changes_long_to_flat():
    state = StateManager.apply_fill(
        StrategyState(),
        event(FillEventType.ENTRY_FILLED),
    )

    result = StateManager.apply_fill(
        state,
        event(
            FillEventType.EXIT_FILLED,
            "110",
            T0 + timedelta(minutes=10),
        ),
    )

    assert result.position == PositionState.FLAT
    assert result.entry_fill_price is None
    assert result.entry_timestamp is None


def test_duplicate_entry_rejected():
    state = StateManager.apply_fill(
        StrategyState(),
        event(FillEventType.ENTRY_FILLED),
    )

    with pytest.raises(StateTransitionError):
        StateManager.apply_fill(
            state,
            event(FillEventType.ENTRY_FILLED),
        )


def test_exit_without_position_rejected():
    with pytest.raises(StateTransitionError):
        StateManager.apply_fill(
            StrategyState(),
            event(FillEventType.EXIT_FILLED),
        )


def test_exit_before_entry_rejected():
    state = StateManager.apply_fill(
        StrategyState(),
        event(FillEventType.ENTRY_FILLED),
    )

    with pytest.raises(StateTransitionError):
        StateManager.apply_fill(
            state,
            event(
                FillEventType.EXIT_FILLED,
                timestamp=T0 - timedelta(minutes=1),
            ),
        )


def test_entry_fill_does_not_mutate_original_state():
    original = StrategyState()

    StateManager.apply_fill(
        original,
        event(FillEventType.ENTRY_FILLED),
    )

    assert original.position == PositionState.FLAT


def test_same_timestamp_exit_is_allowed():
    state = StateManager.apply_fill(
        StrategyState(),
        event(FillEventType.ENTRY_FILLED),
    )

    result = StateManager.apply_fill(
        state,
        event(FillEventType.EXIT_FILLED),
    )

    assert result.position == PositionState.FLAT

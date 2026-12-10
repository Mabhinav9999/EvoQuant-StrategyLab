
"""Fill-driven strategy position state transitions."""

from ..models.state import (
    FillEvent,
    FillEventType,
    PositionState,
    StrategyState,
)


class StateTransitionError(Exception):
    """Raised when a fill cannot be applied to the current state."""


class StateManager:
    @staticmethod
    def apply_fill(
        state: StrategyState,
        event: FillEvent,
    ) -> StrategyState:
        if event.event_type == FillEventType.ENTRY_FILLED:
            if state.position != PositionState.FLAT:
                raise StateTransitionError(
                    "Cannot enter while a position is already open"
                )

            return StrategyState(
                position=PositionState.LONG,
                entry_fill_price=event.fill_price,
                entry_timestamp=event.timestamp,
            )

        if event.event_type == FillEventType.EXIT_FILLED:
            if state.position != PositionState.LONG:
                raise StateTransitionError(
                    "Cannot exit when no position is open"
                )

            if event.timestamp < state.entry_timestamp:
                raise StateTransitionError(
                    "Exit fill cannot precede entry fill"
                )

            return StrategyState(position=PositionState.FLAT)

        raise StateTransitionError("Unsupported fill event")

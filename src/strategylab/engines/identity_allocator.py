
"""Thread-safe in-memory strategy identity allocation."""

from __future__ import annotations

from threading import Lock
from collections.abc import Iterable

from ..models.identity import StrategyIdentity, StrategyRef


class IdentityAllocator:
    def __init__(self, existing_ids: Iterable[str] = ()) -> None:
        self._lock = Lock()
        self._next_id = 1

        for strategy_id in existing_ids:
            if not strategy_id.startswith("STR-") or not strategy_id[4:].isdigit():
                raise ValueError(f"Invalid strategy ID: {strategy_id}")
            self._next_id = max(self._next_id, int(strategy_id[4:]) + 1)

    def allocate(
        self,
        *,
        name: str | None = None,
        tags: tuple[str, ...] = (),
        parents: tuple[StrategyRef, ...] = (),
    ) -> StrategyIdentity:
        with self._lock:
            strategy_id = f"STR-{self._next_id:03d}"
            self._next_id += 1

        return StrategyIdentity(
            strategy_id=strategy_id,
            version=1,
            parents=parents,
            name=name,
            tags=tags,
        )
DEFAULT_IDENTITY_ALLOCATOR = IdentityAllocator()

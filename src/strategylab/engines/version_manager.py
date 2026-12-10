
"""Immutable strategy version storage and lineage management."""

from __future__ import annotations

from threading import RLock

from ..models.identity import StrategyRef
from ..models.strategy import Strategy


class VersionLineageError(Exception):
    pass


class VersionLineageManager:
    def __init__(self) -> None:
        self._strategies: dict[StrategyRef, Strategy] = {}
        self._latest: dict[str, StrategyRef] = {}
        self._children: dict[StrategyRef, set[StrategyRef]] = {}
        self._lock = RLock()

    def commit(self, strategy: Strategy) -> Strategy:
        identity = strategy.identity
        reference = identity.reference
        strategy_id = identity.strategy_id
        version = identity.version
        parents = identity.parents

        with self._lock:
            if reference in self._strategies:
                raise VersionLineageError(
                    f"Version already exists: {reference}"
                )

            for parent in parents:
                if parent not in self._strategies:
                    raise VersionLineageError(
                        f"Parent version does not exist: {parent}"
                    )

            latest = self._latest.get(strategy_id)

            if latest is None:
                if version != 1:
                    raise VersionLineageError(
                        "A new strategy must start at version 1"
                    )
            else:
                if version != latest.version + 1:
                    raise VersionLineageError(
                        f"Expected version {latest.version + 1}, got {version}"
                    )

                if parents != (latest,):
                    raise VersionLineageError(
                        "A revision must reference its immediately "
                        "preceding version"
                    )

            if version == 1 and latest is None and not parents:
                pass
            elif version == 1 and latest is None and parents:
                if any(parent.strategy_id == strategy_id for parent in parents):
                    raise VersionLineageError(
                        "A new strategy cannot have its own ID as a parent"
                    )

            self._strategies[reference] = strategy
            self._latest[strategy_id] = reference
            self._children.setdefault(reference, set())

            for parent in parents:
                self._children.setdefault(parent, set()).add(reference)

            return strategy

    def get(self, reference: StrategyRef) -> Strategy | None:
        with self._lock:
            return self._strategies.get(reference)

    def get_latest(self, strategy_id: str) -> Strategy | None:
        with self._lock:
            reference = self._latest.get(strategy_id)
            return self._strategies.get(reference) if reference else None

    def get_versions(self, strategy_id: str) -> tuple[Strategy, ...]:
        with self._lock:
            versions = [
                strategy
                for reference, strategy in self._strategies.items()
                if reference.strategy_id == strategy_id
            ]
            return tuple(sorted(versions, key=lambda item: item.version))

    def get_parents(self, reference: StrategyRef) -> tuple[StrategyRef, ...]:
        with self._lock:
            strategy = self._strategies.get(reference)
            if strategy is None:
                raise VersionLineageError(
                    f"Unknown strategy version: {reference}"
                )
            return strategy.identity.parents

    def get_children(self, reference: StrategyRef) -> tuple[StrategyRef, ...]:
        with self._lock:
            if reference not in self._strategies:
                raise VersionLineageError(
                    f"Unknown strategy version: {reference}"
                )
            return tuple(sorted(
                self._children.get(reference, set()),
                key=lambda ref: (ref.strategy_id, ref.version),
            ))

    def get_ancestors(self, reference: StrategyRef) -> tuple[StrategyRef, ...]:
        with self._lock:
            if reference not in self._strategies:
                raise VersionLineageError(
                    f"Unknown strategy version: {reference}"
                )

            visited: set[StrategyRef] = set()
            pending = list(self._strategies[reference].identity.parents)

            while pending:
                current = pending.pop()

                if current in visited:
                    continue

                visited.add(current)
                parent_strategy = self._strategies.get(current)

                if parent_strategy is not None:
                    pending.extend(parent_strategy.identity.parents)

            return tuple(sorted(
                visited,
                key=lambda ref: (ref.strategy_id, ref.version),
            ))

    def contains(self, reference: StrategyRef) -> bool:
        with self._lock:
            return reference in self._strategies

    def count(self) -> int:
        with self._lock:
            return len(self._strategies)

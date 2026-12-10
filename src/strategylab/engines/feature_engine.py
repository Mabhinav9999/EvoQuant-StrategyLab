
"""Feature computation, dependency execution and causality validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping

from pydantic import BaseModel, ConfigDict, model_validator

from ..models.features import FeatureInstance, FeatureSet
from .market_data import OHLCVBar


class FeatureEngineError(Exception):
    pass


class FeatureNotRegisteredError(FeatureEngineError):
    pass


class FeatureComputationError(FeatureEngineError):
    pass


class FeatureCausalityError(FeatureEngineError):
    pass


class FeatureValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: Any = None
    ready: bool
    timestamp: datetime | None = None
    available_at: datetime | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def validate_output(self):
        if self.ready:
            if self.value is None:
                raise ValueError("Ready feature output requires a value")
            if self.timestamp is None or self.available_at is None:
                raise ValueError("Ready output requires both timestamps")

        elif self.value is not None:
            raise ValueError("Unready feature output cannot contain a value")

        for timestamp in (self.timestamp, self.available_at):
            if timestamp is not None and (
                timestamp.tzinfo is None or timestamp.utcoffset() is None
            ):
                raise ValueError("Feature timestamps must be timezone-aware")

        if (
            self.timestamp is not None
            and self.available_at is not None
            and self.timestamp > self.available_at
        ):
            raise ValueError("Feature cannot be available before its timestamp")

        return self


@dataclass(frozen=True)
class FeatureContext:
    feature: FeatureInstance
    market_data: Any
    dependencies: Mapping[str, FeatureValue]
    parameters: Mapping[str, Any]
    as_of: datetime


FeatureFunction = Callable[[FeatureContext], FeatureValue]


@dataclass(frozen=True)
class FeatureDefinition:
    feature_type: str
    version: int
    compute: FeatureFunction

    def __post_init__(self):
        if not self.feature_type:
            raise ValueError("Feature type cannot be empty")
        if self.version < 1:
            raise ValueError("Feature version must be positive")
        if not callable(self.compute):
            raise ValueError("Feature compute must be callable")


class FeatureRegistry:
    def __init__(self):
        self._definitions: dict[tuple[str, int], FeatureDefinition] = {}

    def register(self, definition: FeatureDefinition) -> None:
        key = (definition.feature_type, definition.version)

        if key in self._definitions:
            raise ValueError(f"Feature definition already registered: {key}")

        self._definitions[key] = definition

    def get(self, feature_type: str, version: int) -> FeatureDefinition:
        key = (feature_type, version)

        try:
            return self._definitions[key]
        except KeyError:
            raise FeatureNotRegisteredError(
                f"Feature definition not registered: {feature_type}@v{version}"
            ) from None

    def contains(self, feature_type: str, version: int) -> bool:
        return (feature_type, version) in self._definitions


class FeatureEngine:
    def __init__(self, registry: FeatureRegistry):
        self.registry = registry

    def compute_history(
        self,
        feature_set: FeatureSet,
        market_data: tuple[OHLCVBar, ...],
    ) -> dict[str, tuple[FeatureValue, ...]]:
        """Compute feature outputs at every market-data availability time."""
        if not market_data:
            return {feature.feature_id: () for feature in feature_set.features}

        instrument_ids = {bar.instrument_id for bar in market_data}
        timeframes = {bar.timeframe for bar in market_data}

        if len(instrument_ids) != 1:
            raise ValueError(
                "Historical computation requires one instrument per call"
            )
        if len(timeframes) != 1:
            raise ValueError(
                "Historical computation requires one source timeframe"
            )

        source_timeframe = market_data[0].timeframe

        for feature in feature_set.features:
            if feature.timeframe != source_timeframe:
                raise ValueError(
                    f"Feature {feature.feature_id} requires timeframe "
                    f"{feature.timeframe.interval}; source data uses "
                    f"{source_timeframe.interval}"
                )

        ordered = tuple(market_data)
        for previous, current in zip(ordered, ordered[1:]):
            if current.open_time <= previous.open_time:
                raise ValueError("Market data must be strictly ordered")

        outputs: dict[str, list[FeatureValue]] = {
            feature.feature_id: [] for feature in feature_set.features
        }
        availability_times = sorted({bar.available_at for bar in ordered})

        for as_of in availability_times:
            computed = self.compute(feature_set, ordered, as_of)
            for feature_id, result in computed.items():
                outputs[feature_id].append(result)

        return {
            feature_id: tuple(results)
            for feature_id, results in outputs.items()
        }

    @staticmethod
    def _validate_as_of(as_of: datetime) -> None:
        if as_of.tzinfo is None or as_of.utcoffset() is None:
            raise ValueError("Evaluation timestamp must be timezone-aware")

    @staticmethod
    def _execution_order(feature_set: FeatureSet) -> tuple[FeatureInstance, ...]:
        by_id = {feature.feature_id: feature for feature in feature_set.features}
        visited: set[str] = set()
        order: list[FeatureInstance] = []

        def visit(feature_id: str) -> None:
            if feature_id in visited:
                return

            feature = by_id[feature_id]

            for dependency in feature.dependencies:
                visit(dependency.feature_id)

            visited.add(feature_id)
            order.append(feature)

        for feature in feature_set.features:
            visit(feature.feature_id)

        return tuple(order)

    def compute(
        self,
        feature_set: FeatureSet,
        market_data: Any,
        as_of: datetime,
    ) -> dict[str, FeatureValue]:
        """Compute all features in dependency order for one evaluation time."""
        self._validate_as_of(as_of)

        outputs: dict[str, FeatureValue] = {}

        for feature in self._execution_order(feature_set):
            dependencies = {
                dependency.feature_id: outputs[dependency.feature_id]
                for dependency in feature.dependencies
            }

            unavailable = [
                feature_id
                for feature_id, result in dependencies.items()
                if not result.ready
            ]

            if unavailable:
                outputs[feature.feature_id] = FeatureValue(
                    ready=False,
                    reason=(
                        "Dependencies not ready: "
                        + ", ".join(sorted(unavailable))
                    ),
                )
                continue

            definition = self.registry.get(
                feature.definition.feature_type,
                feature.definition.version,
            )

            feature_data = market_data
            if isinstance(market_data, (tuple, list)) and all(
                isinstance(bar, OHLCVBar) for bar in market_data
            ):
                eligible_bars = tuple(
                    bar for bar in market_data
                    if bar.available_at <= as_of
                )
                if len(eligible_bars) < feature.lookback_window:
                    outputs[feature.feature_id] = FeatureValue(
                        ready=False,
                        reason=(
                            f"Warmup incomplete: requires "
                            f"{feature.lookback_window} bars, "
                            f"received {len(eligible_bars)}"
                        ),
                    )
                    continue
                feature_data = eligible_bars[-feature.lookback_window:]

            context = FeatureContext(
                feature=feature,
                market_data=feature_data,
                dependencies=dependencies,
                parameters=feature.parameters,
                as_of=as_of,
            )

            try:
                result = definition.compute(context)
            except Exception as exc:
                raise FeatureComputationError(
                    f"Feature {feature.feature_id} computation failed: {exc}"
                ) from exc

            if not isinstance(result, FeatureValue):
                raise FeatureComputationError(
                    f"Feature {feature.feature_id} returned an invalid result"
                )

            if result.ready and (
                result.available_at > as_of
                or result.timestamp > as_of
            ):
                raise FeatureCausalityError(
                    f"Feature {feature.feature_id} uses future data "
                    f"at evaluation time {as_of.isoformat()}"
                )

            outputs[feature.feature_id] = result

        return outputs

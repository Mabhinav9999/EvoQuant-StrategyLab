"""Feature model.

Features are the named input signals used by strategies.
"""

from __future__ import annotations

import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FeatureType(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    BOOLEAN = "boolean"


class ResamplingMethod(StrEnum):
    MEAN = "mean"
    SUM = "sum"
    LAST = "last"
    OHLCV = "ohlcv"


class AlignmentPolicy(StrEnum):
    INNER = "inner"
    OUTER = "outer"
    LEFT = "left"
    RIGHT = "right"
    LAST_COMPLETED = "last_completed"
    RESAMPLE = "resample"


_ALLOWED_RESAMPLE_RATIOS = {2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60}


def _parse_interval(interval: str) -> int:
    match = re.fullmatch(r"(\d+)([mhd])", interval)
    if not match:
        raise ValueError(f"invalid interval: {interval!r}")
    value = int(match.group(1))
    multiplier = {"m": 1, "h": 60, "d": 1440}[match.group(2)]
    return value * multiplier


class TimeframeSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    interval: str

    @field_validator("interval")
    @classmethod
    def _validate_interval(cls, value: str) -> str:
        _parse_interval(value)
        return value

    @property
    def seconds(self) -> int:
        return _parse_interval(self.interval) * 60

    @property
    def minutes(self) -> int:
        return _parse_interval(self.interval)


class FeatureDefinitionRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    feature_type: str = Field(min_length=1)
    version: int = Field(ge=1)


class FeatureDependency(BaseModel):
    model_config = ConfigDict(frozen=True)

    feature_id: str = Field(min_length=1)
    alignment: AlignmentPolicy | None = None
    resampling_method: ResamplingMethod | None = None

    @model_validator(mode="after")
    def _resampling_requires_method(self) -> "FeatureDependency":
        if self.alignment is AlignmentPolicy.RESAMPLE and self.resampling_method is None:
            raise ValueError("RESAMPLE alignment requires a resampling_method")
        return self


class FeatureInstance(BaseModel):
    model_config = ConfigDict(frozen=True)

    feature_id: str = Field(min_length=1)
    definition: FeatureDefinitionRef
    parameters: dict = Field(default_factory=dict)
    lookback_window: int = Field(default=20, ge=1)
    dependencies: tuple[FeatureDependency, ...] = Field(default_factory=tuple)
    timeframe: TimeframeSpec

    @model_validator(mode="after")
    def _no_duplicate_dependencies(self) -> "FeatureInstance":
        dep_ids = [d.feature_id for d in self.dependencies]
        if len(dep_ids) != len(set(dep_ids)):
            raise ValueError("duplicate dependencies are not allowed")
        return self

    def model_copy(
        self, *, update: dict | None = None, deep: bool = False
    ) -> "FeatureInstance":
        # pydantic's model_copy(update=...) can skip field validation, so
        # re-construct through the constructor to enforce constraints.
        if update:
            merged = self.model_dump()
            merged.update(update)
            return type(self)(**merged)
        return BaseModel.model_copy(self, update=update, deep=deep)


class FeatureSet(BaseModel):
    model_config = ConfigDict(frozen=True)

    features: tuple[FeatureInstance, ...]

    @model_validator(mode="after")
    def _validate(self) -> "FeatureSet":
        features = self.features
        ids = [f.feature_id for f in features]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate feature IDs are not allowed")
        by_id = {f.feature_id: f for f in features}

        # Unknown / duplicate dependencies per instance.
        for feature in features:
            dep_ids = [d.feature_id for d in feature.dependencies]
            if len(dep_ids) != len(set(dep_ids)):
                raise ValueError("duplicate dependencies are not allowed")
            for dep in feature.dependencies:
                if dep.feature_id not in by_id:
                    raise ValueError(f"unknown dependency: {dep.feature_id}")

        # Timeframe alignment + resampling rules.
        for feature in features:
            for dep in feature.dependencies:
                source = by_id[dep.feature_id]
                if source.timeframe.interval == feature.timeframe.interval:
                    continue
                if dep.alignment is None:
                    raise ValueError(
                        f"cross-timeframe dependency {dep.feature_id} requires an alignment policy"
                    )
                if dep.alignment is AlignmentPolicy.RESAMPLE:
                    if feature.timeframe.minutes < source.timeframe.minutes:
                        raise ValueError(
                            "cannot resample from a higher timeframe"
                        )
                    ratio = feature.timeframe.minutes / source.timeframe.minutes
                    if ratio != int(ratio) or int(ratio) not in _ALLOWED_RESAMPLE_RATIOS:
                        raise ValueError("invalid resampling ratio")

        # Dependency cycle detection.
        adjacency = {
            f.feature_id: [d.feature_id for d in f.dependencies if d.feature_id in by_id]
            for f in features
        }
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {fid: WHITE for fid in ids}

        def visit(node: str, stack: tuple[str, ...]) -> None:
            color[node] = GRAY
            for nxt in adjacency[node]:
                if color[nxt] == GRAY:
                    raise ValueError("dependency cycle detected")
                if color[nxt] == WHITE:
                    visit(nxt, stack + (node,))
            color[node] = BLACK

        for fid in ids:
            if color[fid] == WHITE:
                visit(fid, ())

        return self

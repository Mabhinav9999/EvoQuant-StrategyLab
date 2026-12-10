
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from strategylab.engines.feature_engine import (
    FeatureCausalityError,
    FeatureComputationError,
    FeatureDefinition,
    FeatureEngine,
    FeatureNotRegisteredError,
    FeatureRegistry,
    FeatureValue,
)
from strategylab.engines.market_data import OHLCVBar
from strategylab.models.features import (
    FeatureDefinitionRef,
    FeatureDependency,
    FeatureInstance,
    FeatureSet,
    TimeframeSpec,
)


NOW = datetime(2026, 12, 11, 10, 0, tzinfo=timezone.utc)


def make_feature(feature_id, feature_type, dependencies=()):
    return FeatureInstance(
        feature_id=feature_id,
        definition=FeatureDefinitionRef(
            feature_type=feature_type,
            version=1,
        ),
        timeframe=TimeframeSpec(interval="1h"),
        dependencies=dependencies,
    )


def make_output(value, available_at=NOW):
    return FeatureValue(
        value=value,
        ready=True,
        timestamp=available_at,
        available_at=available_at,
    )


def make_registry(feature_type, compute):
    registry = FeatureRegistry()
    registry.register(
        FeatureDefinition(
            feature_type=feature_type,
            version=1,
            compute=compute,
        )
    )
    return registry


def test_registry_register_and_get():
    compute = lambda context: make_output(10)
    registry = make_registry("SMA", compute)

    assert registry.get("SMA", 1).compute is compute
    assert registry.contains("SMA", 1)


def test_registry_rejects_duplicate_registration():
    definition = FeatureDefinition("SMA", 1, lambda context: make_output(10))
    registry = FeatureRegistry()
    registry.register(definition)

    with pytest.raises(ValueError):
        registry.register(definition)


def test_registry_rejects_unknown_feature():
    engine = FeatureEngine(FeatureRegistry())
    feature_set = FeatureSet(
        features=(make_feature("FEAT-1", "UNKNOWN"),)
    )

    with pytest.raises(FeatureNotRegisteredError):
        engine.compute(feature_set, {}, NOW)


def test_engine_computes_feature():
    registry = make_registry(
        "SMA",
        lambda context: make_output(context.market_data["close"]),
    )
    engine = FeatureEngine(registry)
    feature_set = FeatureSet(
        features=(make_feature("FEAT-1", "SMA"),)
    )

    result = engine.compute(feature_set, {"close": 150}, NOW)

    assert result["FEAT-1"].ready
    assert result["FEAT-1"].value == 150


def test_engine_computes_dependencies_first():
    execution = []

    def compute_a(context):
        execution.append("A")
        return make_output(10)

    def compute_b(context):
        execution.append("B")
        value = context.dependencies["FEAT-A"].value
        return make_output(value * 2)

    registry = FeatureRegistry()
    registry.register(FeatureDefinition("A", 1, compute_a))
    registry.register(FeatureDefinition("B", 1, compute_b))

    feature_set = FeatureSet(
        features=(
            make_feature(
                "FEAT-B",
                "B",
                (FeatureDependency(feature_id="FEAT-A"),),
            ),
            make_feature("FEAT-A", "A"),
        )
    )

    result = FeatureEngine(registry).compute(feature_set, {}, NOW)

    assert execution == ["A", "B"]
    assert result["FEAT-B"].value == 20


def test_unready_dependency_propagates():
    registry = FeatureRegistry()
    registry.register(
        FeatureDefinition(
            "A",
            1,
            lambda context: FeatureValue(
                ready=False,
                reason="Insufficient history",
            ),
        )
    )
    registry.register(
        FeatureDefinition(
            "B",
            1,
            lambda context: make_output(20),
        )
    )

    feature_set = FeatureSet(
        features=(
            make_feature("FEAT-A", "A"),
            make_feature(
                "FEAT-B",
                "B",
                (FeatureDependency(feature_id="FEAT-A"),),
            ),
        )
    )

    result = FeatureEngine(registry).compute(feature_set, {}, NOW)

    assert not result["FEAT-A"].ready
    assert not result["FEAT-B"].ready
    assert "FEAT-A" in result["FEAT-B"].reason


def test_future_available_output_rejected():
    future = NOW + timedelta(minutes=1)
    registry = make_registry(
        "SMA",
        lambda context: make_output(10, future),
    )
    feature_set = FeatureSet(
        features=(make_feature("FEAT-1", "SMA"),)
    )

    with pytest.raises(FeatureCausalityError):
        FeatureEngine(registry).compute(feature_set, {}, NOW)


def test_naive_evaluation_timestamp_rejected():
    engine = FeatureEngine(FeatureRegistry())
    feature_set = FeatureSet(features=())

    with pytest.raises(ValueError):
        engine.compute(
            feature_set,
            {},
            datetime(2026, 12, 11, 10, 0),
        )


def test_computation_exception_is_wrapped():
    def broken(context):
        raise RuntimeError("Calculation failed")

    engine = FeatureEngine(make_registry("BROKEN", broken))
    feature_set = FeatureSet(
        features=(make_feature("FEAT-1", "BROKEN"),)
    )

    with pytest.raises(FeatureComputationError, match="FEAT-1"):
        engine.compute(feature_set, {}, NOW)


def test_invalid_computation_return_is_rejected():
    engine = FeatureEngine(
        make_registry("INVALID", lambda context: 123)
    )
    feature_set = FeatureSet(
        features=(make_feature("FEAT-1", "INVALID"),)
    )

    with pytest.raises(FeatureComputationError):
        engine.compute(feature_set, {}, NOW)


def make_history_bar(hour, close):
    start = NOW + timedelta(hours=hour)
    end = start + timedelta(hours=1)

    return OHLCVBar(
        instrument_id="NIFTY",
        timeframe=TimeframeSpec(interval="1h"),
        open_time=start,
        close_time=end,
        available_at=end,
        open_price=Decimal(str(close)),
        high_price=Decimal(str(close + 2)),
        low_price=Decimal(str(close - 2)),
        close_price=Decimal(str(close)),
        volume=Decimal("1000"),
    )


def test_historical_computation():
    bars = (
        make_history_bar(0, 100),
        make_history_bar(1, 110),
        make_history_bar(2, 120),
    )

    feature = make_feature("FEAT-1", "SMA").model_copy(
        update={"lookback_window": 2}
    )

    feature_set = FeatureSet(features=(feature,))

    registry = make_registry(
        "SMA",
        lambda context: make_output(
            sum(bar.close_price for bar in context.market_data)
        ),
    )

    history = FeatureEngine(registry).compute_history(
        feature_set,
        bars,
    )

    results = history["FEAT-1"]

    assert len(results) == 3
    assert not results[0].ready
    assert results[1].ready
    assert results[1].value == Decimal("210")
    assert results[2].value == Decimal("230")


def test_warmup_prevents_early_computation():
    calls = []

    registry = make_registry(
        "SMA",
        lambda context: (
            calls.append(len(context.market_data))
            or make_output(100)
        ),
    )

    feature = make_feature("FEAT-1", "SMA").model_copy(
        update={"lookback_window": 3}
    )

    history = FeatureEngine(registry).compute_history(
        FeatureSet(features=(feature,)),
        (
            make_history_bar(0, 100),
            make_history_bar(1, 110),
        ),
    )

    assert all(not result.ready for result in history["FEAT-1"])
    assert calls == []


def test_history_does_not_use_future_available_bars():
    bars = (
        make_history_bar(0, 100),
        make_history_bar(1, 110),
        make_history_bar(2, 120),
    )

    seen_counts = []

    registry = make_registry(
        "SMA",
        lambda context: (
            seen_counts.append(len(context.market_data))
            or make_output(
                context.market_data[-1].close_price,
                context.as_of,
            )
        ),
    )

    feature = make_feature("FEAT-1", "SMA").model_copy(
        update={"lookback_window": 1}
    )

    FeatureEngine(registry).compute_history(
        FeatureSet(features=(feature,)),
        bars,
    )

    assert seen_counts == [1, 1, 1]


def test_history_rejects_multiple_instruments():
    first = make_history_bar(0, 100)
    second = make_history_bar(1, 110).model_copy(
        update={"instrument_id": "BANKNIFTY"}
    )

    feature_set = FeatureSet(
        features=(make_feature("FEAT-1", "SMA"),)
    )

    with pytest.raises(ValueError, match="one instrument"):
        FeatureEngine(FeatureRegistry()).compute_history(
            feature_set,
            (first, second),
        )


def test_history_rejects_timeframe_mismatch():
    feature = make_feature("FEAT-1", "SMA").model_copy(
        update={"timeframe": TimeframeSpec(interval="2h")}
    )
    feature_set = FeatureSet(features=(feature,))

    bars = (make_history_bar(0, 100),)

    with pytest.raises(ValueError, match="requires timeframe"):
        FeatureEngine(FeatureRegistry()).compute_history(
            feature_set,
            bars,
        )

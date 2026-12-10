import pytest
from pydantic import ValidationError

from strategylab.models.features import (
    AlignmentPolicy,
    FeatureDefinitionRef,
    FeatureDependency,
    FeatureInstance,
    FeatureSet,
    ResamplingMethod,
    TimeframeSpec,
)


def make_feature(
    feature_id,
    timeframe="1h",
    dependencies=(),
):
    return FeatureInstance(
        feature_id=feature_id,
        definition=FeatureDefinitionRef(
            feature_type="sma",
            version=1
        ),
        parameters={"period": 20},
        lookback_window=20,
        dependencies=dependencies,
        timeframe=TimeframeSpec(interval=timeframe),
    )


def test_valid_feature():
    feature = make_feature("FEAT-SMA-01")

    assert feature.feature_id == "FEAT-SMA-01"
    assert feature.lookback_window == 20
    assert feature.timeframe.seconds == 3600


def test_timeframe_conversion():
    assert TimeframeSpec(interval="5m").seconds == 300
    assert TimeframeSpec(interval="1h").seconds == 3600
    assert TimeframeSpec(interval="1d").seconds == 86400


def test_invalid_timeframe():
    with pytest.raises(ValidationError):
        TimeframeSpec(interval="hour")


def test_invalid_lookback():
    with pytest.raises(ValidationError):
        FeatureInstance(
            feature_id="FEAT-01",
            definition=FeatureDefinitionRef(
                feature_type="sma",
                version=1
            ),
            parameters={"period": 20},
            lookback_window=0,
            timeframe=TimeframeSpec(interval="1h"),
        )


def test_valid_same_timeframe_dependency():
    source = make_feature("FEAT-SOURCE")

    consumer = make_feature(
        "FEAT-CONSUMER",
        dependencies=(
            FeatureDependency(feature_id="FEAT-SOURCE"),
        ),
    )

    feature_set = FeatureSet(features=(source, consumer))

    assert len(feature_set.features) == 2


def test_duplicate_feature_ids():
    feature = make_feature("FEAT-01")

    with pytest.raises(ValidationError):
        FeatureSet(features=(feature, feature))


def test_unknown_dependency():
    feature = make_feature(
        "FEAT-CONSUMER",
        dependencies=(
            FeatureDependency(feature_id="FEAT-MISSING"),
        ),
    )

    with pytest.raises(ValidationError):
        FeatureSet(features=(feature,))


def test_duplicate_dependencies():
    with pytest.raises(ValidationError):
        FeatureInstance(
            feature_id="FEAT-01",
            definition=FeatureDefinitionRef(
                feature_type="sma",
                version=1
            ),
            parameters={"period": 20},
            lookback_window=20,
            dependencies=(
                FeatureDependency(feature_id="FEAT-02"),
                FeatureDependency(feature_id="FEAT-02"),
            ),
            timeframe=TimeframeSpec(interval="1h"),
        )


def test_different_timeframes_require_alignment():
    source = make_feature("FEAT-SOURCE", "1d")

    consumer = make_feature(
        "FEAT-CONSUMER",
        "1h",
        (FeatureDependency(feature_id="FEAT-SOURCE"),),
    )

    with pytest.raises(ValidationError):
        FeatureSet(features=(source, consumer))


def test_last_completed_alignment():
    source = make_feature("FEAT-SOURCE", "1d")

    consumer = make_feature(
        "FEAT-CONSUMER",
        "1h",
        (
            FeatureDependency(
                feature_id="FEAT-SOURCE",
                alignment=AlignmentPolicy.LAST_COMPLETED,
            ),
        ),
    )

    feature_set = FeatureSet(features=(source, consumer))

    assert len(feature_set.features) == 2


def test_valid_resampling():
    source = make_feature("FEAT-SOURCE", "1m")

    consumer = make_feature(
        "FEAT-CONSUMER",
        "5m",
        (
            FeatureDependency(
                feature_id="FEAT-SOURCE",
                alignment=AlignmentPolicy.RESAMPLE,
                resampling_method=ResamplingMethod.MEAN,
            ),
        ),
    )

    assert len(FeatureSet(features=(source, consumer)).features) == 2


def test_resampling_requires_method():
    with pytest.raises(ValidationError):
        FeatureDependency(
            feature_id="FEAT-SOURCE",
            alignment=AlignmentPolicy.RESAMPLE,
        )


def test_invalid_resampling_ratio():
    source = make_feature("FEAT-SOURCE", "1m")

    consumer = make_feature(
        "FEAT-CONSUMER",
        "7m",
        (
            FeatureDependency(
                feature_id="FEAT-SOURCE",
                alignment=AlignmentPolicy.RESAMPLE,
                resampling_method=ResamplingMethod.MEAN,
            ),
        ),
    )

    with pytest.raises(ValidationError):
        FeatureSet(features=(source, consumer))


def test_resampling_from_higher_timeframe_rejected():
    source = make_feature("FEAT-SOURCE", "1h")

    consumer = make_feature(
        "FEAT-CONSUMER",
        "5m",
        (
            FeatureDependency(
                feature_id="FEAT-SOURCE",
                alignment=AlignmentPolicy.RESAMPLE,
                resampling_method=ResamplingMethod.MEAN,
            ),
        ),
    )

    with pytest.raises(ValidationError):
        FeatureSet(features=(source, consumer))


def test_dependency_cycle():
    first = make_feature(
        "FEAT-A",
        dependencies=(
            FeatureDependency(feature_id="FEAT-B"),
        ),
    )

    second = make_feature(
        "FEAT-B",
        dependencies=(
            FeatureDependency(feature_id="FEAT-A"),
        ),
    )

    with pytest.raises(ValidationError):
        FeatureSet(features=(first, second))


def test_dependency_chain():
    first = make_feature("FEAT-A")

    second = make_feature(
        "FEAT-B",
        dependencies=(FeatureDependency(feature_id="FEAT-A"),),
    )

    third = make_feature(
        "FEAT-C",
        dependencies=(FeatureDependency(feature_id="FEAT-B"),),
    )

    feature_set = FeatureSet(features=(first, second, third))

    assert len(feature_set.features) == 3

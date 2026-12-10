
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from strategylab.models.identity import StrategyIdentity, StrategyRef


def test_valid_identity():
    identity = StrategyIdentity(strategy_id="STR-001")

    assert identity.strategy_id == "STR-001"
    assert identity.version == 1
    assert identity.parents == ()
    assert identity.created_at.tzinfo is not None


def test_strategy_reference():
    ref = StrategyRef(strategy_id="STR-001", version=2)

    assert str(ref) == "STR-001@v2"


def test_ordinary_revision():
    parent = StrategyRef(strategy_id="STR-001", version=1)

    identity = StrategyIdentity(
        strategy_id="STR-001",
        version=2,
        parents=(parent,)
    )

    assert identity.reference == StrategyRef(
        strategy_id="STR-001",
        version=2
    )


def test_multiple_parents():
    parents = (
        StrategyRef(strategy_id="STR-001", version=2),
        StrategyRef(strategy_id="STR-002", version=1)
    )

    identity = StrategyIdentity(
        strategy_id="STR-003",
        version=1,
        parents=parents
    )

    assert len(identity.parents) == 2


def test_invalid_strategy_id():
    with pytest.raises(ValidationError):
        StrategyIdentity(strategy_id="INVALID-001")


def test_invalid_version():
    with pytest.raises(ValidationError):
        StrategyIdentity(strategy_id="STR-001", version=0)


def test_duplicate_parents():
    parent = StrategyRef(strategy_id="STR-001", version=1)

    with pytest.raises(ValidationError):
        StrategyIdentity(
            strategy_id="STR-002",
            parents=(parent, parent)
        )


def test_future_parent_version():
    parent = StrategyRef(strategy_id="STR-001", version=3)

    with pytest.raises(ValidationError):
        StrategyIdentity(
            strategy_id="STR-001",
            version=2,
            parents=(parent,)
        )


def test_naive_timestamp_rejected():
    with pytest.raises(ValidationError):
        StrategyIdentity(
            strategy_id="STR-001",
            created_at=datetime(2026, 12, 10)
        )


def test_identity_is_frozen():
    identity = StrategyIdentity(strategy_id="STR-001")

    with pytest.raises(ValidationError):
        identity.version = 2


def test_same_version_parent_rejected():
    parent = StrategyRef(strategy_id="STR-001", version=2)

    with pytest.raises(ValidationError):
        StrategyIdentity(
            strategy_id="STR-001",
            version=2,
            parents=(parent,)
        )


def test_revision_references_immediate_parent():
    identity = StrategyIdentity(
        strategy_id="STR-001",
        version=2,
        parents=(StrategyRef(strategy_id="STR-001", version=1),)
    )

    revised = identity.with_version(3)

    assert revised.parents == (identity.reference,)
    assert revised.version == 3
    assert revised.strategy_id == identity.strategy_id


def test_revision_requires_sequential_version():
    identity = StrategyIdentity(strategy_id="STR-001")

    with pytest.raises(ValueError):
        identity.with_version(3)


def test_short_strategy_id_rejected():
    with pytest.raises(ValidationError):
        StrategyIdentity(strategy_id="STR-1")


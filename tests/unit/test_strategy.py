
import pytest
import json
from pydantic import ValidationError

from strategylab.models.strategy import Strategy
from strategylab.models.identity import StrategyIdentity, StrategyRef
from strategylab.models.features import FeatureSet, TimeframeSpec
from strategylab.models.state import StrategyState
from strategylab.models.rules import (
    ExpressionKind,
    ExpressionNode,
    RuleCategory,
    RuleDefinition,
    RuleOutput,
    RuleSet,
)
from strategylab.models.parameters import (
    ParameterDefinition,
    ParameterInstance,
    ParameterSpace,
    ParameterType,
)
from strategylab.models.market import (
    AssetSpec,
    AssetType,
    DataSpecification,
    MarketConfiguration,
    MarketVenue,
    TimestampConvention,
    TradingSession,
)
from strategylab.validation.constraint_checker import ConstraintChecker
from strategylab.engines.identity_allocator import IdentityAllocator
from strategylab.engines.strategy_builder import (
    StrategyBuilder,
    StrategyBuildError,
)
from strategylab.engines.transformation_engine import (
    TransformationEngine,
    TransformationMode,
    CandidateStatus,
    TransformationError,
)


@pytest.fixture
def strategy_components():
    definition = ParameterDefinition(
        name="period",
        data_type=ParameterType.INTEGER,
        required=True,
        minimum=1,
        maximum=100,
    )

    return {
        "identity": StrategyIdentity(strategy_id="STR-001"),
        "features": FeatureSet(features=()),
        "state": StrategyState(),
        "rules": RuleSet(rules=()),
        "parameters": ParameterInstance(values={"period": 20}),
        "parameter_space": ParameterSpace(
            space_id="PS-DEFAULT",
            version=1,
            definitions=(definition,),
            constraints=(),
        ),
        "market": MarketConfiguration(
            assets=(
                AssetSpec(
                    asset_id="NIFTY",
                    symbol="NIFTY",
                    asset_type=AssetType.INDEX,
                    venue_id="NSE",
                    quote_currency="INR",
                ),
            ),
            venues=(
                MarketVenue(
                    venue_id="NSE",
                    name="National Stock Exchange",
                    timezone="Asia/Kolkata",
                ),
            ),
            timeframe=TimeframeSpec(interval="1h"),
            base_currency="INR",
            session=TradingSession(
                timezone="Asia/Kolkata",
                open_time="09:15:00",
                close_time="15:30:00",
            ),
            data_spec=DataSpecification(
                timestamp_convention=TimestampConvention.CANDLE_CLOSE,
            ),
        ),
    }


# STRATEGY MODEL TESTS


def test_valid_strategy(strategy_components):
    strategy = Strategy(**strategy_components)
    assert strategy.strategy_id == "STR-001"
    assert strategy.version == 1


def test_strategy_reference(strategy_components):
    strategy = Strategy(**strategy_components)
    assert strategy.reference == "STR-001@v1"


def test_strategy_is_frozen(strategy_components):
    strategy = Strategy(**strategy_components)

    with pytest.raises(ValidationError):
        strategy.description = "Changed"


def test_invalid_parameter_instance_rejected(strategy_components):
    strategy_components["parameters"] = ParameterInstance(
        values={"period": 200}
    )

    with pytest.raises(ValueError):
        Strategy(**strategy_components)


def test_unknown_parameter_rejected(strategy_components):
    strategy_components["parameters"] = ParameterInstance(
        values={"period": 20, "unknown": 5}
    )

    with pytest.raises(ValueError):
        Strategy(**strategy_components)


def test_missing_required_component_rejected(strategy_components):
    del strategy_components["rules"]

    with pytest.raises(ValidationError):
        Strategy(**strategy_components)


def test_description_is_optional(strategy_components):
    strategy = Strategy(**strategy_components)
    assert strategy.description is None


def test_description_length_limit(strategy_components):
    strategy_components["description"] = "x" * 1001

    with pytest.raises(ValidationError):
        Strategy(**strategy_components)


# CONSTRAINT CHECKER TESTS


def test_constraint_checker_accepts_valid_strategy(strategy_components):
    strategy = Strategy(**strategy_components)
    result = ConstraintChecker().check_strategy(strategy)

    assert result.is_valid
    assert result.error_count == 0


def test_constraint_checker_rejects_unknown_feature(strategy_components):
    expression = ExpressionNode(
        kind=ExpressionKind.FEATURE_REF,
        reference="FEAT-MISSING",
    )

    strategy_components["rules"] = RuleSet(
        rules=(
            RuleDefinition(
                rule_id="RULE-ENTRY",
                category=RuleCategory.ENTRY,
                expression=expression,
                output=RuleOutput.ENTRY_SIGNAL,
            ),
        )
    )

    strategy = Strategy(**strategy_components)
    result = ConstraintChecker().check_strategy(strategy)

    assert not result.is_valid
    assert any(
        issue.code == "UNKNOWN_FEATURE_REFERENCE"
        for issue in result.errors
    )


def test_constraint_checker_rejects_unknown_parameter(strategy_components):
    expression = ExpressionNode(
        kind=ExpressionKind.PARAMETER_REF,
        reference="unknown_parameter",
    )

    strategy_components["rules"] = RuleSet(
        rules=(
            RuleDefinition(
                rule_id="RULE-ENTRY",
                category=RuleCategory.ENTRY,
                expression=expression,
                output=RuleOutput.ENTRY_SIGNAL,
            ),
        )
    )

    strategy = Strategy(**strategy_components)
    result = ConstraintChecker().check_strategy(strategy)

    assert not result.is_valid
    assert any(
        issue.code == "UNKNOWN_PARAMETER_REFERENCE"
        for issue in result.errors
    )


def test_constraint_checker_preserves_parameter_api(strategy_components):
    strategy = Strategy(**strategy_components)
    checker = ConstraintChecker(strategy.parameter_space)

    result = checker.check(strategy.parameters)

    assert result.is_valid


def test_checker_rejects_optional_parameter_without_value_or_default(
    strategy_components,
):
    strategy_components["parameter_space"] = ParameterSpace(
        space_id="PS-DEFAULT",
        version=1,
        definitions=(
            ParameterDefinition(
                name="optional_period",
                data_type=ParameterType.INTEGER,
                required=False,
            ),
        ),
        constraints=(),
    )

    strategy_components["parameters"] = ParameterInstance(values={})

    strategy_components["rules"] = RuleSet(
        rules=(
            RuleDefinition(
                rule_id="RULE-ENTRY",
                category=RuleCategory.ENTRY,
                expression=ExpressionNode(
                    kind=ExpressionKind.PARAMETER_REF,
                    reference="optional_period",
                ),
                output=RuleOutput.ENTRY_SIGNAL,
            ),
        )
    )

    strategy = Strategy.model_construct(**strategy_components)
    result = ConstraintChecker().check_strategy(strategy)

    assert not result.is_valid
    assert any(
        issue.code == "UNRESOLVED_PARAMETER_REFERENCE"
        for issue in result.errors
    )


def test_checker_accepts_optional_parameter_with_default(
    strategy_components,
):
    strategy_components["parameter_space"] = ParameterSpace(
        space_id="PS-DEFAULT",
        version=1,
        definitions=(
            ParameterDefinition(
                name="optional_period",
                data_type=ParameterType.INTEGER,
                required=False,
                default=10,
            ),
        ),
        constraints=(),
    )

    strategy_components["parameters"] = ParameterInstance(values={})

    strategy_components["rules"] = RuleSet(
        rules=(
            RuleDefinition(
                rule_id="RULE-ENTRY",
                category=RuleCategory.ENTRY,
                expression=ExpressionNode(
                    kind=ExpressionKind.PARAMETER_REF,
                    reference="optional_period",
                ),
                output=RuleOutput.ENTRY_SIGNAL,
            ),
        )
    )

    strategy = Strategy(**strategy_components)
    result = ConstraintChecker().check_strategy(strategy)

    assert result.is_valid


# STRATEGY BUILDER TESTS


def test_builder_creates_valid_strategy(strategy_components):
    builder = StrategyBuilder(allocator=IdentityAllocator())

    components = {
        k: v for k, v in strategy_components.items() if k != "identity"
    }

    strategy = builder.build(**components)

    assert strategy.strategy_id == "STR-001"
    assert strategy.version == 1
    assert strategy.reference == "STR-001@v1"


def test_builder_allocates_unique_sequential_ids(strategy_components):
    allocator = IdentityAllocator()
    builder = StrategyBuilder(allocator=allocator)

    components = {
        k: v for k, v in strategy_components.items() if k != "identity"
    }

    first = builder.build(**components)
    second = builder.build(**components)

    assert first.strategy_id == "STR-001"
    assert second.strategy_id == "STR-002"


def test_builder_rejects_invalid_parameters(strategy_components):
    builder = StrategyBuilder(allocator=IdentityAllocator())

    strategy_components["parameters"] = ParameterInstance(
        values={"period": 200}
    )

    components = {
        k: v for k, v in strategy_components.items() if k != "identity"
    }

    with pytest.raises(StrategyBuildError) as exc:
        builder.build(**components)

    assert not exc.value.validation_result.is_valid
    assert any(
        issue.code == "STRATEGY_MODEL_VALIDATION_FAILED"
        for issue in exc.value.validation_result.errors
    )


def test_builder_rejects_unknown_feature_reference(strategy_components):
    builder = StrategyBuilder(allocator=IdentityAllocator())

    strategy_components["rules"] = RuleSet(
        rules=(
            RuleDefinition(
                rule_id="RULE-ENTRY",
                category=RuleCategory.ENTRY,
                expression=ExpressionNode(
                    kind=ExpressionKind.FEATURE_REF,
                    reference="FEAT-MISSING",
                ),
                output=RuleOutput.ENTRY_SIGNAL,
            ),
        )
    )

    components = {
        k: v for k, v in strategy_components.items() if k != "identity"
    }

    with pytest.raises(StrategyBuildError) as exc:
        builder.build(**components)

    assert any(
        issue.code == "UNKNOWN_FEATURE_REFERENCE"
        for issue in exc.value.validation_result.errors
    )


def test_builder_preserves_metadata_and_description(strategy_components):
    builder = StrategyBuilder(allocator=IdentityAllocator())

    components = {
        k: v for k, v in strategy_components.items() if k != "identity"
    }

    strategy = builder.build(
        **components,
        name="Moving Average Strategy",
        tags=("trend", "equity"),
        description="Test strategy",
    )

    assert strategy.identity.name == "Moving Average Strategy"
    assert strategy.identity.tags == ("trend", "equity")
    assert strategy.description == "Test strategy"


def test_builder_preserves_parent_lineage(strategy_components):
    builder = StrategyBuilder(allocator=IdentityAllocator())

    components = {
        k: v for k, v in strategy_components.items() if k != "identity"
    }

    parent = StrategyRef(strategy_id="STR-100", version=2)

    strategy = builder.build(**components, parents=(parent,))

    assert strategy.identity.parents == (parent,)
    assert not strategy.identity.is_root


# TRANSFORMATION ENGINE TESTS


def test_revision_preserves_id_and_increments_version(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    candidate = engine.create_candidate(
        source,
        {"description": "Revised strategy"},
    )

    assert candidate.identity.strategy_id == source.strategy_id
    assert candidate.identity.version == source.version + 1
    assert candidate.identity.parents == (source.identity.reference,)


def test_offspring_gets_new_id_and_parent(strategy_components):
    source = Strategy(**strategy_components)

    allocator = IdentityAllocator(existing_ids=("STR-001",))
    engine = TransformationEngine(allocator=allocator)

    candidate = engine.create_candidate(
        source,
        {"description": "Evolutionary offspring"},
        mode=TransformationMode.OFFSPRING,
    )

    assert candidate.identity.strategy_id == "STR-002"
    assert candidate.identity.version == 1
    assert candidate.identity.parents == (source.identity.reference,)


def test_composition_supports_multiple_parents(strategy_components):
    source = Strategy(**strategy_components)

    allocator = IdentityAllocator(
        existing_ids=("STR-001", "STR-100")
    )

    engine = TransformationEngine(allocator=allocator)

    parents = (
        source.identity.reference,
        StrategyRef(strategy_id="STR-100", version=2),
    )

    candidate = engine.create_candidate(
        source,
        {"description": "Composed strategy"},
        mode=TransformationMode.COMPOSITION,
        parents=parents,
    )

    assert candidate.identity.strategy_id == "STR-101"
    assert candidate.identity.parents == parents


def test_valid_transformation_lifecycle(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    candidate = engine.create_candidate(
        source,
        {"description": "Validated revision"},
    )

    assert candidate.status == CandidateStatus.DRAFT

    result = engine.validate(candidate)

    assert result.is_valid
    assert candidate.status == CandidateStatus.VALIDATED

    engine.accept(candidate)

    assert candidate.status == CandidateStatus.ACCEPTED

    committed = engine.commit(candidate)

    assert candidate.status == CandidateStatus.COMMITTED
    assert committed.description == "Validated revision"
    assert engine.get_committed(committed.reference) == committed


def test_invalid_parameters_reject_transformation(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    candidate = engine.create_candidate(
        source,
        {"parameters": ParameterInstance(values={"period": 200})},
    )

    result = engine.validate(candidate)

    assert not result.is_valid
    assert candidate.status == CandidateStatus.REJECTED
    assert candidate.strategy is None


def test_unknown_feature_rejects_transformation(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    rules = RuleSet(
        rules=(
            RuleDefinition(
                rule_id="RULE-ENTRY",
                category=RuleCategory.ENTRY,
                expression=ExpressionNode(
                    kind=ExpressionKind.FEATURE_REF,
                    reference="FEAT-MISSING",
                ),
                output=RuleOutput.ENTRY_SIGNAL,
            ),
        )
    )

    candidate = engine.create_candidate(
        source,
        {"rules": rules},
    )

    result = engine.validate(candidate)

    assert not result.is_valid
    assert candidate.status == CandidateStatus.REJECTED


def test_no_op_transformation_rejected(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    with pytest.raises(TransformationError):
        engine.create_candidate(
            source,
            {"description": source.description},
        )


def test_unvalidated_candidate_cannot_be_accepted(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    candidate = engine.create_candidate(
        source,
        {"description": "Pending revision"},
    )

    with pytest.raises(TransformationError):
        engine.accept(candidate)


def test_discarded_candidate_cannot_be_committed(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    candidate = engine.create_candidate(
        source,
        {"description": "Discard me"},
    )

    engine.validate(candidate)
    engine.discard(candidate)

    assert candidate.status == CandidateStatus.DISCARDED

    with pytest.raises(TransformationError):
        engine.commit(candidate)


def test_original_strategy_remains_unchanged(strategy_components):
    source = Strategy(**strategy_components)
    engine = TransformationEngine(allocator=IdentityAllocator())

    candidate = engine.create_candidate(
        source,
        {"description": "New version"},
    )

    engine.validate(candidate)
    engine.accept(candidate)
    engine.commit(candidate)

    assert source.version == 1
    assert source.description is None
from strategylab.engines.version_manager import (
    VersionLineageManager,
    VersionLineageError,
)

# VERSION AND LINEAGE MANAGER TESTS


def test_manager_commits_root_strategy(strategy_components):
    strategy = Strategy(**strategy_components)
    manager = VersionLineageManager()

    committed = manager.commit(strategy)

    assert committed == strategy
    assert manager.contains(strategy.identity.reference)
    assert manager.get_latest(strategy.strategy_id) == strategy
    assert manager.count() == 1


def test_manager_commits_sequential_revision(strategy_components):
    source = Strategy(**strategy_components)
    manager = VersionLineageManager()
    manager.commit(source)

    identity = source.identity.with_version(2)
    revision = source.model_copy(
        update={"identity": identity, "description": "Revision"}
    )

    manager.commit(revision)

    assert manager.get_latest(source.strategy_id) == revision
    assert len(manager.get_versions(source.strategy_id)) == 2
    assert manager.get_parents(revision.identity.reference) == (
        source.identity.reference,
    )


def test_manager_rejects_duplicate_version(strategy_components):
    strategy = Strategy(**strategy_components)
    manager = VersionLineageManager()
    manager.commit(strategy)

    with pytest.raises(VersionLineageError):
        manager.commit(strategy)


def test_manager_rejects_skipped_version(strategy_components):
    source = Strategy(**strategy_components)
    manager = VersionLineageManager()
    manager.commit(source)

    identity = source.identity.with_version(2).with_version(3)
    revision = source.model_copy(update={"identity": identity})

    with pytest.raises(VersionLineageError):
        manager.commit(revision)


def test_manager_rejects_missing_parent(strategy_components):
    source = Strategy(**strategy_components)
    manager = VersionLineageManager()

    identity = StrategyIdentity(
        strategy_id="STR-002",
        parents=(StrategyRef(strategy_id="STR-999", version=1),),
    )
    offspring = source.model_copy(update={"identity": identity})

    with pytest.raises(VersionLineageError):
        manager.commit(offspring)


def test_manager_tracks_offspring_lineage(strategy_components):
    source = Strategy(**strategy_components)
    manager = VersionLineageManager()
    manager.commit(source)

    identity = StrategyIdentity(
        strategy_id="STR-002",
        parents=(source.identity.reference,),
    )
    offspring = source.model_copy(update={"identity": identity})

    manager.commit(offspring)

    assert manager.get_parents(offspring.identity.reference) == (
        source.identity.reference,
    )
    assert manager.get_children(source.identity.reference) == (
        offspring.identity.reference,
    )
    assert manager.get_ancestors(offspring.identity.reference) == (
        source.identity.reference,
    )


def test_manager_supports_composition_lineage(strategy_components):
    source = Strategy(**strategy_components)
    second = source.model_copy(
        update={
            "identity": StrategyIdentity(strategy_id="STR-100"),
        }
    )

    manager = VersionLineageManager()
    manager.commit(source)
    manager.commit(second)

    identity = StrategyIdentity(
        strategy_id="STR-101",
        parents=(
            source.identity.reference,
            second.identity.reference,
        ),
    )
    composed = source.model_copy(update={"identity": identity})

    manager.commit(composed)

    ancestors = manager.get_ancestors(composed.identity.reference)

    assert set(ancestors) == {
        source.identity.reference,
        second.identity.reference,
    }


def test_manager_rejects_revision_with_wrong_parent(strategy_components):
    source = Strategy(**strategy_components)
    manager = VersionLineageManager()
    manager.commit(source)

    wrong_parent = StrategyRef(strategy_id="STR-100", version=1)
    identity = StrategyIdentity(
        strategy_id=source.strategy_id,
        version=2,
        parents=(wrong_parent,),
    )
    revision = source.model_copy(update={"identity": identity})

    with pytest.raises(VersionLineageError):
        manager.commit(revision)
from strategylab.serialization import (
    StrategySerializer,
    SerializationError,
)

# SERIALIZATION TESTS


def test_strategy_json_round_trip(strategy_components):
    original = Strategy(**strategy_components)

    serialized = StrategySerializer.serialize(original)
    restored = StrategySerializer.deserialize(serialized)

    assert restored == original


def test_serialization_is_deterministic(strategy_components):
    strategy = Strategy(**strategy_components)

    first = StrategySerializer.serialize(strategy)
    second = StrategySerializer.serialize(strategy)

    assert first == second


def test_content_hash_is_deterministic(strategy_components):
    strategy = Strategy(**strategy_components)

    first = StrategySerializer.content_hash(strategy)
    second = StrategySerializer.content_hash(strategy)

    assert first == second
    assert len(first) == 64


def test_content_hash_changes_when_strategy_changes(strategy_components):
    original = Strategy(**strategy_components)

    modified = original.model_copy(
        update={"description": "Modified strategy"}
    )

    assert (
        StrategySerializer.content_hash(original)
        != StrategySerializer.content_hash(modified)
    )


def test_unsupported_schema_version_rejected(strategy_components):
    strategy = Strategy(**strategy_components)

    payload = StrategySerializer.serialize(strategy)
    data = json.loads(payload)
    data["schema_version"] = "99.0.0"

    with pytest.raises(SerializationError):
        StrategySerializer.deserialize(json.dumps(data))


def test_invalid_json_rejected():
    with pytest.raises(SerializationError):
        StrategySerializer.deserialize("{invalid json")


def test_json_schema_contains_contract_version():
    schema = StrategySerializer.json_schema()

    assert schema["properties"]["schema_version"]["const"] == "1.0.0"
    assert "strategy" in schema["properties"]
    assert set(schema["required"]) == {"schema_version", "strategy"}



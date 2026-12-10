
import pytest
from pydantic import ValidationError

from strategylab.models.rules import (
    ArithmeticOperator,
    ComparisonOperator,
    DependencyType,
    ExpressionKind,
    ExpressionNode,
    LogicalOperator,
    RuleCategory,
    RuleDefinition,
    RuleOutput,
    RuleSet,
    TemporalOperator,
)


def constant(value):
    return ExpressionNode(
        kind=ExpressionKind.CONSTANT,
        value=value,
    )


def feature_ref(feature_id="FEAT-SMA-01"):
    return ExpressionNode(
        kind=ExpressionKind.FEATURE_REF,
        reference=feature_id,
    )


def parameter_ref(name="n_s"):
    return ExpressionNode(
        kind=ExpressionKind.PARAMETER_REF,
        reference=name,
    )


def comparison():
    return ExpressionNode(
        kind=ExpressionKind.COMPARISON,
        operator=ComparisonOperator.GT,
        children=(feature_ref(), constant(20)),
    )


def test_valid_feature_reference():
    node = feature_ref()

    assert node.reference == "FEAT-SMA-01"


def test_invalid_feature_reference():
    with pytest.raises(ValidationError):
        feature_ref("SMA-01")


def test_valid_parameter_reference():
    assert parameter_ref().reference == "n_s"


def test_invalid_parameter_reference():
    with pytest.raises(ValidationError):
        parameter_ref("20period")


def test_valid_state_reference():
    node = ExpressionNode(
        kind=ExpressionKind.STATE_REF,
        reference="position",
    )

    assert node.reference == "position"


def test_unknown_state_reference():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.STATE_REF,
            reference="account_balance",
        )


def test_valid_constant():
    assert constant(20).value == 20


def test_constant_requires_value():
    with pytest.raises(ValidationError):
        ExpressionNode(kind=ExpressionKind.CONSTANT)


def test_non_finite_constant_rejected():
    with pytest.raises(ValidationError):
        constant(float("inf"))


def test_valid_arithmetic_expression():
    node = ExpressionNode(
        kind=ExpressionKind.ARITHMETIC,
        operator=ArithmeticOperator.ADD,
        children=(constant(10), constant(20)),
    )

    assert len(node.children) == 2


def test_arithmetic_requires_two_children():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.ARITHMETIC,
            operator=ArithmeticOperator.ADD,
            children=(constant(10),),
        )


def test_arithmetic_requires_correct_operator():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.ARITHMETIC,
            operator=ComparisonOperator.GT,
            children=(constant(10), constant(20)),
        )


def test_valid_comparison_expression():
    node = comparison()

    assert node.kind == ExpressionKind.COMPARISON


def test_valid_logical_expression():
    node = ExpressionNode(
        kind=ExpressionKind.LOGICAL,
        operator=LogicalOperator.AND,
        children=(comparison(), comparison()),
    )

    assert len(node.children) == 2


def test_not_requires_one_child():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.LOGICAL,
            operator=LogicalOperator.NOT,
            children=(comparison(), comparison()),
        )


def test_and_requires_at_least_two_children():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.LOGICAL,
            operator=LogicalOperator.AND,
            children=(comparison(),),
        )


def test_valid_previous_expression():
    node = ExpressionNode(
        kind=ExpressionKind.TEMPORAL,
        operator=TemporalOperator.PREVIOUS,
        children=(feature_ref(),),
    )

    assert node.operator == TemporalOperator.PREVIOUS


def test_valid_lag_expression():
    node = ExpressionNode(
        kind=ExpressionKind.TEMPORAL,
        operator=TemporalOperator.LAG,
        offset=3,
        children=(feature_ref(),),
    )

    assert node.offset == 3


def test_lag_requires_offset():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.TEMPORAL,
            operator=TemporalOperator.LAG,
            children=(feature_ref(),),
        )


def test_temporal_node_requires_one_child():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.TEMPORAL,
            operator=TemporalOperator.PREVIOUS,
            children=(),
        )


def test_valid_entry_rule():
    rule = RuleDefinition(
        rule_id="RULE-ENTRY-01",
        category=RuleCategory.ENTRY,
        expression=comparison(),
        output=RuleOutput.ENTRY_SIGNAL,
    )

    assert rule.category == RuleCategory.ENTRY


def test_rule_output_must_match_category():
    with pytest.raises(ValidationError):
        RuleDefinition(
            rule_id="RULE-ENTRY-01",
            category=RuleCategory.ENTRY,
            expression=comparison(),
            output=RuleOutput.EXIT_SIGNAL,
        )


def test_invalid_rule_id():
    with pytest.raises(ValidationError):
        RuleDefinition(
            rule_id="ENTRY-01",
            category=RuleCategory.ENTRY,
            expression=comparison(),
            output=RuleOutput.ENTRY_SIGNAL,
        )


def test_rule_dependencies_are_extracted():
    expression = ExpressionNode(
        kind=ExpressionKind.COMPARISON,
        operator=ComparisonOperator.GT,
        children=(
            feature_ref("FEAT-SMA-01"),
            ExpressionNode(
                kind=ExpressionKind.ARITHMETIC,
                operator=ArithmeticOperator.MULTIPLY,
                children=(parameter_ref("n_s"), constant(2)),
            ),
        ),
    )

    rule = RuleDefinition(
        rule_id="RULE-ENTRY-01",
        category=RuleCategory.ENTRY,
        expression=expression,
        output=RuleOutput.ENTRY_SIGNAL,
    )

    dependencies = rule.dependencies

    assert {
        (dependency.dependency_type, dependency.reference)
        for dependency in dependencies
    } == {
        (DependencyType.FEATURE, "FEAT-SMA-01"),
        (DependencyType.PARAMETER, "n_s"),
    }


def test_duplicate_rule_ids_rejected():
    rule = RuleDefinition(
        rule_id="RULE-ENTRY-01",
        category=RuleCategory.ENTRY,
        expression=comparison(),
        output=RuleOutput.ENTRY_SIGNAL,
    )

    with pytest.raises(ValidationError):
        RuleSet(rules=(rule, rule))


def test_valid_rule_set():
    entry = RuleDefinition(
        rule_id="RULE-ENTRY-01",
        category=RuleCategory.ENTRY,
        expression=comparison(),
        output=RuleOutput.ENTRY_SIGNAL,
    )

    exit_rule = RuleDefinition(
        rule_id="RULE-EXIT-01",
        category=RuleCategory.EXIT,
        expression=comparison(),
        output=RuleOutput.EXIT_SIGNAL,
    )

    rule_set = RuleSet(rules=(entry, exit_rule))

    assert len(rule_set.rules) == 2


def test_non_constant_cannot_contain_value():
    with pytest.raises(ValidationError):
        ExpressionNode(
            kind=ExpressionKind.FEATURE_REF,
            reference="FEAT-SMA-01",
            value=20,
        )

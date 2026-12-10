
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from strategylab.engines.feature_engine import FeatureValue
from strategylab.engines.rule_engine import (
    RuleContext,
    RuleEngine,
    RuleEvaluationStatus,
)
from strategylab.models.rules import (
    ArithmeticOperator,
    ComparisonOperator,
    ExpressionKind,
    ExpressionNode,
    LogicalOperator,
    RuleCategory,
    RuleDefinition,
    RuleOutput,
    TemporalOperator,
)
from strategylab.models.state import StrategyState


T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def constant(value):
    return ExpressionNode(kind=ExpressionKind.CONSTANT, value=value)


def feature_ref():
    return ExpressionNode(
        kind=ExpressionKind.FEATURE_REF,
        reference="FEAT-SMA-01",
    )


def comparison(left, operator, right):
    return ExpressionNode(
        kind=ExpressionKind.COMPARISON,
        operator=operator,
        children=(left, right),
    )


def make_rule(expression):
    return RuleDefinition(
        rule_id="RULE-ENTRY-01",
        category=RuleCategory.ENTRY,
        expression=expression,
        output=RuleOutput.ENTRY_SIGNAL,
    )


def make_context(value=25, timestamp=T0, ready=True, available_at=None):
    feature = FeatureValue(
        value=value if ready else None,
        ready=ready,
        timestamp=timestamp if ready else None,
        available_at=(available_at or timestamp) if ready else None,
    )

    return RuleContext(
        features={"FEAT-SMA-01": feature},
        parameters={"n_s": 10},
        state=StrategyState(),
        as_of=T0 + timedelta(minutes=30),
    )


def test_comparison_true():
    rule = make_rule(comparison(feature_ref(), ComparisonOperator.GT, constant(20)))

    result = RuleEngine().evaluate(rule, make_context())

    assert result.status == RuleEvaluationStatus.TRUE


def test_comparison_false():
    rule = make_rule(comparison(feature_ref(), ComparisonOperator.LT, constant(20)))

    result = RuleEngine().evaluate(rule, make_context())

    assert result.status == RuleEvaluationStatus.FALSE


def test_parameter_reference():
    expression = comparison(
        ExpressionNode(kind=ExpressionKind.PARAMETER_REF, reference="n_s"),
        ComparisonOperator.EQ,
        constant(10),
    )

    assert RuleEngine().evaluate(
        make_rule(expression), make_context()
    ).status == RuleEvaluationStatus.TRUE


def test_missing_parameter_returns_not_ready():
    expression = comparison(
        ExpressionNode(kind=ExpressionKind.PARAMETER_REF, reference="missing"),
        ComparisonOperator.GT,
        constant(5),
    )

    result = RuleEngine().evaluate(make_rule(expression), make_context())

    assert result.status == RuleEvaluationStatus.NOT_READY


def test_unready_feature_returns_not_ready():
    result = RuleEngine().evaluate(
        make_rule(comparison(feature_ref(), ComparisonOperator.GT, constant(20))),
        make_context(ready=False),
    )

    assert result.status == RuleEvaluationStatus.NOT_READY


def test_future_feature_returns_not_ready():
    future = T0 + timedelta(hours=1)

    result = RuleEngine().evaluate(
        make_rule(comparison(feature_ref(), ComparisonOperator.GT, constant(20))),
        make_context(timestamp=future),
    )

    assert result.status == RuleEvaluationStatus.NOT_READY


def test_arithmetic_expression():
    arithmetic = ExpressionNode(
        kind=ExpressionKind.ARITHMETIC,
        operator=ArithmeticOperator.MULTIPLY,
        children=(constant(10), constant(2)),
    )

    expression = comparison(arithmetic, ComparisonOperator.EQ, constant(20))

    assert RuleEngine().evaluate(
        make_rule(expression), make_context()
    ).status == RuleEvaluationStatus.TRUE


def test_division_by_zero_returns_not_ready():
    arithmetic = ExpressionNode(
        kind=ExpressionKind.ARITHMETIC,
        operator=ArithmeticOperator.DIVIDE,
        children=(constant(10), constant(0)),
    )

    expression = comparison(arithmetic, ComparisonOperator.GT, constant(1))

    assert RuleEngine().evaluate(
        make_rule(expression), make_context()
    ).status == RuleEvaluationStatus.NOT_READY


def test_logical_and():
    expression = ExpressionNode(
        kind=ExpressionKind.LOGICAL,
        operator=LogicalOperator.AND,
        children=(
            comparison(constant(10), ComparisonOperator.GT, constant(5)),
            comparison(constant(20), ComparisonOperator.GT, constant(15)),
        ),
    )

    assert RuleEngine().evaluate(
        make_rule(expression), make_context()
    ).status == RuleEvaluationStatus.TRUE


def test_logical_not():
    expression = ExpressionNode(
        kind=ExpressionKind.LOGICAL,
        operator=LogicalOperator.NOT,
        children=(comparison(constant(10), ComparisonOperator.GT, constant(20)),),
    )

    assert RuleEngine().evaluate(
        make_rule(expression), make_context()
    ).status == RuleEvaluationStatus.TRUE


def test_not_ready_propagates_through_not():
    expression = ExpressionNode(
        kind=ExpressionKind.LOGICAL,
        operator=LogicalOperator.NOT,
        children=(comparison(feature_ref(), ComparisonOperator.GT, constant(20)),),
    )

    assert RuleEngine().evaluate(
        make_rule(expression), make_context(ready=False)
    ).status == RuleEvaluationStatus.NOT_READY


def test_previous_observation():
    expression = comparison(
        ExpressionNode(
            kind=ExpressionKind.TEMPORAL,
            operator=TemporalOperator.PREVIOUS,
            children=(feature_ref(),),
        ),
        ComparisonOperator.GT,
        constant(20),
    )

    previous = make_context(value=25)
    previous = RuleContext(
        features=previous.features,
        parameters=previous.parameters,
        state=previous.state,
        as_of=T0,
    )

    current = make_context(value=10)

    result = RuleEngine().evaluate(
        make_rule(expression),
        current,
        history=(previous,),
    )

    assert result.status == RuleEvaluationStatus.TRUE


def test_previous_without_history_returns_not_ready():
    expression = comparison(
        ExpressionNode(
            kind=ExpressionKind.TEMPORAL,
            operator=TemporalOperator.PREVIOUS,
            children=(feature_ref(),),
        ),
        ComparisonOperator.GT,
        constant(20),
    )

    assert RuleEngine().evaluate(
        make_rule(expression), make_context()
    ).status == RuleEvaluationStatus.NOT_READY


def test_lag_two_observations():
    expression = comparison(
        ExpressionNode(
            kind=ExpressionKind.TEMPORAL,
            operator=TemporalOperator.LAG,
            offset=2,
            children=(feature_ref(),),
        ),
        ComparisonOperator.GT,
        constant(20),
    )

    history = tuple(
        RuleContext(
            features={
                "FEAT-SMA-01": FeatureValue(
                    value=value,
                    ready=True,
                    timestamp=T0 + timedelta(minutes=i),
                    available_at=T0 + timedelta(minutes=i),
                )
            },
            parameters={"n_s": 10},
            state=StrategyState(),
            as_of=T0 + timedelta(minutes=i),
        )
        for i, value in enumerate((25, 10))
    )

    result = RuleEngine().evaluate(
        make_rule(expression),
        make_context(),
        history=history,
    )

    assert result.status == RuleEvaluationStatus.TRUE


def test_non_boolean_root_returns_not_ready():
    result = RuleEngine().evaluate(
        make_rule(constant(10)),
        make_context(),
    )

    assert result.status == RuleEvaluationStatus.NOT_READY


def test_naive_evaluation_time_rejected():
    context = make_context()
    context = RuleContext(
        features=context.features,
        parameters=context.parameters,
        state=context.state,
        as_of=datetime(2026, 1, 1),
    )

    import pytest
    from strategylab.engines.rule_engine import RuleEvaluationError

    with pytest.raises(RuleEvaluationError):
        RuleEngine().evaluate(make_rule(constant(True)), context)

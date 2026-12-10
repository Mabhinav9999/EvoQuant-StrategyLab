
"""Evaluate strategy rule ASTs against point-in-time data."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Mapping, Sequence

from ..models.rules import (
    ArithmeticOperator,
    ComparisonOperator,
    ExpressionKind,
    ExpressionNode,
    LogicalOperator,
    RuleDefinition,
    TemporalOperator,
)
from ..models.state import StrategyState
from .feature_engine import FeatureValue


class RuleEvaluationStatus(str, Enum):
    TRUE = "TRUE"
    FALSE = "FALSE"
    NOT_READY = "NOT_READY"


@dataclass(frozen=True)
class RuleContext:
    features: Mapping[str, FeatureValue]
    parameters: Mapping[str, Any]
    state: StrategyState
    as_of: datetime


@dataclass(frozen=True)
class RuleEvaluation:
    rule_id: str
    status: RuleEvaluationStatus
    reason: str | None = None


@dataclass(frozen=True)
class _Unavailable:
    reason: str


class RuleEvaluationError(Exception):
    """Raised for invalid rule evaluation requests."""


class RuleEngine:
    def evaluate(
        self,
        rule: RuleDefinition,
        context: RuleContext,
        history: Sequence[RuleContext] = (),
    ) -> RuleEvaluation:
        self._validate_context(context)

        previous = tuple(history)
        for item in previous:
            self._validate_context(item)

        if any(
            previous[i].as_of >= previous[i + 1].as_of
            for i in range(len(previous) - 1)
        ) or (previous and previous[-1].as_of >= context.as_of):
            raise RuleEvaluationError(
                "History must be strictly chronological and precede as_of"
            )

        result = self._evaluate_node(rule.expression, context, previous)

        if isinstance(result, _Unavailable):
            return RuleEvaluation(
                rule_id=rule.rule_id,
                status=RuleEvaluationStatus.NOT_READY,
                reason=result.reason,
            )

        if not isinstance(result, bool):
            return RuleEvaluation(
                rule_id=rule.rule_id,
                status=RuleEvaluationStatus.NOT_READY,
                reason="Rule expression did not produce a boolean",
            )

        return RuleEvaluation(
            rule_id=rule.rule_id,
            status=(
                RuleEvaluationStatus.TRUE
                if result
                else RuleEvaluationStatus.FALSE
            ),
        )

    @staticmethod
    def _validate_context(context: RuleContext) -> None:
        if context.as_of.tzinfo is None or context.as_of.utcoffset() is None:
            raise RuleEvaluationError("as_of must be timezone-aware")

    def _evaluate_node(
        self,
        node: ExpressionNode,
        context: RuleContext,
        history: Sequence[RuleContext],
    ) -> Any:
        kind = node.kind

        if kind == ExpressionKind.CONSTANT:
            return node.value

        if kind == ExpressionKind.FEATURE_REF:
            feature = context.features.get(node.reference)
            if feature is None or not feature.ready:
                return _Unavailable(f"Feature unavailable: {node.reference}")

            if (
                feature.timestamp is None
                or feature.available_at is None
                or feature.timestamp > context.as_of
                or feature.available_at > context.as_of
            ):
                return _Unavailable(
                    f"Feature not available at evaluation time: {node.reference}"
                )

            return feature.value

        if kind == ExpressionKind.PARAMETER_REF:
            if node.reference not in context.parameters:
                return _Unavailable(f"Parameter missing: {node.reference}")

            value = context.parameters[node.reference]
            if value is None:
                return _Unavailable(f"Parameter is null: {node.reference}")

            return value

        if kind == ExpressionKind.STATE_REF:
            value = getattr(context.state, node.reference, None)
            if value is None:
                return _Unavailable(f"State unavailable: {node.reference}")
            return value

        if kind == ExpressionKind.TEMPORAL:
            offset = (
                1
                if node.operator == TemporalOperator.PREVIOUS
                else node.offset
            )
            if offset is None or len(history) < offset:
                return _Unavailable("Insufficient historical observations")

            index = len(history) - offset
            return self._evaluate_node(
                node.children[0],
                history[index],
                history[:index],
            )

        if kind == ExpressionKind.LOGICAL:
            values = [
                self._evaluate_node(child, context, history)
                for child in node.children
            ]

            if node.operator == LogicalOperator.NOT:
                value = values[0]
                return value if isinstance(value, _Unavailable) else (
                    not value if isinstance(value, bool)
                    else _Unavailable("NOT requires a boolean operand")
                )

            if node.operator == LogicalOperator.AND:
                if any(value is False for value in values):
                    return False
                if any(isinstance(value, _Unavailable) for value in values):
                    return _Unavailable("AND has an unavailable operand")
                if all(isinstance(value, bool) for value in values):
                    return True
                return _Unavailable("AND requires boolean operands")

            if node.operator == LogicalOperator.OR:
                if any(value is True for value in values):
                    return True
                if any(isinstance(value, _Unavailable) for value in values):
                    return _Unavailable("OR has an unavailable operand")
                if all(isinstance(value, bool) for value in values):
                    return False
                return _Unavailable("OR requires boolean operands")

        if kind == ExpressionKind.ARITHMETIC:
            left, right = (
                self._evaluate_node(child, context, history)
                for child in node.children
            )
            if isinstance(left, _Unavailable):
                return left
            if isinstance(right, _Unavailable):
                return right

            try:
                a, b = self._decimal(left), self._decimal(right)
                operations = {
                    ArithmeticOperator.ADD: lambda: a + b,
                    ArithmeticOperator.SUBTRACT: lambda: a - b,
                    ArithmeticOperator.MULTIPLY: lambda: a * b,
                    ArithmeticOperator.DIVIDE: lambda: a / b,
                }
                result = operations[node.operator]()
                return result if result.is_finite() else _Unavailable(
                    "Non-finite arithmetic result"
                )
            except (InvalidOperation, ZeroDivisionError, TypeError, ValueError):
                return _Unavailable("Invalid arithmetic operation")

        if kind == ExpressionKind.COMPARISON:
            left, right = (
                self._evaluate_node(child, context, history)
                for child in node.children
            )
            if isinstance(left, _Unavailable):
                return left
            if isinstance(right, _Unavailable):
                return right

            try:
                if self._is_number(left) and self._is_number(right):
                    left, right = self._decimal(left), self._decimal(right)
                elif type(left) is not type(right):
                    if not (
                        isinstance(left, str)
                        and isinstance(right, str)
                    ):
                        return _Unavailable("Incompatible comparison types")

                operations = {
                    ComparisonOperator.GT: lambda: left > right,
                    ComparisonOperator.LT: lambda: left < right,
                    ComparisonOperator.GTE: lambda: left >= right,
                    ComparisonOperator.LTE: lambda: left <= right,
                    ComparisonOperator.EQ: lambda: left == right,
                    ComparisonOperator.NEQ: lambda: left != right,
                }
                if (
                    node.operator in (
                        ComparisonOperator.GT,
                        ComparisonOperator.LT,
                        ComparisonOperator.GTE,
                        ComparisonOperator.LTE,
                    )
                    and not (
                        self._is_number(left)
                        or isinstance(left, (str, datetime))
                    )
                ):
                    return _Unavailable("Ordering is not supported for this type")

                return operations[node.operator]()
            except (TypeError, InvalidOperation, ValueError):
                return _Unavailable("Invalid comparison")

        return _Unavailable("Unsupported expression node")

    @staticmethod
    def _is_number(value: Any) -> bool:
        return (
            isinstance(value, (int, float, Decimal))
            and not isinstance(value, bool)
            and (not isinstance(value, float) or value == value and abs(value) != float("inf"))
            and (not isinstance(value, Decimal) or value.is_finite())
        )

    @classmethod
    def _decimal(cls, value: Any) -> Decimal:
        if not cls._is_number(value):
            raise TypeError("Expected a finite numeric value")
        return Decimal(str(value))

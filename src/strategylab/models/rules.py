
"""Rule representation using a validated Abstract Syntax Tree."""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
import math
import re

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class ExpressionKind(str, Enum):
    FEATURE_REF = "FEATURE_REF"
    PARAMETER_REF = "PARAMETER_REF"
    STATE_REF = "STATE_REF"
    CONSTANT = "CONSTANT"
    ARITHMETIC = "ARITHMETIC"
    COMPARISON = "COMPARISON"
    LOGICAL = "LOGICAL"
    TEMPORAL = "TEMPORAL"


class ArithmeticOperator(str, Enum):
    ADD = "ADD"
    SUBTRACT = "SUBTRACT"
    MULTIPLY = "MULTIPLY"
    DIVIDE = "DIVIDE"


class ComparisonOperator(str, Enum):
    GT = "GT"
    LT = "LT"
    GTE = "GTE"
    LTE = "LTE"
    EQ = "EQ"
    NEQ = "NEQ"


class LogicalOperator(str, Enum):
    AND = "AND"
    OR = "OR"
    NOT = "NOT"


class TemporalOperator(str, Enum):
    PREVIOUS = "PREVIOUS"
    LAG = "LAG"


class RuleCategory(str, Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    FILTER = "FILTER"
    RISK = "RISK"
    CONDITION = "CONDITION"


class RuleOutput(str, Enum):
    ENTRY_SIGNAL = "ENTRY_SIGNAL"
    EXIT_SIGNAL = "EXIT_SIGNAL"
    FILTER_RESULT = "FILTER_RESULT"
    RISK_TRIGGER = "RISK_TRIGGER"
    CONDITION_RESULT = "CONDITION_RESULT"


class DependencyType(str, Enum):
    FEATURE = "FEATURE"
    PARAMETER = "PARAMETER"
    STATE = "STATE"


class RuleDependency(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dependency_type: DependencyType
    reference: str = Field(min_length=1)


class ExpressionNode(BaseModel):
    """A single node in a strategy rule AST."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ExpressionKind
    operator: (
        ArithmeticOperator
        | ComparisonOperator
        | LogicalOperator
        | TemporalOperator
        | None
    ) = None
    reference: str | None = None
    value: bool | int | float | str | Decimal | None = None
    children: tuple[ExpressionNode, ...] = ()
    offset: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_node(self) -> ExpressionNode:
        kind = self.kind
        operator = self.operator
        children = self.children
        reference = self.reference
        offset = self.offset

        if kind != ExpressionKind.CONSTANT and "value" in self.model_fields_set:
            raise ValueError("Only constant nodes can contain literal values")

        if kind not in (
            ExpressionKind.FEATURE_REF,
            ExpressionKind.PARAMETER_REF,
            ExpressionKind.STATE_REF,
        ) and "reference" in self.model_fields_set:
            raise ValueError("Only reference nodes can contain references")

        if kind == ExpressionKind.FEATURE_REF:
            if not reference or not re.fullmatch(
                r"FEAT-[A-Za-z0-9][A-Za-z0-9_-]*", reference
            ):
                raise ValueError("Invalid feature reference")
            if operator is not None or children or offset is not None:
                raise ValueError("Feature references cannot have operators or children")
            if "value" in self.model_fields_set:
                raise ValueError("Feature references cannot have literal values")

        elif kind == ExpressionKind.PARAMETER_REF:
            if not reference or not re.fullmatch(
                r"[A-Za-z][A-Za-z0-9_]*", reference
            ):
                raise ValueError("Invalid parameter reference")
            if operator is not None or children or offset is not None:
                raise ValueError("Parameter references cannot have operators or children")
            if "value" in self.model_fields_set:
                raise ValueError("Parameter references cannot have literal values")

        elif kind == ExpressionKind.STATE_REF:
            allowed = {
                "position",
                "entry_fill_price",
                "entry_timestamp",
            }
            if reference not in allowed:
                raise ValueError("Unknown strategy state reference")
            if operator is not None or children or offset is not None:
                raise ValueError("State references cannot have operators or children")
            if "value" in self.model_fields_set:
                raise ValueError("State references cannot have literal values")

        elif kind == ExpressionKind.CONSTANT:
            if "value" not in self.model_fields_set or self.value is None:
                raise ValueError("Constant nodes require a non-null value")
            if operator is not None or reference is not None or children or offset is not None:
                raise ValueError("Constant nodes cannot have operators, references or children")
            if isinstance(self.value, float) and not math.isfinite(self.value):
                raise ValueError("Constant values must be finite")
            if isinstance(self.value, Decimal) and not self.value.is_finite():
                raise ValueError("Constant values must be finite")

        elif kind == ExpressionKind.ARITHMETIC:
            if not isinstance(operator, ArithmeticOperator):
                raise ValueError("Arithmetic nodes require an arithmetic operator")
            if len(children) != 2 or reference is not None or offset is not None:
                raise ValueError("Arithmetic nodes require exactly two children")

        elif kind == ExpressionKind.COMPARISON:
            if not isinstance(operator, ComparisonOperator):
                raise ValueError("Comparison nodes require a comparison operator")
            if len(children) != 2 or reference is not None or offset is not None:
                raise ValueError("Comparison nodes require exactly two children")

        elif kind == ExpressionKind.LOGICAL:
            if not isinstance(operator, LogicalOperator):
                raise ValueError("Logical nodes require a logical operator")
            if reference is not None or offset is not None:
                raise ValueError("Logical nodes cannot have references or offsets")
            if operator == LogicalOperator.NOT and len(children) != 1:
                raise ValueError("NOT requires exactly one child")
            if operator in (LogicalOperator.AND, LogicalOperator.OR) and len(children) < 2:
                raise ValueError("AND and OR require at least two children")

        elif kind == ExpressionKind.TEMPORAL:
            if not isinstance(operator, TemporalOperator):
                raise ValueError("Temporal nodes require a temporal operator")
            if len(children) != 1 or reference is not None:
                raise ValueError("Temporal nodes require exactly one child")
            if operator == TemporalOperator.PREVIOUS and offset not in (None, 1):
                raise ValueError("PREVIOUS always refers to one observation")
            if operator == TemporalOperator.LAG and offset is None:
                raise ValueError("LAG requires an explicit positive offset")

        if kind not in (
            ExpressionKind.ARITHMETIC,
            ExpressionKind.COMPARISON,
            ExpressionKind.LOGICAL,
            ExpressionKind.TEMPORAL,
        ) and children:
            raise ValueError("Leaf nodes cannot contain children")

        return self


class RuleDefinition(BaseModel):
    """A strategy rule and its declared semantic output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(
        pattern=r"^RULE-[A-Za-z0-9][A-Za-z0-9_-]*$"
    )
    category: RuleCategory
    expression: ExpressionNode
    output: RuleOutput

    @model_validator(mode="after")
    def validate_output(self) -> RuleDefinition:
        expected = {
            RuleCategory.ENTRY: RuleOutput.ENTRY_SIGNAL,
            RuleCategory.EXIT: RuleOutput.EXIT_SIGNAL,
            RuleCategory.FILTER: RuleOutput.FILTER_RESULT,
            RuleCategory.RISK: RuleOutput.RISK_TRIGGER,
            RuleCategory.CONDITION: RuleOutput.CONDITION_RESULT,
        }

        if self.output != expected[self.category]:
            raise ValueError(
                f"{self.category.value} rules must produce "
                f"{expected[self.category].value}"
            )

        return self

    @property
    def dependencies(self) -> tuple[RuleDependency, ...]:
        """Return unique references used by the expression tree."""

        found = set()

        def collect(node: ExpressionNode) -> None:
            if node.kind == ExpressionKind.FEATURE_REF:
                found.add((DependencyType.FEATURE, node.reference))
            elif node.kind == ExpressionKind.PARAMETER_REF:
                found.add((DependencyType.PARAMETER, node.reference))
            elif node.kind == ExpressionKind.STATE_REF:
                found.add((DependencyType.STATE, node.reference))

            for child in node.children:
                collect(child)

        collect(self.expression)

        return tuple(
            RuleDependency(
                dependency_type=dependency_type,
                reference=reference,
            )
            for dependency_type, reference in sorted(
                found, key=lambda item: (item[0].value, item[1])
            )
        )


class RuleSet(BaseModel):
    """Collection of rules with unique identifiers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rules: tuple[RuleDefinition, ...] = ()

    @model_validator(mode="after")
    def validate_rule_ids(self) -> RuleSet:
        rule_ids = [rule.rule_id for rule in self.rules]

        if len(rule_ids) != len(set(rule_ids)):
            raise ValueError("Rule IDs must be unique")

        return self

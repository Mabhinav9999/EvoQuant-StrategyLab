
"""Structural and cross-component strategy constraint checking."""

from __future__ import annotations

from typing import Any

from ..models.parameters import (
    ConstraintOperator,
    ParameterInstance,
    ParameterSpace,
)
from ..models.rules import DependencyType
from ..models.strategy import Strategy
from .results import ValidationIssue, ValidationResult, ValidationSeverity


class ConstraintChecker:
    STATE_REFERENCES = frozenset({
        "position",
        "entry_fill_price",
        "entry_timestamp",
    })

    def __init__(
        self,
        parameter_space: ParameterSpace | None = None,
    ) -> None:
        self.parameter_space = parameter_space

    @staticmethod
    def _issue(
        code: str,
        message: str,
        component: str,
        path: str | None = None,
    ) -> ValidationIssue:
        return ValidationIssue(
            code=code,
            message=message,
            severity=ValidationSeverity.ERROR,
            component=component,
            path=path,
        )

    def check(self, instance: ParameterInstance) -> ValidationResult:
        """Backward-compatible parameter-only validation."""
        if self.parameter_space is None:
            raise ValueError("A ParameterSpace is required for check()")

        issues = self._parameter_issues(instance, self.parameter_space)
        return ValidationResult.from_issues(
            issues,
            target=self.parameter_space.space_id,
        )

    def check_strategy(self, strategy: Strategy) -> ValidationResult:
        """Validate strategy components and their cross-references."""
        issues = list(
            self._parameter_issues(
                strategy.parameters,
                strategy.parameter_space,
            )
        )

        feature_ids = {
            feature.feature_id for feature in strategy.features.features
        }
        definitions = {
            definition.name: definition
            for definition in strategy.parameter_space.definitions
        }
        supplied_values = strategy.parameters.values

        for feature in strategy.features.features:
            for dependency in feature.dependencies:
                if dependency.feature_id not in feature_ids:
                    issues.append(
                        self._issue(
                            "UNKNOWN_FEATURE_DEPENDENCY",
                            f"Feature {feature.feature_id} references "
                            f"unknown feature {dependency.feature_id}",
                            "FEATURES",
                            f"features.{feature.feature_id}.dependencies",
                        )
                    )

        for rule in strategy.rules.rules:
            for dependency in rule.dependencies:
                reference = dependency.reference

                if dependency.dependency_type == DependencyType.FEATURE:
                    if reference not in feature_ids:
                        issues.append(
                            self._issue(
                                "UNKNOWN_FEATURE_REFERENCE",
                                f"Rule {rule.rule_id} references unknown "
                                f"feature {reference}",
                                "RULES",
                                f"rules.{rule.rule_id}.expression",
                            )
                        )

                elif dependency.dependency_type == DependencyType.PARAMETER:
                    definition = definitions.get(reference)

                    if definition is None:
                        issues.append(
                            self._issue(
                                "UNKNOWN_PARAMETER_REFERENCE",
                                f"Rule {rule.rule_id} references unknown "
                                f"parameter {reference}",
                                "RULES",
                                f"rules.{rule.rule_id}.expression",
                            )
                        )
                        continue

                    if reference in supplied_values:
                        resolved = supplied_values[reference] is not None
                    else:
                        resolved = (
                            "default" in definition.model_fields_set
                            and definition.default is not None
                        )

                    if not resolved:
                        issues.append(
                            self._issue(
                                "UNRESOLVED_PARAMETER_REFERENCE",
                                f"Rule {rule.rule_id} references parameter "
                                f"{reference}, but it has no usable "
                                f"value or non-null default",
                                "RULES",
                                f"rules.{rule.rule_id}.expression",
                            )
                        )

                elif dependency.dependency_type == DependencyType.STATE:
                    if reference not in self.STATE_REFERENCES:
                        issues.append(
                            self._issue(
                                "UNKNOWN_STATE_REFERENCE",
                                f"Rule {rule.rule_id} references unknown "
                                f"state field {reference}",
                                "RULES",
                                f"rules.{rule.rule_id}.expression",
                            )
                        )

        return ValidationResult.from_issues(
            tuple(issues),
            target=strategy.reference,
        )

    @staticmethod
    def _parameter_issues(
        instance: ParameterInstance,
        parameter_space: ParameterSpace,
    ) -> tuple[ValidationIssue, ...]:
        issues: list[ValidationIssue] = []

        try:
            instance.validate_against(parameter_space.definitions)
        except (ValueError, TypeError) as exc:
            issues.append(
                ConstraintChecker._issue(
                    "INVALID_PARAMETER_INSTANCE",
                    str(exc),
                    "PARAMETERS",
                    "parameters",
                )
            )

        values = dict(instance.values)

        for definition in parameter_space.definitions:
            if (
                definition.name not in values
                and "default" in definition.model_fields_set
            ):
                values[definition.name] = definition.default

        for index, constraint in enumerate(parameter_space.constraints):
            try:
                ConstraintChecker._check_constraint(constraint, values)
            except (ValueError, TypeError, KeyError) as exc:
                issues.append(
                    ConstraintChecker._issue(
                        "PARAMETER_CONSTRAINT_FAILED",
                        str(exc) or type(exc).__name__,
                        "PARAMETER_SPACE",
                        f"parameter_space.constraints[{index}]",
                    )
                )

        return tuple(issues)

    @staticmethod
    def _check_constraint(
        constraint: Any,
        values: dict[str, Any],
    ) -> None:
        if constraint.left_parameter not in values:
            raise ValueError(
                f"Missing value for constrained parameter: "
                f"{constraint.left_parameter}"
            )

        left = values[constraint.left_parameter]

        if constraint.right_parameter is not None:
            if constraint.right_parameter not in values:
                raise ValueError(
                    f"Missing value for constrained parameter: "
                    f"{constraint.right_parameter}"
                )
            right = values[constraint.right_parameter]
        else:
            right = constraint.right_value

        if left is None or right is None:
            raise ValueError(
                f"Constraint cannot compare null values: "
                f"{constraint.left_parameter}"
            )

        operations = {
            ConstraintOperator.LT: lambda a, b: a < b,
            ConstraintOperator.LTE: lambda a, b: a <= b,
            ConstraintOperator.GT: lambda a, b: a > b,
            ConstraintOperator.GTE: lambda a, b: a >= b,
            ConstraintOperator.EQ: lambda a, b: a == b,
            ConstraintOperator.NEQ: lambda a, b: a != b,
        }

        if not operations[constraint.operator](left, right):
            raise ValueError(
                f"Parameter constraint failed: "
                f"{constraint.left_parameter} "
                f"{constraint.operator.value} "
                f"{constraint.right_parameter or constraint.right_value}"
            )

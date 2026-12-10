
"""Validated construction of immutable strategies."""

from __future__ import annotations

from pydantic import ValidationError

from ..models.features import FeatureSet
from ..models.identity import StrategyRef
from ..models.market import MarketConfiguration
from ..models.parameters import ParameterInstance, ParameterSpace
from ..models.rules import RuleSet
from ..models.state import StrategyState
from ..models.strategy import Strategy
from ..validation.constraint_checker import ConstraintChecker
from ..validation.results import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from .identity_allocator import IdentityAllocator
_DEFAULT_ALLOCATOR = IdentityAllocator()


class StrategyBuildError(Exception):
    def __init__(self, result: ValidationResult) -> None:
        self.validation_result = result
        super().__init__(
            "; ".join(issue.message for issue in result.issues)
            or "Strategy construction failed"
        )


class StrategyBuilder:
    def __init__(
        self,
        checker: ConstraintChecker | None = None,
        allocator: IdentityAllocator | None = None,
    ) -> None:
        self.checker = checker or ConstraintChecker()
        self.allocator = self.allocator = allocator if allocator is not None else _DEFAULT_ALLOCATOR

    def build(
        self,
        *,
        features: FeatureSet,
        state: StrategyState,
        rules: RuleSet,
        parameters: ParameterInstance,
        parameter_space: ParameterSpace,
        market: MarketConfiguration,
        name: str | None = None,
        tags: tuple[str, ...] = (),
        parents: tuple[StrategyRef, ...] = (),
        description: str | None = None,
    ) -> Strategy:
        identity = self.allocator.allocate(
            name=name,
            tags=tags,
            parents=parents,
        )

        try:
            strategy = Strategy(
                identity=identity,
                features=features,
                state=state,
                rules=rules,
                parameters=parameters,
                parameter_space=parameter_space,
                market=market,
                description=description,
            )
        except ValidationError as exc:
            issues = tuple(
                ValidationIssue(
                    code="STRATEGY_MODEL_VALIDATION_FAILED",
                    message=error["msg"],
                    severity=ValidationSeverity.ERROR,
                    component="STRATEGY",
                    path=".".join(map(str, error["loc"])) or None,
                )
                for error in exc.errors()
            )
            result = ValidationResult.from_issues(
                issues,
                target=str(identity.reference),
            )
            raise StrategyBuildError(result) from exc

        result = self.checker.check_strategy(strategy)
        if not result.is_valid:
            raise StrategyBuildError(result)

        return strategy

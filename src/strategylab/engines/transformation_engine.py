
"""Strategy transformation lifecycle and validation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import RLock
from typing import Any, Mapping
from uuid import uuid4

from pydantic import ValidationError

from ..models.identity import StrategyIdentity, StrategyRef
from ..models.strategy import Strategy
from ..validation.constraint_checker import ConstraintChecker
from ..validation.results import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)
from .identity_allocator import (
    DEFAULT_IDENTITY_ALLOCATOR,
    IdentityAllocator,
)
from .version_manager import VersionLineageManager


class TransformationMode(str, Enum):
    REVISION = "REVISION"
    OFFSPRING = "OFFSPRING"
    COMPOSITION = "COMPOSITION"


class CandidateStatus(str, Enum):
    DRAFT = "DRAFT"
    VALIDATED = "VALIDATED"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    COMMITTED = "COMMITTED"
    DISCARDED = "DISCARDED"


class TransformationError(Exception):
    pass


@dataclass(slots=True)
class TransformationCandidate:
    candidate_id: str
    mode: TransformationMode
    source: Strategy
    identity: StrategyIdentity
    changes: Mapping[str, Any]
    status: CandidateStatus = CandidateStatus.DRAFT
    strategy: Strategy | None = None
    validation_result: ValidationResult | None = None


class TransformationEngine:
    def __init__(
        self,
        checker: ConstraintChecker | None = None,
        allocator: IdentityAllocator | None = None,
        version_manager: VersionLineageManager | None = None,
    ) -> None:
        self.checker = checker or ConstraintChecker()
        self.allocator = (
            allocator if allocator is not None else DEFAULT_IDENTITY_ALLOCATOR
        )
        self.version_manager = version_manager
        self._candidates: dict[str, TransformationCandidate] = {}
        self._committed: dict[str, Strategy] = {}
        self._lock = RLock()

    def create_candidate(
        self,
        source: Strategy,
        changes: Mapping[str, Any],
        mode: TransformationMode = TransformationMode.REVISION,
        parents: tuple[StrategyRef, ...] = (),
    ) -> TransformationCandidate:
        allowed = set(Strategy.model_fields) - {"identity"}
        unknown = set(changes) - allowed

        if unknown:
            raise TransformationError(
                f"Unsupported strategy fields: {sorted(unknown)}"
            )

        if not changes or all(
            value == getattr(source, key) for key, value in changes.items()
        ):
            raise TransformationError("A no-op transformation is not allowed")

        if mode == TransformationMode.REVISION:
            if parents:
                raise TransformationError(
                    "Ordinary revisions derive parentage from the source"
                )
            identity = source.identity.with_version(source.version + 1)

        elif mode == TransformationMode.OFFSPRING:
            if parents:
                raise TransformationError(
                    "Offspring parentage is the source strategy"
                )
            identity = self.allocator.allocate(
                name=source.identity.name,
                tags=source.identity.tags,
                parents=(source.identity.reference,),
            )

        elif mode == TransformationMode.COMPOSITION:
            if source.identity.reference not in parents or len(set(parents)) < 2:
                raise TransformationError(
                    "Composition requires at least two unique parents, "
                    "including the source"
                )
            identity = self.allocator.allocate(
                name=source.identity.name,
                tags=source.identity.tags,
                parents=parents,
            )

        else:
            raise TransformationError("Unsupported transformation mode")

        candidate = TransformationCandidate(
            candidate_id=uuid4().hex,
            mode=mode,
            source=source,
            identity=identity,
            changes=dict(changes),
        )

        with self._lock:
            self._candidates[candidate.candidate_id] = candidate

        return candidate

    def validate(
        self,
        candidate: TransformationCandidate,
    ) -> ValidationResult:
        self._require_status(candidate, CandidateStatus.DRAFT)

        data = {
            field: getattr(candidate.source, field)
            for field in Strategy.model_fields
        }
        data.update(candidate.changes)
        data["identity"] = candidate.identity

        try:
            strategy = Strategy(**data)

        except ValidationError as exc:
            result = ValidationResult.from_issues(
                [
                    ValidationIssue(
                        code="STRATEGY_MODEL_VALIDATION_FAILED",
                        message=error["msg"],
                        severity=ValidationSeverity.ERROR,
                        component="STRATEGY",
                        path=".".join(
                            str(part) for part in error["loc"]
                        ) or None,
                    )
                    for error in exc.errors()
                ],
                target=str(candidate.identity.reference),
            )

            candidate.validation_result = result
            candidate.status = CandidateStatus.REJECTED
            return result

        result = self.checker.check_strategy(strategy)
        candidate.validation_result = result

        if not result.is_valid:
            candidate.status = CandidateStatus.REJECTED
            candidate.strategy = None
            return result

        candidate.strategy = strategy
        candidate.status = CandidateStatus.VALIDATED
        return result

    def accept(self, candidate: TransformationCandidate) -> None:
        self._require_status(candidate, CandidateStatus.VALIDATED)
        candidate.status = CandidateStatus.ACCEPTED

    def commit(self, candidate: TransformationCandidate) -> Strategy:
        self._require_status(candidate, CandidateStatus.ACCEPTED)

        if candidate.strategy is None:
            raise TransformationError("Candidate has no validated strategy")

        reference = candidate.strategy.reference

        with self._lock:
            if reference in self._committed:
                raise TransformationError(
                    f"Strategy version already committed: {reference}"
                )

            if self.version_manager is not None:
                try:
                    self.version_manager.commit(candidate.strategy)
                except Exception as exc:
                    raise TransformationError(
                        f"Version registration failed: {exc}"
                    ) from exc

            self._committed[reference] = candidate.strategy
            candidate.status = CandidateStatus.COMMITTED

        return candidate.strategy

    def discard(self, candidate: TransformationCandidate) -> None:
        with self._lock:
            if candidate.status in {
                CandidateStatus.COMMITTED,
                CandidateStatus.DISCARDED,
            }:
                raise TransformationError(
                    f"Cannot discard candidate in {candidate.status.value} state"
                )

            candidate.strategy = None
            candidate.status = CandidateStatus.DISCARDED

    def get_committed(self, reference: str) -> Strategy | None:
        with self._lock:
            if self.version_manager is not None:
                strategy_ref = StrategyRef.model_validate(
                    {
                        "strategy_id": reference.split("@")[0],
                        "version": int(reference.rsplit("v", 1)[1]),
                    }
                )
                return self.version_manager.get(strategy_ref)

            return self._committed.get(reference)

    @staticmethod
    def _require_status(
        candidate: TransformationCandidate,
        expected: CandidateStatus,
    ) -> None:
        if candidate.status != expected:
            raise TransformationError(
                f"Expected {expected.value}, got {candidate.status.value}"
            )

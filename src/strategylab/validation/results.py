
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ValidationSeverity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"


class ValidationIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: ValidationSeverity
    component: str = Field(min_length=1)
    path: str | None = None


class ValidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    is_valid: bool
    issues: tuple[ValidationIssue, ...] = ()
    target: str | None = None

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(
            issue for issue in self.issues
            if issue.severity == ValidationSeverity.ERROR
        )

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(
            issue for issue in self.issues
            if issue.severity == ValidationSeverity.WARNING
        )

    @property
    def error_count(self) -> int:
        return len(self.errors)

    @property
    def warning_count(self) -> int:
        return len(self.warnings)

    @classmethod
    def from_issues(
        cls,
        issues: tuple[ValidationIssue, ...],
        target: str | None = None,
    ) -> "ValidationResult":
        return cls(
            is_valid=not any(
                issue.severity == ValidationSeverity.ERROR
                for issue in issues
            ),
            issues=issues,
            target=target,
        )


def ok(*, target: str | None = None) -> ValidationResult:
    return ValidationResult(
        is_valid=True,
        target=target,
    )


def fail(
    errors: tuple[str, ...],
    *,
    target: str | None = None,
) -> ValidationResult:
    issues = tuple(
        ValidationIssue(
            code="VALIDATION_FAILED",
            message=message,
            severity=ValidationSeverity.ERROR,
            component="PARAMETER_SPACE",
        )
        for message in errors
    )

    return ValidationResult(
        is_valid=False,
        issues=issues,
        target=target,
    )
def combine(
    results: tuple[ValidationResult, ...],
    *,
    target: str | None = None,
) -> ValidationResult:
    issues = tuple(
        issue
        for result in results
        for issue in result.issues
    )

    return ValidationResult.from_issues(issues, target=target)

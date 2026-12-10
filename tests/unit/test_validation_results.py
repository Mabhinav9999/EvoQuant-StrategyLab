
from pydantic import ValidationError
import pytest

from strategylab.validation.results import (
    ValidationIssue,
    ValidationResult,
    ValidationSeverity,
)


def issue(severity):
    return ValidationIssue(
        code="TEST_001",
        message="Test issue",
        severity=severity,
        component="TEST",
    )


def test_valid_result_without_issues():
    result = ValidationResult.from_issues(())
    assert result.is_valid
    assert result.error_count == 0
    assert result.warning_count == 0


def test_error_makes_result_invalid():
    result = ValidationResult.from_issues(
        (issue(ValidationSeverity.ERROR),)
    )
    assert not result.is_valid
    assert result.error_count == 1


def test_warning_does_not_make_result_invalid():
    result = ValidationResult.from_issues(
        (issue(ValidationSeverity.WARNING),)
    )
    assert result.is_valid
    assert result.warning_count == 1


def test_mixed_issues():
    result = ValidationResult.from_issues((
        issue(ValidationSeverity.ERROR),
        issue(ValidationSeverity.WARNING),
    ))
    assert not result.is_valid
    assert result.error_count == 1
    assert result.warning_count == 1


def test_issue_is_frozen():
    item = issue(ValidationSeverity.ERROR)
    with pytest.raises(ValidationError):
        item.code = "CHANGED"


def test_empty_code_rejected():
    with pytest.raises(ValidationError):
        ValidationIssue(
            code="",
            message="Test",
            severity=ValidationSeverity.ERROR,
            component="TEST",
        )


def test_empty_message_rejected():
    with pytest.raises(ValidationError):
        ValidationIssue(
            code="TEST",
            message="",
            severity=ValidationSeverity.ERROR,
            component="TEST",
        )


def test_empty_component_rejected():
    with pytest.raises(ValidationError):
        ValidationIssue(
            code="TEST",
            message="Test",
            severity=ValidationSeverity.ERROR,
            component="",
        )

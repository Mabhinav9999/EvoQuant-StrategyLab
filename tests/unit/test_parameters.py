
import pytest
from pydantic import ValidationError

from strategylab.models.parameters import (
    ConstraintOperator,
    ParameterConstraint,
    ParameterDefinition,
    ParameterInstance,
    ParameterSpace,
    ParameterType,
)


def test_integer_definition():
    definition = ParameterDefinition(
        name="n_s",
        data_type=ParameterType.INTEGER,
        minimum=5,
        maximum=30,
    )

    definition.validate_value(10)


def test_real_definition():
    definition = ParameterDefinition(
        name="SL",
        data_type=ParameterType.REAL,
        minimum=0.0,
        maximum=0.05,
    )

    definition.validate_value(0.02)


def test_boolean_definition():
    definition = ParameterDefinition(
        name="enabled",
        data_type=ParameterType.BOOLEAN,
    )

    definition.validate_value(True)


def test_categorical_definition():
    definition = ParameterDefinition(
        name="method",
        data_type=ParameterType.CATEGORICAL,
        choices=("SMA", "EMA"),
    )

    definition.validate_value("SMA")


def test_integer_rejects_float():
    definition = ParameterDefinition(
        name="period",
        data_type=ParameterType.INTEGER,
    )

    with pytest.raises(ValueError):
        definition.validate_value(10.0)


def test_integer_rejects_boolean():
    definition = ParameterDefinition(
        name="period",
        data_type=ParameterType.INTEGER,
    )

    with pytest.raises(ValueError):
        definition.validate_value(True)


def test_boolean_rejects_integer():
    definition = ParameterDefinition(
        name="enabled",
        data_type=ParameterType.BOOLEAN,
    )

    with pytest.raises(ValueError):
        definition.validate_value(1)


def test_real_rejects_non_finite_value():
    definition = ParameterDefinition(
        name="SL",
        data_type=ParameterType.REAL,
    )

    with pytest.raises(ValueError):
        definition.validate_value(float("inf"))


def test_integer_bounds_must_be_integers():
    with pytest.raises(ValidationError):
        ParameterDefinition(
            name="period",
            data_type=ParameterType.INTEGER,
            minimum=1.5,
        )


def test_minimum_cannot_exceed_maximum():
    with pytest.raises(ValidationError):
        ParameterDefinition(
            name="period",
            data_type=ParameterType.INTEGER,
            minimum=30,
            maximum=5,
        )


def test_numeric_parameter_rejects_choices():
    with pytest.raises(ValidationError):
        ParameterDefinition(
            name="period",
            data_type=ParameterType.INTEGER,
            choices=("10", "20"),
        )


def test_categorical_parameter_requires_choices():
    with pytest.raises(ValidationError):
        ParameterDefinition(
            name="method",
            data_type=ParameterType.CATEGORICAL,
        )


def test_duplicate_categorical_choices_rejected():
    with pytest.raises(ValidationError):
        ParameterDefinition(
            name="method",
            data_type=ParameterType.CATEGORICAL,
            choices=("SMA", "SMA"),
        )


def test_optional_parameter_with_default():
    definition = ParameterDefinition(
        name="enabled",
        data_type=ParameterType.BOOLEAN,
        required=False,
        default=True,
    )

    assert definition.default is True


def test_required_parameter_cannot_have_default():
    with pytest.raises(ValidationError):
        ParameterDefinition(
            name="period",
            data_type=ParameterType.INTEGER,
            default=10,
        )


def test_null_requires_nullable_definition():
    definition = ParameterDefinition(
        name="enabled",
        data_type=ParameterType.BOOLEAN,
        nullable=True,
    )

    definition.validate_value(None)


def test_null_rejected_when_not_nullable():
    definition = ParameterDefinition(
        name="enabled",
        data_type=ParameterType.BOOLEAN,
    )

    with pytest.raises(ValueError):
        definition.validate_value(None)


def test_parameter_instance():
    instance = ParameterInstance(
        values={
            "n_s": 10,
            "n_l": 50,
            "SL": 0.02,
            "TP": 0.04,
        }
    )

    assert instance.values["n_s"] == 10


def test_parameter_instance_rejects_non_finite_values():
    with pytest.raises(ValidationError):
        ParameterInstance(values={"SL": float("nan")})


@pytest.mark.parametrize(
    "name",
    ("1period", "_period", "stop-loss", "period.name", "café"),
)
def test_parameter_instance_rejects_invalid_names(name):
    with pytest.raises(ValidationError):
        ParameterInstance(values={name: 10})


def test_required_parameter_validation():
    definitions = (
        ParameterDefinition(
            name="n_s",
            data_type=ParameterType.INTEGER,
        ),
    )

    instance = ParameterInstance(values={})

    with pytest.raises(ValueError):
        instance.validate_against(definitions)


def test_unknown_parameter_rejected():
    definitions = (
        ParameterDefinition(
            name="n_s",
            data_type=ParameterType.INTEGER,
        ),
    )

    instance = ParameterInstance(values={"unknown": 10})

    with pytest.raises(ValueError):
        instance.validate_against(definitions)


def test_optional_default_can_be_omitted():
    definitions = (
        ParameterDefinition(
            name="enabled",
            data_type=ParameterType.BOOLEAN,
            required=False,
            default=True,
        ),
    )

    ParameterInstance(values={}).validate_against(definitions)


def test_optional_without_default_must_be_supplied():
    definitions = (
        ParameterDefinition(
            name="enabled",
            data_type=ParameterType.BOOLEAN,
            required=False,
        ),
    )

    with pytest.raises(ValueError):
        ParameterInstance(values={}).validate_against(definitions)


def test_parameter_value_must_match_definition():
    definitions = (
        ParameterDefinition(
            name="n_s",
            data_type=ParameterType.INTEGER,
        ),
    )

    instance = ParameterInstance(values={"n_s": 10.5})

    with pytest.raises(ValueError):
        instance.validate_against(definitions)


def test_parameter_value_must_respect_bounds():
    definitions = (
        ParameterDefinition(
            name="n_s",
            data_type=ParameterType.INTEGER,
            minimum=5,
            maximum=30,
        ),
    )

    instance = ParameterInstance(values={"n_s": 40})

    with pytest.raises(ValueError):
        instance.validate_against(definitions)


def test_nullable_parameter_accepts_explicit_null():
    definitions = (
        ParameterDefinition(
            name="enabled",
            data_type=ParameterType.BOOLEAN,
            nullable=True,
        ),
    )

    ParameterInstance(
        values={"enabled": None}
    ).validate_against(definitions)


def test_parameter_constraint_requires_one_operand():
    with pytest.raises(ValidationError):
        ParameterConstraint(
            left_parameter="n_s",
            operator=ConstraintOperator.GT,
        )


def test_parameter_constraint_rejects_self_comparison():
    with pytest.raises(ValidationError):
        ParameterConstraint(
            left_parameter="n_s",
            operator=ConstraintOperator.GT,
            right_parameter="n_s",
        )


def test_parameter_space_accepts_numeric_constraint():
    definitions = (
        ParameterDefinition(
            name="n_s",
            data_type=ParameterType.INTEGER,
        ),
        ParameterDefinition(
            name="n_l",
            data_type=ParameterType.INTEGER,
        ),
    )
    space = ParameterSpace(
        space_id="PS-MACD",
        definitions=definitions,
        constraints=(
            ParameterConstraint(
                left_parameter="n_s",
                operator=ConstraintOperator.LT,
                right_parameter="n_l",
            ),
        ),
    )

    space.validate_instance(
        ParameterInstance(values={"n_s": 10, "n_l": 20})
    )


def test_parameter_space_rejects_failed_constraint():
    definitions = (
        ParameterDefinition(
            name="n_s",
            data_type=ParameterType.INTEGER,
        ),
    )
    space = ParameterSpace(
        space_id="PS-SMA",
        definitions=definitions,
        constraints=(
            ParameterConstraint(
                left_parameter="n_s",
                operator=ConstraintOperator.GTE,
                right_value=10,
            ),
        ),
    )

    with pytest.raises(ValueError):
        space.validate_instance(
            ParameterInstance(values={"n_s": 5})
        )

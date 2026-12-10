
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


def make_space():
    return ParameterSpace(
        space_id="PS-MA-01",
        version=1,
        definitions=(
            ParameterDefinition(
                name="n_s",
                data_type=ParameterType.INTEGER,
                minimum=5,
                maximum=30,
            ),
            ParameterDefinition(
                name="n_l",
                data_type=ParameterType.INTEGER,
                minimum=31,
                maximum=100,
            ),
            ParameterDefinition(
                name="SL",
                data_type=ParameterType.REAL,
                minimum=0.001,
                maximum=0.05,
            ),
            ParameterDefinition(
                name="TP",
                data_type=ParameterType.REAL,
                minimum=0.001,
                maximum=0.10,
            ),
        ),
        constraints=(
            ParameterConstraint(
                left_parameter="n_s",
                operator=ConstraintOperator.LT,
                right_parameter="n_l",
            ),
        ),
    )


def test_valid_parameter_space():
    space = make_space()

    assert space.space_id == "PS-MA-01"
    assert space.version == 1
    assert len(space.definitions) == 4


def test_valid_parameter_instance():
    space = make_space()

    instance = ParameterInstance(
        values={
            "n_s": 10,
            "n_l": 50,
            "SL": 0.02,
            "TP": 0.04,
        }
    )

    space.validate_instance(instance)


def test_relational_constraint_failure():
    space = make_space()

    instance = ParameterInstance(
        values={
            "n_s": 20,
            "n_l": 10,
            "SL": 0.02,
            "TP": 0.04,
        }
    )

    with pytest.raises(ValueError, match="constraint failed"):
        space.validate_instance(instance)


def test_individual_bound_failure():
    space = make_space()

    instance = ParameterInstance(
        values={
            "n_s": 40,
            "n_l": 50,
            "SL": 0.02,
            "TP": 0.04,
        }
    )

    with pytest.raises(ValueError):
        space.validate_instance(instance)


def test_unknown_constraint_parameter():
    with pytest.raises(ValidationError):
        ParameterSpace(
            space_id="PS-01",
            definitions=(
                ParameterDefinition(
                    name="n_s",
                    data_type=ParameterType.INTEGER,
                ),
            ),
            constraints=(
                ParameterConstraint(
                    left_parameter="n_s",
                    operator=ConstraintOperator.LT,
                    right_parameter="missing",
                ),
            ),
        )


def test_duplicate_parameter_definitions():
    definition = ParameterDefinition(
        name="n_s",
        data_type=ParameterType.INTEGER,
    )

    with pytest.raises(ValidationError):
        ParameterSpace(
            space_id="PS-01",
            definitions=(definition, definition),
        )


def test_constraint_against_literal():
    space = ParameterSpace(
        space_id="PS-02",
        definitions=(
            ParameterDefinition(
                name="n_s",
                data_type=ParameterType.INTEGER,
                minimum=1,
                maximum=30,
            ),
        ),
        constraints=(
            ParameterConstraint(
                left_parameter="n_s",
                operator=ConstraintOperator.GT,
                right_value=0,
            ),
        ),
    )

    space.validate_instance(
        ParameterInstance(values={"n_s": 10})
    )


def test_literal_constraint_failure():
    space = ParameterSpace(
        space_id="PS-02",
        definitions=(
            ParameterDefinition(
                name="n_s",
                data_type=ParameterType.INTEGER,
                minimum=0,
                maximum=30,
            ),
        ),
        constraints=(
            ParameterConstraint(
                left_parameter="n_s",
                operator=ConstraintOperator.GT,
                right_value=5,
            ),
        ),
    )

    with pytest.raises(ValueError):
        space.validate_instance(
            ParameterInstance(values={"n_s": 3})
        )


def test_constraint_requires_one_right_operand():
    with pytest.raises(ValidationError):
        ParameterConstraint(
            left_parameter="n_s",
            operator=ConstraintOperator.LT,
        )


def test_constraint_rejects_both_right_operands():
    with pytest.raises(ValidationError):
        ParameterConstraint(
            left_parameter="n_s",
            operator=ConstraintOperator.LT,
            right_parameter="n_l",
            right_value=30,
        )


def test_self_comparison_rejected():
    with pytest.raises(ValidationError):
        ParameterConstraint(
            left_parameter="n_s",
            operator=ConstraintOperator.LT,
            right_parameter="n_s",
        )


def test_incompatible_boolean_comparison():
    with pytest.raises(ValidationError):
        ParameterSpace(
            space_id="PS-03",
            definitions=(
                ParameterDefinition(
                    name="enabled",
                    data_type=ParameterType.BOOLEAN,
                ),
                ParameterDefinition(
                    name="period",
                    data_type=ParameterType.INTEGER,
                ),
            ),
            constraints=(
                ParameterConstraint(
                    left_parameter="enabled",
                    operator=ConstraintOperator.LT,
                    right_parameter="period",
                ),
            ),
        )


def test_optional_default_used_for_constraint():
    space = ParameterSpace(
        space_id="PS-04",
        definitions=(
            ParameterDefinition(
                name="period",
                data_type=ParameterType.INTEGER,
                minimum=1,
                maximum=30,
            ),
            ParameterDefinition(
                name="enabled",
                data_type=ParameterType.BOOLEAN,
                required=False,
                default=True,
            ),
        ),
        constraints=(
            ParameterConstraint(
                left_parameter="period",
                operator=ConstraintOperator.GT,
                right_value=0,
            ),
        ),
    )

    instance = ParameterInstance(values={"period": 10})

    space.validate_instance(instance)

    # Validation must not silently mutate or materialize the instance.
    assert "enabled" not in instance.values


def test_invalid_parameter_space_id():
    with pytest.raises(ValidationError):
        ParameterSpace(
            space_id="INVALID",
            definitions=(),
        )


def test_parameter_space_is_versioned():
    space = make_space()

    assert space.version == 1


def test_nullable_value_cannot_bypass_constraint():
    space = ParameterSpace(
        space_id="PS-05",
        definitions=(
            ParameterDefinition(
                name="period",
                data_type=ParameterType.INTEGER,
                nullable=True,
            ),
        ),
        constraints=(
            ParameterConstraint(
                left_parameter="period",
                operator=ConstraintOperator.GT,
                right_value=0,
            ),
        ),
    )

    with pytest.raises(ValueError, match="null"):
        space.validate_instance(
            ParameterInstance(values={"period": None})
        )


def test_categorical_constraint_rejects_unknown_literal():
    with pytest.raises(ValidationError):
        ParameterSpace(
            space_id="PS-CAT-01",
            definitions=(
                ParameterDefinition(
                    name="method",
                    data_type=ParameterType.CATEGORICAL,
                    choices=("SMA", "EMA"),
                ),
            ),
            constraints=(
                ParameterConstraint(
                    left_parameter="method",
                    operator=ConstraintOperator.EQ,
                    right_value="INVALID",
                ),
            ),
        )


def test_categorical_equality_requires_common_choice():
    with pytest.raises(ValidationError):
        ParameterSpace(
            space_id="PS-CAT-02",
            definitions=(
                ParameterDefinition(
                    name="method_a",
                    data_type=ParameterType.CATEGORICAL,
                    choices=("SMA",),
                ),
                ParameterDefinition(
                    name="method_b",
                    data_type=ParameterType.CATEGORICAL,
                    choices=("EMA",),
                ),
            ),
            constraints=(
                ParameterConstraint(
                    left_parameter="method_a",
                    operator=ConstraintOperator.EQ,
                    right_parameter="method_b",
                ),
            ),
        )


def test_categorical_inequality_must_be_satisfiable():
    with pytest.raises(ValidationError):
        ParameterSpace(
            space_id="PS-CAT-03",
            definitions=(
                ParameterDefinition(
                    name="method_a",
                    data_type=ParameterType.CATEGORICAL,
                    choices=("SMA",),
                ),
                ParameterDefinition(
                    name="method_b",
                    data_type=ParameterType.CATEGORICAL,
                    choices=("SMA",),
                ),
            ),
            constraints=(
                ParameterConstraint(
                    left_parameter="method_a",
                    operator=ConstraintOperator.NEQ,
                    right_parameter="method_b",
                ),
            ),
        )


def test_invalid_right_parameter_name():
    with pytest.raises(ValidationError):
        ParameterConstraint(
            left_parameter="n_s",
            operator=ConstraintOperator.LT,
            right_parameter="invalid-name",
        )

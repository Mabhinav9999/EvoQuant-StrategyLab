
"""Parameter definitions and assigned parameter values."""

from __future__ import annotations

import math
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ParameterType(str, Enum):
    INTEGER = "INTEGER"
    REAL = "REAL"
    BOOLEAN = "BOOLEAN"
    CATEGORICAL = "CATEGORICAL"


class ParameterDefinition(BaseModel):
    """Immutable specification of one strategy parameter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    data_type: ParameterType
    required: bool = True
    nullable: bool = False
    minimum: int | float | None = None
    maximum: int | float | None = None
    choices: tuple[str, ...] = ()
    default: Any = None

    @model_validator(mode="after")
    def validate_definition(self) -> ParameterDefinition:
        numeric = self.data_type in (
            ParameterType.INTEGER,
            ParameterType.REAL,
        )

        if numeric:
            if self.choices:
                raise ValueError("Numeric parameters cannot define choices")

            for bound in (self.minimum, self.maximum):
                if bound is not None:
                    if isinstance(bound, bool) or not isinstance(bound, (int, float)):
                        raise ValueError("Numeric bounds must be numbers")
                    if not math.isfinite(bound):
                        raise ValueError("Numeric bounds must be finite")

            if (
                self.data_type == ParameterType.INTEGER
                and any(
                    bound is not None and type(bound) is not int
                    for bound in (self.minimum, self.maximum)
                )
            ):
                raise ValueError("Integer parameter bounds must be integers")

            if (
                self.minimum is not None
                and self.maximum is not None
                and self.minimum > self.maximum
            ):
                raise ValueError("Minimum cannot exceed maximum")

        elif self.minimum is not None or self.maximum is not None:
            raise ValueError("Only numeric parameters can define bounds")

        if self.data_type == ParameterType.CATEGORICAL:
            if not self.choices:
                raise ValueError("Categorical parameters require choices")
            if len(self.choices) != len(set(self.choices)):
                raise ValueError("Categorical choices must be unique")

        elif self.choices:
            raise ValueError("Only categorical parameters can define choices")

        if self.required and "default" in self.model_fields_set:
            raise ValueError("Required parameters cannot define defaults")

        if "default" in self.model_fields_set:
            self.validate_value(self.default)

        return self

    def validate_value(self, value: Any) -> None:
        """Validate one value against this parameter's definition."""

        if value is None:
            if self.nullable:
                return
            raise ValueError(f"{self.name} cannot be null")

        if self.data_type == ParameterType.INTEGER:
            if type(value) is not int:
                raise ValueError(f"{self.name} must be an integer")

        elif self.data_type == ParameterType.REAL:
            if type(value) not in (int, float):
                raise ValueError(f"{self.name} must be a real number")
            if not math.isfinite(value):
                raise ValueError(f"{self.name} must be finite")

        elif self.data_type == ParameterType.BOOLEAN:
            if type(value) is not bool:
                raise ValueError(f"{self.name} must be a boolean")

        elif self.data_type == ParameterType.CATEGORICAL:
            if type(value) is not str or value not in self.choices:
                raise ValueError(
                    f"{self.name} must be one of {self.choices}"
                )

        if self.data_type in (ParameterType.INTEGER, ParameterType.REAL):
            if self.minimum is not None and value < self.minimum:
                raise ValueError(
                    f"{self.name} must be at least {self.minimum}"
                )
            if self.maximum is not None and value > self.maximum:
                raise ValueError(
                    f"{self.name} must be at most {self.maximum}"
                )


class ParameterInstance(BaseModel):
    """Actual parameter values assigned to a strategy version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    values: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_values(self) -> ParameterInstance:
        for name, value in self.values.items():
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                raise ValueError(f"Invalid parameter name: {name}")

            if value is not None:
                if type(value) not in (int, float, bool, str):
                    raise ValueError(
                        f"Unsupported value type for parameter {name}"
                    )

                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(
                        f"Parameter {name} must have a finite value"
                    )

        return self

    def validate_against(
        self,
        definitions: tuple[ParameterDefinition, ...],
    ) -> None:
        """Validate values and required parameters against definitions."""

        definition_map = {
            definition.name: definition
            for definition in definitions
        }

        if len(definition_map) != len(definitions):
            raise ValueError("Parameter definition names must be unique")

        unknown = set(self.values) - set(definition_map)

        if unknown:
            raise ValueError(
                f"Undefined parameters: {sorted(unknown)}"
            )

        for definition in definitions:
            if definition.name not in self.values:
                if definition.required:
                    raise ValueError(
                        f"Required parameter missing: {definition.name}"
                    )

                if "default" not in definition.model_fields_set:
                    raise ValueError(
                        f"Optional parameter {definition.name} "
                        "must be explicitly supplied or have a default"
                    )
                continue

            definition.validate_value(self.values[definition.name])


class ConstraintOperator(str, Enum):
    LT = "LT"
    LTE = "LTE"
    GT = "GT"
    GTE = "GTE"
    EQ = "EQ"
    NEQ = "NEQ"


class ParameterConstraint(BaseModel):
    """A comparison between two parameters or a parameter and a constant."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    left_parameter: str = Field(
        pattern=r"^[A-Za-z][A-Za-z0-9_]*$"
    )
    operator: ConstraintOperator
    right_parameter: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z][A-Za-z0-9_]*$",
    )
    right_value: Any = None

    @model_validator(mode="after")
    def validate_operand(self) -> ParameterConstraint:
        has_parameter = self.right_parameter is not None
        has_value = "right_value" in self.model_fields_set

        if has_parameter == has_value:
            raise ValueError(
                "Specify exactly one of right_parameter or right_value"
            )

        if self.right_parameter == self.left_parameter:
            raise ValueError("A parameter cannot be compared with itself")

        if has_value:
            value = self.right_value

            if value is None or type(value) not in (int, float, bool, str):
                raise ValueError("Constraint literals must be non-null scalars")

            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Constraint literals must be finite")

        return self


class ParameterSpace(BaseModel):
    """Versioned parameter definitions and relational constraints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    space_id: str = Field(pattern=r"^PS-[A-Za-z0-9][A-Za-z0-9_-]*$")
    version: int = Field(default=1, ge=1)
    definitions: tuple[ParameterDefinition, ...]
    constraints: tuple[ParameterConstraint, ...] = ()

    @model_validator(mode="after")
    def validate_space(self) -> ParameterSpace:
        definition_map = {
            definition.name: definition
            for definition in self.definitions
        }

        if len(definition_map) != len(self.definitions):
            raise ValueError("Parameter definition names must be unique")

        for constraint in self.constraints:
            left = definition_map.get(constraint.left_parameter)

            if left is None:
                raise ValueError(
                    f"Unknown constrained parameter: "
                    f"{constraint.left_parameter}"
                )

            if constraint.right_parameter is not None:
                right = definition_map.get(constraint.right_parameter)

                if right is None:
                    raise ValueError(
                        f"Unknown constrained parameter: "
                        f"{constraint.right_parameter}"
                    )
            else:
                right = None

            self._validate_constraint_types(
                left,
                right,
                constraint,
            )

        return self

    @staticmethod
    def _validate_constraint_types(
        left: ParameterDefinition,
        right: ParameterDefinition | None,
        constraint: ParameterConstraint,
    ) -> None:
        operator = constraint.operator
        numeric = {ParameterType.INTEGER, ParameterType.REAL}
        equality = {ConstraintOperator.EQ, ConstraintOperator.NEQ}

        if right is None:
            value = constraint.right_value

            if left.data_type in numeric:
                if type(value) not in (int, float):
                    raise ValueError("Numeric parameters require numeric constraints")
                return

            if left.data_type == ParameterType.BOOLEAN:
                if type(value) is not bool or operator not in equality:
                    raise ValueError("Boolean parameters support EQ and NEQ only")
                return

            if left.data_type == ParameterType.CATEGORICAL:
                if type(value) is not str or operator not in equality:
                    raise ValueError("Categorical parameters support EQ and NEQ only")

                if operator == ConstraintOperator.EQ and value not in left.choices:
                    raise ValueError("Constraint value is not an allowed category")

                if (
                    operator == ConstraintOperator.NEQ
                    and len(left.choices) == 1
                    and value == left.choices[0]
                ):
                    raise ValueError("Categorical constraint cannot be satisfied")
                return

        if left.data_type in numeric and right.data_type in numeric:
            return

        if left.data_type == right.data_type and operator in equality:
            if left.data_type == ParameterType.CATEGORICAL:
                left_choices = set(left.choices)
                right_choices = set(right.choices)

                if operator == ConstraintOperator.EQ and not (
                    left_choices & right_choices
                ):
                    raise ValueError("Categorical equality has no valid values")

                if operator == ConstraintOperator.NEQ and len(
                    left_choices | right_choices
                ) == 1:
                    raise ValueError("Categorical inequality cannot be satisfied")

            return

        raise ValueError(
            f"Incompatible parameter types for {operator.value}: "
            f"{left.data_type.value} and {right.data_type.value}"
        )

    def validate_instance(self, instance: ParameterInstance) -> None:
        """Validate parameter values and all space constraints."""

        values = dict(instance.values)

        for definition in self.definitions:
            if definition.name not in values:
                if "default" in definition.model_fields_set:
                    values[definition.name] = definition.default

        for constraint in self.constraints:
            try:
                left = values[constraint.left_parameter]
            except KeyError:
                instance.validate_against(self.definitions)
                raise

            if constraint.right_parameter is not None:
                try:
                    right = values[constraint.right_parameter]
                except KeyError:
                    instance.validate_against(self.definitions)
                    raise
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

        instance.validate_against(self.definitions)

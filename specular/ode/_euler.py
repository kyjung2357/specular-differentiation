"""The unscaled two-step specular Euler methods."""

from __future__ import annotations

import math

import numpy as np

from ..backends.numpy._types import Matrix, VectorToScalarFunc
from ..calculation import scaled_mean
from ._field import _FieldEvaluationCounter, _field_value
from ._result import ODEResult


def euler_scheme_1(
    F: VectorToScalarFunc,
    grid: Matrix,
    *,
    h: float,
) -> ODEResult:
    """Fill the supplied solution row using the Type 1 recurrence."""

    if not callable(F):
        raise TypeError("F must be callable")
    t_values, u_values = grid
    step_count = len(t_values) - 1
    counted_field = _FieldEvaluationCounter(F)

    if step_count > 1:
        F_previous = _field_value(
            counted_field, float(t_values[0]), float(u_values[0]), step=0,
        )
        for step in range(1, step_count):
            u_n = float(u_values[step])
            F_current = _field_value(
                counted_field, float(t_values[step]), u_n, step=step,
            )
            slope = float(scaled_mean(F_current, F_previous))
            u_values[step + 1] = math.fma(h, slope, u_n)
            if not math.isfinite(u_values[step + 1]):
                raise RuntimeError(f"the solution is non-finite at step {step}")
            F_previous = F_current

    return ODEResult(
        t=t_values,
        u=u_values,
        sigma=np.ones(step_count, dtype=np.float64),
        number_of_field_evaluations=counted_field.number_of_field_evaluations,
    )


def euler_scheme_2(
    F: VectorToScalarFunc,
    grid: Matrix,
    *,
    h: float,
) -> ODEResult:
    """Fill the supplied solution row using the Type 2 recurrence."""

    if not callable(F):
        raise TypeError("F must be callable")
    t_values, u_values = grid
    step_count = len(t_values) - 1
    counted_field = _FieldEvaluationCounter(F)

    for step in range(1, step_count):
        u_n = float(u_values[step])
        backward = (u_n - float(u_values[step - 1])) / h
        if not math.isfinite(backward):
            raise RuntimeError(f"the backward difference is non-finite at step {step}")
        F_current = _field_value(
            counted_field, float(t_values[step]), u_n, step=step,
        )
        slope = float(scaled_mean(F_current, backward))
        u_values[step + 1] = math.fma(h, slope, u_n)
        if not math.isfinite(u_values[step + 1]):
            raise RuntimeError(f"the solution is non-finite at step {step}")

    return ODEResult(
        t=t_values,
        u=u_values,
        sigma=np.ones(step_count, dtype=np.float64),
        number_of_field_evaluations=counted_field.number_of_field_evaluations,
    )


__all__ = ["euler_scheme_1", "euler_scheme_2"]

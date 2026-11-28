"""Scalar field evaluation, domain checks, and derivatives along the ODE flow."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..backends.numpy._types import Scalar, Vector, VectorToScalarFunc, VectorToVectorFunc


class _FieldEvaluationCounter:
    """Count evaluations performed through a scalar field."""

    __slots__ = ("_field", "number_of_field_evaluations")

    def __init__(self, field: VectorToScalarFunc) -> None:
        self._field = field
        self.number_of_field_evaluations = 0

    def __call__(self, point: Vector) -> Scalar:
        self.number_of_field_evaluations += 1
        return self._field(point)


def _field_value(
    F: VectorToScalarFunc,
    t: float,
    u: float,
    *,
    step: int,
) -> float:
    """Evaluate ``F`` at the vector ``[t, u]`` and validate its scalar value."""

    value = float(F(np.array([t, u], dtype=np.float64)))
    if not math.isfinite(value):
        raise ValueError(f"F([{t!r}, {u!r}]) at step {step} must be finite")
    return value


def _require_domain(
    domain: Callable[[float, float], bool] | None,
    t: float,
    u: float,
    *,
    step: int,
) -> None:
    """Check a point before evaluating the field or its derivatives."""

    if not math.isfinite(t) or not math.isfinite(u):
        raise RuntimeError(f"a point is non-finite at step {step}")
    if domain is not None:
        inside = domain(t, u)
        if not isinstance(inside, (bool, np.bool_)):
            raise TypeError("domain must return a boolean")
        if not inside:
            raise RuntimeError(f"point is outside domain at step {step}")


def _finite_point(t: float, u: float, *, step: int) -> None:
    """Reject a non-finite intermediate point before evaluating ``F``."""

    if not math.isfinite(t) or not math.isfinite(u):
        raise RuntimeError(
            f"a derivative sample is non-finite at step {step}"
        )


def _flow_endpoint(
    F: VectorToScalarFunc,
    t: float,
    u: float,
    delta: float,
    F_0: float,
    *,
    step: int,
) -> float:
    """Approximate the local ODE flow with one classical RK4 step."""

    half_delta = 0.5 * delta
    t_half = t + half_delta
    t_end = t + delta

    u_2 = math.fma(half_delta, F_0, u)
    _finite_point(t_half, u_2, step=step)
    k_2 = _field_value(F, t_half, u_2, step=step)

    u_3 = math.fma(half_delta, k_2, u)
    _finite_point(t_half, u_3, step=step)
    k_3 = _field_value(F, t_half, u_3, step=step)

    u_4 = math.fma(delta, k_3, u)
    _finite_point(t_end, u_4, step=step)
    k_4 = _field_value(F, t_end, u_4, step=step)

    weighted_slope = (F_0 + 2.0 * k_2 + 2.0 * k_3 + k_4) / 6.0
    endpoint = math.fma(delta, weighted_slope, u)
    _finite_point(t_end, endpoint, step=step)
    return endpoint


def _default_derivative_step(
    t: float,
    u: float,
    F_0: float,
) -> float:
    """Choose a float64 step for two flow-centered derivatives of ``F``."""

    eps = np.finfo(np.float64).eps
    # Richardson extrapolation leaves fourth-order truncation while the
    # centered second derivative amplifies roundoff by delta**-2.  Their
    # float64 balance is eps**(1/6).  The target is translation invariant;
    # ulp-based floors below enlarge it only when the represented point would
    # otherwise fail to move.
    delta = eps ** (1.0 / 6.0)

    # Both delta and delta / 2 must move the represented point.  The state
    # term matters for autonomous fields at a large-magnitude value.
    floor = 4.0 * math.ulp(t)
    if F_0 != 0.0:
        state_floor = 4.0 * math.ulp(u) / abs(F_0)
        if math.isfinite(state_floor):
            floor = max(floor, state_floor)
    return max(delta, floor, np.finfo(np.float64).tiny)


def _numeric_derivatives_of_F(
    F: VectorToScalarFunc,
    t: float,
    u: float,
    F_0: float,
    derivative_step: float | None,
    *,
    step: int,
) -> tuple[float, float]:
    """Estimate ``D_F F`` and ``D_F^2 F`` along a local RK4 flow."""

    delta = (
        _default_derivative_step(t, u, F_0)
        if derivative_step is None
        else derivative_step
    )
    half_delta = 0.5 * delta
    if (
        not math.isfinite(delta)
        or delta <= 0.0
        or t + half_delta == t
        or t - half_delta == t
    ):
        raise ValueError(
            "derivative_step does not produce distinct float64 samples"
        )

    def centered(radius: float) -> tuple[float, float]:
        u_plus = _flow_endpoint(
            F, t, u, radius, F_0, step=step
        )
        u_minus = _flow_endpoint(
            F, t, u, -radius, F_0, step=step
        )
        F_plus = _field_value(F, t + radius, u_plus, step=step)
        F_minus = _field_value(F, t - radius, u_minus, step=step)
        Q = (F_plus - F_minus) / (2.0 * radius)
        radius_squared = radius * radius
        if radius_squared == 0.0 or not math.isfinite(radius_squared):
            raise ValueError("derivative_step squared is outside float64 range")
        R = (F_plus - 2.0 * F_0 + F_minus) / radius_squared
        return Q, R

    Q_full, R_full = centered(delta)
    Q_half, R_half = centered(half_delta)
    if not all(
        math.isfinite(value)
        for value in (Q_full, R_full, Q_half, R_half)
    ):
        raise RuntimeError(
            f"numerical derivatives of F are non-finite at step {step}"
        )
    Q = (4.0 * Q_half - Q_full) / 3.0
    R = (4.0 * R_half - R_full) / 3.0
    if not math.isfinite(Q) or not math.isfinite(R):
        raise RuntimeError(
            f"numerical derivatives of F are non-finite at step {step}"
        )
    return Q, R


def _field_quantities(
    F: VectorToScalarFunc,
    t: float,
    u: float,
    derivatives_of_F: VectorToVectorFunc | None,
    derivative_step: float | None,
    *,
    step: int,
) -> tuple[float, float, float]:
    """Return ``F``, ``D_F F``, and ``D_F^2 F`` at one point."""

    F_0 = _field_value(F, t, u, step=step)
    if derivatives_of_F is None:
        Q, R = _numeric_derivatives_of_F(
            F,
            t,
            u,
            F_0,
            derivative_step,
            step=step,
        )
        return F_0, Q, R

    point = np.array([t, u], dtype=np.float64)
    values = np.asarray(derivatives_of_F(point.copy()))
    if values.shape != (2,) or values.dtype.kind not in "iuf":
        raise TypeError(
            "derivatives_of_F must return a real vector with shape (2,)"
        )
    derivatives = values.astype(np.float64, copy=False)
    if not np.all(np.isfinite(derivatives)):
        raise ValueError("derivatives_of_F must return finite values")
    return F_0, float(derivatives[0]), float(derivatives[1])

"""The lightweight scalar ODE specular ellipse method."""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import numpy as np

from ..backends.numpy._types import (
    Matrix,
    Scalar,
    Vector,
    VectorToScalarFunc,
    VectorToVectorFunc,
)
from ..calculation import scaled_mean
from ._field import (
    _FieldEvaluationCounter,
    _field_quantities,
    _field_value,
    _require_domain,
)
from ._implicit_eq_solver import _fixed_point_iter
from ._result import ODEResult


type StepScale = Callable[[int, float, float, float], Scalar]


class _ScaleSelectionError(RuntimeError):
    """Internal marker for an unavailable automatic scale branch."""


def _positive_scale(value: Scalar, *, step: int) -> float:
    """Validate a scale selected for one time step."""

    scale = float(value)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"sigma_n at step {step} must be finite and positive")
    return scale


def _elliptic_malleability(
    quantities: tuple[float, float, float],
    *,
    step: int,
) -> bool:
    """Check elliptic malleability: ``0 < beta*a < 3*p``."""

    beta, Q, a = quantities
    p = Q * Q
    beta_a = beta * a
    three_p = 3.0 * p
    if not all(math.isfinite(value) for value in (beta_a, three_p)):
        raise _ScaleSelectionError(
            f"scale-selection guard is non-finite at step {step}"
        )
    return 0.0 < beta_a < three_p


def _SE2(
    F: VectorToScalarFunc,
    *,
    step: int,
    t_next: float,
    u_n: float,
    h_n: float,
    F_left: float,
    sigma: float = 1.0,
    domain: Callable[[float, float], bool] | None,
) -> Callable[[float], tuple[float, float]]:
    """Return the SE2 map, or the map for a prescribed positive scale."""

    def _Phi(v: float) -> tuple[float, float]:
        _require_domain(domain, t_next, v, step=step)
        F_right = _field_value(F, t_next, v, step=step)
        mean = float(scaled_mean(F_right, F_left, sigma))
        return math.fma(h_n, mean, u_n), sigma

    return _Phi


def _SE3(
    F: VectorToScalarFunc,
    *,
    step: int,
    t_next: float,
    u_n: float,
    h_n: float,
    left: tuple[float, float, float],
    domain: Callable[[float, float], bool] | None,
) -> Callable[[float], tuple[float, float]]:
    """Select the SE3 scale once and return the corresponding map."""

    beta, Q, a = left
    sigma = 1.0
    if _elliptic_malleability(left, step=step):
        p = Q * Q
        sigma_squared = 3.0 * beta * p / a - beta * beta
        if not math.isfinite(sigma_squared) or sigma_squared <= 0.0:
            raise _ScaleSelectionError(
                f"third-order squared scale is not finite and positive at step {step}"
            )
        sigma = math.sqrt(sigma_squared)

    def _Phi(v: float) -> tuple[float, float]:
        _require_domain(domain, t_next, v, step=step)
        alpha = _field_value(F, t_next, v, step=step)
        mean = float(scaled_mean(alpha, beta, sigma))
        return math.fma(h_n, mean, u_n), sigma

    return _Phi


def _SE4(
    F: VectorToScalarFunc,
    *,
    step: int,
    t_next: float,
    u_n: float,
    h_n: float,
    left: tuple[float, float, float],
    derivatives_of_F: VectorToVectorFunc | None,
    derivative_step: float | None,
    SE3_fallback: bool = False,
    domain: Callable[[float, float], bool] | None,
) -> Callable[[float], tuple[float, float]]:
    """Return the SE4 map, recomputing its scale for each trial value.

    With ``SE3_fallback=True``, use the left SE3 scale when its elliptic
    malleability condition holds and the SE4 scale is not selected.
    """

    beta, Q, a = left
    left_malleable = _elliptic_malleability(left, step=step)

    def _Phi(v: float) -> tuple[float, float]:
        _require_domain(domain, t_next, v, step=step)
        sigma = 1.0
        if left_malleable:
            right = _field_quantities(
                F, t_next, v, derivatives_of_F, derivative_step, step=step,
            )
            alpha, R, d = right
            selected_fourth = False
            p = Q * Q
            if _elliptic_malleability(right, step=step):
                q = R * R
                b = 3.0 * beta * p
                c = beta * beta
                e = 3.0 * alpha * q
                f = alpha * alpha
                A = a + d
                C = A * c * f - b * f - e * c
                if not all(math.isfinite(value) for value in (b, c, e, f, A, C)):
                    raise _ScaleSelectionError(
                        f"fourth-order coefficients are non-finite at step {step}"
                    )
                if A < 0.0 < C or C < 0.0 < A:
                    B = A * (c + f) - b - e
                    if not math.isfinite(B):
                        raise _ScaleSelectionError(
                            f"fourth-order coefficient B is non-finite at step {step}"
                        )
                    # Compute (|B| + sqrt(D)) / 2 without forming B**2 or A*C.
                    half_B = 0.5 * abs(B)
                    q_abs = half_B + math.hypot(
                        half_B, math.sqrt(abs(A)) * math.sqrt(abs(C))
                    )
                    # Rationalize the positive root when the numerator cancels.
                    if (A > 0.0 and B > 0.0) or (A < 0.0 and B < 0.0):
                        sigma_squared = abs(C) / q_abs
                    else:
                        sigma_squared = q_abs / abs(A)
                    if not math.isfinite(sigma_squared) or sigma_squared <= 0.0:
                        raise _ScaleSelectionError(
                            f"fourth-order squared scale is not finite and positive at step {step}"
                        )
                    sigma = math.sqrt(sigma_squared)
                    selected_fourth = True
            if SE3_fallback and not selected_fourth:
                sigma_squared = 3.0 * beta * p / a - beta * beta
                if not math.isfinite(sigma_squared) or sigma_squared <= 0.0:
                    raise _ScaleSelectionError(
                        f"third-order squared scale is not finite and positive at step {step}"
                    )
                sigma = math.sqrt(sigma_squared)
        else:
            # SE4 does not require right-endpoint derivatives in this branch.
            alpha = _field_value(F, t_next, v, step=step)
        mean = float(scaled_mean(alpha, beta, sigma))
        return math.fma(h_n, mean, u_n), sigma

    return _Phi


def _validated_inputs(
    F: VectorToScalarFunc,
    *,
    sigma_n: Scalar | StepScale | None,
    third_order: bool,
    fourth_order: bool,
    auto: bool,
    domain: Callable[[float, float], bool] | None,
    admissible: Callable[[float, float], bool] | None,
    derivatives_of_F: VectorToVectorFunc | None,
    derivative_step: Scalar | None,
    atol: Scalar,
    rtol: Scalar,
    max_iter: int,
) -> tuple[
    float | StepScale | None,
    bool,
    bool,
    bool,
    VectorToVectorFunc | None,
    float | None,
    float,
    int,
]:
    """Validate the public API before the first evaluation of ``F``."""

    if not isinstance(third_order, (bool, np.bool_)):
        raise TypeError("third_order must be a boolean")
    if not isinstance(fourth_order, (bool, np.bool_)):
        raise TypeError("fourth_order must be a boolean")
    if not isinstance(auto, (bool, np.bool_)):
        raise TypeError("auto must be a boolean")
    for name, predicate in (("domain", domain), ("admissible", admissible)):
        if predicate is not None and not callable(predicate):
            raise TypeError(f"{name} must be callable")
    use_auto = bool(auto)
    use_third = bool(third_order)
    use_fourth = bool(fourth_order)
    if sum((use_third, use_fourth, use_auto)) > 1:
        raise ValueError(
            "third_order, fourth_order, and auto are mutually "
            "exclusive"
        )

    automatic = use_third or use_fourth or use_auto
    if automatic and sigma_n is not None:
        raise ValueError("sigma_n must be None in an automatic mode")
    if not automatic and sigma_n is None:
        raise ValueError("sigma_n is required in the base mode")
    if not automatic and derivatives_of_F is not None:
        raise ValueError(
            "derivatives_of_F requires third_order=True, fourth_order=True, "
            "or auto=True"
        )
    if not automatic and derivative_step is not None:
        raise ValueError(
            "derivative_step requires third_order=True, fourth_order=True, "
            "or auto=True"
        )
    if derivatives_of_F is not None and not callable(derivatives_of_F):
        raise TypeError("derivatives_of_F must be callable")
    if derivatives_of_F is not None and derivative_step is not None:
        raise ValueError(
            "derivative_step cannot be used together with derivatives_of_F"
        )

    if not callable(F):
        raise TypeError("F must be callable")
    if isinstance(max_iter, (bool, np.bool_)):
        raise TypeError("max_iter must be an integer")
    iteration_limit = operator.index(max_iter)
    if iteration_limit <= 0:
        raise ValueError("max_iter must be positive")

    absolute_tolerance = float(atol)
    relative_tolerance = float(rtol)
    if not math.isfinite(absolute_tolerance) or absolute_tolerance <= 0.0:
        raise ValueError("atol must be finite and positive (the fixed-point tolerance zeta)")
    if relative_tolerance != 0.0:
        raise ValueError("rtol must be zero; the algorithm uses absolute tolerance atol")

    selected_derivative_step: float | None = None
    if derivative_step is not None:
        selected_derivative_step = float(derivative_step)
        if not math.isfinite(selected_derivative_step) or selected_derivative_step <= 0.0:
            raise ValueError("derivative_step must be finite and positive")

    selected_sigma: float | StepScale | None
    if sigma_n is None or callable(sigma_n):
        selected_sigma = sigma_n
    else:
        selected_sigma = _positive_scale(sigma_n, step=0)

    return (
        selected_sigma,
        use_third,
        use_fourth,
        use_auto,
        derivatives_of_F,
        selected_derivative_step,
        absolute_tolerance,
        iteration_limit,
    )


def ellipse_scheme(
    F: VectorToScalarFunc,
    grid: Matrix,
    *,
    h: float,
    sigma_n: Scalar | StepScale | None = None,
    third_order: bool = False,
    fourth_order: bool = False,
    auto: bool = False,
    domain: Callable[[float, float], bool] | None = None,
    admissible: Callable[[float, float], bool] | None = None,
    derivatives_of_F: VectorToVectorFunc | None = None,
    derivative_step: Scalar | None = None,
    atol: Scalar = 1e-12,
    rtol: Scalar = 0.0,
    max_iter: int = 100,
) -> ODEResult:
    """Fill the preallocated solution row using the prescribed step h.

    The returned time and solution arrays are views of the supplied grid.
    """

    (
        selected_sigma,
        use_third,
        use_fourth,
        use_auto,
        selected_derivatives,
        selected_derivative_step,
        absolute_tolerance,
        iteration_limit,
    ) = _validated_inputs(
        F,
        sigma_n=sigma_n,
        third_order=third_order,
        fourth_order=fourth_order,
        auto=auto,
        domain=domain,
        admissible=admissible,
        derivatives_of_F=derivatives_of_F,
        derivative_step=derivative_step,
        atol=atol,
        rtol=rtol,
        max_iter=max_iter,
    )
    t_values, u_values = grid
    step_count = len(t_values) - 1
    _require_domain(domain, float(t_values[0]), float(u_values[0]), step=0)

    def field_in_domain(point: Vector) -> Scalar:
        # Numerical derivative stencils must also remain in Omega.
        _require_domain(domain, float(point[0]), float(point[1]), step=step)
        return F(point)

    counted_field = _FieldEvaluationCounter(field_in_domain)

    if (
        selected_derivative_step is not None
        and selected_derivatives is None
    ):
        derivative_times = (
            t_values
            if use_fourth or use_auto
            else t_values[:-1]
        )
        for sample_time_value in derivative_times:
            sample_time = float(sample_time_value)
            for radius in (
                0.5 * selected_derivative_step,
                selected_derivative_step,
            ):
                forward_time = sample_time + radius
                backward_time = sample_time - radius
                if (
                    not math.isfinite(forward_time)
                    or not math.isfinite(backward_time)
                    or forward_time == sample_time
                    or backward_time == sample_time
                ):
                    raise ValueError(
                        "derivative_step does not produce distinct float64 "
                        "samples on [t_0, T]"
                    )

    sigma_values = np.empty(step_count, dtype=np.float64)

    for step in range(step_count):
        t_n = float(t_values[step])
        t_next = float(t_values[step + 1])
        u_n = float(u_values[step])

        if not use_third and not use_fourth and not use_auto:
            if callable(selected_sigma):
                sigma = _positive_scale(
                    selected_sigma(step, t_n, u_n, h), step=step
                )
            else:
                assert selected_sigma is not None
                sigma = selected_sigma
            F_left = _field_value(counted_field, t_n, u_n, step=step)
            _Phi = _SE2(
                counted_field,
                step=step,
                t_next=t_next,
                u_n=u_n,
                h_n=h,
                F_left=F_left,
                sigma=sigma,
                domain=domain,
            )
        else:
            left = _field_quantities(
                counted_field,
                t_n,
                u_n,
                selected_derivatives,
                selected_derivative_step,
                step=step,
            )
            F_left = left[0]
            if use_third:
                _Phi = _SE3(
                    counted_field,
                    step=step,
                    t_next=t_next,
                    u_n=u_n,
                    h_n=h,
                    left=left,
                    domain=domain,
                )
            else:
                _Phi = _SE4(
                    counted_field,
                    step=step,
                    t_next=t_next,
                    u_n=u_n,
                    h_n=h,
                    left=left,
                    derivatives_of_F=selected_derivatives,
                    derivative_step=selected_derivative_step,
                    SE3_fallback=use_auto,
                    domain=domain,
                )

        u_next, sigma = _fixed_point_iter(
            _Phi, step=step, t_next=t_next, u_n=u_n, h_n=h,
            F_left=F_left, atol=absolute_tolerance, max_iter=iteration_limit,
            domain=domain, admissible=admissible,
        )
        u_values[step + 1] = u_next
        sigma_values[step] = sigma

    return ODEResult(
        t=t_values,
        u=u_values,
        sigma=sigma_values,
        number_of_field_evaluations=counted_field.number_of_field_evaluations,
    )


__all__ = ["ellipse_scheme"]

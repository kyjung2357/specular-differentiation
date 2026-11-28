"""Public scalar ODE solvers and solution-grid initialization."""

from __future__ import annotations

import math
from collections.abc import Callable

from ..backends.numpy._types import Scalar, VectorToScalarFunc, VectorToVectorFunc
from . import _ellipse, _euler
from ._common import _initialize_grid
from ._ellipse import StepScale
from ._result import ODEResult


def ellipse_scheme(
    F: VectorToScalarFunc,
    t_0: Scalar,
    T: Scalar,
    u_0: Scalar,
    *,
    h: Scalar,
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
    r"""Apply the scalar specular ellipse method with prescribed step ``h``.

    ``F`` accepts a NumPy vector ``[t, u]`` and returns a real scalar.
    The solver allocates the mesh ``t_n = t_0 + n*h`` for
    ``n = 0, ..., floor((T-t_0)/h)`` and its solution row before passing
    them to the method. No shortened final step is added.

    In the base mode, ``sigma_n`` is a positive scalar or a callable
    ``sigma_n(n, t_n, u_n, h)`` and is frozen during its implicit step.
    The fourth argument is the same prescribed ``h`` at every step.
    ``third_order=True`` uses the SE3 scale when its left-endpoint guard
    holds and scale ``1.0`` otherwise. ``fourth_order=True`` uses SE4's
    two endpoint guards and ``A*C < 0``, with scale ``1.0`` otherwise.
    ``auto=True`` first attempts SE4 and uses the SE3 scale as fallback.
    The three automatic modes are mutually exclusive.

    When ``derivatives_of_F`` is omitted, ``D_F F`` and ``D_F^2 F`` are
    estimated from ``F`` along a local RK4 flow. Otherwise the callback
    maps ``[t, u]`` to ``[D_F F, D_F^2 F]``.

    Each step uses the Euler predictor and at most ``max_iter`` fixed-point
    updates, accepting the new iterate when its absolute change is strictly
    below ``atol``. ``rtol`` must be zero. ``domain(t, u)`` tests membership
    in Omega; ``admissible(t, v)`` tests membership in the trial set V at the
    next time. Omitted predicates admit all finite points, subject to the
    supplied domain. Both the input and output of each map evaluation must
    be admissible. ``result.sigma`` records the scale used in the last map
    evaluation of each accepted step.
    """

    h = float(h)
    grid = _initialize_grid(t_0, T, h, u_0)
    return _ellipse.ellipse_scheme(
        F, grid, h=h, sigma_n=sigma_n,
        third_order=third_order, fourth_order=fourth_order,
        auto=auto,
        domain=domain, admissible=admissible,
        derivatives_of_F=derivatives_of_F, derivative_step=derivative_step,
        atol=atol, rtol=rtol, max_iter=max_iter,
    )


def euler_scheme_1(
    F: VectorToScalarFunc,
    t_0: Scalar,
    T: Scalar,
    u_0: Scalar,
    u_1: Scalar,
    *,
    h: Scalar,
) -> ODEResult:
    """Apply Type 1 on the preallocated mesh ``t_n = t_0 + n*h``.

    ``u_1`` supplies the value at ``t_0 + h``. The last node is
    ``t_0 + floor((T-t_0)/h)*h``.
    """

    h = float(h)
    grid = _initialize_grid(t_0, T, h, u_0)
    grid[1, 1] = float(u_1)
    if not math.isfinite(grid[1, 1]):
        raise ValueError("u_1 must be finite")
    return _euler.euler_scheme_1(F, grid, h=h)


def euler_scheme_2(
    F: VectorToScalarFunc,
    t_0: Scalar,
    T: Scalar,
    u_0: Scalar,
    u_1: Scalar,
    *,
    h: Scalar,
) -> ODEResult:
    """Apply Type 2 on the preallocated mesh ``t_n = t_0 + n*h``.

    ``u_1`` supplies the value at ``t_0 + h``. The last node is
    ``t_0 + floor((T-t_0)/h)*h``.
    """

    h = float(h)
    grid = _initialize_grid(t_0, T, h, u_0)
    grid[1, 1] = float(u_1)
    if not math.isfinite(grid[1, 1]):
        raise ValueError("u_1 must be finite")
    return _euler.euler_scheme_2(F, grid, h=h)


def euler_scheme_5(
    F: VectorToScalarFunc,
    t_0: Scalar,
    T: Scalar,
    u_0: Scalar,
    *,
    h: Scalar,
    atol: Scalar = 1e-12,
    rtol: Scalar = 0.0,
    max_iter: int = 100,
    domain: Callable[[float, float], bool] | None = None,
    admissible: Callable[[float, float], bool] | None = None,
) -> ODEResult:
    r"""Apply Type 5, the ellipse method with fixed scale :math:`\sigma_n=1`.

    The mesh is ``t_n = t_0 + n*h`` through ``floor((T-t_0)/h)`` steps.
    """

    return ellipse_scheme(
        F, t_0, T, u_0, h=h, sigma_n=1.0,
        atol=atol, rtol=rtol, max_iter=max_iter,
        domain=domain, admissible=admissible,
    )


__all__ = [
    "ellipse_scheme",
    "euler_scheme_1",
    "euler_scheme_2",
    "euler_scheme_5",
]

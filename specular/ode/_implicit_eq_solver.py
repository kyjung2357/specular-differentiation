"""Fixed-point iteration for the scalar implicit ODE update."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ._field import _require_domain


def _require_admissible(
    admissible: Callable[[float, float], bool] | None,
    domain: Callable[[float, float], bool] | None,
    t: float,
    v: float,
    *,
    step: int,
) -> None:
    """Check membership in the trial set V and its domain containment."""

    if not math.isfinite(v):
        raise RuntimeError(f"a trial value is non-finite at step {step}")
    if admissible is not None:
        inside = admissible(t, v)
        if not isinstance(inside, (bool, np.bool_)):
            raise TypeError("admissible must return a boolean")
        if not inside:
            raise RuntimeError(
                f"trial value is outside admissible set at step {step}"
            )
    _require_domain(domain, t, v, step=step)


def _fixed_point_iter(
    phi: Callable[[float], tuple[float, float]],
    *,
    step: int,
    t_next: float,
    u_n: float,
    h_n: float,
    F_left: float,
    atol: float,
    max_iter: int,
    domain: Callable[[float, float], bool] | None,
    admissible: Callable[[float, float], bool] | None,
) -> tuple[float, float]:
    """Run the manuscript's fixed-point algorithm and return v_(m+1)."""

    v = math.fma(h_n, F_left, u_n)
    for _ in range(max_iter):
        _require_admissible(admissible, domain, t_next, v, step=step)
        updated, sigma = phi(v)
        _require_admissible(admissible, domain, t_next, updated, step=step)
        if abs(updated - v) < atol:
            return updated, sigma
        v = updated
    raise RuntimeError(
        "fixed-point iteration failed to converge "
        f"at step {step} after {max_iter} iterations"
    )

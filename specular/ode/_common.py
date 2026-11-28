"""Shared time-grid construction for ODE methods."""

from __future__ import annotations

import math

import numpy as np

from ..backends.numpy._types import Matrix, Scalar


def _initialize_grid(
    t_0: Scalar,
    T: Scalar,
    h: float,
    u_0: Scalar,
) -> Matrix:
    """Allocate the uniform time row and the initial-value solution row."""

    t_0, T, u_0 = float(t_0), float(T), float(u_0)
    if not all(math.isfinite(value) for value in (t_0, T, h, u_0)):
        raise ValueError("t_0, T, h, and u_0 must be finite")
    if T <= t_0:
        raise ValueError("T must be greater than t_0")
    if not 0.0 < h <= T - t_0:
        raise ValueError("h must satisfy 0 < h <= T - t_0")
    N_h = math.floor((T - t_0) / h)
    grid = np.full((2, N_h + 1), np.nan)
    grid[0] = t_0 + h * np.arange(N_h + 1)
    if not np.all(np.isfinite(grid[0])) or np.any(grid[0, 1:] <= grid[0, :-1]):
        raise ValueError("h must produce distinct finite time nodes")
    grid[1, 0] = u_0
    return grid
"""Small helpers shared by the scalar ODE examples."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
from specular.backends.numpy._types import VectorToScalarFunc

import numpy as np


type ExactSolution = Callable[[np.ndarray], np.ndarray]


def maximum_error(
    t: np.ndarray,
    u: np.ndarray,
    exact: ExactSolution,
) -> float:
    """Return the maximum nodal error."""

    exact_values = np.asarray(exact(t), dtype=np.float64)
    return float(np.max(np.abs(u - exact_values)))


def observed_order(coarse_error: float, fine_error: float) -> float:
    """Return the order observed after halving the step size."""

    return math.log2(coarse_error / fine_error)


def uniform_step_count(t_0: float, T: float, h: float) -> int:
    """Return the number of uniform steps for a prescribed step size."""

    return math.floor((T - t_0) / h)


def crank_nicolson(
    F: VectorToScalarFunc,
    t_0: float,
    T: float,
    u_0: float,
    h: float,
    *,
    atol: float = 1e-14,
    max_iter: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the implicit Crank--Nicolson method by fixed-point iteration."""

    n_steps = uniform_step_count(t_0, T, h)
    t = t_0 + h * np.arange(n_steps + 1)
    u = np.empty(n_steps + 1, dtype=np.float64)
    u[0] = u_0

    for n in range(n_steps):
        t_n = float(t[n])
        t_next = float(t[n + 1])
        u_n = float(u[n])
        F_n = float(F(np.array([t_n, u_n])))
        u_next = u_n + h * F_n

        for _ in range(max_iter):
            candidate = u_n + 0.5 * h * (F_n + float(F(np.array([t_next, u_next]))))
            if abs(candidate - u_next) < atol:
                u[n + 1] = candidate
                break
            u_next = candidate
        else:
            raise RuntimeError(
                "Crank--Nicolson iteration failed to converge "
                f"at step {n} after {max_iter} iterations"
            )

    return t, u


def rk3(
    F: VectorToScalarFunc,
    t_0: float,
    T: float,
    u_0: float,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Kutta's explicit third-order Runge--Kutta method."""

    n_steps = uniform_step_count(t_0, T, h)
    t = t_0 + h * np.arange(n_steps + 1)
    u = np.empty(n_steps + 1, dtype=np.float64)
    u[0] = u_0

    for n in range(n_steps):
        t_n = float(t[n])
        u_n = float(u[n])
        k_1 = float(F(np.array([t_n, u_n])))
        k_2 = float(F(np.array([t_n + 0.5 * h, u_n + 0.5 * h * k_1])))
        k_3 = float(F(np.array([t_n + h, u_n - h * k_1 + 2.0 * h * k_2])))
        u[n + 1] = u_n + (h / 6.0) * (k_1 + 4.0 * k_2 + k_3)

    return t, u


def rk4(
    F: VectorToScalarFunc,
    t_0: float,
    T: float,
    u_0: float,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the classical explicit fourth-order Runge--Kutta method."""

    n_steps = uniform_step_count(t_0, T, h)
    t = t_0 + h * np.arange(n_steps + 1)
    u = np.empty(n_steps + 1, dtype=np.float64)
    u[0] = u_0

    for n in range(n_steps):
        t_n = float(t[n])
        u_n = float(u[n])
        k_1 = float(F(np.array([t_n, u_n])))
        k_2 = float(F(np.array([t_n + 0.5 * h, u_n + 0.5 * h * k_1])))
        k_3 = float(F(np.array([t_n + 0.5 * h, u_n + 0.5 * h * k_2])))
        k_4 = float(F(np.array([t_n + h, u_n + h * k_3])))
        u[n + 1] = u_n + (h / 6.0) * (
            k_1 + 2.0 * k_2 + 2.0 * k_3 + k_4
        )

    return t, u


def save_figure(figure, directory: str | Path, stem: str) -> None:
    """Save the same figure in all three manuscript/export formats."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("eps", "pdf", "png"):
        # Type 3 outlines preserve every EPS glyph with the bundled fonts.
        # Type 42 EPS exports can lose Times New Roman labels in Ghostscript.
        with mpl.rc_context({"ps.fonttype": 3}):
            figure.savefig(directory / f"{stem}.{extension}", dpi=300, facecolor="white")


def save_table(
    directory: str | Path, stem: str, plain_text: str, latex_text: str,
) -> None:
    """Write readable data and separately copyable LaTeX, both as TXT."""

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{stem}.txt").write_text(plain_text.rstrip() + "\n", encoding="utf-8")
    (directory / f"{stem}_latex.txt").write_text(latex_text.rstrip() + "\n", encoding="utf-8")

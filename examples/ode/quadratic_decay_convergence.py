"""Compare CN, SE2, SE3, SE4, RK3, RK4, and fourth-order Hermite for u' = -u^2."""

from __future__ import annotations

import math
import os
from collections.abc import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import specular

from _common import (
    crank_nicolson,
    maximum_error,
    rk3,
    rk4,
    save_figure,
    save_table,
    uniform_step_count,
)


T_0 = 0.0
T = 1.0
U_0 = 1.0
STEP_SIZES = 1.0e-1 * 2.0 ** (-np.arange(6, dtype=np.float64))
ATOL = 1e-15
MAX_ITER = 2000
type ErrorSolver = Callable[[float], float]
type Method = tuple[str, ErrorSolver]
type ErrorSeries = tuple[str, np.ndarray]

figures_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
tables_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables")

matplotlib.rcParams["mathtext.fontset"] = "cm"
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.axisbelow": True,
        "lines.dashed_pattern": (3.7, 1.6),
        "lines.dash_capstyle": "butt",
        "lines.scale_dashes": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
    }
)


def exact(t: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + t)


def F(point: np.ndarray) -> float:
    _, u = map(float, point)
    return -(u * u)


def first_total_derivative(u: float) -> float:
    return 2.0 * u**3


def derivatives_of_F(point: np.ndarray) -> np.ndarray:
    """Return D_F F and D_F^2 F at ``point = [t, u]``."""

    _, u = map(float, point)
    return np.array([first_total_derivative(u), -6.0 * u**4])


def solve_se(h: float, mode: str) -> float:
    common_options = {
        "h": h,
        "atol": ATOL,
        "rtol": 0.0,
        "max_iter": MAX_ITER,
        "domain": lambda t, u: u > 0.0,
    }
    if mode == "fixed":
        result = specular.ellipse_scheme(
            F,
            T_0,
            T,
            U_0,
            sigma_n=1.0,
            **common_options,
        )
    elif mode == "third":
        result = specular.ellipse_scheme(
            F,
            T_0,
            T,
            U_0,
            third_order=True,
            derivatives_of_F=derivatives_of_F,
            **common_options,
        )
    elif mode == "fourth":
        result = specular.ellipse_scheme(
            F,
            T_0,
            T,
            U_0,
            fourth_order=True,
            derivatives_of_F=derivatives_of_F,
            **common_options,
        )
    else:
        raise ValueError(f"unknown SE mode: {mode}")

    return maximum_error(result.t, result.u, exact)


def solve_classical(
    method: Callable[..., tuple[np.ndarray, np.ndarray]],
    h: float,
) -> float:
    if method is crank_nicolson:
        t, u = method(
            F,
            T_0,
            T,
            U_0,
            h,
            atol=ATOL,
            max_iter=MAX_ITER,
        )
    else:
        t, u = method(F, T_0, T, U_0, h)
    return maximum_error(t, u, exact)


def solve_hermite(h: float) -> float:
    """Apply the implicit fourth-order two-point Hermite formula."""
    n_steps = uniform_step_count(T_0, T, h)
    t = T_0 + h * np.arange(n_steps + 1)
    u = np.empty_like(t)
    u[0] = U_0
    for n in range(n_steps):
        t_n, t_next = float(t[n]), float(t[n + 1])
        u_n = float(u[n])
        f_n = F(np.array([t_n, u_n]))
        df_n = first_total_derivative(u_n)
        v = u_n + h * f_n
        for _ in range(MAX_ITER):
            updated = (
                u_n + (h / 2) * (f_n + F(np.array([t_next, v])))
                + (h**2 / 12) * (df_n - first_total_derivative(v))
            )
            if abs(updated - v) < ATOL:
                u[n + 1] = updated
                break
            v = updated
        else:
            raise RuntimeError(f"Hermite iteration failed to converge at step {n}")
    return maximum_error(t, u, exact)


def evaluate(methods: tuple[Method, ...]) -> tuple[ErrorSeries, ...]:
    """Return the error series for the requested methods."""

    return tuple(
        (
            label,
            np.array(
                [solver(float(h)) for h in STEP_SIZES],
                dtype=np.float64,
            ),
        )
        for label, solver in methods
    )


def main() -> None:
    methods: tuple[Method, ...] = (
        ("CN", lambda h: solve_classical(crank_nicolson, h)),
        (r"SE2", lambda h: solve_se(h, "fixed")),
        (r"SE3", lambda h: solve_se(h, "third")),
        (r"SE4", lambda h: solve_se(h, "fourth")),
        ("RK3", lambda h: solve_classical(rk3, h)),
        ("RK4", lambda h: solve_classical(rk4, h)),
        ("IH4", solve_hermite),
    )
    series = evaluate(methods)
    plain_rows = ["h\t" + "\t".join(label for label, _ in series)]
    latex_rows = [
        r"\begin{tabular}{r" + "r" * len(series) + "}",
        r"\toprule",
        "$h$ & " + " & ".join(label for label, _ in series) + r" \\",
        r"\midrule",
    ]
    for index, h in enumerate(STEP_SIZES):
        values = [float(h)] + [float(errors[index]) for _, errors in series]
        plain_rows.append("\t".join(f"{value:.17e}" for value in values))
        latex_rows.append(
            " & ".join(r"\texttt{" + f"{value:.8e}" + "}" for value in values)
            + r" \\"
        )
    latex_rows.extend((r"\bottomrule", r"\end{tabular}"))
    save_table(
        tables_dir,
        "quadratic_decay_convergence",
        "\n".join(plain_rows),
        "\n".join(latex_rows),
    )

    coarse_index = 0
    fine_index = -1
    coarse_h = float(STEP_SIZES[coarse_index])
    fine_h = float(STEP_SIZES[fine_index])
    print("u' = -u^2 on [0, 1]")
    print(f"{'method':<24} {f'error at h={fine_h:.8g}':>24} {'order':>10}")
    for label, errors in series:
        order = math.log(errors[coarse_index] / errors[fine_index]) / math.log(
            coarse_h / fine_h
        )
        print(f"{label:<24} {errors[fine_index]:24.8e} {order:10.6f}")

    figure, ax = plt.subplots(figsize=(5.125, 1.8))
    colors = (
        "#7b3294",
        "#fcbba1",
        "#ef3b2c",
        "#99000d",
        "#238b45",
        "#08519c",
        "#000000",
    )
    markers = ("x", "s", "o", "D", ">", "v", "<")
    line_styles = ("--", "-", "-", "-", "--", "--", "-.")
    for (label, errors), color, marker, line_style in zip(
        series,
        colors,
        markers,
        line_styles,
        strict=True,
    ):
        ax.loglog(
            STEP_SIZES,
            errors,
            color=color,
            marker=marker,
            markersize=3.0,
            linewidth=1.1,
            linestyle=line_style,
            label=label,
        )

    ax.set_xlim(1.15 * STEP_SIZES[0], STEP_SIZES[-1] / 1.15)
    ax.set_xlabel(r"$h$")
    ax.set_ylabel(r"$E_{\mathrm{g}}$")
    ax.grid(color="0.85", linewidth=0.4, which="major")
    legend = ax.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncol=1,
        fontsize=7.5,
        handlelength=1.7,
        handletextpad=0.6,
        labelspacing=0.45,
        borderpad=0.4,
        markerscale=1.0,
        frameon=True,
        facecolor="white",
        framealpha=1.0,
    )
    legend.get_frame().set_edgecolor("0.75")
    legend.get_frame().set_linewidth(0.6)

    figure.subplots_adjust(
        left=0.105,
        right=0.78,
        bottom=0.22,
        top=0.97,
    )
    save_figure(figure, figures_dir, "quadratic_decay_convergence")
    plt.close(figure)


if __name__ == "__main__":
    main()

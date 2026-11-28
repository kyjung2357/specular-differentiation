"""Compare SE scale choices and classical methods for u' = 1/u."""

from __future__ import annotations

import os
from collections.abc import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import specular

from _common import crank_nicolson, maximum_error, rk3, rk4, save_figure, uniform_step_count


STEP_COUNTS = np.rint(np.logspace(1.0, 3.0, 17)).astype(np.int64)
STEP_SIZES = 1.0 / STEP_COUNTS.astype(np.float64)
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
    return np.sqrt(1.0 + 2.0 * t)


def F(point: np.ndarray) -> float:
    return 1.0 / float(point[1])


def solve_SE(sigma_n: float, h: float) -> float:
    result = specular.ellipse_scheme(
        F,
        0.0,
        1.0,
        1.0,
        h=h,
        sigma_n=sigma_n,
        atol=1e-14,
        max_iter=200,
    )
    return maximum_error(result.t, result.u, exact)


def solve_classical(
    method: Callable[..., tuple[np.ndarray, np.ndarray]],
    h: float,
) -> float:
    if method is crank_nicolson:
        t, u = method(
            F,
            0.0,
            1.0,
            1.0,
            h,
            atol=1e-14,
            max_iter=200,
        )
    else:
        t, u = method(F, 0.0, 1.0, 1.0, h)
    return maximum_error(t, u, exact)


def solve_ih4(h: float) -> float:
    """Apply the implicit two-point Hermite formula with u'' = -1/u**3."""
    n_steps = uniform_step_count(0.0, 1.0, h)
    t = h * np.arange(n_steps + 1, dtype=np.float64)
    u = np.empty_like(t)
    u[0] = 1.0
    for n in range(n_steps):
        left = float(u[n])
        left_slope = 1.0 / left
        v = left + h * left_slope
        for _ in range(200):
            right_slope = 1.0 / v
            candidate = (
                left + 0.5 * h * (left_slope + right_slope)
                + (h**2 / 12) * (right_slope**3 - left_slope**3)
            )
            if abs(candidate - v) < 1e-14:
                u[n + 1] = candidate
                break
            v = candidate
        else:
            raise RuntimeError(f"IH4 iteration failed to converge at step {n}")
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
        (r"SE2 $(\sigma_n = 1)$", lambda h: solve_SE(1.0, h)),
        (
            r"SE $\left(\sigma_n = \sqrt{h}\right)$",
            lambda h: solve_SE(h**0.5, h),
        ),
        (r"SE $(\sigma_n = h)$", lambda h: solve_SE(h**1, h)),
        (r"SE $\left(\sigma_n = h^{2}\right)$", lambda h: solve_SE(h**2, h)),
        (r"SE $\left(\sigma_n = h^{3}\right)$", lambda h: solve_SE(h**3, h)),
        (r"SE $\left(\sigma_n = h^{4}\right)$", lambda h: solve_SE(h**4, h)),
        ("CN", lambda h: solve_classical(crank_nicolson, h)),
        ("RK3", lambda h: solve_classical(rk3, h)),
        ("RK4", lambda h: solve_classical(rk4, h)),
        ("IH4", solve_ih4),
    )
    series = evaluate(methods)
    n_steps = np.array([uniform_step_count(0.0, 1.0, float(h)) for h in STEP_SIZES])
    os.makedirs(tables_dir, exist_ok=True)
    np.savetxt(
        os.path.join(tables_dir, "inverse_equation_small_scale.txt"),
        np.column_stack((STEP_SIZES, n_steps, n_steps * STEP_SIZES, *(errors for _, errors in series))),
        fmt="%.17e", delimiter="\t",
        header=(
            "u'=1/u, u(0)=1; prescribed h, N_h=floor(1/h); atol=1e-14; max_iter=200\n"
            "Maximum nodal errors on the actual mesh; N_h=421 when h=1/422.\n"
            "h\tN_h\tt_last\tE_SE_sigma1\tE_SE_sqrt_h\tE_SE_h\tE_SE_h2\tE_SE_h3\tE_SE_h4"
            "\tE_CN\tE_RK3\tE_RK4\tE_IH4"
        ),
    )

    print("u' = 1/u on [0, 1]")
    final_h = float(STEP_SIZES[-1])
    print(f"{'method':<26} {f'error at h={final_h:.8g}':>24}")
    for label, errors in series:
        print(f"{label:<26} {errors[-1]:24.8e}")

    figure, ax = plt.subplots(figsize=(5.125, 2.55))
    colors = (
        "#fcbba1",
        "#fc9272",
        "#fb6a4a",
        "#ef3b2c",
        "#cb181d",
        "#99000d",
        "#7b3294",
        "#238b45",
        "#08519c",
        "#000000",
    )
    markers = ("o", "s", "^", "D", "P", "X", "x", ">", "v", "<")
    line_styles = ("-", "-", "-", "-", "-", "-", "--", "--", "--", "-.")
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
            markersize=3.2,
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
        right=0.75,
        bottom=0.15,
        top=0.97,
    )
    save_figure(figure, figures_dir, "inverse_equation_small_scale")
    plt.close(figure)


if __name__ == "__main__":
    main()

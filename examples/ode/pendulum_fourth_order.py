"""Compare SE2, SE3, SE4, RK4, and IH4 on normalized pendulum branches."""

from __future__ import annotations

import math
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

import specular

from _common import maximum_error, rk4, save_figure, save_table, uniform_step_count


# At xi_0=0 the SE3 and SE4 guards fail, so both use sigma_0=1.
X_LEFT = 0.0
X_RIGHT = 0.8
STEP_SIZES = np.array(
    (
        1.0e-1,
        5.714285714285715e-2,
        3.2e-2,
        1.7777777777777778e-2,
        1.0e-2,
        5.633802816901409e-3,
        3.1620553359683794e-3,
        1.7777777777777779e-3,
        1.0e-3,
        5.621925509487e-4,
        3.1620553359683795e-4,
        1.7777777777777778e-4,
        1.0e-4,
    ),
    dtype=np.float64,
)
AMPLITUDES = (1.0, 0.25, 0.1, 0.01)
ATOL = 2e-16
MAX_ITER = 2000
TABLE_STEP_SIZE = 1e-2

METHOD_STYLES = (
    (r"SE2", "fixed", "#fcbba1", "s", "-"),
    (r"SE3", "third", "#ef3b2c", "o", "-"),
    (
        r"SE4",
        "fourth",
        "#99000d",
        "D",
        "-",
    ),
    ("RK4", "rk4", "#08519c", "v", "--"),
    ("IH4", "ih4", "#000000", "<", "-."),
)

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


def exact_solution(amplitude: float, x: np.ndarray) -> np.ndarray:
    left = np.sin(0.5 * amplitude * (1.0 + x))
    right = np.sin(0.5 * amplitude * (1.0 - x))
    return (2.0 / amplitude) * np.sqrt(np.maximum(left * right, 0.0))


def field(amplitude: float):
    def F(point: np.ndarray) -> float:
        x, y = map(float, point)
        return -math.sin(amplitude * x) / (amplitude * y)

    return F


def field_derivatives(amplitude: float):
    def derivatives(point: np.ndarray) -> np.ndarray:
        x, y = map(float, point)
        s = math.sin(amplitude * x)
        c = math.cos(amplitude * x)
        f = -s / (amplitude * y)
        first = -(c + f**2) / y
        second = (amplitude * s - 3.0 * f * first) / y
        return np.array([first, second])

    return derivatives


def solve_se(amplitude: float, h: float, mode: str):
    exact = lambda x: exact_solution(amplitude, x)
    y_0 = float(exact(np.array(X_LEFT)))
    common_options = {
        "h": h,
        "atol": ATOL,
        "rtol": 0.0,
        "max_iter": MAX_ITER,
        "domain": lambda x, y: y > 0.0,
    }
    if mode == "fixed":
        result = specular.ellipse_scheme(
            field(amplitude),
            X_LEFT,
            X_RIGHT,
            y_0,
            sigma_n=1.0,
            **common_options,
        )
    elif mode == "third":
        result = specular.ellipse_scheme(
            field(amplitude),
            X_LEFT,
            X_RIGHT,
            y_0,
            third_order=True,
            derivatives_of_F=field_derivatives(amplitude),
            **common_options,
        )
    elif mode == "fourth":
        result = specular.ellipse_scheme(
            field(amplitude),
            X_LEFT,
            X_RIGHT,
            y_0,
            fourth_order=True,
            derivatives_of_F=field_derivatives(amplitude),
            **common_options,
        )
    else:
        raise ValueError(f"unknown SE mode: {mode}")

    return result


def run_rk4(amplitude: float, h: float) -> float:
    exact = lambda x: exact_solution(amplitude, x)
    y_0 = float(exact(np.array(X_LEFT)))
    t, y = rk4(field(amplitude), X_LEFT, X_RIGHT, y_0, h)
    return maximum_error(t, y, exact)


def run_ih4(amplitude: float, h: float) -> float:
    """Apply the implicit fourth-order two-point Hermite formula."""
    n_steps = uniform_step_count(X_LEFT, X_RIGHT, h)
    t = X_LEFT + h * np.arange(n_steps + 1)
    u = np.empty_like(t)
    u[0] = float(exact_solution(amplitude, t[0]))
    F = field(amplitude)
    for n in range(n_steps):
        t_n, t_next = float(t[n]), float(t[n + 1])
        u_n = float(u[n])
        f_n = F(np.array([t_n, u_n]))
        # Differentiating u u' = -sin(amplitude*t)/amplitude gives u''.
        df_n = -(math.cos(amplitude * t_n) + f_n**2) / u_n
        cos_next = math.cos(amplitude * t_next)
        v = u_n + h * f_n
        for _ in range(MAX_ITER):
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"Invalid IH4 trial at step {n}: {v}")
            f_next = F(np.array([t_next, v]))
            df_next = -(cos_next + f_next**2) / v
            updated = (
                u_n + h / 2 * (f_n + f_next)
                + h**2 / 12 * (df_n - df_next)
            )
            if not math.isfinite(updated) or updated <= 0.0:
                raise ValueError(f"Invalid IH4 update at step {n}: {updated}")
            if abs(updated - v) < ATOL:
                u[n + 1] = updated
                break
            v = updated
        else:
            raise RuntimeError(f"IH4 iteration failed to converge at step {n}")
    return maximum_error(t, u, lambda x: exact_solution(amplitude, x))


def run_method(amplitude: float, h: float, method: str) -> float:
    if method in {"fixed", "third", "fourth"}:
        result = solve_se(amplitude, h, method)
        return maximum_error(
            result.t, result.u, lambda x: exact_solution(amplitude, x)
        )
    if method == "rk4":
        return run_rk4(amplitude, h)
    if method == "ih4":
        return run_ih4(amplitude, h)
    raise ValueError(f"unknown method: {method}")


def save_scale_table() -> None:
    """Report the used SE4 scales and defects at accepted numerical pairs."""
    summary = [
        "Pure SE4; h=0.01; n=1,...,79 (the initial fallback step is excluded).",
        "theta\tmin_sigma\tmax_sigma\tmax_cancellation_residual",
    ]
    latex = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ranges of the selected scales and maximum cancellation "
        r"residuals over $n=1,2,\ldots,79$ for the normalized pendulum "
        r"problem with $h=10^{-2}$.}",
        r"\label{tbl:pendulum_scale}",
        r"\begin{tabular}{cccc}",
        r"\toprule",
        r"$\theta$ & $\min_n \sigma_n$ & $\max_n \sigma_n$ & "
        r"$\max_n |\mathcal{D}_{\sigma_n}(\xi_n,u_n)"
        r"+\mathcal{D}_{\sigma_n}(\xi_{n+1},u_{n+1})|$ \\",
        r"\midrule",
    ]
    detail = ["theta\tn\txi_n\tu_n\txi_next\tu_next\tsigma\tcancellation_residual"]
    detail_latex = [
        r"\begin{tabular}{rrrrrrrr}",
        r"\toprule",
        r"$\theta$ & $n$ & $\xi_n$ & $u_n$ & $\xi_{n+1}$ & $u_{n+1}$ "
        r"& $\sigma_n$ & cancellation residual \\",
        r"\midrule",
    ]
    for amplitude in AMPLITUDES:
        result = solve_se(amplitude, TABLE_STEP_SIZE, "fourth")
        F = field(amplitude)
        derivatives = field_derivatives(amplitude)
        residuals = []
        for n, sigma in enumerate(result.sigma):
            defects = []
            for k in (n, n + 1):
                point = np.array([result.t[k], result.u[k]])
                f = F(point)
                first, second = derivatives(point)
                defects.append(second - 3.0 * f * first**2 / (sigma**2 + f**2))
            residual = abs(float(sum(defects)))
            residuals.append(residual)
            values = (
                amplitude, n, result.t[n], result.u[n], result.t[n + 1],
                result.u[n + 1], sigma, residual,
            )
            detail.append("\t".join(f"{value:.17e}" for value in values))
            detail_latex.append(
                " & ".join(r"\texttt{" + f"{value:.8e}" + "}" for value in values)
                + r" \\"
            )
        minimum = float(np.min(result.sigma[1:]))
        maximum = float(np.max(result.sigma[1:]))
        residual = max(residuals[1:])
        summary.append(
            f"{amplitude:g}\t{minimum:.17e}\t{maximum:.17e}\t{residual:.17e}"
        )
        mantissa, exponent = f"{residual:.3e}".split("e")
        latex.append(
            "$" + f"{amplitude:g}" + "$ & $" + f"{minimum:.5f}"
            + "$ & $" + f"{maximum:.5f}" + "$ & $"
            + rf"{mantissa}\times10^{{{int(exponent)}}}$ \\"
        )
    latex.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}"))
    detail_latex.extend((r"\bottomrule", r"\end{tabular}"))
    save_table(tables_dir, "pendulum_scale", "\n".join(summary), "\n".join(latex))
    save_table(
        tables_dir, "pendulum_scale_steps", "\n".join(detail),
        "\n".join(detail_latex),
    )
    print("\n".join(summary))


def main() -> None:
    print("Normalized pendulum: SE2, SE3, SE4, RK4, and IH4")
    print(f"{'theta':>5} {'method':>36} {'error at h=1e-4':>20}")

    plot_data: list[tuple[float, dict[str, np.ndarray]]] = []
    for amplitude in AMPLITUDES:
        errors_by_method: dict[str, np.ndarray] = {}
        for label, method, *_ in METHOD_STYLES:
            errors = np.array(
                [
                    run_method(amplitude, float(h), method)
                    for h in STEP_SIZES
                ],
                dtype=np.float64,
            )
            errors_by_method[method] = errors
            print(f"{amplitude:5.2f} {label:>36} {errors[-1]:20.6e}")
        plot_data.append((amplitude, errors_by_method))

    plain_rows = ["theta\th\t" + "\t".join(row[0] for row in METHOD_STYLES)]
    latex_rows = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"$\theta$ & $h$ & "
        + " & ".join(row[0] for row in METHOD_STYLES) + r" \\",
        r"\midrule",
    ]
    for amplitude, errors_by_method in plot_data:
        for index, h in enumerate(STEP_SIZES):
            values = [amplitude, float(h)] + [
                float(errors_by_method[method][index])
                for _, method, *_ in METHOD_STYLES
            ]
            plain_rows.append("\t".join(f"{value:.17e}" for value in values))
            latex_rows.append(
                " & ".join(r"\texttt{" + f"{value:.8e}" + "}" for value in values)
                + r" \\"
            )
    latex_rows.extend((r"\bottomrule", r"\end{tabular}"))
    save_table(
        tables_dir, "pendulum_fourth_order_se4_fallback",
        "\n".join(plain_rows), "\n".join(latex_rows),
    )
    save_scale_table()

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(5.125, 3.35),
        sharex=True,
        sharey=True,
    )
    for ax, (amplitude, errors_by_method) in zip(
        axes.flat,
        plot_data,
        strict=True,
    ):
        for label, method, color, marker, linestyle in METHOD_STYLES:
            ax.loglog(
                STEP_SIZES,
                errors_by_method[method],
                color=color,
                marker=marker,
                markersize=2.8,
                linewidth=1.0,
                linestyle=linestyle,
                label=label,
            )

        ax.set_xlim(1e-1, 1e-4)
        ax.set_xticks(
            (1e-1, 1e-2, 1e-3, 1e-4),
            (r"$10^{-1}$", r"$10^{-2}$", r"$10^{-3}$", r"$10^{-4}$"),
        )
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(rf"$\theta={amplitude:g}$")
        ax.grid(color="0.85", linewidth=0.4, which="major")

    for ax in axes[-1, :]:
        ax.set_xlabel(r"$h$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$E_{\mathrm{g}}$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = figure.legend(
        handles,
        labels,
        loc="center right",
        bbox_to_anchor=(0.985, 0.5),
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
        left=0.14,
        right=0.82,
        bottom=0.13,
        top=0.95,
        wspace=0.18,
        hspace=0.28,
    )
    save_figure(figure, figures_dir, "pendulum_fourth_order_se4_fallback")
    plt.close(figure)


if __name__ == "__main__":
    main()

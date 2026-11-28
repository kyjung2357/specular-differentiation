"""Compare SE and Crank--Nicolson trajectories on two ellipses."""

from __future__ import annotations

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

import specular

from _common import crank_nicolson, maximum_error, save_figure, save_table, uniform_step_count


STEP_SIZE = 0.3
ENDPOINT_MARGIN = 0.01
TIME_SHIFT = 2.25

figures_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures')
tables_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tables')

matplotlib.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 8,
        "axes.axisbelow": True,
        "lines.dashed_pattern": (3.7, 1.6),
        "lines.dash_capstyle": "butt",
        "lines.scale_dashes": False,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
    }
)

def _upper_arc_mesh(a: float, p: float, h: float) -> tuple[float, float, int]:
    """Return an ``h``-mesh just inside the singular ellipse endpoints."""

    t_0 = max(0.0, p - a + ENDPOINT_MARGIN)
    T = p + a - ENDPOINT_MARGIN
    n_steps = uniform_step_count(t_0, T, h)
    return t_0, T, n_steps


def plot_case(ax: Axes, a: float, b: float, p: float, h: float) -> tuple[float, float]:
    """Plot one ellipse and return the SE and CN maximum nodal errors."""

    sigma = b / a
    is_SE2 = np.isclose(sigma, 1.0)
    method_label = "SE2" if is_SE2 else r"SE $\left(\sigma_n = \frac{b}{a}\right)$"
    legend_label = (
        r"SE2 $(\sigma_n = 1)$"
        if is_SE2
        else r"SE $\left(\sigma_n = \frac{b}{a}\right)$"
    )
    method_color = "#fc9272" if is_SE2 else "#cb181d"

    def F(point: np.ndarray) -> float:
        t, u = map(float, point)
        return -(b * b * (t - p)) / (a * a * u)

    def exact(t: np.ndarray) -> np.ndarray:
        return b * np.sqrt(np.maximum(0.0, 1.0 - ((t - p) / a) ** 2))

    t_0, T, n_steps = _upper_arc_mesh(a, p, h)
    u_0 = float(exact(np.asarray(t_0)))

    SE = specular.ellipse_scheme(
        F,
        t_0,
        T,
        u_0,
        h=h,
        sigma_n=sigma,
        atol=1e-14,
        max_iter=1000,
    )
    CN_t, CN_u = crank_nicolson(
        F,
        t_0,
        T,
        u_0,
        h,
        atol=1e-14,
        max_iter=1000,
    )

    SE_error = maximum_error(SE.t, SE.u, exact)
    CN_error = maximum_error(CN_t, CN_u, exact)
    ellipse_residual = float(
        np.max(np.abs(((SE.t - p) / a) ** 2 + (SE.u / b) ** 2 - 1.0))
    )
    marker_stride = max(1, n_steps // 10)

    print(
        f"a={a:g}, b={b:g}, h={h:g}: "
        f"{method_label} error={SE_error:.3e}, "
        f"CN error={CN_error:.3e}, "
        f"{method_label} ellipse residual={ellipse_residual:.3e}"
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 1000)
    os.makedirs(tables_dir, exist_ok=True)
    case = f"a{a:g}_b{b:g}"
    np.savetxt(
        os.path.join(tables_dir, f"ellipse_exactness_{case}.txt"),
        np.column_stack((SE.t, exact(SE.t), SE.u, CN_u, SE.u - exact(SE.t), CN_u - exact(CN_t))),
        fmt="%.17e", delimiter="\t",
        header=f"p={p:g}, h={h:g}, sigma={sigma:.17g}; atol=1e-14; max_iter=1000\nt\tu_exact\tu_SE\tu_CN\terror_SE\terror_CN",
    )
    np.savetxt(
        os.path.join(tables_dir, f"ellipse_exactness_{case}_curve.txt"),
        np.column_stack((p + a * np.cos(theta), b * np.sin(theta))),
        fmt="%.17e", delimiter="\t", header="t\tu_exact_ellipse",
    )
    ax.plot(
        p + a * np.cos(theta),
        b * np.sin(theta),
        color="0.6",
        linestyle="--",
        linewidth=1.0,
        label="Exact Ellipse",
    )
    ax.plot(
        SE.t,
        SE.u,
        color=method_color,
        marker="o",
        markevery=marker_stride,
        markersize=3.2,
        linewidth=1.1,
        label=legend_label,
    )
    ax.plot(
        CN_t,
        CN_u,
        color="#7b3294",
        marker="x",
        markevery=marker_stride,
        markersize=3.8,
        linewidth=1.1,
        linestyle="--",
        label="CN",
    )

    plotted_extent = max(
        a,
        b,
        float(np.max(np.abs(SE.u))),
        float(np.max(np.abs(CN_u))),
    )
    limit = 1.1 * plotted_extent
    ax.set_xlim(p - limit, p + limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(rf"$a={a:g},\ b={b:g},\ h={h:g}$")
    ax.set_xlabel(r"$t$")
    ax.grid(color="0.85", linewidth=0.4)
    return SE_error, CN_error


def main() -> None:
    print("Elliptic exact-tracing calibration")

    figure, axes = plt.subplots(1, 2, figsize=(5.125, 2.6))
    eps = np.finfo(np.float64).eps
    error_rows = []
    for ax, (a, b) in zip(axes, [(2.26, 2.26), (2.26, 1.5)], strict=True):
        se_error, cn_error = plot_case(ax, a=a, b=b, p=TIME_SHIFT, h=STEP_SIZE)
        error_rows.append((a, b, se_error, se_error / eps, cn_error))
    axes[0].set_ylabel(r"$u$")

    common_radius = max(
        max(
            0.5 * (ax.get_xlim()[1] - ax.get_xlim()[0]),
            abs(ax.get_ylim()[0]),
            abs(ax.get_ylim()[1]),
        )
        for ax in axes
    )
    for ax in axes:
        ax.set_xlim(TIME_SHIFT - common_radius, TIME_SHIFT + common_radius)
        ax.set_ylim(-common_radius, common_radius)

    handles_by_label = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            handles_by_label.setdefault(label, handle)
    legend_labels = [
        "Exact Ellipse",
        r"SE2 $(\sigma_n = 1)$",
        r"SE $\left(\sigma_n = \frac{b}{a}\right)$",
        "CN",
    ]
    legend = figure.legend(
        [handles_by_label[label] for label in legend_labels],
        legend_labels,
        loc="center left",
        bbox_to_anchor=(0.735, 0.5),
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
        left=0.075,
        right=0.72,
        bottom=0.19,
        top=0.86,
        wspace=0.20,
    )
    save_figure(figure, figures_dir, "ellipse_exactness")
    plain = (
        f"# specular-differentiation {specular.__version__}; NumPy {np.__version__}\n"
        f"# p={TIME_SHIFT:g}, q=0, h={STEP_SIZE:g}, sigma=b/a, float64 eps={eps:.16e}\n"
        "# atol=1e-14; max_iter=1000\n"
        "# E = max_n |u_n - u(t_n)|, with the exact solution evaluated in float64\n"
        "Method\ta\tb\tsigma\tE_g\tE_r\n"
    )
    latex = [
        r"\begin{table}[!tbh]",
        r"\caption{Maximum global error $E_{\mathrm{g}}$ and its ratio $E_{\mathrm{r}}$ to machine epsilon for the elliptic problem with $h=0.3$.}",
        r"\label{tbl:ellipse_exactness_errors}",
        r"\centering",
        r"\medskip\small\renewcommand{\arraystretch}{1.15}",
        r"\begin{tabular}{||c|c|c|c|c|c||}",
        r"\hline",
        r"Method & $a$ & $b$ & $\sigma_n$ & $E_{\mathrm{g}}$ & $E_{\mathrm{r}}$ \\",
        r"\hline",
    ]
    for method in ("SE", "CN"):
        for index, (a, b, se_error, _, cn_error) in enumerate(error_rows):
            error = se_error if method == "SE" else cn_error
            ratio = error / eps
            sigma = f"{b / a:.17g}" if method == "SE" else "---"
            plain += f"{method}\t{a:g}\t{b:g}\t{sigma}\t{error:.16e}\t{ratio:.16e}\n"
            mantissa, exponent = f"{error:.4e}".split("e")
            error_tex = rf"{mantissa}\times10^{{{int(exponent)}}}" if method == "SE" else f"{error:.5g}"
            mantissa, exponent = f"{ratio:.4e}".split("e")
            ratio_tex = f"{ratio:g}" if method == "SE" else rf"{mantissa}\times10^{{{int(exponent)}}}"
            sigma_tex = f"${b / a:.2g}$" if method == "SE" else "---"
            method_tex = rf"\multirow{{2}}{{*}}{{{method}}}" if index == 0 else ""
            latex.append(
                f"{method_tex} & ${a:.2f}$ & ${b:.2f}$ & {sigma_tex}"
                f" & ${error_tex}$ & ${ratio_tex}$ \\\\"
            )
        latex.append(r"\hline")
    latex.extend((r"\end{tabular}", r"\end{table}"))
    save_table(tables_dir, "ellipse_exactness_errors", plain, "\n".join(latex) + "\n")
    plt.close(figure)


if __name__ == "__main__":
    main()

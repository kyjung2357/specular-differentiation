"""Reproduce the paper's SE3 fallback figure and sample table for u'=1-u^2."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterMathtext, LogLocator

import specular

from _common import save_figure, save_table


T = 2.0
T_STAR = float(np.arctanh(1 / np.sqrt(3)))
PLOT_STEPS = (0.1, 0.01, 0.001)
REFINEMENT_STEPS = tuple(T / n for n in (40, 80, 160, 320, 640, 1280, 2560))
TOL = 1e-14
MAX_ITER = 200
COLORS = ("#fcae91", "#fb6a4a", "#de2d26")
MARKERS = ("o", "s", "^")
GUIDE = dict(color="0.56", linestyle="--", linewidth=0.9, zorder=1)


def field(point):
    _, u = point
    return 1.0 - u * u


def in_g3(u):
    u2 = u * u
    return (3 * u2 > 1) & (u2 != 1)


def terminal_scale(u):
    """Evaluate the SE3 rule at t=T for the table, without another step."""
    if not in_g3(u):
        return 1.0
    u2 = u * u
    return abs(1.0 - u2) * np.sqrt((3 * u2 + 1) / (3 * u2 - 1))


def field_derivatives(point):
    _, u = point
    f = 1.0 - u * u
    return -2 * u * f, 2 * f * (3 * u * u - 1)


def simulate(h, *, fourth_order=False):
    options = (dict(fourth_order=True, derivatives_of_F=field_derivatives)
               if fourth_order else dict(third_order=True, derivatives_of_F=field_derivatives))
    result = specular.ellipse_scheme(field, 0.0, T, 0.0, h=h,
                                     atol=TOL, rtol=0.0, max_iter=MAX_ITER, **options)
    return result, np.tanh(result.t) - result.u


def write_samples_table(histories, directory, suffix=""):
    """Export the active paper table, including its terminal scale diagnostic."""
    text_lines = [
        "# SE3 with fallback for u'=1-u^2, u(0)=0.",
        f"# t_star={T_STAR:.16g}; t_- and t_+ are its immediate mesh neighbors.",
        "# The scale at t=2 is evaluated at u_N for this table only; no extra step is taken.",
    ]
    sampled = []
    for h, (result, error) in histories.items():
        first_after = int(np.searchsorted(result.t, T_STAR))
        indices = [0, first_after - 1, None, first_after,
                   round(1.0 / h), round(1.5 / h), len(result.t) - 1]
        text_lines.append(f"# h={h:g}: t_-={result.t[first_after-1]:.12g}, "
                          f"t_+={result.t[first_after]:.12g}")
        scales = np.append(result.sigma, terminal_scale(result.u[-1]))
        sampled.append((h, indices, scales, np.abs(error)))
    text_lines.append("h\tquantity\t0\tt_-\tt_star\tt_+\t1\t1.5\t2")
    tex_rows = []
    for quantity, values_index in (("sigma_n", 2), ("|e_n|", 3)):
        for k, sample in enumerate(sampled):
            h, indices = sample[:2]
            values = sample[values_index]
            cells = ["---" if n is None else
                     "0.0" if values[n] == 0 else
                     "1.0" if quantity == "sigma_n" and values[n] == 1 else
                     f"{values[n]:.4e}" for n in indices]
            text_lines.append("\t".join([f"{h:g}", quantity, *cells]))
            symbol = r"\sigma_n" if quantity == "sigma_n" else "|e_n|"
            label = rf"\multirow{{{len(sampled)}}}{{*}}{{${symbol}$}}" if k == 0 else ""
            tex_cells = []
            for n in indices:
                if n is None:
                    tex_cells.append("---")
                elif quantity == "sigma_n" or values[n] == 0:
                    tex_cells.append(f"${values[n]:.5g}$")
                else:
                    mantissa, exponent = f"{values[n]:.4e}".split("e")
                    tex_cells.append(rf"${mantissa}\times10^{{{int(exponent)}}}$")
            tex_rows.append("        " + " & ".join([f"${h:g}$", label, *tex_cells]) + r" \\")
        tex_rows.append(r"        \hline")
    plain = "\n".join(text_lines) + "\n"
    latex = r"""\begin{table}[!tbh]
    \caption{Scales $\sigma_n$ and absolute errors $|e_n|$ for SE3 with fallback in Example~\ref{ex:SE_fallback_tanh}. The terminal scale at $t=2$ is evaluated at $u_N$ without advancing the solution.}
    \label{tbl:tanh_fallback_samples}
    \centering
    \medskip\small\renewcommand{\arraystretch}{1.15}
    \setlength{\tabcolsep}{4pt}
    \begin{tabular}{||c|c|ccccccc||}
        \hline
        $h$ & & $0$ & $t_-$ & $t_\ast$ & $t_+$ & $1$ & $1.5$ & $2$ \\
        \hline
""" + "\n".join(tex_rows) + r"""
    \end{tabular}
\end{table}
"""
    save_table(directory, f"tanh_fallback_samples{suffix}", plain, latex)
    print(plain, end="")


def time_axis(ax):
    ax.set_xlim(-.04 * T, 1.04 * T)
    ax.set_xticks([0, T_STAR, 1, 1.5, T],
                  [r"$0$", r"$t_\ast$", r"$1$", r"$1.5$", r"$2$"])
    ax.set_xlabel(r"$t$")
    ax.axvline(T_STAR, **GUIDE)
    ax.grid(color="0.85", linewidth=0.4, which="major")


def plot_method(scale_ax, error_ax, histories):
    for k, ((h, (result, error)), color, marker) in enumerate(
        zip(histories.items(), COLORS, MARKERS, strict=True)
    ):
        n_steps = len(result.sigma)
        style = dict(color=color, linestyle="-", linewidth=1.2, marker=marker,
                     markersize=3.1, markerfacecolor="white", markeredgewidth=.7,
                     zorder=len(COLORS) + 1 - k)
        # Stagger the markers since the frozen scales coincide during fallback.
        every = max(1, n_steps // 10)
        marked = set(range(k * every // 3, n_steps, every))
        marked.add(int(np.argmax(result.sigma)))
        scale_ax.plot(result.t[:-1], result.sigma, markevery=sorted(marked),
                      label=rf"$h={h:g}$", **style)
        # e_0=0 has no logarithmic ordinate.
        error_ax.plot(result.t[1:], np.abs(error[1:]), markevery=every, **style)


def plot_panels(histories, directory, suffix, se4=None):
    if se4 is None:
        fig, (scale_ax, error_ax) = plt.subplots(1, 2, figsize=(5.125, 1.9), sharex=True)
        plotted_methods = [histories]
    else:
        fig, axes = plt.subplots(2, 2, figsize=(5.125, 3.4), sharex=True, sharey="row")
        scale_ax, error_ax = axes[:, 0]
        for col, method in enumerate(("SE3", "SE4")):
            axes[0, col].set_title(method, fontsize=8.5)
        plotted_methods = [histories, se4]
        plot_method(*axes[:, 1], se4)
    plot_method(scale_ax, error_ax, histories)
    for ax in fig.axes:
        time_axis(ax)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
    if se4 is not None:
        for ax in axes[0]:
            ax.set_xlabel("")

    scale_ax.set_ylabel(r"$\sigma_n$")
    largest_scale = max(result.sigma.max() for method in plotted_methods
                        for result, _ in method.values())
    scale_ax.set_ylim(.065, max(17, 1.7 * largest_scale))
    error_ax.set_ylabel(r"$|e_n|$")
    smallest_error = min(np.abs(error[error != 0]).min() for method in plotted_methods
                         for _, error in method.values())
    lower = 2e-7 if smallest_error > 2e-7 else 10.0 ** np.floor(np.log10(smallest_error))
    error_ax.set_ylim(lower / 2, 2e-3)
    legend = fig.legend(*scale_ax.get_legend_handles_labels(), loc="center left",
                        bbox_to_anchor=(.80, .56), handlelength=1.7,
                        handletextpad=.6, labelspacing=.45, borderpad=.4,
                        framealpha=1, facecolor="white")
    legend.get_frame().set_edgecolor("0.75")
    legend.get_frame().set_linewidth(.6)
    if se4 is None:
        fig.subplots_adjust(left=.092, right=.785, bottom=.23, top=.92, wspace=.55)
        stem = "tanh_fallback_panels"
    else:
        fig.subplots_adjust(left=.11, right=.795, bottom=.13, top=.925,
                            wspace=.16, hspace=.18)
        stem = "tanh_fallback_se3_se4"
    save_figure(fig, directory, f"{stem}{suffix}")
    plt.close(fig)


def main(directory, tables_directory=None, *, compare=False, decades=True):
    directory.mkdir(parents=True, exist_ok=True)
    tables_directory = tables_directory or directory.parent / "tables"
    tables_directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Times New Roman", "mathtext.fontset": "cm",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.axisbelow": True,
        "lines.dashed_pattern": (3.7, 1.6), "lines.scale_dashes": False,
        "lines.dash_capstyle": "butt", "ps.fonttype": 3,
    })

    plot_steps = PLOT_STEPS if decades else REFINEMENT_STEPS[:3]
    step_sizes = plot_steps if decades else REFINEMENT_STEPS
    suffix = "_decades" if decades else ""
    histories = {}
    with (tables_directory / f"tanh_fallback_results{suffix}.txt").open("w", encoding="utf-8") as out:
        print(f"# SE3 with fallback; specular-differentiation {specular.__version__}; NumPy {np.__version__}", file=out)
        print(f"# [0,{T:g}], u(0)=0, t_star={T_STAR:.16g}, atol={TOL:g}, rtol=0, max_iter={MAX_ITER}", file=out)
        print("# Analytic D_F F and D_F^2 F; e_n=tanh(t_n)-u_n.", file=out)
        print("# sigma_n is the scale recorded by the package; no scale or step at the terminal node.", file=out)
        print("# N\th\tfallback_count\th*fallback_count\tE_g\tE_g/h^2\torder", file=out)
        previous_error = None
        previous_h = None
        for h in step_sizes:
            result, error = simulate(h)
            n_steps = len(result.sigma)
            max_error = np.max(np.abs(error))
            count = np.count_nonzero(~in_g3(result.u[:-1]))
            order = ("-" if previous_error is None else
                     f"{np.log(previous_error / max_error) / np.log(previous_h / h):.8f}")
            print(f"{n_steps}\t{h:.10g}\t{count}\t{h*count:.10g}\t{max_error:.16e}\t"
                  f"{max_error/h**2:.10g}\t{order}", file=out)
            previous_error, previous_h = max_error, h
            histories[h] = result, error

        for h, (result, error) in histories.items():
            n_steps = len(result.sigma)
            print(f"\n# Time history: h={h:g}", file=out)
            print("# n\tt_n\tu_n\te_n\tsigma_n\tstep_rule", file=out)
            for n, (t, u, e) in enumerate(zip(result.t, result.u, error, strict=True)):
                scale, rule = "-", "-"
                if n < n_steps:
                    scale = f"{result.sigma[n]:.17g}"
                    rule = "G3" if in_g3(u) else "fallback"
                print(f"{n}\t{t:.17g}\t{u:.17g}\t{e:.16e}\t{scale}\t{rule}", file=out)
    plotted = {h: histories[h] for h in plot_steps}
    write_samples_table(plotted, tables_directory, suffix="" if decades else "_refinements")
    plot_panels(plotted, directory, suffix)

    if compare:
        se4 = {h: simulate(h, fourth_order=True) for h in plot_steps}
        with (tables_directory / f"tanh_fallback_se3_se4{suffix}.txt").open("w", encoding="utf-8") as out:
            print(f"# specular-differentiation {specular.__version__}; t_star={T_STAR:.16g}; "
                  f"atol={TOL:g}; rtol=0; max_iter={MAX_ITER}", file=out)
            print("# Pure SE4: fourth_order=True; failed scale conditions use sigma=1.", file=out)
            for h in plot_steps:
                r3, e3 = plotted[h]
                r4, e4 = se4[h]
                print(f"\n# h={h:g}, E_g(SE3)={np.abs(e3).max():.16e}, "
                      f"E_g(SE4)={np.abs(e4).max():.16e}", file=out)
                print("# n\tt_n\tsigma_n(SE3)\tsigma_n(SE4)\te_n(SE3)\te_n(SE4)", file=out)
                for n, t in enumerate(r3.t):
                    scales = (f"{r3.sigma[n]:.17g}\t{r4.sigma[n]:.17g}"
                              if n < len(r3.sigma) else "-\t-")
                    print(f"{n}\t{t:.17g}\t{scales}\t{e3[n]:.16e}\t{e4[n]:.16e}", file=out)
        plot_panels(plotted, directory, suffix, se4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    parser.add_argument("--tables-dir", type=Path, help="Default: tables/ beside the figure directory.")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--decades", action="store_true", help="Use the paper's default h=0.1, 0.01, and 0.001.")
    grid.add_argument("--refinements", action="store_true", help="Use the ancillary h=0.05 halving sequence.")
    parser.add_argument("--compare", action="store_true", help="Also compare SE3 and pure SE4 on a 2-by-2 grid.")
    args = parser.parse_args()
    main(args.output_dir, args.tables_dir, compare=args.compare, decades=not args.refinements)

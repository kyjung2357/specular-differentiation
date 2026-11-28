"""Compare generated manuscript tables with preserved numerical references.

Run the examples first. This checker reads their TXT files without solving an
ODE or regenerating a figure. Reference provenance is in reference_results.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
EPS = sys.float_info.epsilon


def read_rows(path: Path, header_start: str) -> list[dict[str, str]]:
    """Read the first TSV section with the requested (possibly commented) header."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines)
                 if line.lstrip("# ").startswith(header_start))
    data = [lines[start].lstrip("# ")]
    for line in lines[start + 1:]:
        if not line.strip() or line.startswith("#"):
            break
        data.append(line)
    return list(csv.DictReader(data, delimiter="\t"))


def main(tables: Path, reference: Path) -> int:
    refs = json.loads(reference.read_text(encoding="utf-8"))
    lines = [
        "Manuscript numerical reproduction check",
        "The references are preserved source values, not output from this run.",
        "This checks numerical agreement; it does not claim byte-identical figures.",
        "Roundoff allowances below are empirical comparison budgets, not rigorous error bounds.",
        "Columns: status, case, reference, current, absolute_difference, allowance, interpretation.",
    ]
    failures: list[str] = []
    checks = 0

    def check(case: str, old: float, new: float, allowance: float, note: str) -> None:
        nonlocal checks
        checks += 1
        difference = abs(new - old)
        passed = math.isfinite(new) and difference <= allowance
        if not passed:
            failures.append(case)
        lines.append("\t".join((
            "PASS" if passed else "FAIL", case, f"{old:.17e}", f"{new:.17e}",
            f"{difference:.17e}", f"{allowance:.17e}", note,
        )))

    required = (
        "ellipse_exactness_errors.txt", "inverse_equation_small_scale.txt",
        "tanh_fallback_results_decades.txt", "tanh_fallback_samples.txt",
        "pendulum_fourth_order_se4_fallback.txt", "pendulum_scale.txt",
        "pendulum_scale_steps.txt", "quadratic_decay_convergence.txt",
        "quadratic_decay_defect_scales.txt", "quadratic_decay_defect_cancellation.txt",
        "autonomous_large_scale.txt",
    )
    missing = [name for name in required if not (tables / name).is_file()]
    if missing:
        lines.extend(f"FAIL\tmissing generated table\t{name}" for name in missing)
        tables.mkdir(parents=True, exist_ok=True)
        (tables / "reproduction_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("Run the examples first; missing tables: " + ", ".join(missing))
        return 1

    lines.append("\nELLIPSE: exact tracing is at the double-precision roundoff level.")
    ellipse = read_rows(tables / "ellipse_exactness_errors.txt", "Method\t")
    check("ellipse row count", 4, len(ellipse), 0, "SE and CN for both ellipses")
    for expected in refs["ellipse"]["rows"]:
        for method in ("SE", "CN"):
            row = next(r for r in ellipse if r["Method"] == method
                       and float(r["a"]) == expected["a"] and float(r["b"]) == expected["b"])
            value = float(row["E_g"])
            case = f"ellipse {method}, a={expected['a']}, b={expected['b']}"
            check(case, expected[method], value, 1e-13,
                  "absolute comparison; changed roundoff-level SE error is expected")
            if method == "SE":
                check(case + " roundoff ceiling", 0, value, 1e-13,
                      "exact tracing must stay below 1e-13 (451 machine epsilons)")
                check(case + " sigma", expected["b"] / expected["a"], float(row["sigma"]), EPS,
                      "numeric table keeps b/a; LaTeX may display 0.66")
            ratio = value / EPS
            check(case + " E_r", ratio, float(row["E_r"]), 4 * EPS * max(1, ratio),
                  "ratio is derived from this run's E_g, including CN")

    lines.append("\nTANH: archived SE3 maxima and exact fallback counts.")
    tanh = read_rows(tables / "tanh_fallback_results_decades.txt", "N\t")
    check("tanh global row count", 3, len(tanh), 0, "h=0.1,0.01,0.001")
    for expected in refs["tanh_global"]["rows"]:
        row = next(r for r in tanh if float(r["h"]) == expected["h"])
        case = f"tanh h={expected['h']}"
        check(case + " N", expected["N"], float(row["N"]), 0, "same prescribed mesh")
        check(case + " fallback_count", expected["fallback_count"], float(row["fallback_count"]), 0,
              "discrete switching index must agree exactly")
        check(case + " E_g", expected["E_g"], float(row["E_g"]), 2e-14,
              "absolute allowance for double-precision implicit iteration")

    lines.append("\nTANH SAMPLES: all 36 values at the paper's five-significant-digit precision.")
    samples = read_rows(tables / "tanh_fallback_samples.txt", "h\tquantity\t")
    check("tanh sample row count", 6, len(samples), 0, "two quantities at three h values")
    for expected in refs["tanh_samples"]["rows"]:
        for quantity, key in (("sigma_n", "sigma"), ("|e_n|", "error")):
            row = next(r for r in samples if float(r["h"]) == float(expected["h"])
                       and r["quantity"] == quantity)
            check(f"tanh {quantity} h={expected['h']} t_star placeholder", 1,
                  int(row["t_star"] == "---"), 0, "t_star is not a mesh point")
            for position, value in zip(refs["tanh_samples"]["positions"], expected[key], strict=True):
                rounded = float(format(float(value), refs["tanh_samples"]["display_format"]))
                check(f"tanh {quantity} h={expected['h']} t={position}", rounded,
                      float(row[position]), 0, "exact agreement after .4e display rounding")

    lines.append("\nINVERSE: seven overlapping archived values; no archived reference for the other curves/meshes.")
    inverse = read_rows(tables / "inverse_equation_small_scale.txt", "h\tN_h\t")
    check("inverse row count", 17, len(inverse), 0, "all plotted step sizes")
    for expected in refs["inverse"]["rows"]:
        row = next(r for r in inverse if float(r["h"]) == expected["h"])
        check(f"inverse {expected['method']} h={expected['h']}", expected["E_g"],
              float(row[expected["method"]]), 2e-14, "historical secant solution versus current fixed point")
    for row in inverse:
        h = float(row["h"])
        n = math.floor(1 / h)
        check(f"inverse h={h:.8g} N_h", n, float(row["N_h"]), 0,
              "native floor mesh; h=1/422 has 421 steps")
        check(f"inverse h={h:.8g} t_last", n * h, float(row["t_last"]), 0,
              "all comparators use the same prescribed-h endpoint")

    lines.append("\nPENDULUM: all 260 values from the current-paper baseline (SE4 revised).")
    lines.append("Allowance = 8*machine_epsilon*sqrt(N), an empirical accumulated-roundoff budget.")
    pendulum = read_rows(tables / "pendulum_fourth_order_se4_fallback.txt", "theta\th\t")
    check("pendulum row count", 52, len(pendulum), 0, "four amplitudes, thirteen meshes, five methods")
    current = {(float(r["theta"]), float(r["h"])): r for r in pendulum}
    for expected in refs["pendulum"]["rows"]:
        row = current[expected["theta"], expected["h"]]
        allowance = 8 * EPS * math.sqrt(expected["N"])
        for method in ("SE2", "SE3", "SE4", "RK4", "IH4"):
            check(f"pendulum theta={expected['theta']} h={expected['h']:.8g} {method}",
                  expected[method], float(row[method]), allowance,
                  "absolute comparison; fine-mesh errors can be dominated by roundoff")
    lines.append("\nPREVIOUS SE4 CONTROL: intentionally different guards; not the current-paper baseline.")
    for expected in refs["pendulum"]["rows"]:
        value = float(current[expected["theta"], expected["h"]]["SE4"])
        old = expected["SE4_previous"]
        lines.append(
            f"INFO\tprevious SE4 theta={expected['theta']} h={expected['h']:.8g}"
            f"\t{old:.17e}\t{value:.17e}\t{abs(value-old):.17e}\tN/A"
            "\tintentional initial scale-one fallback; current SE4 was checked against revised reference above"
        )

    lines.append("\nPENDULUM SCALE DIAGNOSTICS: analytic cancellation after the initial fallback, not historical reproduction.")
    steps = read_rows(tables / "pendulum_scale_steps.txt", "theta\tn\t")
    summaries = read_rows(tables / "pendulum_scale.txt", "theta\tmin_sigma\t")
    check("pendulum diagnostic step count", 320, len(steps), 0, "four amplitudes with 80 steps")
    check("pendulum diagnostic summary count", 4, len(summaries), 0, "one summary per amplitude")
    for summary in summaries:
        theta = float(summary["theta"])
        block = [r for r in steps if float(r["theta"]) == theta]
        check(f"pendulum theta={theta} diagnostic step count", 80, len(block), 0,
              "the diagnostic mesh contains 80 steps")
        first = next(r for r in block if int(float(r["n"])) == 0)
        check(f"pendulum theta={theta} initial sigma", 1, float(first["sigma"]), 0,
              "the failed initial left guard requires pure SE4 fallback")
        interior = [r for r in block if int(float(r["n"])) > 0]
        for label, value in (
            ("min_sigma", min(float(r["sigma"]) for r in interior)),
            ("max_sigma", max(float(r["sigma"]) for r in interior)),
            ("max_cancellation_residual", max(float(r["cancellation_residual"]) for r in interior)),
        ):
            check(f"pendulum theta={theta} {label}", value, float(summary[label]), 0,
                  "summary excludes n=0 and is derived from stored step diagnostics")
        check(f"pendulum theta={theta} cancellation", 0,
              float(summary["max_cancellation_residual"]), 128 * EPS,
              "absolute double-precision cancellation allowance for n=1,...,79")

    lines.append("\nQUADRATIC: twelve archived SE4/IH4 values on the same IVP and meshes.")
    quadratic = read_rows(tables / "quadratic_decay_convergence.txt", "h\tCN\t")
    check("quadratic convergence row count", 6, len(quadratic), 0, "six plotted step sizes")
    for expected in refs["quadratic"]["rows"]:
        row = next(r for r in quadratic if float(r["h"]) == expected["h"])
        allowance = 16 * EPS * math.sqrt(1 / expected["h"])
        for method in ("SE4", "IH4"):
            check(f"quadratic h={expected['h']} {method}", expected[method], float(row[method]), allowance,
                  "empirical accumulated-roundoff budget; archived Hermite is IH4")

    lines.append("\nQUADRATIC ORDERS: mathematical convergence checks for all seven methods.")
    for method, expected_order in (("CN", 2), ("SE2", 2), ("SE3", 3), ("SE4", 4),
                                   ("RK3", 3), ("RK4", 4), ("IH4", 4)):
        errors = [float(row[method]) for row in quadratic]
        positive = all(math.isfinite(error) and error > 0 for error in errors)
        check(f"quadratic {method} positive finite errors", 1, int(positive), 0,
              "all six errors must be usable on the logarithmic plot")
        if not positive:
            continue
        coarse, fine = errors[-2:]
        if min(coarse, fine) <= 128 * EPS:
            lines.append(f"INFO\tquadratic {method} last observed order\ttoo close to roundoff; not assessed")
            continue
        order = math.log(coarse / fine) / math.log(float(quadratic[-2]["h"]) / float(quadratic[-1]["h"]))
        check(f"quadratic {method} last observed order", expected_order, order, 0.03,
              "final two meshes, both errors above 128 machine epsilons; mathematical trend, not historical reproduction")

    lines.append("\nQUADRATIC DEFECTS: analytic checks, with no claimed historical numerical baseline.")
    scales = read_rows(tables / "quadratic_decay_defect_scales.txt", "n\tt_n\t")
    defects = read_rows(tables / "quadratic_decay_defect_cancellation.txt", "method\tn\t")
    check("quadratic defect scale row count", 3, len(scales), 0, "three exact endpoint pairs")
    for row in scales:
        n = int(row["n"])
        u = 1 / (1 + 0.3 * n)
        v = 1 / (1 + 0.3 * (n + 1))
        check(f"quadratic n={n} exact u", u, float(row["u_exact_n"]), EPS, "u(t)=1/(1+t)")
        for method in ("SE3", "SE4"):
            sigma = float(row[f"sigma_{method}"])
            points = (u,) if method == "SE3" else (u, v)
            residual = abs(sum(6*x**4*(x**4-sigma**2)/(x**4+sigma**2) for x in points))
            check(f"quadratic n={n} {method} selected-scale cancellation", 0, residual, 128 * EPS,
                  "independent algebraic form 6*u^4*(u^4-sigma^2)/(u^4+sigma^2)")
            curve = [r for r in defects if int(r["n"]) == n and r["method"] == method]
            check(f"quadratic n={n} {method} curve coverage", 1, int(len(curve) >= 401), 0,
                  "all 401 logarithmic samples and the selected scale must be retained")
            maximum_difference = 0.0
            for sample in curve:
                s = float(sample["sigma"])
                value = float(sample["absolute_defect"])
                if not math.isfinite(s) or not math.isfinite(value) or value < 0:
                    maximum_difference = math.inf
                    break
                analytic = abs(sum(6*x**4*(x**4-s*s)/(x**4+s*s) for x in points))
                maximum_difference = max(maximum_difference, abs(value-analytic))
            check(f"quadratic n={n} {method} plotted defect curve", 0, maximum_difference, 128 * EPS,
                  f"all {len(curve)} plotted samples agree with the analytic expression")

    lines.append("\nAUTONOMOUS LARGE SCALE: analytic classification and asymptotic orders; no historical numeric baseline found.")
    autonomous = read_rows(tables / "autonomous_large_scale.txt", "h\tt_left\t")
    check("autonomous row count", 7, len(autonomous), 0, "seven one-step pairs")
    for row in autonomous:
        h = float(row["h"])
        check(f"autonomous h={h} A", 0, float(row["A"]), 1e-14, "selected pair satisfies A=0 to roundoff")
        check(f"autonomous h={h} B<0,C<0,cf>0", 1,
              int(float(row["B"]) < 0 and float(row["C"]) < 0 and float(row["cf"]) > 0), 0,
              "E3b1 coefficient signs")
    for method, expected_order in (("E_SE_sigma1", 3), ("E_SE_sigma3", 3), ("E_SE_sigma10", 3),
                                   ("E_SE_inverse_h", 5), ("E_CN", 5)):
        coarse, fine = (float(r[method]) for r in autonomous[-2:])
        order = math.log(coarse / fine) / math.log(float(autonomous[-2]["h"]) / float(autonomous[-1]["h"]))
        check(f"autonomous {method} last observed order", expected_order, order, 0.06,
              "asymptotic trend check on the final two meshes, not an archived-value comparison")

    lines.append("\nPRESERVED SOURCE PROVENANCE (SHA-256 at snapshot creation)")
    for name, source in refs["sources"].items():
        lines.append(f"{name}\t{source['path']}\t{source['sha256']}")
    lines.append(f"\nRESULT: {checks-len(failures)}/{checks} checks passed; {len(failures)} material mismatches.")
    output = tables / "reproduction_check.txt"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(lines[-1])
    print("260 current-paper pendulum values and 36 rounded tanh samples checked.")
    print("Previous SE4 is reported separately; analytic-only checks are labelled explicitly.")
    print(f"Full comparison: {output}")
    for failure in failures:
        print("FAIL:", failure)
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-dir", type=Path, default=HERE / "tables")
    parser.add_argument("--reference", type=Path, default=HERE / "reference_results.json")
    args = parser.parse_args()
    raise SystemExit(main(args.tables_dir, args.reference))

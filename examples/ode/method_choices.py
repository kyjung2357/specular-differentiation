"""Export Table 1 (the eight choices in the specular Euler formula).

Source: Jung/2026b/NMTMA - revision 1/Jung-revision-1.tex,
tbl:choices_of_alpha_m_and_beta_m. This table contains no numerical results.
"""

from pathlib import Path

from _common import save_table


def main() -> None:
    rows = (
        (r"F(t_n,u_n)", r"F(t_{n-1},u_{n-1})", "explicit", "externally", "two", "Type 1"),
        (r"F(t_n,u_n)", r"\dfrac{u_n-u_{n-1}}{h}", "explicit", "externally", "two", "Type 2"),
        (r"F(t_n,u_n)", r"F(t_n,u_n)", "explicit", "internally", "one", "Explicit Euler"),
        (r"\dfrac{u_{n+1}-u_n}{h}", r"F(t_{n-1},u_{n-1})", "explicit", "externally", "two", "Type 3"),
        (r"\dfrac{u_{n+1}-u_n}{h}", r"F(t_n,u_n)", "explicit", "internally", "one", "Type 4"),
        (r"F(t_{n+1},u_{n+1})", r"F(t_n,u_n)", "implicit", "internally", "one", "Type 5"),
        (r"F(t_{n+1},u_{n+1})", r"\dfrac{u_{n+1}-u_n}{h}", "implicit", "internally", "one", "Type 6"),
        (r"F(t_{n+1},u_{n+1})", r"F(t_{n+1},u_{n+1})", "implicit", "internally", "one", "Implicit Euler"),
    )
    plain = "alpha_n\tbeta_n\tFormulation\tu_1 assignment\tStep\tName\n"
    plain += "\n".join("\t".join(row) for row in rows)
    latex = [
        r"\begin{table}[!tbh]",
        r"\caption{Choices of $\alpha_n$ and $\beta_n$ in the specular Euler formula.}",
        r"\label{tbl:choices_of_alpha_m_and_beta_m}",
        r"\centering",
        r"\footnotesize\renewcommand{\arraystretch}{2}",
        r"\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{llllll}",
        r"\hline",
        r"$\alpha_n$ & $\beta_n$ & Formulation & $u_1$ assignment & Step & Name \\",
        r"\hline",
    ]
    for alpha, beta, formulation, assignment, step, name in rows:
        latex.append(f"${alpha}$ & ${beta}$ & {formulation} & {assignment} & {step} & {name}" + r" \\")
    latex.extend((r"\hline", r"\end{tabular}", r"\end{table}"))
    save_table(Path(__file__).resolve().parent / "tables", "method_choices", plain, "\n".join(latex))


if __name__ == "__main__":
    main()

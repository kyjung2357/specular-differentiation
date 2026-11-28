"""Generate all seven numerical figures and all four manuscript tables."""

import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    directory = Path(__file__).resolve().parent
    environment = os.environ.copy()
    environment["MPLBACKEND"] = "Agg"
    # Import this checkout even when another specular release is installed.
    environment["PYTHONPATH"] = str(directory.parent.parent) + os.pathsep + environment.get("PYTHONPATH", "")
    for script in (
        "method_choices.py",
        "ellipse_exactness.py",
        "inverse_equation_small_scale.py",
        "pendulum_fourth_order.py",
        "quadratic_decay_defect_cancellation.py",
        "quadratic_decay_convergence.py",
        "tanh_fallback.py",
        "autonomous_large_scale.py",
    ):
        print(f"\nGenerating {script} ...", flush=True)
        subprocess.run([sys.executable, str(directory / script)], env=environment, check=True)
    print(f"\nFigures: {directory / 'figures'}\nTables: {directory / 'tables'}")


if __name__ == "__main__":
    main()

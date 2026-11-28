"""Result model shared by the scalar ODE methods."""

from dataclasses import dataclass

from ..backends.numpy._types import Vector


@dataclass(frozen=True, slots=True)
class ODEResult:
    """Values produced by a scalar specular ODE method.

    ``t`` and ``u`` contain the initial value and every accepted step, while
    ``sigma`` contains the scale associated with each represented interval.
    ``number_of_field_evaluations`` counts calls to ``F([t, u])`` made by the
    solver.
    """

    t: Vector
    u: Vector
    sigma: Vector
    number_of_field_evaluations: int


__all__ = ["ODEResult"]

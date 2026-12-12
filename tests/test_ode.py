"""Tests for the scalar specular ODE methods."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import fields

import numpy as np
import pytest

import specular
from specular.ode import (
    ODEResult,
    ellipse_scheme,
    euler_scheme_1,
    euler_scheme_2,
    euler_scheme_5,
)
from specular.ode import solver as ode_solver
from specular.ode._ellipse import (
    _SE2,
    _SE4,
    _SE3,
)
from specular.ode._field import (
    _flow_endpoint,
    _numeric_derivatives_of_F,
)


def test_ode_api_is_available_from_the_top_level_package() -> None:
    assert specular.ODEResult is ODEResult
    assert specular.ellipse_scheme is ellipse_scheme
    assert specular.euler_scheme_1 is euler_scheme_1
    assert specular.euler_scheme_2 is euler_scheme_2
    assert specular.euler_scheme_5 is euler_scheme_5
    assert ode_solver.ellipse_scheme is ellipse_scheme
    assert ode_solver.euler_scheme_1 is euler_scheme_1
    assert ode_solver.euler_scheme_2 is euler_scheme_2
    assert ode_solver.euler_scheme_5 is euler_scheme_5
    assert "euler_scheme_1" in specular.__all__
    assert "euler_scheme_2" in specular.__all__
    assert "euler_scheme_5" in specular.__all__
    assert "ellipse_scheme_3rd_order" not in specular.__all__
    assert "ellipse_scheme_4th_order" not in specular.__all__
    assert not hasattr(specular, "ellipse_scheme_3rd_order")
    assert not hasattr(specular, "ellipse_scheme_4th_order")
    assert not hasattr(sys.modules["specular.ode"], "ellipse_scheme_3rd_order")
    assert not hasattr(sys.modules["specular.ode"], "ellipse_scheme_4th_order")
    assert [field.name for field in fields(ODEResult)] == [
        "t",
        "u",
        "sigma",
        "number_of_field_evaluations",
    ]


def test_importing_specular_does_not_import_heavy_example_dependencies() -> None:
    code = (
        "import sys; import specular; "
        "assert 'specular.ode' not in sys.modules; "
        "assert specular.euler_scheme_1.__name__ == 'euler_scheme_1'; "
        "assert specular.euler_scheme_2.__name__ == 'euler_scheme_2'; "
        "assert specular.euler_scheme_5.__name__ == 'euler_scheme_5'; "
        "assert specular.ellipse_scheme.__name__ == 'ellipse_scheme'; "
        "assert 'specular.ode' in sys.modules; "
        "assert 'jax' not in sys.modules; "
        "assert 'jaxlib' not in sys.modules; "
        "assert 'numba' not in sys.modules; "
        "assert 'scipy' not in sys.modules; "
        "assert 'pandas' not in sys.modules; "
        "assert 'matplotlib' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )


def test_constant_equation_is_exact_and_result_has_minimal_shapes() -> None:
    calls = 0

    def F(point: np.ndarray) -> float:
        t, u = point
        nonlocal calls
        calls += 1
        return 2.5

    result = ellipse_scheme(
        F,
        1.0,
        2.5,
        -3.0,
        h=0.25,
        sigma_n=0.75,
    )
    expected_t = np.linspace(1.0, 2.5, 7)

    assert isinstance(result, ODEResult)
    assert result.t.shape == (7,)
    assert result.u.shape == (7,)
    assert result.sigma.shape == (6,)
    np.testing.assert_array_equal(result.t, expected_t)
    np.testing.assert_allclose(
        result.u,
        -3.0 + 2.5 * (expected_t - expected_t[0]),
        rtol=0.0,
        atol=2e-14,
    )
    np.testing.assert_array_equal(result.sigma, np.full(6, 0.75))
    assert result.number_of_field_evaluations == calls


def test_ellipse_scheme_avoids_intermediate_overflow_in_finite_update(
) -> None:
    result = ellipse_scheme(
        lambda point: 1e308,
        0.0,
        2.0,
        -1e308,
        h=2.0,
        sigma_n=1.0,
    )

    np.testing.assert_array_equal(result.u, [-1e308, 1e308])


def test_coupled_ellipse_scheme_avoids_intermediate_overflow(
) -> None:
    result = ellipse_scheme(
        lambda point: 1e308,
        0.0,
        2.0,
        -1e308,
        h=2.0,
        fourth_order=True,
        derivatives_of_F=lambda point: np.array([0.0, 0.0]),
    )

    np.testing.assert_array_equal(result.u, [-1e308, 1e308])
    np.testing.assert_array_equal(result.sigma, [1.0])


@pytest.mark.parametrize("mode", ["fourth_order", "auto"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_coupled_iteration_does_not_rescue_a_noncontractive_step(
    mode: str, sign: float,
) -> None:
    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(
            lambda point: -point[1], 0.0, 2.0, sign, h=2.0,
            derivatives_of_F=lambda point: np.array([point[1], -point[1]]),
            atol=1e-13, max_iter=1, **{mode: True},
        )


def test_coupled_iteration_limit_is_not_extended_by_a_root_scan() -> None:
    u_0 = 6.0
    h = (64.0 / 45.0) * math.sqrt(u_0)
    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(
            lambda point: math.sqrt(point[1]), 0.0, h, u_0, h=h,
            fourth_order=True,
            derivatives_of_F=lambda point: np.array([0.5, 0.0]),
            max_iter=1, atol=1e-13,
        )


def test_coupled_iteration_limit_does_not_probe_a_wide_bracket() -> None:
    scale = 0.6
    coefficient = 128.0 / 441.0
    calls = []

    def field(point: np.ndarray) -> float:
        t, u = point
        calls.append((t, u))
        return -scale * math.sqrt(1.0 + coefficient * (1.0 - u / scale))

    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(
            field, 0.0, 2.0, scale, h=2.0, fourth_order=True,
            derivatives_of_F=lambda point: np.array([-0.5 * coefficient * scale, 0.0]),
            max_iter=1, atol=1e-13,
        )
    assert [t for t, _ in calls].count(2.0) == 1


@pytest.mark.parametrize("mode", ["third_order", "fourth_order", "auto"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_automatic_derivatives_support_constant_fields(
    mode: str, sign: float
) -> None:
    field_value = sign * 1000.0
    result = ellipse_scheme(
        lambda point: field_value,
        0.0,
        0.001,
        0.0,
        h=0.001,
        **{mode: True},
    )

    np.testing.assert_array_equal(result.u, [0.0, 0.001 * field_value])
    np.testing.assert_array_equal(result.sigma, [1.0])


def test_numeric_flow_is_exact_for_a_constant_field() -> None:
    endpoint = _flow_endpoint(
        lambda point: 3.0, 0.0, -2.0, 2.0, 3.0, step=0,
    )
    assert endpoint == 4.0


@pytest.mark.parametrize("tiny", [1e-300, 1e-310, np.nextafter(0.0, 1.0)])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_type_2_backward_slope_handles_widely_separated_state_magnitudes(
    tiny: float, sign: float
) -> None:
    result = euler_scheme_2(
        lambda point: sign,
        0.0,
        2.0,
        sign * tiny,
        sign,
        h=1.0,
    )

    np.testing.assert_array_equal(result.u, [sign * tiny, sign, 2.0 * sign])


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_automatic_modes_count_every_internal_field_evaluation(
    mode: str,
) -> None:
    calls = 0

    def F(point: np.ndarray) -> float:
        t, u = point
        nonlocal calls
        calls += 1
        return -u

    result = ellipse_scheme(
        F,
        0.0,
        0.1,
        1.0,
        h=0.1,
        atol=1e-13,
        rtol=0.0,
        **{mode: True},
    )

    assert result.number_of_field_evaluations == calls


def test_divisible_uniform_mesh_reaches_both_endpoints_exactly() -> None:
    result = ellipse_scheme(
        lambda point: 0.0,
        -0.75,
        1.25,
        4.0,
        h=0.25,
        sigma_n=1.0,
    )

    assert result.t[0] == -0.75
    assert result.t[-1] == 1.25
    np.testing.assert_allclose(np.diff(result.t), 0.25, rtol=0.0, atol=0.0)


def test_uniform_mesh_across_zero_uses_the_prescribed_step() -> None:
    result = ellipse_scheme(lambda point: 0.0, -3.0, 5.0, 0.0,
                            h=2.0, sigma_n=1.0)
    np.testing.assert_array_equal(result.t, [-3.0, -1.0, 1.0, 3.0, 5.0])
    np.testing.assert_array_equal(result.u, np.zeros(5))


def test_solver_uses_prescribed_h_despite_time_rounding() -> None:
    calls = []

    def sigma_n(n, t_n, u_n, h):
        calls.append((n, t_n, u_n, h))
        return h

    t_0 = 1e16
    result = ellipse_scheme(lambda point: 1.0, t_0, t_0 + 10.0, 7.0,
                            h=3.0, sigma_n=sigma_n)
    np.testing.assert_array_equal(result.t, t_0 + 3.0 * np.arange(4))
    np.testing.assert_array_equal(result.u, [7.0, 10.0, 13.0, 16.0])
    np.testing.assert_array_equal(result.sigma, [3.0, 3.0, 3.0])
    assert [entry[3] for entry in calls] == [3.0, 3.0, 3.0]


def _reference_unscaled_C(alpha: float, beta: float) -> float:
    """Evaluate the defining unscaled specular mean on moderate data."""

    slope_sum = alpha + beta
    if slope_sum == 0.0:
        return 0.0
    w = (alpha * beta - 1.0) / slope_sum
    return w + math.copysign(math.sqrt(1.0 + w * w), slope_sum)


@pytest.mark.parametrize(
    ("method", "uses_field_history"),
    [(euler_scheme_1, True), (euler_scheme_2, False)],
)
def test_two_step_euler_methods_follow_their_defining_recurrence(
    method,
    uses_field_history: bool,
) -> None:
    def F(point: np.ndarray) -> float:
        t, u = point
        return 1.0 + t + 0.2 * u

    result = method(F, 0.0, 1.5, 0.5, 0.9, h=0.5)
    expected = np.empty(4)
    expected[:2] = [0.5, 0.9]

    for step in range(1, 3):
        current = F(np.array([float(result.t[step]), float(expected[step])], dtype=np.float64))
        if uses_field_history:
            second_slope = F(
                np.array([float(result.t[step - 1]), float(expected[step - 1])], dtype=np.float64),
            )
        else:
            second_slope = (
                float(expected[step]) - float(expected[step - 1])
            ) / float(result.t[step] - result.t[step - 1])
        expected[step + 1] = expected[step] + (
            float(result.t[step + 1] - result.t[step])
            * _reference_unscaled_C(current, second_slope)
        )

    np.testing.assert_allclose(
        result.u,
        expected,
        rtol=2e-15,
        atol=2e-15,
    )
    np.testing.assert_array_equal(result.sigma, np.ones(3))


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_two_step_euler_methods_are_exact_for_a_constant_field(
    method,
) -> None:
    t_0 = -0.5
    T = 1.5
    n_steps = 8
    u_0 = -3.0
    slope = 2.5
    h = (T - t_0) / n_steps

    result = method(
        lambda point: slope,
        t_0,
        T,
        u_0,
        u_0 + h * slope,
        h=(T - t_0) / n_steps,
    )

    np.testing.assert_allclose(
        result.u,
        u_0 + slope * (result.t - t_0),
        rtol=0.0,
        atol=2e-15,
    )
    np.testing.assert_array_equal(result.sigma, np.ones(n_steps))


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_two_step_euler_methods_require_an_external_u_1(method) -> None:
    with pytest.raises(TypeError, match="u_1"):
        method(  # type: ignore[call-arg]
            lambda point: 0.0,
            0.0,
            1.0,
            0.0,
            h=1.0,
        )


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_one_interval_two_step_call_returns_the_starter_without_F(
    method,
) -> None:
    calls = 0

    def F(point: np.ndarray) -> float:
        t, u = point
        nonlocal calls
        calls += 1
        raise AssertionError("F must not be evaluated for a single interval")

    result = method(F, 2.0, 5.0, -1.0, 7.0, h=3.0)

    assert calls == 0
    np.testing.assert_array_equal(result.t, [2.0, 5.0])
    np.testing.assert_array_equal(result.u, [-1.0, 7.0])
    np.testing.assert_array_equal(result.sigma, [1.0])
    assert result.number_of_field_evaluations == 0


@pytest.mark.parametrize(
    ("method", "expected_indices"),
    [
        (euler_scheme_1, [0, 1, 2, 3]),
        (euler_scheme_2, [1, 2, 3]),
    ],
)
def test_two_step_euler_field_evaluation_counts_and_nodes(
    method,
    expected_indices: list[int],
) -> None:
    calls: list[tuple[float, float]] = []

    def F(point: np.ndarray) -> float:
        t, u = point
        calls.append((t, u))
        return 0.25

    result = method(F, 0.0, 1.0, 2.0, 2.0625, h=0.25)

    assert len(calls) == len(expected_indices)
    assert result.number_of_field_evaluations == len(calls)
    np.testing.assert_array_equal(
        [call[0] for call in calls],
        result.t[expected_indices],
    )
    np.testing.assert_array_equal(
        [call[1] for call in calls],
        result.u[expected_indices],
    )


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_two_step_euler_methods_have_generic_first_order_convergence(
    method,
) -> None:
    errors = []
    for n_steps in (20, 40, 80):
        h = 1.0 / n_steps
        result = method(
            lambda point: -point[1],
            0.0,
            1.0,
            1.0,
            math.exp(-h),
            h=1.0 / n_steps,
        )
        errors.append(abs(result.u[-1] - math.exp(-1.0)))

    assert errors[0] > errors[1] > errors[2] > 0.0
    observed_orders = [
        math.log2(errors[index] / errors[index + 1]) for index in (0, 1)
    ]
    assert min(observed_orders) > 0.97


def test_euler_scheme_5_is_the_unit_scale_ellipse_scheme() -> None:
    def F(point: np.ndarray) -> float:
        t, u = point
        return 1.0 - 0.5 * u + 0.1 * math.sin(t)

    kwargs = {
        "h": 1.0 / 16,
        "atol": 1e-13,
        "rtol": 0.0,
        "max_iter": 200,
    }
    actual = euler_scheme_5(F, 0.0, 1.0, -1.0, **kwargs)
    expected = ellipse_scheme(F, 0.0, 1.0, -1.0, sigma_n=1.0, **kwargs)

    np.testing.assert_array_equal(actual.t, expected.t)
    np.testing.assert_array_equal(actual.u, expected.u)
    np.testing.assert_array_equal(actual.sigma, expected.sigma)
    np.testing.assert_array_equal(actual.sigma, np.ones(16))
    assert (
        actual.number_of_field_evaluations
        == expected.number_of_field_evaluations
    )


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_two_step_euler_methods_use_the_prescribed_grid(method) -> None:
    result = method(lambda point: 0.0, -3.0, 5.0, 3.0, 3.0, h=4.0)
    np.testing.assert_array_equal(result.t, [-3.0, 1.0, 5.0])
    np.testing.assert_array_equal(result.u, [3.0, 3.0, 3.0])
    np.testing.assert_array_equal(result.sigma, [1.0, 1.0])


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_two_step_euler_methods_reject_nonfinite_field_values(
    method,
) -> None:
    with pytest.raises(ValueError, match=r"F\(.*must be finite"):
        method(
            lambda point: math.nan,
            0.0,
            1.0,
            0.0,
            0.0,
            h=0.5,
        )


@pytest.mark.parametrize(
    ("method", "u_0", "u_1"),
    [
        (euler_scheme_1, np.finfo(np.float64).max, np.finfo(np.float64).max),
        (euler_scheme_2, 0.0, np.finfo(np.float64).max),
    ],
)
def test_two_step_euler_methods_reject_a_nonfinite_advanced_state(
    method,
    u_0: float,
    u_1: float,
) -> None:
    with pytest.raises(OverflowError):
        method(
            lambda point: np.finfo(np.float64).max,
            0.0,
            2.0,
            u_0,
            u_1,
            h=1.0,
        )


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
@pytest.mark.parametrize("bad_u_1", [math.nan, math.inf, -math.inf])
def test_two_step_euler_methods_reject_nonfinite_u_1_before_F(
    method,
    bad_u_1: float,
) -> None:
    calls = 0

    def F(point: np.ndarray) -> float:
        t, u = point
        nonlocal calls
        calls += 1
        return 0.0

    with pytest.raises(ValueError, match="u_1"):
        method(F, 0.0, 1.0, 0.0, bad_u_1, h=0.5)

    assert calls == 0


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
@pytest.mark.parametrize("bad_h", [0.0, -1.0, math.nan, math.inf, 1.5])
def test_two_step_euler_methods_validate_h_before_F(method, bad_h) -> None:
    calls = []

    def F(point: np.ndarray):
        t, u = point
        calls.append((t, u))
        return 0.0

    with pytest.raises(ValueError, match="h"):
        method(F, 0.0, 1.0, 0.0, 0.0, h=bad_h)
    assert calls == []


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
@pytest.mark.parametrize(
    ("t_0", "T"),
    [(0.0, 0.0), (1.0, 0.0), (0.0, math.inf), (math.nan, 1.0)],
)
def test_two_step_euler_methods_validate_the_time_interval_before_F(
    method,
    t_0: float,
    T: float,
) -> None:
    calls = 0

    def F(point: np.ndarray) -> float:
        t, u = point
        nonlocal calls
        calls += 1
        return 0.0

    with pytest.raises((TypeError, ValueError)):
        method(F, t_0, T, 0.0, 0.0, h=(T - t_0) / 2)

    assert calls == 0


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_two_step_euler_methods_reject_a_noncallable_field(method) -> None:
    with pytest.raises(TypeError, match="F"):
        method(1.0, 0.0, 1.0, 0.0, 0.0, h=0.5)


@pytest.mark.parametrize("method", [euler_scheme_1, euler_scheme_2])
def test_two_step_euler_methods_preserve_field_exceptions(method) -> None:
    class FieldError(Exception):
        pass

    def F(point: np.ndarray) -> float:
        t, u = point
        raise FieldError("field failed")

    with pytest.raises(FieldError, match="field failed"):
        method(F, 0.0, 1.0, 0.0, 0.0, h=0.5)


def test_affine_equation_matches_its_exact_solution() -> None:
    # u' = 1 - u/2, u(0) = -1 has u(t) = 2 - 3 exp(-t/2).
    result = ellipse_scheme(
        lambda point: 1.0 - 0.5 * point[1],
        0.0,
        1.0,
        -1.0,
        h=0.01,
        sigma_n=0.7,
        atol=1e-13,
        rtol=0.0,
        max_iter=100,
    )
    expected = 2.0 - 3.0 * np.exp(-0.5 * result.t)

    np.testing.assert_allclose(result.u, expected, rtol=0.0, atol=2e-5)


def test_sigma_n_callback_receives_step_index_state_and_step_size_once() -> None:
    calls: list[tuple[int, float, float, float]] = []

    def sigma_n(n: int, t_n: float, u_n: float, h_n: float) -> float:
        calls.append((n, t_n, u_n, h_n))
        return (n + 1) * h_n

    result = ellipse_scheme(
        lambda point: 3.0,
        2.0,
        3.0,
        -1.0,
        h=0.125,
        sigma_n=sigma_n,
    )

    assert len(calls) == 8
    assert [call[0] for call in calls] == list(range(8))
    np.testing.assert_allclose([call[1] for call in calls], result.t[:-1])
    np.testing.assert_allclose([call[2] for call in calls], result.u[:-1])
    np.testing.assert_array_equal([call[3] for call in calls], np.full(8, 0.125))
    np.testing.assert_allclose(result.sigma, 0.125 * np.arange(1.0, 9.0))


def test_mesh_dependent_scale_reproduces_fourth_order_inverse_ode_family(
) -> None:
    # For u' = 1/u and sigma_n = h, the manuscript proves order 2 + 2 = 4.
    errors = []
    for n_steps in (20, 40, 80):
        result = ellipse_scheme(
            lambda point: 1.0 / point[1],
            0.0,
            1.0,
            1.0,
            h=1.0 / n_steps,
            sigma_n=lambda n, t_n, u_n, h_n: h_n,
            atol=1e-14,
            rtol=0.0,
            max_iter=100,
        )
        errors.append(abs(result.u[-1] - math.sqrt(3.0)))

    assert errors[0] > errors[1] > errors[2] > 0.0
    observed_orders = [
        math.log2(errors[index] / errors[index + 1]) for index in (0, 1)
    ]
    assert min(observed_orders) > 3.7


def _decay_derivatives(point: np.ndarray) -> np.ndarray:
    """Return ``(L_F F, L_F^2 F)`` for ``F(t, u) = -u``."""

    u = float(point[1])
    return np.array([u, -u])


def _defect_for_decay(u: float, sigma: float) -> float:
    F_value = -u
    first_derivative = u
    second_derivative = -u
    return second_derivative - (
        3.0 * F_value * first_derivative**2
        / (sigma**2 + F_value**2)
    )


def test_third_order_selects_the_left_defect_cancelling_scale() -> None:
    received: list[tuple[np.ndarray, np.ndarray]] = []
    returned: list[tuple[np.ndarray, np.ndarray]] = []

    def derivatives_of_F(point: np.ndarray) -> np.ndarray:
        received.append((point, point.copy()))
        values = _decay_derivatives(point)
        values.setflags(write=False)
        returned.append((values, values.copy()))
        return values

    result = ellipse_scheme(
        lambda point: -point[1],
        0.0,
        0.4,
        1.0,
        h=0.1,
        third_order=True,
        derivatives_of_F=derivatives_of_F,
        atol=1e-13,
        rtol=0.0,
    )

    # Here Q = L_F F = u and R = L_F^2 F = -u, so the unique
    # defect-cancelling scale is sigma_n = sqrt(2) u_n.
    np.testing.assert_allclose(
        result.sigma,
        math.sqrt(2.0) * result.u[:-1],
        rtol=2e-13,
        atol=2e-13,
    )
    assert received
    assert returned
    for values, original in [*received, *returned]:
        np.testing.assert_array_equal(values, original)


def test_third_order_default_numerical_derivatives_select_expected_scale(
) -> None:
    result = ellipse_scheme(
        lambda point: -point[1],
        0.0,
        0.2,
        1.0,
        h=0.1,
        third_order=True,
        atol=1e-13,
        rtol=0.0,
    )

    np.testing.assert_allclose(
        result.sigma,
        math.sqrt(2.0) * result.u[:-1],
        rtol=2e-5,
        atol=2e-5,
    )


def test_numerical_field_derivatives_recover_a_quadratic_field() -> None:
    Q, R = _numeric_derivatives_of_F(
        lambda point: 1.0 + point[0] * point[0], 0.0, 0.0, 1.0, 0.01, step=0,
    )
    assert Q == pytest.approx(0.0, abs=1e-12)
    assert R == pytest.approx(2.0, abs=1e-10)


@pytest.mark.parametrize(
    ("mode", "expected_scale_ratio"),
    [
        ("third_order", math.sqrt(2.0)),
        ("fourth_order", 1.3497316999446598),
    ],
)
@pytest.mark.parametrize("amplitude", [1e-60, 1e-54, 1e-4, 1.0, 1e4, 1e55])
def test_automatic_scale_selection_on_representative_amplitudes(
    mode: str,
    expected_scale_ratio: float,
    amplitude: float,
) -> None:
    result = ellipse_scheme(
        lambda point: -point[1],
        0.0,
        0.1,
        amplitude,
        h=0.1,
        derivatives_of_F=_decay_derivatives,
        atol=amplitude * 1e-13,
        rtol=0.0,
        max_iter=200,
        **{mode: True},
    )

    assert result.sigma[0] / amplitude == pytest.approx(
        expected_scale_ratio,
        rel=2e-13,
    )
    assert result.u[-1] / amplitude == pytest.approx(
        0.9048325141612076
        if mode == "third_order"
        else 0.904837117132141,
        rel=2e-13,
    )


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_fourth_order_equal_endpoints_recover_the_left_scale(sign) -> None:
    quantities = (4.0 * sign, 3.0, 2.0 * sign)
    phi = _SE4(
        lambda point: quantities[0], step=0, t_next=0.1, u_n=0.0, h_n=0.1,
        left=quantities, derivatives_of_F=lambda point: np.array(quantities[1:]),
        derivative_step=None, domain=None,
    )
    assert phi(0.0)[1] == pytest.approx(math.sqrt(38.0))


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_fourth_order_scale_uses_the_guarded_e5b_root(sign: float) -> None:
    left = (sign, 1.0, sign)
    right = (2.0 * sign, 2.0, 2.0 * sign)
    # Both endpoint inequalities hold and z^2 - 4z - 8 = 0.
    phi = _SE4(
        lambda point: right[0], step=0, t_next=0.1, u_n=0.0, h_n=0.1,
        left=left, derivatives_of_F=lambda point: np.array(right[1:]),
        derivative_step=None, domain=None,
    )
    assert phi(0.0)[1] == pytest.approx(math.sqrt(2.0 + 2.0 * math.sqrt(3.0)))


@pytest.mark.parametrize("mode", ["fourth_order", "auto"])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_se4_recovers_small_positive_root_after_cancellation(mode, sign) -> None:
    def field(point):
        x = 1.0 - point[0] + 1e-5
        return sign * x**2 / (1.0 + 4.0 * x)

    def derivatives(point):
        x = 1.0 - point[0] + 1e-5
        den = 1.0 + 4.0 * x
        return sign * np.array([-x * (2.0 + 4.0 * x) / den**2, 2.0 / den**3])

    result = ellipse_scheme(
        field, 0.0, 1.0, 0.0, h=1.0, derivatives_of_F=derivatives, **{mode: True},
    )
    # Both guards hold, but sqrt(D) rounds to |B| in binary64.
    assert result.sigma[0] == pytest.approx(3.068740842105046e-10, rel=2e-13, abs=0.0)



@pytest.mark.parametrize(
    ("case", "left", "right"),
    [
        ("E1", (1.0, 1.0, 0.0), (-1.0, 1.0, 0.0)),
        ("E2", (1.0, 1.0, 0.0), (-2.0, 1.0, 0.0)),
        ("E3a", (1.0, 1.0, 0.0), (-4.0, 2.0, 0.0)),
        ("E3b", (1.0, 1.0, 0.0), (2.0, 1.0, 0.0)),
        ("E4", (-4.0, 2.0, 0.0), (1.0, 1.0, -1.0)),
        ("E5c", (-4.0, 3.0, 0.0), (1.0, 1.0, -5.0)),
        ("E6a", (1.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        ("E6b(i)", (-4.0, 0.0, 0.0), (-4.0, 2.0, -3.0)),
        ("E6b(ii)", (0.0, 0.0, 3.0), (1.0, 1.0, 0.0)),
        (
            "E6c (interior)",
            (-4.0, 1.0, 0.0),
            (1.0, 1.0, -20.0),
        ),
        (
            "E6c (zero boundary)",
            (1.0, 1.0, 10.0),
            (1.0, 1.0, 0.0),
        ),
        (
            "E6c (infinite boundary)",
            (-4.0, 0.0, 0.0),
            (-4.0, 1.0, 1.0),
        ),
    ],
)
def test_fourth_order_scale_uses_one_outside_the_guarded_branch(
    case: str,
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> None:
    phi = _SE4(
        lambda point: right[0], step=0, t_next=0.1, u_n=0.0, h_n=0.1,
        left=left, derivatives_of_F=lambda point: np.array(right[1:]),
        derivative_step=None, domain=None,
    )
    assert phi(0.0)[1] == 1.0, case


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_third_order_scale_matches_the_manuscript_formula(sign) -> None:
    # beta=+/-4, a=+/-2, p=9 gives sigma^2=3 beta p/a-beta^2=38.
    phi = _SE3(
        lambda point: 4.0 * sign, step=0, t_next=0.1, u_n=0.0, h_n=0.1,
        left=(4.0 * sign, 3.0, 2.0 * sign), domain=None,
    )
    assert phi(0.0)[1] == pytest.approx(math.sqrt(38.0))


def test_fourth_order_balances_the_two_endpoint_defects() -> None:
    result = ellipse_scheme(
        lambda point: -point[1],
        0.0,
        0.4,
        1.0,
        h=0.1,
        fourth_order=True,
        derivatives_of_F=_decay_derivatives,
        atol=1e-13,
        rtol=0.0,
    )

    for u_n, u_next, sigma in zip(
        result.u[:-1],
        result.u[1:],
        result.sigma,
        strict=True,
    ):
        defect_sum = _defect_for_decay(float(u_n), float(sigma))
        defect_sum += _defect_for_decay(float(u_next), float(sigma))
        assert defect_sum == pytest.approx(0.0, rel=0.0, abs=5e-11)


def test_fourth_order_default_numerical_derivatives_balance_defects() -> None:
    result = ellipse_scheme(
        lambda point: -point[1],
        0.0,
        0.1,
        1.0,
        h=0.1,
        fourth_order=True,
        atol=1e-13,
        rtol=0.0,
    )

    defect_sum = _defect_for_decay(float(result.u[0]), result.sigma[0])
    defect_sum += _defect_for_decay(float(result.u[1]), result.sigma[0])
    assert defect_sum == pytest.approx(0.0, rel=0.0, abs=2e-5)


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_automatic_modes_use_one_for_an_all_scale_cancelling_case(
    mode: str,
) -> None:
    result = ellipse_scheme(
        lambda point: 2.0,
        0.0,
        0.3,
        -1.0,
        h=0.09999999999999999,
        **{mode: True},
    )

    np.testing.assert_allclose(result.u, -1.0 + 2.0 * result.t)
    np.testing.assert_array_equal(result.sigma, np.ones(3))


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_default_derivative_radius_is_not_limited_by_a_tiny_ode_step(
    mode: str,
) -> None:
    result = ellipse_scheme(
        lambda point: -point[1],
        0.0,
        1e-8,
        1.0,
        h=1e-08,
        **{mode: True},
    )

    assert result.sigma[0] == pytest.approx(math.sqrt(2.0), rel=2e-5)
    assert result.u[1] == pytest.approx(math.exp(-1e-8), rel=0.0, abs=2e-16)


@pytest.mark.parametrize(
    ("mode", "minimum_order"),
    [("third_order", 2.9), ("fourth_order", 3.9)],
)
def test_default_derivative_radius_is_time_translation_invariant(
    mode: str,
    minimum_order: float,
) -> None:
    shift = 1000.0

    def F(point: np.ndarray) -> float:
        t, u = point
        local_t = t - shift
        return 3.0 - math.sin(local_t) - math.cos(local_t)

    exact = -2.0 + 0.3 + math.cos(0.1) - math.sin(0.1)
    errors = []
    for n_steps in (5, 10, 20):
        result = ellipse_scheme(
            F,
            shift,
            shift + 0.1,
            -1.0,
            h=(shift + 0.1 - shift) / n_steps,
            atol=1e-14,
            rtol=0.0,
            max_iter=200,
            **{mode: True},
        )
        errors.append(abs(result.u[-1] - exact))

    observed_orders = [
        math.log2(errors[index] / errors[index + 1]) for index in (0, 1)
    ]
    assert min(observed_orders) > minimum_order


def test_fourth_order_rechecks_scale_after_the_euler_trial_falls_back(
) -> None:
    result = ellipse_scheme(
        lambda point: -point[1],
        0.0,
        1.0,
        1.0,
        h=1.0,
        fourth_order=True,
        derivatives_of_F=_decay_derivatives,
        atol=1e-13,
        rtol=0.0,
        max_iter=200,
    )

    assert result.u[1] == pytest.approx(0.357783068978, abs=2e-12)
    assert result.sigma[0] == pytest.approx(1.17029793038, abs=2e-12)
    defect_sum = _defect_for_decay(float(result.u[0]), result.sigma[0])
    defect_sum += _defect_for_decay(float(result.u[1]), result.sigma[0])
    assert defect_sum == pytest.approx(0.0, abs=2e-12)


@pytest.mark.parametrize(
    ("mode", "minimum_order"),
    [("third_order", 2.9), ("fourth_order", 3.9)],
)
def test_default_numerical_derivatives_recover_the_requested_order(
    mode: str,
    minimum_order: float,
) -> None:
    errors = []
    for n_steps in (10, 20, 40):
        result = ellipse_scheme(
            lambda point: -point[1],
            0.0,
            1.0,
            1.0,
            h=1.0 / n_steps,
            atol=1e-14,
            rtol=0.0,
            max_iter=200,
            **{mode: True},
        )
        errors.append(abs(result.u[-1] - math.exp(-1.0)))

    assert errors[0] > errors[1] > errors[2] > 0.0
    observed_orders = [
        math.log2(errors[index] / errors[index + 1]) for index in (0, 1)
    ]
    assert min(observed_orders) > minimum_order


def test_third_order_uses_one_when_no_positive_cancelling_scale_exists() -> None:
    def F(point: np.ndarray) -> float:
        t, u = point
        return u**0.25

    def derivatives_of_F(point: np.ndarray) -> np.ndarray:
        u = float(point[1])
        return np.array([0.25 * u**-0.5, -0.125 * u**-1.25])

    actual = ellipse_scheme(
        F, 0.0, 0.1, 1.0, h=0.1, third_order=True,
        derivatives_of_F=derivatives_of_F,
    )
    expected = ellipse_scheme(F, 0.0, 0.1, 1.0, h=0.1, sigma_n=1.0)
    np.testing.assert_array_equal(actual.u, expected.u)
    np.testing.assert_array_equal(actual.sigma, [1.0])


def test_fourth_order_e6c_infinite_boundary_matches_unit_scale_method(
) -> None:
    def F(point: np.ndarray) -> float:
        t, u = point
        return u**0.25

    def derivatives_of_F(point: np.ndarray) -> np.ndarray:
        u = float(point[1])
        return np.array([0.25 * u**-0.5, -0.125 * u**-1.25])

    result = ellipse_scheme(
        F,
        0.0,
        0.1,
        1.0,
        h=0.1,
        fourth_order=True,
        derivatives_of_F=derivatives_of_F,
        atol=1e-13,
        rtol=0.0,
    )
    unit_scale = ellipse_scheme(
        F,
        0.0,
        0.1,
        1.0,
        h=0.1,
        sigma_n=1.0,
        atol=1e-13,
        rtol=0.0,
    )

    np.testing.assert_array_equal(result.sigma, [1.0])
    np.testing.assert_allclose(
        result.u,
        unit_scale.u,
        rtol=5e-15,
        atol=5e-16,
    )


def test_fourth_order_e3a_matches_the_unit_scale_method() -> None:
    # Endpoint data are (F, L_F F, L_F^2 F) = (1, 1, -39) and
    # (-4, 2, 39), which is case E3a and therefore falls back to unit scale.
    def F(point: np.ndarray) -> float:
        t, u = point
        del u
        return 1.0 + t - 19.5 * t**2 + 14.0 * t**3 - 0.5 * t**4

    def derivatives_of_F(point: np.ndarray) -> np.ndarray:
        t = float(point[0])
        first = 1.0 - 39.0 * t + 42.0 * t**2 - 2.0 * t**3
        second = -39.0 + 84.0 * t - 6.0 * t**2
        return np.array([first, second])

    result = ellipse_scheme(
        F,
        0.0,
        1.0,
        0.0,
        h=1.0,
        fourth_order=True,
        derivatives_of_F=derivatives_of_F,
    )
    unit_scale = ellipse_scheme(
        F,
        0.0,
        1.0,
        0.0,
        h=1.0,
        sigma_n=1.0,
    )

    np.testing.assert_array_equal(result.sigma, [1.0])
    np.testing.assert_allclose(
        result.u,
        unit_scale.u,
        rtol=5e-15,
        atol=5e-16,
    )


def test_fourth_order_e4_matches_the_unit_scale_method() -> None:
    # This quintic has endpoint data F=(1, -2), L_F F=(1, 1), and
    # L_F^2 F=(-0.05, -0.05).  The resulting scale equation has two
    # distinct positive roots, so E4 falls back to unit scale.
    def F(point: np.ndarray) -> float:
        t, u = point
        return (
            1.0
            + t
            - 0.025 * t**2
            - 39.95 * t**3
            + 59.975 * t**4
            - 24.0 * t**5
        )

    def derivatives_of_F(point: np.ndarray) -> np.ndarray:
        t = float(point[0])
        first = (
            1.0
            - 0.05 * t
            - 119.85 * t**2
            + 239.9 * t**3
            - 120.0 * t**4
        )
        second = -0.05 - 239.7 * t + 719.7 * t**2 - 480.0 * t**3
        return np.array([first, second])

    result = ellipse_scheme(
        F,
        0.0,
        1.0,
        0.0,
        h=1.0,
        fourth_order=True,
        derivatives_of_F=derivatives_of_F,
    )
    unit_scale = ellipse_scheme(
        F,
        0.0,
        1.0,
        0.0,
        h=1.0,
        sigma_n=1.0,
    )

    np.testing.assert_array_equal(result.sigma, [1.0])
    np.testing.assert_allclose(
        result.u,
        unit_scale.u,
        rtol=5e-15,
        atol=5e-16,
    )


@pytest.mark.parametrize(
    ("first_mode", "second_mode"),
    [
        ("third_order", "fourth_order"),
        ("auto", "third_order"),
        ("auto", "fourth_order"),
    ],
)
def test_automatic_modes_are_mutually_exclusive(
    first_mode: str,
    second_mode: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="mutually exclusive|cannot.*True|only one",
    ):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            1.0,
            1.0,
            h=1.0,
            **{first_mode: True, second_mode: True},
        )


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
@pytest.mark.parametrize("bad_value", [0, 1, 1.0, None, "true"])
def test_automatic_mode_flags_require_booleans(
    mode: str,
    bad_value,
) -> None:
    with pytest.raises(TypeError, match=mode):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            1.0,
            1.0,
            h=1.0,
            sigma_n=1.0,
            **{mode: bad_value},
        )


def test_base_mode_requires_sigma_n() -> None:
    with pytest.raises(ValueError, match="sigma_n"):
        ellipse_scheme(lambda point: -point[1], 0.0, 1.0, 1.0, h=1.0)


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_automatic_modes_reject_sigma_n(mode: str) -> None:
    with pytest.raises(ValueError, match="sigma_n"):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            1.0,
            1.0,
            h=1.0,
            sigma_n=1.0,
            **{mode: True},
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"derivatives_of_F": _decay_derivatives},
        {"derivative_step": 1e-4},
    ],
)
def test_base_mode_rejects_automatic_derivative_options(extra: dict) -> None:
    with pytest.raises(
        ValueError,
        match="automatic|third_order|fourth_order|auto",
    ):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            1.0,
            1.0,
            h=1.0,
            sigma_n=1.0,
            **extra,
        )


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_exact_and_numerical_derivative_options_cannot_be_combined(
    mode: str,
) -> None:
    with pytest.raises(
        ValueError,
        match="derivatives_of_F.*derivative_step|derivative_step.*derivatives_of_F",
    ):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            1.0,
            1.0,
            h=1.0,
            derivatives_of_F=_decay_derivatives,
            derivative_step=1e-4,
            **{mode: True},
        )


@pytest.mark.parametrize(
    "bad_values",
    [
        np.array(1.0),
        np.array([1.0]),
        np.array([[1.0, -1.0]]),
        np.array([1.0, -1.0, 2.0]),
    ],
)
@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_derivatives_of_F_requires_a_length_two_vector(
    mode: str,
    bad_values: np.ndarray,
) -> None:
    with pytest.raises((TypeError, ValueError), match="derivatives_of_F"):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            0.1,
            1.0,
            h=0.1,
            derivatives_of_F=lambda point: bad_values,
            **{mode: True},
        )


@pytest.mark.parametrize(
    "bad_values",
    [np.array([math.nan, -1.0]), np.array([1.0, math.inf])],
)
@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_derivatives_of_F_requires_finite_values(
    mode: str,
    bad_values: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="derivatives_of_F"):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            0.1,
            1.0,
            h=0.1,
            derivatives_of_F=lambda point: bad_values,
            **{mode: True},
        )


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_derivatives_of_F_must_be_callable(mode: str) -> None:
    with pytest.raises(TypeError, match="derivatives_of_F"):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            0.1,
            1.0,
            h=0.1,
            derivatives_of_F=1.0,  # type: ignore[arg-type]
            **{mode: True},
        )


@pytest.mark.parametrize(
    "bad_step",
    [0.0, -1.0, math.nan, math.inf],
)
@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_invalid_derivative_step_is_rejected(mode: str, bad_step) -> None:
    with pytest.raises((TypeError, ValueError), match="derivative_step"):
        ellipse_scheme(
            lambda point: -point[1],
            0.0,
            0.1,
            1.0,
            h=0.1,
            derivative_step=bad_step,
            **{mode: True},
        )


@pytest.mark.parametrize(
    "mode",
    ["third_order", "fourth_order", "auto"],
)
def test_unrepresentable_derivative_step_is_rejected_before_F(
    mode: str,
) -> None:
    calls = 0

    def F(point: np.ndarray) -> float:
        t, u = point
        nonlocal calls
        calls += 1
        return -u

    with pytest.raises(ValueError, match="derivative_step"):
        ellipse_scheme(
            F,
            1e16,
            1e16 + 4.0,
            1.0,
            h=(1e16 + 4.0 - 1e16),
            derivative_step=1e-8,
            **{mode: True},
        )

    assert calls == 0


@pytest.mark.parametrize("mode", ["fourth_order"])
def test_overflowing_full_derivative_radius_is_rejected_before_F(
    mode: str,
) -> None:
    calls = 0

    def F(point: np.ndarray) -> float:
        t, u = point
        nonlocal calls
        calls += 1
        return 0.0

    with pytest.raises(ValueError, match="derivative_step"):
        ellipse_scheme(
            F,
            1.6e308,
            1.7e308,
            0.0,
            h=9.999999999999996e+306,
            derivative_step=1e307,
            **{mode: True},
        )

    assert calls == 0


@pytest.mark.parametrize(
    "t_0, T",
    [
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, math.inf),
        (math.nan, 1.0),
    ],
)
def test_invalid_time_interval_is_rejected(t_0: float, T: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        ellipse_scheme(
            lambda point: 0.0,
            t_0,
            T,
            0.0,
            h=(T - t_0),
            sigma_n=1.0,
        )


@pytest.mark.parametrize("bad_h", [0.0, -1.0, math.nan, math.inf, 2.0])
def test_invalid_step_size_is_rejected(bad_h) -> None:
    with pytest.raises(ValueError, match="h"):
        ellipse_scheme(lambda point: 0.0, 0.0, 1.0, 0.0,
                       h=bad_h, sigma_n=1.0)


@pytest.mark.parametrize("bad_h", [1.0 + 0.0j, [0.1], None])
def test_step_size_propagates_native_float_errors(bad_h) -> None:
    with pytest.raises(TypeError):
        ellipse_scheme(lambda point: 0.0, 0.0, 1.0, 0.0,
                       h=bad_h, sigma_n=1.0)


@pytest.mark.parametrize("bad_sigma", [0.0, -1.0, math.nan, math.inf])
def test_invalid_scalar_scale_is_rejected(bad_sigma: float) -> None:
    with pytest.raises(ValueError, match="sigma"):
        ellipse_scheme(
            lambda point: 0.0,
            0.0,
            1.0,
            0.0,
            h=1.0,
            sigma_n=bad_sigma,
        )


@pytest.mark.parametrize("bad_sigma", [1.0 + 0.0j, [1.0]])
def test_invalid_scale_type_is_rejected(bad_sigma) -> None:
    with pytest.raises(TypeError):
        ellipse_scheme(
            lambda point: 0.0,
            0.0,
            1.0,
            0.0,
            h=1.0,
            sigma_n=bad_sigma,
        )


@pytest.mark.parametrize("bad_value", [0.0, -1.0, math.nan, math.inf])
def test_invalid_scale_callback_output_is_rejected(
    bad_value: float,
) -> None:
    with pytest.raises(ValueError, match="sigma"):
        ellipse_scheme(
            lambda point: 0.0,
            0.0,
            1.0,
            0.0,
            h=1.0,
            sigma_n=lambda n, t_n, u_n, h_n: bad_value,
        )


@pytest.mark.parametrize("bad_value", [1.0 + 0.0j, [1.0]])
def test_invalid_scale_callback_output_type_is_rejected(bad_value) -> None:
    with pytest.raises(TypeError):
        ellipse_scheme(
            lambda point: 0.0,
            0.0,
            1.0,
            0.0,
            h=1.0,
            sigma_n=lambda n, t_n, u_n, h_n: bad_value,
        )


@pytest.mark.parametrize(
    "keyword, bad_value",
    [
        ("atol", -1.0),
        ("atol", math.nan),
        ("rtol", -1.0),
        ("rtol", math.inf),
        ("max_iter", 0),
    ],
)
def test_invalid_iteration_controls_are_rejected(
    keyword: str,
    bad_value,
) -> None:
    kwargs = {
        "h": 1.0,
        "sigma_n": 1.0,
        keyword: bad_value,
    }
    with pytest.raises((TypeError, ValueError), match=keyword):
        ellipse_scheme(lambda point: 0.0, 0.0, 1.0, 0.0, **kwargs)


def test_absolute_tolerance_must_be_positive() -> None:
    with pytest.raises(ValueError, match="atol"):
        ellipse_scheme(
            lambda point: 0.0, 0.0, 1.0, 0.0,
            h=1.0, sigma_n=1.0, atol=0.0, rtol=0.0,
        )


@pytest.mark.parametrize("rtol", [1e-10, 1.0])
@pytest.mark.parametrize("method", [ellipse_scheme, euler_scheme_5])
def test_nonzero_relative_tolerance_is_rejected(method, rtol: float) -> None:
    options = {"sigma_n": 1.0} if method is ellipse_scheme else {}
    with pytest.raises(ValueError, match="rtol"):
        method(lambda point: 0.0, 0.0, 1.0, 0.0,
               h=1.0, rtol=rtol, **options)


@pytest.mark.parametrize("bad_u_0", [math.nan, math.inf, -math.inf])
def test_nonfinite_initial_value_is_rejected(bad_u_0: float) -> None:
    with pytest.raises(ValueError, match="u_0"):
        ellipse_scheme(
            lambda point: 0.0,
            0.0,
            1.0,
            bad_u_0,
            h=1.0,
            sigma_n=1.0,
        )


def test_noncallable_field_is_rejected_before_solving() -> None:
    with pytest.raises(TypeError, match="F"):
        ellipse_scheme(  # type: ignore[arg-type]
            1.0,
            0.0,
            1.0,
            0.0,
            h=1.0,
            sigma_n=1.0,
        )


def test_callback_errors_are_not_silently_replaced() -> None:
    class CallbackError(Exception):
        pass

    def sigma_n(n: int, t_n: float, u_n: float, h_n: float) -> float:
        raise CallbackError("user scale failed")

    with pytest.raises(CallbackError, match="user scale failed"):
        ellipse_scheme(
            lambda point: 0.0,
            0.0,
            1.0,
            0.0,
            h=1.0,
            sigma_n=sigma_n,
        )


def test_fixed_scale_reports_nonconvergence_without_root_rescue() -> None:
    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(
            lambda point: -2.0 * point[1], 0.0, 1.0, 1.0,
            h=1.0, sigma_n=1.0, atol=1e-13, max_iter=100,
        )


def test_fixed_scale_rejects_a_nonconvergent_discontinuous_map(
) -> None:
    def field(point: np.ndarray) -> float:
        t, u = point
        if t == 0.0:
            return 0.0
        return 1.0 if u <= 0.0 else -1.0

    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(
            field,
            0.0,
            1.0,
            0.0,
            h=1.0,
            sigma_n=1.0,
        )


def test_fixed_scale_preserves_trial_field_exceptions() -> None:
    class FieldError(Exception):
        pass

    def field(point: np.ndarray) -> float:
        t, u = point
        if t == 1.0 and u == -1.0:
            raise FieldError("trial sample failed")
        return -2.0 * u

    with pytest.raises(FieldError, match="trial sample failed"):
        ellipse_scheme(
            field,
            0.0,
            1.0,
            1.0,
            h=1.0,
            sigma_n=1.0,
            max_iter=1,
        )


def test_fixed_point_nonconvergence_reports_the_step() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"fixed-point iteration failed to converge at step 0",
    ):
        ellipse_scheme(
            lambda point: point[1],
            0.0,
            1.0,
            1.0,
            h=1.0,
            sigma_n=1.0,
            atol=1e-15,
            rtol=0.0,
            max_iter=1,
        )
def test_fixed_scale_stops_after_the_last_permitted_trial() -> None:
    calls = []

    def field(point: np.ndarray):
        t, u = point
        calls.append((t, u))
        if t == 0.0:
            return 0.0
        return (14.0 * u + 3.0) / 3.0

    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(field, 0.0, 1.0, 0.0,
                       h=1.0, sigma_n=1.0, max_iter=1)
    assert [(t, u) for t, u in calls if t == 1.0] == [(1.0, 0.0)]


def test_coupled_stops_after_the_last_permitted_trial() -> None:
    calls = []

    def field(point: np.ndarray) -> float:
        t, u = point
        calls.append((t, u))
        return math.sqrt(u)

    expected = (49.0 / 31.0) ** 2
    h = (expected - 1.0) / 1.25
    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(
            field, 0.0, h, 1.0, h=h, fourth_order=True,
            derivatives_of_F=lambda p: np.array([0.5, 0.0]), max_iter=1,
        )
    assert [(t, u) for t, u in calls if t == h] == [(h, 1.0 + h)]


@pytest.mark.parametrize(
    "quantities",
    [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 1.0, -1.0),
     (1.0, 1.0, 3.0), (1.0, 0.0, 1.0)],
)
def test_third_order_guard_includes_neither_boundary(quantities) -> None:
    phi = _SE3(
        lambda point: quantities[0], step=0, t_next=0.1, u_n=0.0, h_n=0.1,
        left=quantities, domain=None,
    )
    assert phi(0.0)[1] == 1.0


def test_third_order_does_not_carry_a_scale_into_a_degenerate_step() -> None:
    result = ellipse_scheme(
        lambda point: (point[0] - 1.0)**3, 0.0, 2.0, 0.0, h=1.0,
        third_order=True,
        derivatives_of_F=lambda p: np.array([3.0 * (p[0] - 1.0)**2,
                                             6.0 * (p[0] - 1.0)]),
    )
    assert result.sigma[0] == pytest.approx(math.sqrt(3.5))
    assert result.sigma[1] == 1.0


@pytest.mark.parametrize(
    "left, right, auto_scale",
    [
        ((1.0, 1.0, 0.0), (0.0, 0.0, 1.0), 1.0),  # old E5a
        ((1.0, 1.0, 0.0), (-2.0, 1.0, 1.0), 1.0),  # old E5b
        ((1.0, 1.0, 1.0), (1.0, 1.0, 0.0), math.sqrt(2.0)),
        ((1.0, 1.0, 1.0), (1.0, 1.0, 3.0), math.sqrt(2.0)),
        ((1.0, 1.0, 1.0), (-1.0, 1.0, -1.0), math.sqrt(2.0)),  # AC=0
        ((1.0, 1.0, 1.0), (-4.0, 2.0, -2.0), math.sqrt(2.0)),  # AC>0
    ],
)
def test_se4_and_auto_have_distinct_fallback_scales(left, right, auto_scale) -> None:
    for auto, expected in ((False, 1.0), (True, auto_scale)):
        phi = _SE4(
            lambda point: right[0], step=0, t_next=0.1, u_n=0.0, h_n=0.1,
            left=left, derivatives_of_F=lambda point: np.array(right[1:]),
            derivative_step=None, SE3_fallback=auto, domain=None,
        )
        assert phi(0.0)[1] == pytest.approx(expected)


@pytest.mark.parametrize("mode", ["fourth_order", "auto"])
def test_left_guard_failure_skips_right_derivatives(mode: str) -> None:
    points = []

    def derivatives(point):
        points.append(tuple(point))
        assert point[0] == 0.0
        return np.array([0.0, 0.0])

    result = ellipse_scheme(
        lambda point: 2.0, 0.0, 0.1, 0.0, h=0.1,
        derivatives_of_F=derivatives, **{mode: True},
    )
    assert points == [(0.0, 0.0)]
    np.testing.assert_array_equal(result.sigma, [1.0])


def _reference_decay_iteration(mode, h, tolerance):
    """Literal manuscript iteration, using the defining angular mean."""
    beta, a, p = -1.0, -1.0, 1.0
    v = 1.0 + h * beta
    trace = []
    for _ in range(200):
        sigma = math.sqrt(2.0) if mode in ("third_order", "auto") else 1.0
        if mode in ("fourth_order", "auto"):
            alpha, d, q = -v, -v, v * v
            if 0.0 < alpha * d < 3.0 * q:
                b, c, e, f = 3.0 * beta * p, beta * beta, 3.0 * alpha * q, alpha * alpha
                A = a + d
                C = A * c * f - b * f - e * c
                if A * C < 0.0:
                    B = A * (c + f) - b - e
                    D = B * B - 4.0 * A * C
                    sigma = math.sqrt((-B + math.copysign(math.sqrt(D), A)) / (2.0 * A))
        slope = sigma * math.tan((math.atan(-v / sigma) + math.atan(beta / sigma)) / 2.0)
        updated = 1.0 + h * slope
        trace.append((v, updated, sigma))
        if abs(updated - v) < tolerance:
            return updated, sigma, trace
        v = updated
    raise AssertionError("reference iteration did not converge")


@pytest.mark.parametrize("mode", ["fixed", "third_order", "fourth_order", "auto"])
@pytest.mark.parametrize("h, tolerance", [(0.1, 0.01), (1.0, 1e-10)])
def test_solver_matches_the_manuscript_iteration_and_last_scale(mode, h, tolerance) -> None:
    calls = []

    def field(point: np.ndarray):
        t, u = point
        if t == h:
            calls.append(u)
        return -u

    options = ({"sigma_n": 1.0} if mode == "fixed" else
               {mode: True, "derivatives_of_F": _decay_derivatives})
    actual = ellipse_scheme(field, 0.0, h, 1.0, h=h,
                            atol=tolerance, max_iter=200, **options)
    expected_u, expected_sigma, trace = _reference_decay_iteration(mode, h, tolerance)
    assert actual.u[-1] == pytest.approx(expected_u, abs=2e-14, rel=0.0)
    assert actual.sigma[0] == pytest.approx(expected_sigma, abs=2e-14, rel=0.0)
    assert len(calls) == len(trace)
    np.testing.assert_allclose(calls, [row[0] for row in trace], atol=2e-14, rtol=0.0)
    if h == 1.0 and mode in ("fourth_order", "auto"):
        assert trace[0][2] == (1.0 if mode == "fourth_order" else math.sqrt(2.0))
        assert trace[-1][2] != trace[0][2]


@pytest.mark.parametrize("mode", ["fixed", "third_order", "fourth_order", "auto"])
def test_fixed_point_uses_a_strict_tolerance_and_returns_updated_value(mode) -> None:
    options = ({"sigma_n": 1.0} if mode == "fixed" else
               {mode: True, "derivatives_of_F": lambda p: np.zeros(2)})
    field = lambda point: 0.0 if point[0] == 0.0 else 4.0 / 3.0
    increment = float(specular.scaled_mean(4.0 / 3.0, 0.0))
    with pytest.raises(RuntimeError, match="failed to converge.*step 0"):
        ellipse_scheme(field, 0.0, 1.0, 0.0, h=1.0,
                       atol=increment, max_iter=1, **options)
    accepted = ellipse_scheme(field, 0.0, 1.0, 0.0, h=1.0,
                              atol=0.6, max_iter=1, **options)
    assert accepted.u[-1] == increment


@pytest.mark.parametrize("predicate_name", ["domain", "admissible"])
def test_trial_membership_is_checked_before_field_evaluation(predicate_name) -> None:
    calls = []

    def field(point: np.ndarray):
        t, u = point
        calls.append((t, u))
        return 1.0

    with pytest.raises(RuntimeError, match=predicate_name):
        ellipse_scheme(field, 0.0, 1.0, 0.0, h=1.0, sigma_n=1.0,
                       **{predicate_name: lambda t, u: u < 0.5})
    assert not any(t == 1.0 for t, _ in calls)


@pytest.mark.parametrize("predicate_name", ["domain", "admissible"])
def test_updated_trial_membership_is_checked_before_acceptance(predicate_name) -> None:
    calls = []

    def field(point: np.ndarray):
        t, u = point
        calls.append((t, u))
        return 0.0 if t == 0.0 else 4.0 / 3.0

    with pytest.raises(RuntimeError, match=predicate_name):
        ellipse_scheme(field, 0.0, 1.0, 0.0, h=1.0, sigma_n=1.0,
                       atol=10.0, **{predicate_name: lambda t, u: u < 0.25})
    assert [(t, u) for t, u in calls if t == 1.0] == [(1.0, 0.0)]


def test_initial_domain_is_checked_before_the_field() -> None:
    def forbidden_field(point: np.ndarray):
        t, u = point
        raise AssertionError("invalid initial point must not be evaluated")

    with pytest.raises(RuntimeError, match="domain"):
        ellipse_scheme(forbidden_field, 0.0, 1.0, 0.0, h=1.0,
                       sigma_n=1.0, domain=lambda t, u: u > 0.0)


def test_numerical_derivative_samples_respect_the_domain() -> None:
    def field(point: np.ndarray):
        t, u = point
        assert t >= 0.0
        return -u

    with pytest.raises(RuntimeError, match="domain"):
        ellipse_scheme(field, 0.0, 0.1, 1.0, h=0.1,
                       third_order=True, domain=lambda t, u: t >= 0.0)


@pytest.mark.parametrize("predicate_name", ["domain", "admissible"])
def test_membership_predicates_must_be_callable(predicate_name) -> None:
    with pytest.raises(TypeError, match=predicate_name):
        ellipse_scheme(lambda point: 0.0, 0.0, 1.0, 0.0,
                       h=1.0, sigma_n=1.0, **{predicate_name: 1})


@pytest.mark.parametrize("predicate_name", ["domain", "admissible"])
@pytest.mark.parametrize("value", [1, "yes", np.array([True])])
def test_membership_predicates_must_return_booleans(predicate_name, value) -> None:
    with pytest.raises(TypeError, match=predicate_name):
        ellipse_scheme(lambda point: 0.0, 0.0, 1.0, 0.0, h=1.0,
                       sigma_n=1.0, **{predicate_name: lambda t, u: value})


@pytest.mark.parametrize("mode, expected_scale", [("fourth_order", 1.0), ("auto", math.sqrt(3.5))])
def test_cubic_opposite_endpoint_data_use_the_ac_zero_fallback(mode, expected_scale) -> None:
    result = ellipse_scheme(
        lambda point: (point[0] - 1.0)**3, 0.0, 2.0, 0.0, h=2.0,
        derivatives_of_F=lambda p: np.array([3.0 * (p[0] - 1.0)**2,
                                             6.0 * (p[0] - 1.0)]),
        **{mode: True},
    )
    assert result.u[-1] == 0.0
    assert result.sigma[0] == pytest.approx(expected_scale)


@pytest.mark.parametrize(
    "quantities",
    [(1e200, 1e200, 1e200), (1.0, 1e154, 1.0)],
)
def test_third_order_rejects_nonfinite_scale_arithmetic(quantities) -> None:
    with pytest.raises(RuntimeError, match="step 7"):
        _SE3(
            lambda point: quantities[0], step=7, t_next=0.1, u_n=0.0, h_n=0.1,
            left=quantities, domain=None,
        )


def test_fourth_order_rejects_nonfinite_scale_coefficients() -> None:
    quantities = (1e100, 1e100, 1e100)
    phi = _SE4(
        lambda point: quantities[0], step=7, t_next=0.1, u_n=0.0, h_n=0.1,
        left=quantities, derivatives_of_F=lambda point: np.array(quantities[1:]),
        derivative_step=None, domain=None,
    )
    with pytest.raises(RuntimeError, match="step 7"):
        phi(0.0)


def test_numerical_derivatives_reject_nonfinite_rk_sums() -> None:
    with pytest.raises(RuntimeError, match="non-finite.*step 7"):
        _numeric_derivatives_of_F(
            lambda point: 1e308, 0.0, 0.0, 1e308, 0.01, step=7,
        )


@pytest.mark.parametrize("value", [True, "1.0"])
@pytest.mark.parametrize("as_callback", [False, True])
def test_prescribed_scale_uses_native_float_conversion(value, as_callback) -> None:
    sigma = (lambda n, t, u, h: value) if as_callback else value
    actual = ellipse_scheme(lambda point: 1.0, 0.0, 1.0, 0.0,
                            h=0.5, sigma_n=sigma)
    expected = ellipse_scheme(lambda point: 1.0, 0.0, 1.0, 0.0,
                              h=0.5, sigma_n=1.0)
    np.testing.assert_array_equal(actual.u, expected.u)
    np.testing.assert_array_equal(actual.sigma, expected.sigma)


@pytest.mark.parametrize("value", [True, "0.001"])
def test_derivative_step_uses_native_float_conversion(value) -> None:
    result = ellipse_scheme(lambda point: 2.0, 0.0, 1.0, 0.0,
                            h=0.5, third_order=True, derivative_step=value)
    np.testing.assert_array_equal(result.u, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(result.sigma, [1.0, 1.0])


def test_scalar_parameters_and_field_values_use_native_float_conversion() -> None:
    result = ellipse_scheme(lambda point: "2.0", "0.0", "1.0", False,
                            h=0.5, sigma_n=True, atol="1e-12", rtol="0")
    np.testing.assert_array_equal(result.u, [0.0, 1.0, 2.0])


@pytest.mark.parametrize("keyword", ["t_0", "T", "u_0", "h", "sigma_n", "atol", "rtol"])
def test_malformed_float_input_propagates_native_value_error(keyword) -> None:
    options = dict(F=lambda point: 1.0, t_0=0.0, T=1.0, u_0=0.0,
                   h=0.5, sigma_n=1.0)
    options[keyword] = "not a number"
    with pytest.raises(ValueError, match="could not convert string to float"):
        ellipse_scheme(**options)


@pytest.mark.parametrize("method", [ellipse_scheme, euler_scheme_1, euler_scheme_2, euler_scheme_5])
def test_nondivisible_interval_stops_at_the_last_uniform_mesh_point(method) -> None:
    extra_args = (0.75,) if method in (euler_scheme_1, euler_scheme_2) else ()
    options = {"sigma_n": 1.0} if method is ellipse_scheme else {}
    result = method(lambda point: 2.0, 0.0, 1.0, 0.0, *extra_args,
                    h=0.375, **options)
    np.testing.assert_array_equal(result.t, [0.0, 0.375, 0.75])
    np.testing.assert_array_equal(result.u, [0.0, 0.75, 1.5])
    assert len(result.sigma) == math.floor(1.0 / 0.375)


@pytest.mark.parametrize("value", [True, "0.5"])
def test_step_size_uses_native_float_conversion(value) -> None:
    result = ellipse_scheme(lambda point: 1.0, 0.0, 1.0, 0.0,
                            h=value, sigma_n=1.0)
    expected = np.arange(math.floor(1.0 / float(value)) + 1) * float(value)
    np.testing.assert_array_equal(result.t, expected)
    np.testing.assert_array_equal(result.u, expected)


@pytest.mark.parametrize("bad_max_iter", [True, np.bool_(True), 1.5, "10"])
def test_iteration_limit_requires_a_nonboolean_index(bad_max_iter) -> None:
    with pytest.raises(TypeError):
        ellipse_scheme(lambda point: 0.0, 0.0, 1.0, 0.0,
                       h=0.5, sigma_n=1.0, max_iter=bad_max_iter)



def test_grid_preallocation_uses_floor_count_and_nan_solution_entries() -> None:
    from specular.ode._common import _initialize_grid

    grid = _initialize_grid(0.0, 1.0, 0.2, -1.0)
    assert grid.shape == (2, 6)
    np.testing.assert_array_equal(grid[0], 0.2 * np.arange(6))
    assert grid[1, 0] == -1.0
    assert np.all(np.isnan(grid[1, 1:]))


def test_time_step_must_produce_distinct_nodes_before_field_evaluation() -> None:
    def F(point: np.ndarray) -> float:
        t, u = point
        pytest.fail("F must not be evaluated on repeated time nodes")

    with pytest.raises(ValueError, match="distinct finite time nodes"):
        ellipse_scheme(F, 1e16, 1e16 + 4.0, 0.0, h=0.5, sigma_n=1.0)


def test_public_ellipse_passes_and_returns_the_same_preallocated_grid(monkeypatch) -> None:
    from specular.ode import _ellipse

    implementation = _ellipse.ellipse_scheme
    received = []

    def inspect_grid(F, grid, **options):
        assert grid.shape == (2, 6)
        assert grid[1, 0] == -1.0
        assert np.all(np.isnan(grid[1, 1:]))
        received.append(grid)
        return implementation(F, grid, **options)

    monkeypatch.setattr(_ellipse, "ellipse_scheme", inspect_grid)
    result = ellipse_scheme(lambda point: 2.0, 0.0, 1.0, -1.0,
                            h=0.2, sigma_n=1.0)
    assert len(received) == 1
    assert np.shares_memory(result.t, received[0])
    assert np.shares_memory(result.u, received[0])
    np.testing.assert_array_equal(result.t, received[0][0])
    np.testing.assert_array_equal(result.u, received[0][1])
    np.testing.assert_allclose(result.u, -1.0 + 2.0 * result.t, atol=1e-15, rtol=0.0)
    assert not np.any(np.isnan(received[0][1]))



@pytest.mark.parametrize("factory", [_SE2, _SE3, _SE4])
def test_map_factory_defers_right_evaluations_and_does_not_solve(factory, monkeypatch) -> None:
    from specular.ode import _ellipse

    field_calls = []
    derivative_calls = []

    def field(point: np.ndarray):
        t, v = point
        field_calls.append((t, v))
        return -v

    def derivatives(point):
        derivative_calls.append(tuple(point))
        return _decay_derivatives(point)

    def forbidden_iteration(*args, **kwargs):
        raise AssertionError("a map factory must not run fixed-point iteration")

    monkeypatch.setattr(_ellipse, "_fixed_point_iter", forbidden_iteration)
    options = dict(step=0, t_next=0.1, u_n=1.0, h_n=0.1, domain=None)
    if factory is _SE2:
        options["F_left"] = -1.0
    else:
        options["left"] = (-1.0, 1.0, -1.0)
    if factory is _SE4:
        options.update(derivatives_of_F=derivatives, derivative_step=None)
    phi = factory(field, **options)
    assert field_calls == derivative_calls == []
    updated, sigma = phi(1.0)
    assert updated == pytest.approx(0.9)
    assert sigma > 0.0
    assert field_calls == [(0.1, 1.0)]
    assert derivative_calls == ([(0.1, 1.0)] if factory is _SE4 else [])


def test_same_se3_map_keeps_its_left_endpoint_scale_for_all_trials() -> None:
    phi = _SE3(
        lambda point: -point[1], step=0, t_next=0.1, u_n=1.0, h_n=0.1,
        left=(-1.0, 1.0, -1.0), domain=None,
    )
    trials = [0.0, 1.0, 2.0, 0.0]
    values = [phi(v) for v in trials]
    assert [sigma for _, sigma in values] == [math.sqrt(2.0)] * len(trials)
    assert len({updated for updated, _ in values}) == 3


@pytest.mark.parametrize("auto", [False, True])
def test_same_se4_map_recomputes_and_resets_scale_for_each_trial(auto) -> None:
    derivative_calls = []

    def derivatives(point):
        derivative_calls.append(float(point[1]))
        return _decay_derivatives(point)

    phi = _SE4(
        lambda point: -point[1], step=0, t_next=0.1, u_n=1.0, h_n=0.1,
        left=(-1.0, 1.0, -1.0), derivatives_of_F=derivatives,
        derivative_step=None, SE3_fallback=auto, domain=None,
    )
    trials = [1.0, 0.0, 2.0, 0.0]
    scales = [phi(v)[1] for v in trials]
    fallback = math.sqrt(2.0) if auto else 1.0
    np.testing.assert_allclose(
        scales, [math.sqrt(2.0), fallback, math.sqrt(2.0 + 2.0 * math.sqrt(3.0)), fallback],
        atol=1e-14, rtol=0.0,
    )
    assert derivative_calls == trials



def test_auto_uses_finite_se4_scale_without_evaluating_an_overflowing_fallback() -> None:
    # The left SE3 formula overflows, but the SE4 polynomial is z^2-4z-5.
    phi = _SE4(
        lambda point: 1.0, step=0, t_next=0.1, u_n=0.0, h_n=0.1,
        left=(1.0, 1.0, 1e-308), derivatives_of_F=lambda point: np.array([1.0, 1.0]),
        derivative_step=None, SE3_fallback=True, domain=None,
    )
    updated, sigma = phi(0.0)
    assert updated == pytest.approx(0.1)
    assert sigma == pytest.approx(math.sqrt(5.0))



@pytest.mark.parametrize(
    "method, options",
    [
        (euler_scheme_1, {}),
        (euler_scheme_2, {}),
        (euler_scheme_5, {}),
        (ellipse_scheme, {"sigma_n": 1.0}),
        (ellipse_scheme, {"third_order": True}),
        (ellipse_scheme, {"third_order": True, "derivatives_of_F": _decay_derivatives}),
        (ellipse_scheme, {"fourth_order": True}),
        (ellipse_scheme, {"fourth_order": True, "derivatives_of_F": _decay_derivatives}),
        (ellipse_scheme, {"auto": True}),
        (ellipse_scheme, {"auto": True, "derivatives_of_F": _decay_derivatives}),
    ],
)
def test_field_receives_fresh_float64_vectors_without_exposing_solver_storage(method, options) -> None:
    received = []

    def mutating_field(point):
        assert isinstance(point, np.ndarray)
        assert point.shape == (2,)
        assert point.dtype == np.dtype(np.float64)
        value = -float(point[1])
        received.append(point)
        point[:] = [-999.0, 999.0]
        return value

    extra = (math.exp(-0.1),) if method in (euler_scheme_1, euler_scheme_2) else ()
    actual = method(mutating_field, 0.0, 0.2, 1.0, *extra, h=0.1, **options)
    expected = method(lambda point: -float(point[1]), 0.0, 0.2, 1.0, *extra,
                      h=0.1, **options)
    assert len(received) == actual.number_of_field_evaluations > 0
    assert len({id(point) for point in received}) == len(received)
    assert all(not np.shares_memory(point, actual.t) for point in received)
    assert all(not np.shares_memory(point, actual.u) for point in received)
    np.testing.assert_array_equal(actual.t, expected.t)
    np.testing.assert_array_equal(actual.u, expected.u)
    np.testing.assert_array_equal(actual.sigma, expected.sigma)

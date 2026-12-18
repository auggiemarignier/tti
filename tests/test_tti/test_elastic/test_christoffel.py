"""Test equations relating to the Christoffel matrix."""

from collections.abc import Callable

import numpy as np
import pytest

from tti.elastic.christoffel import (
    _eigenvalues_at_stationary_point_lambda2,
    _internal_stationary_point_lambda1,
    _internal_stationary_point_lambda2,
    _second_grad_at_stationary_lambda2,
    christoffel_matrix,
    ti_christoffel_matrix,
    ti_eigenvalues,
    ti_eigenvalues_at_stationary_points,
    ti_eigenvalues_grad,
    ti_eigenvalues_second_grad,
    ti_eigenvalues_second_grad_at_stationary_points,
    ti_eigenvalues_stationary_points,
)
from tti.elastic.fourth import transverse_isotropic_tensor


def path_direction_from_zeta(zeta: np.ndarray) -> np.ndarray:
    """Get the unit vector for a direction at angle zeta from the z-axis.

    zeta is in radians.

    returned shape is (len(zeta), 3)
    """
    return np.array([np.sin(zeta), np.zeros(zeta.size), np.cos(zeta)]).T


def test_ti_eigenvalues_polar_paths(rng: np.random.Generator) -> None:
    """Polar paths have eigenvalues lambda_P = C, lambda_SV = L, lambda_SH = L.

    lambda_P is taken to be the largest eigen value, and we generally assume C>L
    """
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)
    zeta = np.zeros(1)

    leading_shape = (A.shape[-1], zeta.shape[0])
    lambda_ = ti_eigenvalues(A, C, F, L, N, zeta)
    np.testing.assert_allclose(
        lambda_[..., 0], np.broadcast_to(C[..., None], leading_shape)
    )
    np.testing.assert_allclose(
        lambda_[..., 1], np.broadcast_to(L[..., None], leading_shape)
    )
    np.testing.assert_allclose(
        lambda_[..., 2], np.broadcast_to(L[..., None], leading_shape)
    )


def test_ti_eigenvalues_equatorial_paths(rng: np.random.Generator) -> None:
    """Equatorial paths have eigenvalues lambda_P = A, lambda_SV = L, lambda_SH = N.

    lambda_P is taken to be the largest eigen value, and we generally assume A>L
    """
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)
    zeta = np.array([np.pi / 2])

    leading_shape = (A.shape[-1], zeta.shape[0])
    lambda_ = ti_eigenvalues(A, C, F, L, N, zeta)
    np.testing.assert_allclose(
        lambda_[..., 0], np.broadcast_to(A[..., None], leading_shape)
    )
    np.testing.assert_allclose(
        lambda_[..., 1], np.broadcast_to(L[..., None], leading_shape)
    )
    np.testing.assert_allclose(
        lambda_[..., 2], np.broadcast_to(N[..., None], leading_shape)
    )


def test_ti_eigenvalues_oblique_paths(rng: np.random.Generator) -> None:
    """Oblique paths test - sub in pi/4 to the equation.

    lambda_P is taken to be the largest eigen value, and we generally assume C,A>L
    """
    A = rng.uniform(10, 50, 1)
    C = rng.uniform(10, 50, 1)
    F = rng.uniform(10, 50, 1)
    L = rng.uniform(1, 9, 1)
    N = rng.uniform(1, 9, 1)
    zeta = np.array([np.pi / 4])

    leading_shape = (A.shape[-1], zeta.shape[0])
    lambda_ = ti_eigenvalues(A, C, F, L, N, zeta)

    first_term = (A + C + 2 * L) * 0.25
    second_term = 0.5 * np.sqrt((0.5 * (A - C)) ** 2 + (L + F) ** 2)
    lambda_P_expected = first_term + second_term
    lambda_SV_expected = first_term - second_term
    lambda_SH_expected = 0.5 * (N + L)
    np.testing.assert_allclose(
        lambda_[..., 0], np.broadcast_to(lambda_P_expected[..., None], leading_shape)
    )
    np.testing.assert_allclose(
        lambda_[..., 1], np.broadcast_to(lambda_SV_expected[..., None], leading_shape)
    )
    np.testing.assert_allclose(
        lambda_[..., 2], np.broadcast_to(lambda_SH_expected[..., None], leading_shape)
    )


def test_ti_christoffel_matrix_shape(rng: np.random.Generator) -> None:
    """Checking that the shape of the returned Christoffel tensor is correct."""
    A = rng.uniform(10, 50, 4)
    C = rng.uniform(10, 50, 4)
    F = rng.uniform(10, 50, 4)
    L = rng.uniform(1, 9, 4)
    N = rng.uniform(1, 9, 4)
    zeta = np.zeros(5)
    n = path_direction_from_zeta(zeta)  # (5, 3)
    elastic_tensor = transverse_isotropic_tensor(A, C, F, L, N)  # (4, 3, 3, 3, 3)
    christoffel = christoffel_matrix(elastic_tensor, n)

    assert christoffel.shape == (4, 5, 3, 3)


def test_christoffel_matrix_matches_eigenvalues_for_ti(
    rng: np.random.Generator,
) -> None:
    """Test that ti_christoffel gives a matrix that has eigenvalues that match ti_eigenvalues."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)
    zeta = rng.uniform(0, np.pi / 2, 10)
    n = path_direction_from_zeta(zeta)

    elastic_tensor = transverse_isotropic_tensor(A, C, F, L, N)
    christoffel = christoffel_matrix(elastic_tensor, n)
    eigval = np.linalg.eigvals(christoffel)

    np.testing.assert_allclose(
        np.sort(eigval), np.sort(ti_eigenvalues(A, C, F, L, N, zeta))
    )


def test_ti_christofell_matrix_matches_generic_christoffel_matrix(
    rng: np.random.Generator,
) -> None:
    """Check analytical TI Christoffel matrix matches generic einstein summation."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)
    zeta = rng.uniform(0, np.pi / 2, 10)
    n = path_direction_from_zeta(zeta)

    ti_christoffel = ti_christoffel_matrix(A, C, F, L, N, zeta)
    elastic_tensor = transverse_isotropic_tensor(A, C, F, L, N)
    generic_christoffel = christoffel_matrix(elastic_tensor, n)

    np.testing.assert_allclose(ti_christoffel, generic_christoffel)


def test_ti_eigenvalues_grad_matches_finite_diff(rng: np.random.Generator) -> None:
    """Check that the analytical expression of the gradient of the eigenvalues wrt zeta matches a finite difference approximation."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)
    zeta = rng.uniform(0, np.pi / 2, 10)

    analytical_grad = ti_eigenvalues_grad(A, C, F, L, N, zeta)
    dzeta = 1e-6
    zeta_plus = zeta + dzeta
    zeta_minus = zeta - dzeta
    numerical_grad = (
        ti_eigenvalues(A, C, F, L, N, zeta_plus)
        - ti_eigenvalues(A, C, F, L, N, zeta_minus)
    ) / (dzeta * 2)

    np.testing.assert_allclose(analytical_grad, numerical_grad)


@pytest.mark.parametrize(
    ("callable", "lambdai"),
    [(_internal_stationary_point_lambda1, 0), (_internal_stationary_point_lambda2, 1)],
)
def test_ti_eigenvals_grad_is_zero_at_internal_stationary_point(
    rng: np.random.Generator, callable: Callable, lambdai: int
) -> None:
    """Find the analytical slow direction and check that the gradient is zero there."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)

    stationary_point = callable(A, C, F, L, N)

    # Only take the diagonal because each element of stationary_point corresponds to a single (A,C,F,L,N)
    # but the broadcasting in `ti_eigenvalues_grad` calculates all combinations of path and parameters.
    grad = np.diag(ti_eigenvalues_grad(A, C, F, L, N, stationary_point)[..., lambdai])

    np.testing.assert_allclose(grad, np.zeros_like(grad), atol=1e-12)


def test_ti_eigenvals_grad_is_zero_at_endpoints(rng: np.random.Generator) -> None:
    """Check that the gradient of the eigenvalues is zero at zeta=0 and zeta=pi/2."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)

    zeta = np.array([0, np.pi / 2])

    # Only grab the gradient of lambda1: [...,0]
    # Only take the diagonal because each element of zeta corresponds to a single (A,C,F,L,N)
    # but the broadcasting in `ti_eigenvalues_grad` calculates all combinations of path and parameters.
    grad = np.diag(ti_eigenvalues_grad(A, C, F, L, N, zeta)[..., 0])

    np.testing.assert_allclose(grad, np.zeros_like(grad), atol=1e-12)


def test_ti_slow_direction_polar(rng: np.random.Generator) -> None:
    """When all Love parameters are zero except A the slow direction should be polar."""
    A = rng.uniform(10, 50, 5)
    C = np.zeros_like(A)
    F = np.zeros_like(A)
    L = np.zeros_like(A)
    N = np.zeros_like(A)

    zeta_slow = _internal_stationary_point_lambda1(A, C, F, L, N)
    np.testing.assert_allclose(zeta_slow, np.full_like(zeta_slow, 0.0))


def test_ti_slow_direction_equatorial(rng: np.random.Generator) -> None:
    """When all Love parameters are zero except C the slow direction should be equatorial."""
    C = rng.uniform(10, 50, 5)
    A = np.zeros_like(C)
    F = np.zeros_like(C)
    L = np.zeros_like(C)
    N = np.zeros_like(C)

    zeta_slow = _internal_stationary_point_lambda1(A, C, F, L, N)
    np.testing.assert_allclose(zeta_slow, np.full_like(zeta_slow, np.pi / 2))


def test_second_derivative_matches_finite_diff(
    rng: np.random.Generator,
) -> None:
    """Check that the analytical implementation of the second derivative matches finite differences."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)
    zeta = rng.uniform(0, np.pi / 2, 10)

    analytical_grad_grad = ti_eigenvalues_second_grad(A, C, F, L, N, zeta)
    dzeta = 1e-6
    zeta_plus = zeta + dzeta
    zeta_minus = zeta - dzeta
    numerical_grad_grad = (
        ti_eigenvalues_grad(A, C, F, L, N, zeta_plus)
        - ti_eigenvalues_grad(A, C, F, L, N, zeta_minus)
    ) / (dzeta * 2)

    np.testing.assert_allclose(analytical_grad_grad, numerical_grad_grad)


def test_ti_eigenvalues_reduce_in_isotropic_case(rng: np.random.Generator) -> None:
    """Check that in the isotropic case the eigenvalues have the correct values."""

    A = rng.uniform(10, 50, 10000)
    C = A
    L = rng.uniform(1, 4, 10000)
    N = L
    F = A - 2 * N
    zeta = rng.uniform(0, np.pi / 2, 10)
    leading_shape = (A.shape[-1], zeta.shape[0])

    lambda_ = F  # Lamé parameter lambda, not eigenvalue
    mu = L

    eigenvalues = ti_eigenvalues(A, C, F, L, N, zeta)

    lambda_P_expected = lambda_ + 2 * mu
    lambda_SV_expected = mu
    lambda_SH_expected = mu
    np.testing.assert_allclose(
        eigenvalues[..., 0],
        np.broadcast_to(lambda_P_expected[..., None], leading_shape),
    )
    np.testing.assert_allclose(
        eigenvalues[..., 1],
        np.broadcast_to(lambda_SV_expected[..., None], leading_shape),
    )
    np.testing.assert_allclose(
        eigenvalues[..., 2],
        np.broadcast_to(lambda_SH_expected[..., None], leading_shape),
    )


def test_ti_eigenvalues_stationary_points(rng: np.random.Generator) -> None:
    """Check that the stationary points array has the right shape and that the first column is 0 and the last is pi/2."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)

    stationary_points = ti_eigenvalues_stationary_points(A, C, F, L, N)
    assert stationary_points.shape == (5, 3, 3)
    np.testing.assert_allclose(stationary_points[..., 0], np.zeros((5, 3)))
    np.testing.assert_allclose(stationary_points[..., 2], np.full((5, 3), np.pi / 2))
    np.testing.assert_equal(stationary_points[:, 2, 1], np.full((5), np.nan))


def test_lambda2_stationary_point_when_k_equals_two_abs_r() -> None:
    """The lambda2 stationary solution remains finite at and near k=2|r|."""
    A = np.full(3, 30.0)
    C = np.full(3, 20.0)
    F = np.array([21.0 - 1e-8, 21.0, 21.0 + 1e-8])
    L = np.full(3, 2.0)
    N = np.full(3, 3.0)

    with np.errstate(divide="raise", invalid="raise"):
        zeta = _internal_stationary_point_lambda2(A, C, F, L, N)
        values = _eigenvalues_at_stationary_point_lambda2(A, C, F, L, N)[..., 1]
        curvatures = _second_grad_at_stationary_lambda2(A, C, F, L, N)[..., 1]

    np.testing.assert_allclose(np.cos(2 * zeta[1]), 10 / 92)
    np.testing.assert_allclose(
        np.diag(ti_eigenvalues_grad(A, C, F, L, N, zeta)[..., 1]), 0, atol=1e-12
    )
    np.testing.assert_allclose(
        values, np.diag(ti_eigenvalues(A, C, F, L, N, zeta)[..., 1])
    )
    np.testing.assert_allclose(
        curvatures,
        np.diag(ti_eigenvalues_second_grad(A, C, F, L, N, zeta)[..., 1]),
    )


@pytest.mark.parametrize(("a", "c"), [(30.0, 20.0), (20.0, 30.0)])
@pytest.mark.parametrize("f", [-10.0, 6.0])
def test_internal_stationary_values_and_curvatures(
    a: float, c: float, f: float
) -> None:
    """Internal values and curvatures agree for either sign of L + F."""
    A, C, F, L, N = (np.array(x) for x in (a, c, f, 2.0, 3.0))
    zeta = ti_eigenvalues_stationary_points(A, C, F, L, N)[:2, 1]
    indices = np.arange(2)

    np.testing.assert_allclose(
        ti_eigenvalues_grad(A, C, F, L, N, zeta)[indices, indices], 0, atol=1e-12
    )
    np.testing.assert_allclose(
        ti_eigenvalues_at_stationary_points(A, C, F, L, N)[:2, 1],
        ti_eigenvalues(A, C, F, L, N, zeta)[indices, indices],
    )
    np.testing.assert_allclose(
        ti_eigenvalues_second_grad_at_stationary_points(A, C, F, L, N)[:2, 1],
        ti_eigenvalues_second_grad(A, C, F, L, N, zeta)[indices, indices],
    )


@pytest.mark.parametrize("scalar", [True, False])
def test_missing_internal_stationary_values_and_curvatures(scalar: bool) -> None:
    """Missing internal angles produce NaNs without affecting other entries."""
    models = np.array(
        [
            [[30, 20, 20, 2, 3], [30, 20, -10, 2, 3]],
            [[30, -20, 2, 2, 3], [20, 30, 6, 2, 3]],
        ],
        dtype=float,
    )
    if scalar:
        models = models[0, 0]
    A, C, F, L, N = np.moveaxis(models, -1, 0)

    with np.errstate(invalid="ignore"):
        angles = ti_eigenvalues_stationary_points(A, C, F, L, N)
        values = ti_eigenvalues_at_stationary_points(A, C, F, L, N)
        curvatures = ti_eigenvalues_second_grad_at_stationary_points(A, C, F, L, N)

        assert np.isnan(angles[..., 0, 1]).flat[0]
        if not scalar:
            assert np.isnan(angles[1, 0, 1, 1])
        for index in np.ndindex(A.shape):
            params = tuple(np.asarray(param[index]) for param in (A, C, F, L, N))
            for eigenvalue in range(3):
                zeta = angles[index + (eigenvalue, slice(None))]
                expected_values = ti_eigenvalues(*params, zeta)[..., eigenvalue]
                expected_curvatures = ti_eigenvalues_second_grad(*params, zeta)[
                    ..., eigenvalue
                ]
                np.testing.assert_allclose(
                    values[index + (eigenvalue, slice(None))], expected_values
                )
                np.testing.assert_allclose(
                    curvatures[index + (eigenvalue, slice(None))], expected_curvatures
                )


def test_analytical_grad_grad_at_stationary_points_matches_functional(
    rng: np.random.Generator,
) -> None:
    """Test that the analytical second derivative at stationary points matches ti_eigenvalues_second_grad(..., stationary_points)."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)

    # The result has axes (model, model used for zeta, stationary eigenvalue,
    # stationary point, eigenvalue differentiated). Keep matching models and
    # matching eigenvalues, leaving (model, eigenvalue, stationary point).
    stationary_points = ti_eigenvalues_stationary_points(A, C, F, L, N)
    second_grad = ti_eigenvalues_second_grad(A, C, F, L, N, stationary_points)
    model_diagonal = np.diagonal(second_grad, axis1=0, axis2=1)
    # np.diagonal appends its diagonal axis at the end: (eigenvalue, point,
    # eigenvalue, model). Take the eigenvalue diagonal, then order axes to match
    # ti_eigenvalues_second_grad_at_stationary_points.
    eigenvalue_diagonal = np.diagonal(model_diagonal, axis1=0, axis2=2)
    expected = np.transpose(eigenvalue_diagonal, (1, 2, 0))

    analytical = ti_eigenvalues_second_grad_at_stationary_points(A, C, F, L, N)

    np.testing.assert_allclose(analytical, expected)


def test_analytical_eigenvalues_at_stationary_points_matches_functional(
    rng: np.random.Generator,
) -> None:
    """Test that the analytical eigenvalue at stationary points matches ti_eigenvalues(..., stationary_points)."""
    A = rng.uniform(10, 50, 5)
    C = rng.uniform(10, 50, 5)
    F = rng.uniform(10, 50, 5)
    L = rng.uniform(1, 9, 5)
    N = rng.uniform(1, 9, 5)

    # The result has axes (model, model used for zeta, stationary eigenvalue,
    # stationary point, eigenvalue differentiated). Keep matching models and
    # matching eigenvalues, leaving (model, eigenvalue, stationary point).
    stationary_points = ti_eigenvalues_stationary_points(A, C, F, L, N)
    lambdas = ti_eigenvalues(A, C, F, L, N, stationary_points)
    model_diagonal = np.diagonal(lambdas, axis1=0, axis2=1)
    # np.diagonal appends its diagonal axis at the end: (eigenvalue, point,
    # eigenvalue, model). Take the eigenvalue diagonal, then order axes to match
    # ti_eigenvalues_at_stationary_points.
    eigenvalue_diagonal = np.diagonal(model_diagonal, axis1=0, axis2=2)
    expected = np.transpose(eigenvalue_diagonal, (1, 2, 0))

    analytical = ti_eigenvalues_at_stationary_points(A, C, F, L, N)

    np.testing.assert_allclose(analytical, expected)

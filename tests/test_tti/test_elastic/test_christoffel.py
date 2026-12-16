"""Test equations relating to the Christoffel matrix."""

import numpy as np

from tti.elastic.christoffel import (
    christoffel_matrix,
    ti_christoffel_matrix,
    ti_eigenvalues,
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
    A = rng.uniform(10, 50, 4)
    C = rng.uniform(10, 50, 4)
    F = rng.uniform(10, 50, 4)
    L = rng.uniform(1, 9, 4)
    N = rng.uniform(1, 9, 4)
    zeta = np.zeros(5)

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
    A = rng.uniform(10, 50, 1)
    C = rng.uniform(10, 50, 1)
    F = rng.uniform(10, 50, 1)
    L = rng.uniform(1, 9, 1)
    N = rng.uniform(1, 9, 1)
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
    """Equatorial paths have eigenvalues lambda_P = A, lambda_SV = L, lambda_SH = N.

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
    """Checking that the shape of the returned Christofell tensor is correct."""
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

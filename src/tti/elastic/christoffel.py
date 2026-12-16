"""Functions relating to the Christoffel Matrix in TI medium."""

import numpy as np


def ti_eigenvalues(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Returns the 3 eigenvalues of the Christoffel matrix in 3D media given the love parameters (A, C, F, L, N) and a propagation direction (zeta).

    Parameters
    ----------
    A, C, F, L, N : ndarray, shape (...,)
        Love parameters. Must all have the same shape.
    zeta : ndarray, shape (npaths,)
        Elastic tensor in Voigt notation.  Leading dimensions are arbitrary.

    Returns
    -------
    np.ndarray, shape (..., npaths, 3)
        Relative traveltime perturbation.  Batched according to the leading dimensions of D_voigt.
    """
    A = A[..., None]
    C = C[..., None]
    F = F[..., None]
    L = L[..., None]
    N = N[..., None]
    s2 = (np.sin(zeta) ** 2)[None, ...]
    c2 = (np.cos(zeta) ** 2)[None, ...]

    pm_first_term = 0.5 * (A * s2 + C * c2 + L)
    pm_second_term = np.sqrt(
        (0.5 * ((A - L) * s2 + (L - C) * c2)) ** 2 + (L + F) ** 2 * s2 * c2
    )
    lambda1 = pm_first_term + pm_second_term
    lambda2 = pm_first_term - pm_second_term

    lambda3 = N * s2 + L * c2

    return np.array([lambda1, lambda2, lambda3]).transpose(1, 2, 0)


def ti_christoffel_matrix(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Christoffel matrix given TI Love parameters and angle from symmetry axis (z)."""
    leading_shape = (*A.shape, zeta.shape[0])

    A = A[..., None]
    C = C[..., None]
    F = F[..., None]
    L = L[..., None]
    N = N[..., None]
    s = np.sin(zeta)[None, ...]
    c = np.cos(zeta)[None, ...]
    s2 = s**2
    c2 = c**2

    Gamma = np.zeros((*leading_shape, 3, 3))

    g11 = A * s2 + L * c2
    g22 = N * s2 + L * c2
    g33 = L * s2 + C * c2
    g13 = (L + F) * s * c

    Gamma[..., 0, 0] = g11
    Gamma[..., 1, 1] = g22
    Gamma[..., 2, 2] = g33
    Gamma[..., 0, 2] = g13
    Gamma[..., 2, 0] = g13

    return Gamma


def christoffel_matrix(elastic_tensor: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Generic Christoffel matrix given a 4th-order elastic tensor and propagation direction.

        Gamma_ik = C_ijkl n_j n_l

    Parameters
    ----------
    elastic_tensor : ndarray, shape (..., 3, 3, 3, 3)

    direction : ndarray, shape (npaths, 3)

    Returns
    -------
    Christoffel matrices : ndarray, shape (..., npaths, 3, 3)

    """
    return np.einsum(
        "...ijkl,...pj,...pl->...pik", elastic_tensor, direction, direction
    )

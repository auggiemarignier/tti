"""Functions relating to the Christoffel Matrix in TI medium."""

import numpy as np


def _reparametrise_love(
    A: np.ndarray, C: np.ndarray, F: np.ndarray, L: np.ndarray, N: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Helpful reparameterisation."""
    return A - C, L + F, A + C - 2 * L


def _broadcast_inputs(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
    zeta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a_ndim = A.ndim
    z_ndim = zeta.ndim
    A = A[(...,) + (None,) * z_ndim]
    C = C[(...,) + (None,) * z_ndim]
    F = F[(...,) + (None,) * z_ndim]
    L = L[(...,) + (None,) * z_ndim]
    N = N[(...,) + (None,) * z_ndim]
    zeta = zeta[(None,) * a_ndim + (...,)]

    return A, C, F, L, N, zeta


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
    zeta : ndarray, shape (...,)
        Angle from symmetry axis in radians.  Leading dimensions are arbitrary.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Eigenvalues.  Shape is determined by the broadcasting of {A, C, F, L, N} with zeta.
    """
    A, C, F, L, N, zeta = _broadcast_inputs(A, C, F, L, N, zeta)
    s2 = np.sin(zeta) ** 2
    c2 = np.cos(zeta) ** 2

    pm_first_term = 0.5 * (A * s2 + C * c2 + L)
    pm_second_term = np.sqrt(
        (0.5 * ((A - L) * s2 + (L - C) * c2)) ** 2 + (L + F) ** 2 * s2 * c2
    )
    lambda1 = pm_first_term + pm_second_term
    lambda2 = pm_first_term - pm_second_term

    lambda3 = N * s2 + L * c2

    return np.moveaxis(np.array([lambda1, lambda2, lambda3]), 0, -1)


def ti_eigenvalues_grad(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Analytical gradient of the eigenvalues wrt zeta."""
    A, C, F, L, N, zeta = _broadcast_inputs(A, C, F, L, N, zeta)

    u = np.cos(2 * zeta)
    u2 = u**2
    dudzeta = -2 * np.sin(2 * zeta)

    g, r, k = _reparametrise_love(A, C, F, L, N)
    a = g**2 + 4 * r**2
    b = k**2 - 4 * r**2

    bugk = b * u - g * k
    in_roots = a - 2 * g * k * u + b * u2

    pm_first_term_grad = -g
    pm_second_term_grad = in_roots**-0.5 * bugk

    lambda1_grad = (pm_first_term_grad + pm_second_term_grad) * 0.25 * dudzeta
    lambda2_grad = (pm_first_term_grad - pm_second_term_grad) * 0.25 * dudzeta
    lambda3_grad = 2 * (N - L) * np.sin(zeta) * np.cos(zeta)

    return np.moveaxis(np.array([lambda1_grad, lambda2_grad, lambda3_grad]), 0, -1)


def ti_eigenvalues_second_grad(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Analytical second gradient of the eigenvalues wrt zeta."""
    A, C, F, L, N, zeta = _broadcast_inputs(A, C, F, L, N, zeta)

    u = np.cos(2 * zeta)
    u2 = u**2

    g, r, k = _reparametrise_love(A, C, F, L, N)
    a = g**2 + 4 * r**2
    b = k**2 - 4 * r**2

    bugk = b * u - g * k
    in_roots = a - 2 * g * k * u + b * u2

    first_term = (in_roots**-0.5 * b - in_roots**-1.5 * bugk**2) * (1 - u2)
    lambda1_grad_grad = first_term - (in_roots**-0.5 * bugk - g) * u
    lambda2_grad_grad = -first_term + (g + in_roots**-0.5 * bugk) * u

    lambda3_grad_grad = 2 * (N - L) * u
    return np.moveaxis(
        np.array([lambda1_grad_grad, lambda2_grad_grad, lambda3_grad_grad]), 0, -1
    )


def _internal_stationary_point_lambda1(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    """Analytical stationary point obtained by setting the gradient of lambda1 to 0.

    Ignores trivial solutions at 0 and pi/2
    """
    g, r, k = _reparametrise_love(A, C, F, L, N)
    u = g * (k + 2 * np.abs(r)) / (k**2 - 4 * r**2)
    return 0.5 * np.arccos(u)


def _internal_stationary_point_lambda2(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    """Analytical stationary point obtained by setting the gradient of lambda2 to 0.

    Ignores trivial solutions at 0 and pi/2
    """
    g, r, k = _reparametrise_love(A, C, F, L, N)
    u = g / (k + 2 * np.abs(r))
    return 0.5 * np.arccos(u)


def _internal_stationary_point_lambda3(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    """lambda3 has no internal stationary points.

    This is implemented just for consistency.
    """
    return np.full_like(N, np.nan, dtype=float)


def ti_eigenvalues_stationary_points(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    """Find the stationary points of the eigenvalues in zeta.

    For each eigenvalue there are at least 2 and at most 3 stationary points as a function of zeta.
    [0, pi/2] are always stationary points.
    There may be an internal stationary point.

    The returned array has shape (..., 3, 3).
    The last axis gives the stationary points [0, internal, pi/2].
    If there is no internal stationary point this is replaced by np.nan.
    The second-last axis is for the 3 eigenvalues.
    """
    leading_shape = A.shape
    stationary_points = np.empty((*leading_shape, 3, 3))
    stationary_points[..., 0] = 0.0

    for i, func in enumerate(
        (
            _internal_stationary_point_lambda1,
            _internal_stationary_point_lambda2,
            _internal_stationary_point_lambda3,
        )
    ):
        stationary_points[..., i, 1] = func(A, C, F, L, N)

    stationary_points[..., 2] = np.pi / 2
    return stationary_points


def _eigenvalues_at_stationary_point_lambda1(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    g, r, k = _reparametrise_love(A, C, F, L, N)

    at_0 = np.maximum(C, L)
    at_half_pi = np.maximum(A, L)

    a = g**2 + 4 * r**2
    b = k**2 - 4 * r**2
    at_internal = 0.25 * (
        A + C + 2 * L - g**2 * b**-1 * (k + 2 * np.abs(r)) + (a - g**2) ** 0.5
    )
    return np.moveaxis(np.array([at_0, at_internal, at_half_pi]), 0, -1)


def _eigenvalues_at_stationary_point_lambda2(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    g, r, k = _reparametrise_love(A, C, F, L, N)

    at_0 = np.minimum(C, L)
    at_half_pi = np.minimum(A, L)

    a = g**2 + 4 * r**2
    u = g / (k + 2 * np.abs(r))
    at_internal = 0.25 * (A + C + 2 * L - g * u - (a - g**2) ** 0.5)
    return np.moveaxis(np.array([at_0, at_internal, at_half_pi]), 0, -1)


def ti_eigenvalues_at_stationary_points(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    """Analytical solution of the eigenvalues at the stationary points.

    The returned array has shape (..., 3, 3).
    The last axis gives the eigenvalue at stationary points [0, internal, pi/2].
    If there is no internal stationary point this is replaced by np.nan.
    The second-last axis is for the 3 eigenvalues.
    """
    leading_shape = A.shape
    lambdas = np.empty((*leading_shape, 3, 3))

    lambdas[..., 0, :] = _eigenvalues_at_stationary_point_lambda1(A, C, F, L, N)
    lambdas[..., 1, :] = _eigenvalues_at_stationary_point_lambda2(A, C, F, L, N)
    missing = np.isnan(ti_eigenvalues_stationary_points(A, C, F, L, N)[..., :2, 1])
    lambdas[..., :2, 1] = np.where(missing, np.nan, lambdas[..., :2, 1])

    lambdas[..., 2, 0] = L
    lambdas[..., 2, 1] = np.nan
    lambdas[..., 2, 2] = N

    return lambdas


def _second_grad_at_stationary_lambda1(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    g, r, k = _reparametrise_love(A, C, F, L, N)
    a = g**2 + 4 * r**2
    b = k**2 - 4 * r**2
    gk = g * k

    at_0 = g - (b - gk) * (a - 2 * gk + b) ** -0.5
    at_half_pi = -g - (b + gk) * (a + 2 * gk + b) ** -0.5

    k2r = k + 2 * np.abs(r)
    ag2 = a - g**2
    gr = g * np.abs(r)
    at_internal = (b * ag2**-0.5 - 4 * gr**2 * ag2**-1.5) * (
        1 - g**2 * k2r**2 * b**-2
    ) - (2 * gr * ag2**-0.5 - g) * (g * k2r * b**-1)

    return np.moveaxis(np.array([at_0, at_internal, at_half_pi]), 0, -1)


def _second_grad_at_stationary_lambda2(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    g, r, k = _reparametrise_love(A, C, F, L, N)
    a = g**2 + 4 * r**2
    b = k**2 - 4 * r**2
    gk = g * k

    at_0 = g + (b - gk) * (a - 2 * gk + b) ** -0.5
    at_half_pi = -g + (b + gk) * (a + 2 * gk + b) ** -0.5

    ag2 = a - g**2
    u = g / (k + 2 * np.abs(r))
    gr = g * np.abs(r)
    at_internal = (b * ag2**-0.5 - 4 * gr**2 * ag2**-1.5) * (u**2 - 1) + (
        g - 2 * gr * ag2**-0.5
    ) * u

    return np.moveaxis(np.array([at_0, at_internal, at_half_pi]), 0, -1)


def ti_eigenvalues_second_grad_at_stationary_points(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
) -> np.ndarray:
    """Analytical solution of the second derivatives at the stationary points.

    The returned array has shape (..., 3, 3).
    The last axis gives the second derivative at stationary points [0, internal, pi/2].
    If there is no internal stationary point this is replaced by np.nan.
    The second-last axis is for the 3 eigenvalues.
    """
    leading_shape = A.shape
    grad_grad = np.empty((*leading_shape, 3, 3))

    grad_grad[..., 0, :] = _second_grad_at_stationary_lambda1(A, C, F, L, N)
    grad_grad[..., 1, :] = _second_grad_at_stationary_lambda2(A, C, F, L, N)
    missing = np.isnan(ti_eigenvalues_stationary_points(A, C, F, L, N)[..., :2, 1])
    grad_grad[..., :2, 1] = np.where(missing, np.nan, grad_grad[..., :2, 1])

    grad_grad[..., 2, 0] = 2 * (N - L)
    grad_grad[..., 2, 1] = np.nan
    grad_grad[..., 2, 2] = -2 * (N - L)

    return grad_grad


def ti_christoffel_matrix(
    A: np.ndarray,
    C: np.ndarray,
    F: np.ndarray,
    L: np.ndarray,
    N: np.ndarray,
    zeta: np.ndarray,
) -> np.ndarray:
    """Christoffel matrix given TI Love parameters and angle from symmetry axis (z)."""
    leading_shape = (*A.shape, *zeta.shape)

    A, C, F, L, N, zeta = _broadcast_inputs(A, C, F, L, N, zeta)

    s = np.sin(zeta)
    c = np.cos(zeta)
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

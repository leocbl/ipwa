import numpy as np
from numpy.typing import ArrayLike, NDArray


def fischer_burmeister(M, q, z):
    """Calcula a função de Fischer-Burmeister e sua jacobiana."""

    w = M @ z + q

    r = np.hypot(z, w)

    phi = r - z - w

    # Derivadas da função de Fischer-Burmeister
    a = np.divide(z, r, out=np.zeros_like(z), where=r > 0) - 1
    b = np.divide(w, r, out=np.zeros_like(w), where=r > 0) - 1

    # Matriz jacobiana
    J = np.diag(a) + np.diag(b) @ M

    return phi, J

def solve_lcp_fischer(
    M: ArrayLike,
    q: ArrayLike, *,
    z0: ArrayLike | None = None,
    tol: float = 1e-6,
    max_iter: int = 100,
    display: bool = False
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Solve a Linear Complementarity Problem (LCP). This function
    implements the semismooth algorithm as described in (Fischer,
    1995) with a least-squares minimization of the Fischer-
    Burmeister function using a Levenberg-Marquardt trust-region
    scheme with mu-control as in (Bazarraa, Sherali, Shetty, 1993).

    The problem consists of finding vectors z and w satisfying:

        w = M @ z + q
        z >= 0
        w >= 0
        z.T @ w = 0

    Parameters
    ----------
    M : array_like, shape (n, n)
        Coefficient matrix of the linear complementarity problem.
    q : array_like, shape (n,)
        Constant vector of the problem.
    z0 : array_like, shape (n,), optional
        Initial guess for the solution vector z. If None, a vector
        of ones is used. The initial guess is projected onto the
        nonnegative orthant. Default is None.
    tol : float, optional
        Absolute tolerance used in the convergence criterion.
        Must be finite and strictly positive. Default is 1e-6.
    max_iter : int, optional
        Maximum number of trial steps, including both accepted
        and rejected steps. Must be a positive integer. Default
        is 100.
    display : bool, optional
        If True, display iteration information, including the
        natural residual, merit function value, ratio of actual
        to predicted reduction, and regularization parameter.
        Default is False.

    Returns
    -------
    w : ndarray, shape (n,), dtype float64
        Complementary vector computed as w = M @ z + q.
    z : ndarray, shape (n,), dtype float64
        Approximate solution of the linear complementarity problem.

    Raises
    ------
    ValueError
        If the problem dimension is zero, the dimensions of M, q, or 
        z0 are incompatible, any input array contains nonfinite values,
        tol is not finite and strictly positive, or max_iter is not
        a positive integer.
    RuntimeError
        If the convergence criterion is not satisfied within the maximum
        number of trial steps.

    Notes
    -----
    This function is a Python version of (Yuval, 2008) LCP function
    for MATLAB.

    The convergence criterion is based on the infinity norm of the
    natural residual::

        norm(minimum(z, w), inf) <= tol

    Convergence to a solution is not guaranteed for arbitrary
    coefficient matrices. For problems with multiple solutions,
    the computed solution may depend on the initial guess.

    Failure to converge does not imply that the LCP has no solution.

    Examples
    --------
    >>> M = np.array([[1.0, 2.0],[2.0, 1.0]])
    >>> q = np.array([-1.0, -1.0])
    >>> w, z = solve_lcp(M, q, z0=[0.9, 0.1])
    >>> np.allclose(z, [1.0, 0.0])
    True
    >>> np.allclose(w, [0.0, 1.0])
    True
    """

    M = np.atleast_2d(np.asarray(M, dtype=float))
    q = np.asarray(q, dtype=float).reshape(-1)
    n = q.size

    if n == 0:
        raise ValueError("The problem dimension must be positive.")
    if M.shape != (n, n):
        raise ValueError("Incompatible dimensions of M and q.")
    if not np.all(np.isfinite(M)) or not np.all(np.isfinite(q)):
        raise ValueError("M and q must contain only finite values.")
    if tol <= 0 or not np.isfinite(tol):
        raise ValueError("Tolerance must be finite and strictly positive.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer.")

    if z0 is None:
        z = np.ones(n)
    else:
        z = np.asarray(z0, dtype=float).reshape(-1)
        if z.size != n:
            raise ValueError("Incompatible dimension of z0.")
        if not np.all(np.isfinite(z)):
            raise ValueError("z0 must contain only finite values.")
        z = np.maximum(z, 0.0)

    mu = 1e-3  # Initial regularization parameter
    I = np.eye(n)

    for iteration in range(max_iter + 1):
        w = M @ z + q
        residual = np.max(np.abs(np.minimum(z, w)))
        if residual <= tol:
            return w, z
        if iteration == max_iter:
            raise RuntimeError(
                f"The method failed to converge after {max_iter} iterations. "
                f"Final residual: {residual:.3e}"
            )
        
        phi, J = fischer_burmeister(M, q, z)
        merit = 0.5 * (phi @ phi)
        
        # Levenberg-Marquardt linear system
        H = J.T @ J + mu * I
        g = J.T @ phi

        # Compute the search direction
        try:
            d = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            d = np.linalg.lstsq(H, -g, rcond=None)[0]

        z_trial = z + d
        phi_trial, _ = fischer_burmeister(M, q, z_trial)
        merit_trial = 0.5 * (phi_trial @ phi_trial)
        predicted_reduction = -(g @ d + 0.5 * (d @ H @ d))
        actual_reduction = merit - merit_trial

        if predicted_reduction > 0:
            ratio = actual_reduction / predicted_reduction
        else:
            ratio = -np.inf

        if ratio > 0:
            z = z_trial

        if ratio < 0.3:
            mu *= 5.0
        elif ratio > 0.8:
            mu = max(mu / 5.0, 1e-12)

        if display:
            print(
                f"Iteration: {iteration + 1:3d} | "
                f"Residual: {residual:.3e} | "
                f"Merit: {merit:.3e} | "
                f"Ratio: {ratio:.3e} | "
                f"Mu: {mu:.3e}"
            )
    raise RuntimeError("Unexpected termination of the iteration loop.")
"""Simulate discrete-time piecewise-affine systems in the ramp-based implicit representation."""

import numpy as np
from numpy.typing import ArrayLike

from .ieq import solve_ieq, _finite_array


class DiscreteTimePWA:
    """
    Discrete-time PWA system in the ramp-based implicit representation.

    Parameters
    ----------
    A : array_like, shape (n, n)
        State transition matrix.
    B : array_like, shape (n, m)
        Ramp coefficient matrix for the state update.
    C : array_like, shape (m, n)
        State coefficient matrix for the implicit equation.
    D : array_like, shape (m, m)
        Ramp coefficient matrix for the implicit equation.
    a : array_like, shape (n,) or (n, 1)
        State update offset.
    e : array_like, shape (m,) or (m, 1)
        Implicit equation offset.
    T : float or None, optional
        Positive finite sampling period. The default is None, which uses
        integer step indices for time.

    Raises
    ------
    TypeError
        If a parameter is not real numeric data.
    ValueError
        If a parameter has an incompatible shape or nonfinite value, or
        if the sampling period is nonpositive.

    Notes
    -----
    The state update is :
    
    x_next = A @ x + B @ ramp(y) + a
    y = C @ x + D @ ramp(y) + e
    """

    def __init__(
        self,
        A: ArrayLike,
        B: ArrayLike,
        C: ArrayLike,
        D: ArrayLike,
        a: ArrayLike,
        e: ArrayLike,
        T: float | None = None,
    ):
        A = _finite_array(A, "A")
        B = _finite_array(B, "B")
        C = _finite_array(C, "C")
        D = _finite_array(D, "D")
        a = _finite_array(a, "a")
        e = _finite_array(e, "e")

        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A must have shape (n, n)")
        n = A.shape[0]
        if C.ndim != 2 or C.shape[1] != n:
            raise ValueError("C must have shape (m, n)")
        m = C.shape[0]
        if B.shape != (n, m):
            raise ValueError("B must have shape (n, m)")
        if D.shape != (m, m):
            raise ValueError("D must have shape (m, m)")
        if a.shape not in ((n,), (n, 1)):
            raise ValueError("a must have shape (n,) or (n, 1)")
        if e.shape not in ((m,), (m, 1)):
            raise ValueError("e must have shape (m,) or (m, 1)")
        if T is not None:
            period = _finite_array(T, "T")
            if period.ndim != 0 or period <= 0:
                raise ValueError("T must be a positive scalar")
            T = float(period)

        self.A = A
        self.B = B
        self.C = C
        self.D = D
        self.a = a.reshape(n)
        self.e = e.reshape(m)
        self.T = T

    def simulate(self, x0: ArrayLike, steps: int, tol: float = 1e-8,) -> tuple[np.ndarray, np.ndarray]:
        """
        Simulate a trajectory from an initial state.

        Parameters
        ----------
        x0 : array_like, shape (n,) or (n, 1)
            Initial state.
        steps : int
            Number of state transitions. Zero returns only the initial state.
        tol : float, optional
            Maximum accepted Euclidean norm of the implicit equation residual.
            Must be finite and nonnegative. Default is 1e-8.

        Returns
        -------
        trajectory : ndarray, shape (n, steps + 1)
            Trajectory with the initial state in column 0.
        time : ndarray, shape (steps + 1,)
            Step indices, multiplied by the sampling period when specified.

        Raises
        ------
        TypeError
            If x0 is not real numeric data or steps is not an integer.
        ValueError
            If x0 has the wrong shape or nonfinite values, or steps is negative.
        RuntimeError
            If the implicit equation solver fails to converge at a step.

        Notes
        -----
        Each LCP after the first uses the previous ramp vector as its
        initial guess to improve performance.
        """
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)):
            raise TypeError("steps must be an integer")
        if steps < 0:
            raise ValueError("steps must be nonnegative")
        steps = int(steps)
        n = self.A.shape[0]
        x0 = _finite_array(x0, "x0")
        if x0.shape not in ((n,), (n, 1)):
            raise ValueError("x0 must have shape (n,) or (n, 1)")
        tolerance = _finite_array(tol, "tol")
        if tolerance.ndim != 0 or tolerance < 0:
            raise ValueError("tol must be a finite nonnegative scalar")

        trajectory = np.empty((n, steps + 1))
        trajectory[:, 0] = x0.reshape(n)
        z0 = None
        for k in range(steps):
            x = trajectory[:, k]
            try:
                _, r, _, error = solve_ieq(x[:, None], self.C, self.D, self.e, z0=z0)
            except RuntimeError as exc:
                raise RuntimeError(f"Implicit equation failed at step {k}: {exc}") from exc
            residual = error[0]
            if not np.isfinite(residual) or residual > tolerance:
                raise RuntimeError(
                    f"Implicit equation failed at step {k}: "
                    f"residual {residual} is nonfinite or exceeds tolerance {tol}"
                )
            z0 = r[:, 0]
            trajectory[:, k + 1] = self.A @ x + self.B @ z0 + self.a

        time = np.arange(steps + 1)
        if self.T is not None:
            time = time * self.T
        return trajectory, time

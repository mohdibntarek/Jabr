"""Exceptions raised by the Jabr Python wrapper."""

from __future__ import annotations

import numpy as np


class JabrError(Exception):
    """Base class for errors reported by libjabr or the Python wrapper."""


class DimensionMismatch(JabrError, ValueError):
    """Matrix/vector dimensions are incompatible."""


class InvalidArgument(JabrError, ValueError):
    """An argument was rejected by libjabr."""


class InvalidThreadCount(InvalidArgument):
    """The requested thread count is invalid for the workspace."""


class LinAlgError(JabrError, np.linalg.LinAlgError):
    """A factorization failed (singular or not positive definite).

    ``info`` is the 1-based pivot index reported by libjabr, or 0 when the
    solver did not report a pivot.
    """

    def __init__(self, message: str, info: int = 0):
        super().__init__(message)
        self.info = int(info)


class SingularError(LinAlgError):
    """A zero pivot was encountered during LU or LDLT factorization."""


class PosDefError(LinAlgError):
    """A non-positive pivot was encountered during Cholesky factorization."""


class ConvergenceError(LinAlgError):
    """An eigenvalue or SVD iteration did not converge."""


class ClosedWorkspaceError(InvalidArgument):
    """The workspace has already been closed."""

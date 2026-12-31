# Full Python example

The complete runnable Python example from `python/examples/usage.py` (run it
after installing the package with `python python/examples/usage.py`). It walks
through NumPy-style arrays and operators, dense factorization objects,
NumPy/SciPy-style convenience functions, explicit BLAS calls, and optional
complex support. See [Julia `LinearAlgebra`-inspired API](linearalgebra.md)
for structured views, `jabr.LinearAlgebra`, and in-place operations.

```python
# Jabr Python usage example. From the repository root:
#   python python/examples/usage.py       (after `pip install .`)
# The Zig-backed complex sections run when libjabr was built with c64
# (`zig build lib -Dtypes=all`); the Python package defaults to all types.
import numpy as np

import jabr

print("libjabr:", jabr.libpath(), "types:", ", ".join(jabr.available_tags()))

# ---------------------------------------------------------------------------
# NumPy-style arrays and operators. jabr.array returns a numpy.ndarray
# subclass whose @ uses Zig GEMM; all results are row-major arrays.
# ---------------------------------------------------------------------------
A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
C = jabr.matmul(A, B)
assert np.allclose(C, A @ B)
assert (jabr.array(A) @ B).flags.c_contiguous
print("A * B =", C)

# In-place updates with NumPy-style out= and alpha/beta options.
jabr.matmul(A, B, out=C, alpha=2.0, beta=1.0)
assert np.allclose(C, 3.0 * (A @ B))

# Zero-copy interop with NumPy layouts: transposes, Fortran arrays and strided
# views are fed straight to the Zig kernels; other layouts are copied.
G = A.T @ A
assert np.allclose(jabr.matmul(A.T, A), G)

# dot/vdot/norm and BLAS verbs accept array-like inputs.
x = np.array([1.0, 2.0, 3.0])
y = np.array([4.0, 5.0, 6.0])
assert np.isclose(jabr.dot(x, y), 32.0)
assert np.isclose(jabr.norm(x), np.linalg.norm(x))
assert np.isclose(jabr.vdot(x, y), np.vdot(x, y))

# ---------------------------------------------------------------------------
# Dense factorizations. Factor objects expose accessors, solves, reconstruction
# and determinants; pivots/permutations are 0-based and row-major like NumPy.
# ---------------------------------------------------------------------------
SPD = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
F = jabr.CholeskyFactor(SPD)
assert F.issuccess()
print("L =", F.L)
assert np.allclose(F.L @ F.L.T, SPD)
assert np.isclose(F.det(), 56.0)
rhs = np.array([1.0, 2.0, 3.0])
sol = F.solve(rhs)
assert np.allclose(SPD @ sol, rhs)
assert np.allclose(F.reconstruct(), SPD)

# NumPy/SciPy-style convenience functions.
assert np.allclose(jabr.solve(SPD, rhs), sol)
assert np.isclose(jabr.det(SPD), 56.0)
assert np.allclose(jabr.cholesky(SPD), F.L)
Q, R = jabr.qr(A)
assert np.allclose(Q @ R, A)
P, L, U = jabr.lu(SPD)
assert np.allclose(P @ L @ U, SPD)
assert np.allclose(jabr.solve_triangular(F.L, F.L @ rhs, lower=True), rhs, atol=1e-12)

# Unpivoted / Bunch-Kaufman LDLT (first/solve) and LQ (minimum norm).
Ld, Dd, perm = jabr.ldlt(SPD)
assert np.allclose(Ld @ Dd @ Ld.T, SPD[np.ix_(perm, perm)])
Lq, Qq = jabr.lq(A)
assert np.allclose(Lq @ Qq, A)

# Eigenvalues and singular values (NumPy-style and factor objects).
w, V = jabr.eigh(SPD)
assert np.allclose(SPD @ V, V * w)
w, V = jabr.eig(A[:, :2])  # general solver: complex unless all real
assert np.allclose(A[:, :2] @ V, V * w)
U, s, Vh = jabr.svd(A, full_matrices=False)
assert np.allclose((U * s) @ Vh, A)
E = jabr.LinearAlgebra.eigen(jabr.Symmetric(SPD))
assert E.hermitian and np.allclose(E.reconstruct(), SPD)

# ---------------------------------------------------------------------------
# BLAS levels 1-3 (explicit calls, row-major Python API).
# ---------------------------------------------------------------------------
assert np.isclose(jabr.blas.nrm2(x), np.sqrt(14.0))
z = np.zeros(3)
jabr.blas.axpy(2.0, x, z)
assert np.allclose(z, 2.0 * x)
assert np.allclose(jabr.gemv(A, B[:, 0]), A @ B[:, 0])
c = jabr.syrk(A)
assert np.allclose(np.triu(c), np.triu(A @ A.T))
T = np.array([[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 3.0, 4.0]])
X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
assert np.allclose(jabr.trsm(T, T @ X, uplo="L"), X, atol=1e-12)

# ---------------------------------------------------------------------------
# Optional complex support (compiled into libjabr with -Dtypes=all).
# ---------------------------------------------------------------------------
if jabr.has_type(np.complex128):
    H = np.array([[2.0, 1.0 + 1.0j], [1.0 - 1.0j, 3.0]], dtype=np.complex128)
    FH = jabr.CholeskyFactor(H)
    assert np.allclose(FH.reconstruct(), H)
    b = np.array([1.0 + 2.0j, 3.0 - 1.0j], dtype=np.complex128)
    assert np.allclose(H @ FH.solve(b), b)
    print("Complex example passed.")

print("All Python examples passed.")
```

# Dense and sparse factorizations, eigen/SVD

Factor objects mirror the Zig/Julia API while exposing row-major NumPy arrays
and 0-based permutations/pivots. Each constructor validates its input, copies
when needed and calls the Zig factorization kernels in `libjabr`; solves use
the Zig TRSM kernels. All factor arrays returned to Python are row-major.

## Factor objects

```python
import numpy as np
import jabr

A = np.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
F = jabr.CholeskyFactor(A)
print(F.L)                  # lower Cholesky factor
print(F.det())              # 56.0
b = np.array([1.0, 2.0, 3.0])
x = F.solve(b)              # A \ b
F.ldiv(b)                   # in-place solve
print(F.reconstruct())      # L @ L.H
```

| Constructor | Factor | Options (defaults) |
|---|---|---|
| `CholeskyFactor(a, uplo="U", check=True)` | `A = L @ L.H` | input triangle `U`/`L` (always Hermitian), `check` |
| `LDLTFactor(a, uplo="U", pivot=True, hermitian=None, check=True)` | `A[p, p] = L @ D @ L.H` | `pivot=True` is Bunch–Kaufman (1×1/2×2); `hermitian` defaults to true for complex input; `pivot=False` is unpivoted |
| `LUFactor(a, check=True)` | `A[p, :] = L @ U` | partial pivoting |
| `QRFactor(a, pivot=False, full=False)` | `A[:, p] = Q @ R` | optional Buser–Golub column pivoting; `full=True` gives an `m × m` `Q` and an `m × n` `R` (zero rows below `min(m, n)`) |
| `LQFactor(a)` | `A = L @ Q` | computed from the QR of `A.H` |
| `TriangularFactor(view)` | `A = view` | returned by `factorize` for triangular/packed-triangular views |
| `EigenFactor(a, uplo="U", hermitian=None, vectors=True)` | `A @ V = V @ diag(w)` | Hermitian solver (real ascending `w`, orthonormal `V`) for `Symmetric`/`Hermitian`/packed views or `hermitian=True`; general solver (complex eigenpairs) otherwise |
| `SVDFactor(a, full=False, vectors=True)` | `A = U @ diag(S) @ Vt` | thin factors by default, square orthogonal/unitary factors with `full=True`; `S` descending |

All factor constructors accept dense arrays, `Symmetric`/`Hermitian` views
(Cholesky/LDLT read only the stored triangle) and packed symmetric/Hermitian
matrices, plus `threads=None`, `workspace=None` and `dtype=None`. With
`check=True` (the default), a singular pivot raises `jabr.SingularError` and a
non-positive Cholesky pivot raises `jabr.PosDefError`. Both subclass
`jabr.LinAlgError`, which subclasses `numpy.linalg.LinAlgError`, and carry the
1-based failing pivot in `.info`. With `check=False` the partial factor is
returned, `.issuccess()` is false and `.info` reports the pivot.

### Accessors and methods

| Factor | Accessors / fields |
|---|---|
| `CholeskyFactor` | `.L`, `.U` (`L.H`), `.factors`, `.info`, `.uplo` |
| `LDLTFactor` | `.L` (unit lower), `.D`, `.p`/`.perm` (0-based), `.block2`, `.hermitian`, `.info`, `.uplo` |
| `LUFactor` | `.L`, `.U`, `.factors`, `.p`/`.perm` (0-based), `.ipiv`/`.piv` (0-based row swaps), `.info` |
| `QRFactor` | `.Q`, `.R`, `.factors`, `.tau`, `.p`/`.perm` (0-based column permutation), `.pivoted`, `.full`, `.info` |
| `LQFactor` | `.L`, `.Q`, `.factors`, `.qr`, `.info` |
| `EigenFactor` | `.values`, `.vectors` (columns), `.hermitian`, `.info`; unpacks as `w, V = F` |
| `SVDFactor` | `.U`, `.S`, `.Vt`, `.V` (`Vt.H`), `.full`, `.info`; unpacks as `U, S, Vt = F` |

Common methods:

- `F.solve(b, trans="N", threads=None, workspace=None)` — allocating solve.
  `trans` is `"N"`, `"T"`, `"C"` or `"J"` (transposed/conjugated solves are
  supported by all dense factors; transposed LQ requires a square factor). A
  1-D `b` returns a 1-D result; a 2-D `b` keeps its columns. LU requires a
  square factor; QR supports tall/square least-squares solves (`m >= n`); LQ
  supports wide/square minimum-norm solves (`m <= n`).
- `F.ldiv(x, out=None, trans="N", threads=None, workspace=None)` — solve in
  place returning `x`, or write into `out` (which may be `x` or a distinct
  array of exactly the factor's dtype, leaving `x` unchanged). `x` has `n` rows for Cholesky/LDLT/LU, `m`
  rows for QR (the solution is written to the leading `n` rows) and `n` rows
  for LQ (the right-hand side occupies the leading `m` rows). Solving in
  place needs a writable array of the factor's dtype: another dtype raises
  `InvalidArgument` (the solution would be narrowed or computed from a
  narrowed copy) and a list raises `TypeError`; use `F.solve` or `out=` to
  get a converted result.
- `F.reconstruct()` — materialize the original matrix (unpermuting pivoted
  factors), row-major. `EigenFactor` and `SVDFactor` need their vectors
  (`vectors=True`, the default).
- `F.det()` — determinant for square factors; rectangular LU/QR/LQ factors
  raise `DimensionMismatch`.
- `F.issuccess()` — whether `info == 0`.
- `jabr.bunchkaufman(a, ...)` — `LDLTFactor` with Bunch–Kaufman pivoting.
- `jabr.factorize(a, assume_a=None, ...)` — choose a factor: LU for dense,
  Cholesky/LDLT for `assume_a="pos"`/`"sym"`/`"her"` (`"sym"` is complex
  symmetric, `"her"` Hermitian), LDLT for structured
  symmetric/Hermitian/packed views, `TriangularFactor` for triangular views.

`LDLTFactor` pivoted and unpivoted factors both reconstruct and solve; the
permutation `p` satisfies `A[p, p] == L @ D @ L.H` (or `L @ D @ L.T` for
complex symmetric input with `hermitian=False`).

## NumPy/SciPy-style functions

| Function | Result / convention |
|---|---|
| `jabr.cholesky(a, lower=True, *, upper=None, uplo="U", ...)` | Lower factor `L` (or upper `U = L.H` with `upper=True` as in NumPy 2, or `lower=False`; contradictory values raise). |
| `jabr.qr(a, mode="reduced", pivot=False, ...)` | `(Q, R)` (`mode='reduced'`, `'complete'`, or just `R` with `mode='r'`); with `pivot=True` returns `(Q, R, p)` (`(R, p)` for `mode='r'`) where `p` is 0-based and `a[:, p] == Q @ R`. |
| `jabr.lu(a, ...)` | `(P, L, U)` with `a == P @ L @ U`. |
| `jabr.ldlt(a, ...)` / `jabr.ldl(a, lower=True, ...)` | `(L, D, p)` with `a[p, p] == L @ D @ L.H` and 0-based `p`. |
| `jabr.lq(a, ...)` | `(L, Q)` with `a == L @ Q`. |
| `jabr.lu_factor(a, ...)` / `jabr.lu_solve((lu, piv), b, trans="N")` | SciPy-style compact LU and solve; `piv` is 0-based. |
| `jabr.cho_factor(a, lower=False, ...)` / `jabr.cho_solve((c, lower), b)` | SciPy-style Cholesky factor pair and solve. |
| `jabr.solve(a, b, assume_a=None, trans="N", ...)`, `jabr.inv(a)`, `jabr.det(a)`, `jabr.slogdet(a)` | NumPy-style derived operations (LU by default; `assume_a="pos"`/`"spd"` uses Cholesky, `"sym"`/`"her"` uses LDLT; structured triangular views use TRSM). |
| `jabr.logabsdet(a)` | Julia-order `(logabs, sign)` (reverse of `slogdet`). |
| `jabr.logdet(a)` | Log-determinant (raises `ValueError` for negative real determinants). |
| `jabr.eig(a)` / `jabr.eigvals(a)` | General eigenpairs `(w, v)` / eigenvalues, complex also for real input (like `numpy.linalg.eig` in NumPy >= 2.6). Stacked `(..., M, M)` input is decomposed per matrix (also for `eigh`, `svd`, `cond`, `pinv`). |
| `jabr.eigh(a, UPLO="L")` / `jabr.eigvalsh(a, UPLO="L")` | Symmetric/Hermitian eigenpairs / eigenvalues from the `UPLO` triangle (a `jabr.Symmetric`/`Hermitian` view uses its own triangle instead): real ascending `w`, orthonormal `v`. |
| `jabr.svd(a, full_matrices=True, compute_uv=True)` / `jabr.svdvals(a)` | `(U, S, Vh)` like `numpy.linalg.svd` (thin with `full_matrices=False`), or the descending singular values. |
| `jabr.cond(a, p=None)`, `jabr.matrix_rank(a, tol=None)`, `jabr.pinv(a, rcond=None)` | Condition number, numerical rank and pseudo-inverse from Jabr's SVD (NumPy's default tolerances). |

```python
import numpy as np
import jabr

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
Q, R = jabr.qr(A)
assert np.allclose(Q @ R, A)

Q, R, p = jabr.qr(A, pivot=True)
assert np.allclose(Q @ R, A[:, p])       # p is 0-based

P, L, U = jabr.lu(A)
assert np.allclose(P @ L @ U, A)

F = jabr.QRFactor(A.T, pivot=True)       # tall: QR solves need rows >= cols
x = F.solve(np.array([1.0, 2.0, 3.0]))   # least-squares solution
assert x.shape == (2,)

F = jabr.LQFactor(A)                     # wide: LQ gives the minimum-norm solution
x = F.solve(np.array([1.0, 2.0]))
assert x.shape == (3,) and np.allclose(A @ x, [1.0, 2.0])
```

## Eigenvalues and singular values

```python
import numpy as np
import jabr

S = np.array([[2.0, 1.0], [1.0, 2.0]])
w, V = jabr.eigh(S)                      # real ascending: [1.0, 3.0]
assert np.allclose(S @ V, V * w)

A = np.array([[0.0, -1.0], [1.0, 0.0]])
w, V = jabr.eig(A)                       # complex: ±1j
assert np.allclose(A @ V, V * w)

B = np.array([[3.0, 0.0], [4.0, 5.0], [0.0, 0.0]])
U, s, Vh = jabr.svd(B, full_matrices=False)
assert np.allclose((U * s) @ Vh, B)

F = jabr.LinearAlgebra.eigen(jabr.Symmetric(S))   # EigenFactor (Hermitian solver)
assert F.hermitian and np.allclose(F.reconstruct(), S)
```

The Hermitian solver uses Householder tridiagonalization and a
divide-and-conquer tridiagonal eigensolver; the general solver uses a
Hessenberg reduction and shifted QR iterations; the SVD uses Householder
bidiagonalization. An iteration that does not converge raises
`jabr.ConvergenceError` (a `jabr.LinAlgError`). NumPy has no complex
`float16`, so general (non-symmetric) eigen of a `float16` matrix raises
`TypeError`; symmetric eigen and SVD support `float16`.

Dense factorization inputs accept the same array-like objects as the rest of
the package (NumPy arrays, Fortran/strided views, PyTorch CPU tensors, SciPy
sparse matrices, ...). Complex Cholesky requires a complex build of `libjabr`;
see [Arrays and interop](arrays.md#supported-scalar-types).

## Sparse factorizations

`SparseCholeskyFactor`, `SparseLDLTFactor`, `SparseLUFactor` and
`SparseQRFactor` factor a sparse matrix once into an opaque native handle and
then solve any number of right-hand sides.

**Input.** The constructors take a `jabr.SparseCSC` or a SciPy CSC
matrix/array, passed to libjabr without copying.

**Right-hand sides.** The sparse solve ABI takes contiguous columns, which
are passed without copying: a contiguous 1-D vector or a 2-D array with unit
row stride (Fortran order, or column slices of it). Other layouts (C-order
2-D arrays, strided vectors) raise `jabr.InvalidArgument` naming
`np.asfortranarray(b)` / `np.ascontiguousarray(b)`; a list or another dtype
is converted into a new array. `solve` returns a column-major result.
`ldiv` solves in place for square factors; a tall `SparseQRFactor` needs
`out=` (the solution fills its leading `cols` rows) or `solve`.
`jabr.SparseCSC(data, indices, indptr, shape)` (aliases `values`, `rowval`,
`colptr`) wraps contiguous 1-D NumPy arrays of the ABI types (`np.intp`
indices, float or complex values) as is; keep them alive and unmodified while
the matrix or a factorization being built uses them. Anything that would need a
copy raises `TypeError` naming the explicit conversion: lists or other index
dtypes (`np.asarray(x, dtype=np.intp)`), dense arrays, SciPy CSR/COO or SciPy
matrices with 32-bit indices (`jabr.as_sparse_csc(A)`, which copies). The CSC
rules are the same for every input:

- indices are **0-based**; `indptr` has `cols + 1` entries, starts at 0 and
  ends at `nnz`, and every row index lies in `[0, rows)`;
- row indices must be strictly ascending within each column (canonical form):
  unsorted or duplicate rows raise `jabr.InvalidArgument` naming
  `jabr.canonicalize_csc`, including SciPy matrices in non-canonical form
  (`A.sum_duplicates()` / `A.sort_indices()` also fix those);
- `jabr.canonicalize_csc(data, indices, indptr, shape)` (or
  `jabr.canonicalize_csc(A)` for a SciPy matrix or `SparseCSC`) returns a new
  canonical `SparseCSC`: each column sorted and duplicate rows summed, like
  SciPy's `sum_duplicates`; the inputs are never modified. SciPy's COO to CSC
  conversion also sums duplicates.

Values use the usual dtype promotion (`float32`, `float64`, `complex64`,
`complex128`, as built into `libjabr`); `dtype=` forces one.

| Constructor | Factorization | Input |
|---|---|---|
| `SparseCholeskyFactor(a, check=True)` | `A = L Lᴴ` | square Hermitian positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage raises `InvalidArgument` |
| `SparseLDLTFactor(a)` | `A = L D Lᴴ`, unpivoted | square symmetric/Hermitian, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot raises `SingularError` even for a nonsingular indefinite matrix |
| `SparseLUFactor(a)` | `A = P L U` | square, partial pivoting |
| `SparseQRFactor(a)` | Householder QR | `rows >= cols`; tall systems are solved in the least-squares sense (not rank revealing) |

All constructors also take `workspace=None`, `threads=None` and `dtype=None`.
`F.solve(b)` accepts a vector or a matrix (solved column by column) and
`F.ldiv(b)` solves in place; only `trans="N"` is supported. `F.close()` (or a
`with` block) frees the handle early; otherwise it is freed when the factor is
garbage collected, and solving a closed factor raises `InvalidArgument`.

Failures raise `PosDefError` (checked Cholesky), `SingularError`,
`DimensionMismatch` or `InvalidArgument`; NaN or Inf values raise `InvalidArgument`.
With `check=False`, Cholesky replaces
non-positive pivots instead of failing: the factor is returned, `F.info` is the
1-based column of the first such pivot and `F.issuccess()` is false. Such a
factor does not represent `a` and its solves are meaningless.

```python
import numpy as np
import jabr

# Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
A = jabr.SparseCSC(
    np.array([4.0, 1.0, 4.0, 1.0, 4.0]),
    np.array([0, 1, 1, 2, 2], dtype=np.intp),
    np.array([0, 2, 4, 5], dtype=np.intp),
    (3, 3),
)
with jabr.SparseCholeskyFactor(A) as F:
    print(F.solve(np.array([1.0, 2.0, 3.0])))   # [0.17857143 0.28571429 0.67857143]

T = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
with jabr.SparseQRFactor(jabr.as_sparse_csc(T)) as Q:
    print(Q.solve(np.array([1.0, 2.0, 2.0, 4.0])))   # least squares: [0.9 0.9]

F = jabr.SparseCholeskyFactor(jabr.as_sparse_csc(np.diag([1.0, -1.0])), check=False)
print(F.info, F.issuccess())   # 2 False
F.close()
```

# Dense and sparse factorizations (Mojo)

`Workspace` methods return factor structs with Julia-style accessors, solves,
reconstruction and determinants. Pivots and permutations are **0-based**.

## Entry points

| Call | Result |
|---|---|
| `ws.cholesky(a)` | `CholeskyFactor` |
| `ws.ldlt(a)` / `ws.ldlt(a, True)` | `LDLTFactor` (unpivoted when `True`) |
| `ws.lu(a)` | `LUFactor` |
| `ws.qr(a)` / `ws.qr(a, True)` | `QRFactor` (column-pivoted when `True`) |
| `ws.lq(a)` | `LQFactor` |
| `ws.eigen_sym(a)` / `ws.eigen_sym(a, True)` | `SymEigenFactor` (reads the upper triangle, or the lower when `True`) |
| `ws.eigen(a)` | `EigenFactor` (general matrix, complex results) |
| `ws.svd(a)` / `ws.svd(a, True)` | `SVDFactor` (thin, or full when `True`) |
| `ws.eigvals_sym(a)`, `ws.eigvals(a)`, `ws.svdvals(a)` | values only (no vectors computed) |

## Factor structs

- `CholeskyFactor`: `l()`, `u()`, `factors()`, `solve_mat`, `solve_vec`,
  `reconstruct`, `det`, `success`.
- `LUFactor`: `l()`, `u()`, `p()`, `ipiv()`, `factors()`, `solve_mat`,
  `solve_vec`, `reconstruct`, `det`.
- `QRFactor`: `q()`, `q_full()`, `r()`, `p()`, `tau()`, `factors()`,
  `solve_mat`, `solve_vec`, `reconstruct`, `det`.
- `LDLTFactor`: `l()`, `d_matrix()`, `p()`, `block2()`, `solve_mat`,
  `solve_vec`, `reconstruct`, `det`.
- `LQFactor`: `l()`, `q()`, `solve_mat`, `solve_vec`, `reconstruct`, `det`.
- `SymEigenFactor`: `values()` (ascending), `vectors()`, `hermitian()`
  (`True`), `reconstruct` (`V*diag(values)*V^T`), `success`.
- `EigenFactor`: complex results split into real and imaginary parts:
  `values_re()`, `values_im()`, `vectors_re()`, `vectors_im()`,
  `hermitian()` (`False`), and `reconstruct()`, which returns the
  `(real, imaginary)` parts of `V*diag(values)*inv(V)`.
- `SVDFactor`: `u()`, `s()` (descending), `vt()`, `v()`, `full()`,
  `reconstruct` (`U*diag(S)*Vt`), `success`.

```mojo
from jabr import Workspace, array

var spd = array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
var ws = Workspace(2)
var chol = ws.cholesky(spd)
print(chol.success(), chol.det())
var x = chol.solve_vec(List[Float64]([1.0, 2.0, 3.0]))
print(x, chol.reconstruct())

var wide = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
var qr = ws.qr(wide, True)
print(len(qr.p()), qr.reconstruct())

var sym = ws.eigen_sym(spd)
print(sym.values(), sym.reconstruct())
var gen = ws.eigen(array([[0.0, -1.0], [1.0, 0.0]]))
print(gen.values_re(), gen.values_im())  # eigenvalues are +/- i
var svd = ws.svd(wide)
print(svd.s(), svd.u(), svd.vt())
```

## Solving and errors

`ws.solve(a, b)` and `ws.solve_vec(a, b)` use LU with partial pivoting.
`ws.solve_triangular`/`solve_triangular_vec` accept a `lower` flag. Factor
methods raise Mojo `Error` on invalid dimensions or failed solves; check
`success()` on factor objects to detect singularity or indefiniteness.

The eigen/SVD routines raise an `Error` when the iteration fails to converge;
test for that case with `is_no_convergence(e)` (exported from `jabr`).

## Sparse factorizations

`sparse_cholesky(a, check=True)`, `sparse_ldlt(a)`, `sparse_lu(a)` and
`sparse_qr(a)` (also `ws.sparse_cholesky`, `ws.sparse_ldlt`, `ws.sparse_lu`,
`ws.sparse_qr`) factor a double-precision `SparseCSC` once into an opaque
native handle (`SparseFactor`) and then solve any number of right-hand sides.

**Input.** `SparseCSC(rows, cols, colptr^, rowval^, data^)` holds 0-based CSC
arrays (`List[UInt]`, `List[UInt]`, `List[Float64]`; `nnz` is `len(data)`),
which the factor functions pass to libjabr in place (no copy): `colptr` has
`cols + 1` entries starting at 0 and ending at `nnz`, and every row index is in
`[0, rows)`. Row indices must be strictly ascending within each column:
unsorted or duplicate rows raise an error naming `sparse_canonicalize`, which
returns a new canonical `SparseCSC` (each column sorted, duplicate rows summed)
without modifying its input. `sparse_from_dense(m)` builds a `SparseCSC` from
the nonzeros of a dense `Matrix`.

| Call | Factorization | Input |
|---|---|---|
| `sparse_cholesky(a, check=True)` | `A = L Lᵀ` | square symmetric positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage raises |
| `sparse_ldlt(a)` | `A = L D Lᵀ`, unpivoted | square symmetric, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot raises (singular) even for a nonsingular indefinite matrix |
| `sparse_lu(a)` | `A = P L U` | square, partial pivoting |
| `sparse_qr(a)` | Householder QR | `rows >= cols`; tall systems are solved in the least-squares sense (not rank revealing) |

`f.solve_vec(b)` and `f.solve_mat(B)` (column by column) support repeated
solves; `f.success()` and `f.info()` describe the factor. The handle is freed
when the factor is destroyed or earlier with `f.free()`; solving a freed factor
raises. Failures raise an `Error` with the native status message; NaN or Inf
values raise an invalid-argument error. With
`check=False`, Cholesky replaces non-positive pivots instead of failing:
`f.info()` is the 1-based column of the first such pivot and `f.success()` is
`False`; such a factor does not represent `A` and its solves are meaningless.

```mojo
from jabr import SparseCSC, array, sparse_cholesky, sparse_from_dense, sparse_qr

# Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
var colptr = List[UInt]()
for p in [0, 2, 4, 5]:
    colptr.append(UInt(p))
var rowval = List[UInt]()
for r in [0, 1, 1, 2, 2]:
    rowval.append(UInt(r))
var a = SparseCSC(3, 3, colptr^, rowval^, List[Float64]([4.0, 1.0, 4.0, 1.0, 4.0]))
var chol = sparse_cholesky(a)
print(chol.solve_vec(List[Float64]([1.0, 2.0, 3.0])))  # [0.1786, 0.2857, 0.6786]

var t = sparse_from_dense(array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]]))
var qr = sparse_qr(t)
print(qr.solve_vec(List[Float64]([1.0, 2.0, 2.0, 4.0])))  # least squares: [0.9, 0.9]

var u = sparse_cholesky(sparse_from_dense(array([[1.0, 0.0], [0.0, -1.0]])), check=False)
print(u.info(), u.success())  # 2 False
```

Next: [NumPy-style API](numpy.md).

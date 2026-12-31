# Dense factorizations (Fortran)

## Entry points

The `jabr` module provides factor derived types with type-bound procedures.
All factor constructors are methods on `workspace`:

| Call | Result |
|---|---|
| `ws%cholesky(a)` | `cholesky_factor` |
| `ws%lu(a)` / `ws%lu(a, check=.false.)` | `lu_factor` with partial pivoting; `check=.false.` factors a singular matrix to completion |
| `ws%qr(a)` / `ws%qr(a, .true.)` | `qr_factor`; `.true.` enables column pivoting |
| `ws%ldlt(a)` / `ws%ldlt(a, .true.)` | `ldlt_factor`; `.true.` selects unpivoted |
| `ws%lq(a)` | `lq_factor` |
| `ws%eigen_sym(a [, lower, vectors])` | `sym_eigen_factor`; real ascending eigenvalues of a symmetric matrix (upper triangle read unless `lower=.true.`) |
| `ws%eigen(a [, vectors])` | `eigen_factor`; complex eigenvalues/eigenvectors of a general square matrix |
| `ws%svd(a [, full, vectors])` | `svd_factor`; thin unless `full=.true.` |

Values-only helpers return arrays directly: `ws%eigvals_sym(a [, lower])`
(real ascending), `ws%eigvals(a)` (`complex(c_double_complex)`) and
`ws%svdvals(a)` (descending).

## Factor objects

- `cholesky_factor`: `l()`, `u()`, `factors()`, generic `solve` for vectors or
  matrices, `reconstruct()`, `det()`, `success()`, `info()`, `status()`.
- `lu_factor`: `l()`, `u()`, `factors()`, `p()`, `ipiv()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `qr_factor`: `q()`, `q_full()`, `r()`, `factors()`, `tau_vec()`, `p()`,
  `solve(...)`, `reconstruct()`, `det()`.
- `ldlt_factor`: `l()`, `d_matrix()`, `p()`, `block2_vec()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `lq_factor`: `l()`, `q()`, `factors()`, `solve(...)`, `reconstruct()`,
  `det()`.
- `sym_eigen_factor`: `values()`, `vectors()` (orthonormal columns),
  `hermitian()` (`.true.`), `reconstruct()` (`V * diag(w) * V^T`).
- `eigen_factor`: `values()` and `vectors()` as `complex(c_double_complex)`
  arrays (unit-norm columns; a real matrix's conjugate pairs are adjacent with
  the positive imaginary part first), `hermitian()` (`.false.`),
  `reconstruct()` (complex `V * diag(w) * inv(V)`).
- `svd_factor`: `u()`, `s()`, `vt()`, `v()`, `full()`, `reconstruct()`
  (`U(:, 1:k) * diag(S) * Vt(1:k, :)`). Thin factors have `k = min(m, n)`
  columns in `u()` and rows in `vt()`; full factors make both square.

All factor objects also provide `success()`, `info()` and `status()`.

Pivots and permutations are 0-based C indices.

`ws%lu` always factors to completion. For a singular matrix a checked
`ws%lu(a)` reports `JABR_SINGULAR` through `status()`, and `det()` is 0, or NaN
when a pivot is NaN or a zero pivot meets an infinite one.

```fortran
use, intrinsic :: iso_c_binding, only: c_double
use jabr
implicit none
type(workspace) :: ws
real(c_double), allocatable :: spd(:,:), solution(:)
type(cholesky_factor) :: chol
type(qr_factor) :: qr

spd = reshape([4.0_c_double, 1.0_c_double, 0.0_c_double, &
               1.0_c_double, 4.0_c_double, 1.0_c_double, &
               0.0_c_double, 1.0_c_double, 4.0_c_double], [3, 3])
call ws%init(2)
chol = ws%cholesky(spd)
solution = chol%solve([1.0_c_double, 2.0_c_double, 3.0_c_double])
print *, "success =", chol%success(), "det =", chol%det()
print *, "solve =", solution, "reconstruct =", chol%reconstruct()

qr = ws%qr(spd, .true.)
print *, "pivoted =", qr%p(), "R =", qr%r()
call ws%destroy()
```

```fortran
type(sym_eigen_factor) :: eig
type(svd_factor) :: sv

call ws%init(1)
eig = ws%eigen_sym(spd)               ! real ascending eigenvalues
print *, "w =", eig%values(), "V =", eig%vectors()
sv = ws%svd(spd(1:2, :))              ! thin SVD of a 2 x 3 matrix
print *, "S =", sv%s(), "Vt shape =", shape(sv%vt())
print *, "complex eigenvalues =", ws%eigvals(spd)
call ws%destroy()
```

## Solving and errors

`ws%solve(a, b)` and `solve` on factors accept matrix or vector right-hand
sides. Factoring a singular or non-positive-definite matrix returns a factor
with `success() == .false.` and a nonzero `status()`/`info()` instead of
stopping the program; solving with a failed factor reports an error. Check
`success()`/`status()` after factorization to handle these cases yourself.
Eigen and SVD factors work the same way: a non-square eigen input gives
`JABR_DIMENSION_MISMATCH` and a failed iteration gives `JABR_NO_CONVERGENCE`.
Their accessors stop the program on a failed factor. `vectors()`, `u()` and
`vt()` also stop on a factor built with `vectors=.false.`.

Next: [NumPy-style API](numpy.md).

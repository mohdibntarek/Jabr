# Dense and sparse factorizations (Fortran)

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
stopping the program; solving with a failed factor reports an error. This
includes an unchecked `ws%lu(a, check=.false.)` of a singular matrix: its
`status()` stays `JABR_OK` but `info()` is nonzero, so `success()` is
`.false.` and solves stop with `JABR_SINGULAR` (`det()` still reads the
complete factor and returns 0). Check
`success()`/`status()` after factorization to handle these cases yourself.
Eigen and SVD factors work the same way: a non-square eigen input gives
`JABR_DIMENSION_MISMATCH` and a failed iteration gives `JABR_NO_CONVERGENCE`.
Their accessors stop the program on a failed factor. `vectors()`, `u()` and
`vt()` also stop on a factor built with `vectors=.false.`.

## Sparse factorizations

`jabr_sparse_cholesky(a [, check])`, `jabr_sparse_ldlt(a)`,
`jabr_sparse_lu(a)` and `jabr_sparse_qr(a)` factor a double-precision
`sparse_csc` once into an opaque native handle (`sparse_factor`) and then solve
any number of right-hand sides.

**Input.** `sparse_csc` holds the C ABI arrays directly: `rows`, `cols`,
`nnz`, `colptr(cols + 1)` and `rowval(nnz)` (`integer(c_size_t)`, **0-based**)
and `data(nnz)`; the factor constructors pass them to libjabr in place (no
copy). `colptr` starts at 0 and ends at `nnz`, and every row index is in
`[0, rows)`. Row indices must be strictly ascending within each column:
unsorted or duplicate rows give status `JABR_INVALID_ARGUMENT`, and solving
such a factor stops with a message naming `jabr_sparse_canonicalize(a)`, which
returns a new canonical `sparse_csc` (each column sorted, duplicate rows
summed) without modifying `a`. `jabr_sparse_from_dense(a)` builds a
`sparse_csc` from the nonzeros of a dense array.

| Call | Factorization | Input |
|---|---|---|
| `jabr_sparse_cholesky(a [, check])` | `A = L Lᵀ` | square symmetric positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage gives `JABR_INVALID_ARGUMENT` |
| `jabr_sparse_ldlt(a)` | `A = L D Lᵀ`, unpivoted | square symmetric, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot gives `JABR_SINGULAR` even for a nonsingular indefinite matrix |
| `jabr_sparse_lu(a)` | `A = P L U` | square, partial pivoting |
| `jabr_sparse_qr(a)` | Householder QR | `rows >= cols`; tall systems are solved in the least-squares sense (not rank revealing) |

The constructors do not stop the program on failure: check `f%status()`
(`JABR_OK`, `JABR_NOT_POSITIVE_DEFINITE`, `JABR_SINGULAR`,
`JABR_DIMENSION_MISMATCH`, `JABR_INVALID_ARGUMENT`) or `f%success()`; NaN or
Inf values give `JABR_INVALID_ARGUMENT`. The
generic `f%solve(b)` (also `jabr_sparse_solve(f, b)`) takes a vector or a
matrix (column by column) and stops the program on a failed or freed factor.
`sparse_factor` has no finalizer: call `f%free()` (or `jabr_sparse_free(f)`)
to release the handle. Assignment (`g = f`) shares the factor: freeing it
through any copy frees it for all of them, and later solves through any copy
stop with an error instead of using freed memory. That check is not
synchronized: solves through one factor (or its copies) may run concurrently,
but `free` must not race with them or with another `free`.
With `check=.false.`, Cholesky replaces non-positive
pivots instead of failing: `f%status()` is `JABR_OK`, `f%info()` is the
1-based column of the first such pivot and `f%success()` is `.false.`; such a
factor does not represent `A` and its solves are meaningless.

```fortran
use, intrinsic :: iso_c_binding, only: c_double, c_size_t
use jabr
type(sparse_csc) :: a, d
type(sparse_factor) :: f, q, u
real(c_double), allocatable :: x(:)

! Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
a%rows = 3
a%cols = 3
a%nnz = 5
a%colptr = [0_c_size_t, 2_c_size_t, 4_c_size_t, 5_c_size_t]
a%rowval = [0_c_size_t, 1_c_size_t, 1_c_size_t, 2_c_size_t, 2_c_size_t]
a%data = [4.0_c_double, 1.0_c_double, 4.0_c_double, 1.0_c_double, 4.0_c_double]
f = jabr_sparse_cholesky(a)
x = f%solve([1.0_c_double, 2.0_c_double, 3.0_c_double])   ! 0.1786 0.2857 0.6786
call f%free()

q = jabr_sparse_qr(jabr_sparse_from_dense(reshape([1.0_c_double, 1.0_c_double, &
    1.0_c_double, 1.0_c_double, 0.0_c_double, 1.0_c_double, 2.0_c_double, &
    3.0_c_double], [4, 2])))
x = q%solve([1.0_c_double, 2.0_c_double, 2.0_c_double, 4.0_c_double])   ! least squares: 0.9 0.9
call q%free()

d = jabr_sparse_from_dense(reshape([1.0_c_double, 0.0_c_double, 0.0_c_double, &
    -1.0_c_double], [2, 2]))
u = jabr_sparse_cholesky(d, check=.false.)
print *, u%status() == JABR_OK, u%info(), u%success()   ! T 2 F
call u%free()
```

Next: [NumPy-style API](numpy.md).

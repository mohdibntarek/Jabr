# Dense factorizations (Fortran)

## Entry points

The `jabr` module provides factor derived types with type-bound procedures.
All factor constructors are methods on `workspace`:

| Call | Result |
|---|---|
| `ws%cholesky(a)` | `cholesky_factor` |
| `ws%lu(a)` | `lu_factor` with partial pivoting |
| `ws%qr(a)` / `ws%qr(a, .true.)` | `qr_factor`; `.true.` enables column pivoting |
| `ws%ldlt(a)` / `ws%ldlt(a, .true.)` | `ldlt_factor`; `.true.` selects unpivoted |
| `ws%lq(a)` | `lq_factor` |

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

Pivots and permutations are 0-based C indices.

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

## Solving and errors

`ws%solve(a, b)` and `solve` on factors accept matrix or vector right-hand
sides. Factoring a singular or non-positive-definite matrix returns a factor
with `success() == .false.` and a nonzero `status()`/`info()` instead of
stopping the program; solving with a failed factor reports an error. Check
`success()`/`status()` after factorization to handle these cases yourself.

Next: [NumPy-style API](numpy.md).

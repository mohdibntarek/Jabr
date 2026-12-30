# Dense factorizations (Fortran)

The `jabr` module provides factor derived types with type-bound procedures:

- `cholesky_factor`: `l()`, `u()`, `factors()`, generic `solve` for vectors or
  matrices, `reconstruct()`, `det()`, `success()`, `info()`, `status()`.
- `lu_factor`: `l()`, `u()`, `factors()`, `p()`, `ipiv()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `qr_factor`: `q()`, `q_full()`, `r()`, `factors()`, `tau_vec()`, `p()`,
  `solve(...)`, `reconstruct()`, `det()`; use `ws%qr(a, .true.)` for column
  pivoting.
- `ldlt_factor`: `l()`, `d_matrix()`, `p()`, `block2_vec()`, `solve(...)`,
  `reconstruct()`, `det()`; use `ws%ldlt(a, .true.)` for unpivoted.
- `lq_factor`: `l()`, `q()`, `factors()`, `solve(...)`, `reconstruct()`,
  `det()`.

Factoring a singular or non-positive-definite matrix returns a factor with
`success() == .false.` and a nonzero `status()`/`info()` instead of stopping
the program; solving with a failed factor reports an error. Pivots and
permutations are 0-based.

Next: [NumPy-style API](numpy.md).

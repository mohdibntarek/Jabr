# NumPy-style API (Fortran)

Use module `jabr_numpy` when you prefer NumPy-style names. Because both
modules export similar names, `use` one or the other in a given program unit.

```fortran
use, intrinsic :: iso_c_binding, only: c_double
use jabr_numpy
implicit none

real(c_double), allocatable :: a(:,:), b(:,:), c(:,:), q(:,:), r(:,:)
integer, allocatable :: p(:)

a = array([1.0_c_double, 4.0_c_double, 2.0_c_double, &
           5.0_c_double, 3.0_c_double, 6.0_c_double], 2, 3)
b = array([1.0_c_double, 0.0_c_double, 1.0_c_double, &
           0.0_c_double, 1.0_c_double, 1.0_c_double], 3, 2)
c = matmul(a, b)
call qr(a, q, r)
print *, "C =", c, "Q shape =", shape(q), "R shape =", shape(r)
```

## Creation

- `zeros(rows, cols)`, `ones(rows, cols)`, `eye(n)`
- `array(values, rows, cols)` — column-major flat data
- `matmul(a, b)` and matrix-vector `matmul(a, x)`

## Products and reductions

Generic `matmul` (matrix-matrix and matrix-vector), generic `dot`, `vdot`,
`outer`, generic `norm` (vector or Frobenius/flat matrix), `trace`, generic
`solve`, generic `solve_triangular`, `inv`, `det`, and the subroutine
`slogdet(a, sign, logabsdet)`.

## Factorizations

- `cholesky(a [, lower])` returns the triangular factor.
- Subroutines `qr(a, q, r)`, `qr_pivoted(a, q, r, p)`, `lu(a, p, l, u)` and
  `lq(a, l, q)`.
- `ldlt(a)` returns an `ldlt_factor`.

## Eigenvalues and singular values

- `call eig(a, w, v)`: complex eigenvalues `w` and unit-norm eigenvectors `v`
  (`complex(c_double_complex)`); `eigvals(a)` returns `w` only.
- `call eigh(a, w, v [, lower])`: real ascending eigenvalues and orthonormal
  eigenvectors of a symmetric matrix. It reads the lower triangle by default,
  like NumPy's `UPLO="L"`. `eigvalsh(a [, lower])` returns `w` only.
- `call svd(a, u, s, vh [, full_matrices])`: `a = u(:, 1:k) * diag(s) * vh(1:k, :)`.
  `u` and `vh` are square unless `full_matrices=.false.`. `svdvals(a)` returns
  `s` only.
- `cond(a)`: 2-norm condition number `s(1) / s(k)` (`+Inf` when the smallest singular value is exactly zero).
- `matrix_rank(a [, tol])`: singular values above `tol`; the default is
  `s(1) * max(m, n) * epsilon`.
- `pinv(a [, rcond])`: Moore–Penrose pseudo-inverse via the thin SVD; the
  default `rcond` is NumPy's `1e-15`.

An explicit `tol` or `rcond` must be non-negative; a negative value stops
the program with an error (Fortran has optional arguments, so there is no
negative "use the default" sentinel as in Go or C++).

```fortran
real(c_double), allocatable :: w(:), v(:,:), u(:,:), s(:), vh(:,:)
call eigh(array([2.0_c_double, 1.0_c_double, 1.0_c_double, 2.0_c_double], 2, 2), w, v)
call svd(a, u, s, vh, full_matrices=.false.)
print *, "w =", w, "s =", s, "rank =", matrix_rank(a), "cond =", cond(a)
```

## LFortran compatibility

The wrapper, tests and examples compile and pass with LFortran 0.71 using the
CMake target (which enables `--realloc-lhs-arrays`). LFortran is actively
maintained; GNU Fortran remains the primary compiler for older environments.
Runtime code in `fortran/src/` uses only standard Fortran 2008 and
`iso_c_binding`, with no GNU extensions.

Next: [Full example](examples.md).

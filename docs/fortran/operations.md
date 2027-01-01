# Operations and BLAS (Fortran)

## Workspace lifecycle

Module `jabr` provides `workspace` with `init([max_threads])`, `destroy()`,
`is_initialized()` and `max_threads()`. `max_threads` defaults to 1; pass the
desired thread count to `init`. Always call `destroy()` when finished.

```fortran
use, intrinsic :: iso_c_binding, only: c_double
use jabr
implicit none
type(workspace) :: ws
real(c_double), allocatable :: a(:,:), b(:,:), c(:,:)

a = reshape([1.0_c_double, 4.0_c_double, 2.0_c_double, &
             5.0_c_double, 3.0_c_double, 6.0_c_double], [2, 3])
b = reshape([1.0_c_double, 0.0_c_double, 1.0_c_double, &
             0.0_c_double, 1.0_c_double, 1.0_c_double], [3, 2])
call ws%init(2)
c = ws%mul(a, b)
print *, "C =", c, "threads =", ws%max_threads()
call ws%destroy()
```

## LinearAlgebra-style helpers

Type-bound workspace procedures: `mul`, `cholesky`, `lu`, `qr`, `ldlt`, `lq`,
`solve`, `inv`, `det` and `solve_triangular` (factor objects are covered on
the next page). `solve` uses LU with partial pivoting; factor constructors
return factor objects with `success()`/`info()`.

## BLAS levels 1–3

`workspace` exposes dense BLAS levels 1–3:

- **Level 3:** `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`.
- **Level 2:** `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`.
- **Level 1:** `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`,
  `copy`, `swap`, `rot`, `rotg`.

Optional scalar, operation (`JABR_OP_N/T/J/C`) and logical-flag arguments take
natural defaults. `workspace` methods pass assumed-shape arrays (including
column blocks and strided vector sections) to libjabr without copies and
stop with an explicit message for sections the C ABI cannot describe (see
[Array sections](matrices.md#array-sections-zero-copy)); use one workspace
per concurrent caller.

```fortran
real(c_double), allocatable :: x(:), y(:)
x = [1.0_c_double, 2.0_c_double, 3.0_c_double]
y = [4.0_c_double, 5.0_c_double, 6.0_c_double]
print *, "dot =", ws%dot(x, y), "nrm2 =", ws%nrm2(x)
call ws%axpy(2.0_c_double, x, y)
```

Invalid arguments or dimension mismatches report the status and terminate
with `error stop`; check `factor%success()` for factorization results.

Next: [Factorizations](factorizations.md).

# Matrices and vectors (Fortran)

Fortran arrays are column-major and use `real(c_double)` (`f64`) elements.
Inputs and outputs are assumed-shape arrays passed to libjabr without copies
(see [Array sections](#array-sections-zero-copy)). All indices and
pivots are **1-based** in Fortran arrays, while permutations returned by
factorization helpers are 0-based C indices.

## Creating arrays

Use Fortran array constructors and `reshape` (column-major order):

```fortran
use, intrinsic :: iso_c_binding, only: c_double
use jabr
implicit none

real(c_double), allocatable :: a(:,:), b(:,:), c(:,:), x(:)

a = reshape([1.0_c_double, 4.0_c_double, 2.0_c_double, &
             5.0_c_double, 3.0_c_double, 6.0_c_double], [2, 3])
b = reshape([1.0_c_double, 0.0_c_double, 1.0_c_double, &
             0.0_c_double, 1.0_c_double, 1.0_c_double], [3, 2])
x = [1.0_c_double, 2.0_c_double, 3.0_c_double]
```

The `jabr_numpy` module also provides `zeros(rows, cols)`,
`ones(rows, cols)`, `eye(n)` and `array(values, rows, cols)` (column-major
flat data).

## Workspace operations and transforms

`type(workspace)` provides `mul`, `solve`, `inv`, `det`, `solve_triangular`
and factorization constructors. `transpose` is the Fortran intrinsic;
`matmul` is available from `jabr_numpy` (or use `ws%mul`). Index arrays with
standard Fortran `a(i, j)` syntax.

```fortran
type(workspace) :: ws
real(c_double), allocatable :: a(:,:), c(:,:), t(:,:), x(:)

call ws%init(2)
c = ws%mul(a, b)
t = transpose(a)
x = ws%solve(a, [1.0_c_double, 2.0_c_double, 3.0_c_double])
print *, "C =", c
call ws%destroy()
```

## Library information and errors

Module `jabr`: `jabr_version()`, `jabr_has_type(tag)`,
`jabr_scalar_size(tag)`, `jabr_scalar_align(tag)`,
`jabr_status_string(status)` plus public status/op/layout constants.
Invalid dimensions or workspace calls print the status and terminate with
`error stop`; check `factor%success()` after a factorization to handle
indefiniteness yourself. The high-level API is double precision; other
scalar types are available through the C ABI in `native/include/jabr.h`.

Next: [Operations and BLAS](operations.md).

## Array sections (zero copy)

The `workspace` methods take assumed-shape dummies without the `contiguous`
attribute, so an array section arrives as a descriptor of your storage (no
copy-in/copy-out) and the wrapper hands libjabr its base address and strides:

- Matrices: any section with unit stride along the first dimension, such as
  a column block `a(2:3, 2:4)` of a larger matrix, is described as
  column-major with the parent's leading dimension and updated in place. A
  section with unit stride along the second dimension (e.g. a pointer
  remapped onto a row-major buffer) is described as row-major.
- Vectors: any section, including strided and reversed ones such as
  `y(6:2:-2)`, maps to the C ABI's signed stride.
- Sections that are strided in both dimensions (`a(1:m:2, 1:n:2)`) or
  reversed matrix sections cannot be described by the C ABI. The wrapper
  stops with a message naming the argument instead of copying; copy the
  section into a contiguous array yourself (`tmp = a(1:m:2, :)`) and copy
  results back.
- The sparse solve takes contiguous vectors, so a strided right-hand-side
  section also stops with a message.

Expressions such as `transpose(a)`, `a + b` or vector-subscripted sections
(`a([1, 3], :)`) are evaluated by the Fortran compiler into temporaries before
the call; that is ordinary Fortran semantics, not a copy made by Jabr. For
intent(inout) arguments the standard does not allow such expressions anyway.

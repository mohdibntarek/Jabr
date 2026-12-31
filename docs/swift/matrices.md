# Matrices and vectors (Swift)

`Matrix` is a value-type dense row-major `Double` (`f64`) matrix. Row and
column indices are **0-based**.

## Construction

```swift
import Jabr

let zeros = Matrix(rows: 2, cols: 3)
let ones = Matrix.ones(2, 2)
let id = Matrix.eye(3)
let a = Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
let flat = Matrix(flat: [1.0, 2.0, 3.0, 4.0], rows: 2, cols: 2)
let values = Matrix(rows: 2, cols: 2, values: [1, 2, 3, 4])
```

Factories: `Matrix.zeros(rows:cols:)`, `ones`, `eye`, `array(_:)`;
initializers accept nested `[[Double]]`, flat values plus dimensions, or
dimensions alone.

## Access, shapes and conversion

- `m[i, j]` reads and writes elements; `flat(_:)` reads one row-major slot.
- `rows`, `cols`, `size` report dimensions; `clone()` copies the matrix.
- `toRows()` returns `[[Double]]`; `data` exposes the row-major `[Double]`.
- `transpose`, `adjoint`, `conjugate`, `norm()` and `trace()` transform or
  reduce matrices.

```swift
var m = Matrix([[1.0, 2.0], [3.0, 4.0]])
m[0, 1] = 9.0
print("\(m.rows)x\(m.cols), first=\(m[0, 0]), flat=\(m.flat(1))")
let copy = m.clone()
let rows = m.toRows()
let t = m.transpose
print(t, m.norm(), m.trace())
```

The package also exposes `Matrix` via `NumPy.array` and factor `.L()`,
`.U()`, `.Q()`, `.R()` accessors (see [Dense factorizations](factorizations.md)).

## Errors and scalar types

`JabrError` carries `message`, `status`, `info`, `isSingular`,
`isNotPositiveDefinite` and `isNoConvergence`; ABI statuses run from `0` (OK)
through `7` (no convergence). The high-level Swift API is double precision; other scalar types
are available through the C ABI in `native/include/jabr.h`.

Next: [Operations and BLAS](operations.md).

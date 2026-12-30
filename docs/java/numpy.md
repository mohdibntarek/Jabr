# NumPy-style API (Java / JVM)

The static `NumPy` class provides the NumPy-style API:

- Creation: `zeros`, `ones`, `eye`, `array`.
- Products and reductions: `matmul`, `dot`, `vdot`, `outer`, `norm`, `trace`.
- Linear algebra: `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`,
  `qrPivoted`, `lu`, `lq`, `ldlt`, `solveTriangular`.

`NumPy.qr` returns `Matrix[] { Q, R }`; `NumPy.lu` returns
`Matrix[] { P, L, U }`; `NumPy.slogdet` returns `double[] { sign, logabsdet }`.
Pivots and permutations are 0-based. `Jabr` exposes `load()`, `libraryPath()`,
`version()`, `hasType(tag)`, `availableTags()`, `scalarSize(tag)` and
`scalarAlign(tag)`. The high-level API is double precision; other scalar types
are available through the C ABI in `native/include/jabr.h`.

Next: [Full example](examples.md).

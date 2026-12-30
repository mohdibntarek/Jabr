# NumPy-style API (Swift)

The `NumPy` enum provides the NumPy-style API:

- Creation: `zeros`, `ones`, `eye`, `array`.
- Products and reductions: `matmul`, `dot`, `vdot`, `outer`, `norm`, `trace`.
- Linear algebra: `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`,
  `qrPivoted`, `lu`, `lq`, `ldlt`, `solveTriangular`.

`NumPy.qr` returns `(q: Matrix, r: Matrix)`; `NumPy.lu` returns
`(p: Matrix, l: Matrix, u: Matrix)`; `NumPy.slogdet` returns
`(sign: Double, logabsdet: Double)`. Pivots and permutations are 0-based.
`JabrInfo` exposes `load()`, `version()`, `isLoaded`, `hasType(_:)`,
`availableTags()`, `scalarSize(_:)` and `scalarAlign(_:)`.

Next: [Full example](examples.md).

# NumPy-style API (C# / .NET)

The static `NumPy` class provides the NumPy-style API:

- Creation: `Zeros`, `Ones`, `Eye`, `Array`.
- Products and reductions: `Matmul`, `Dot`, `Vdot`, `Outer`, `Norm`, `Trace`.
- Linear algebra: `Solve`, `Inv`, `Det`, `Slogdet`, `Cholesky`, `Qr`,
  `QrPivoted`, `Lu`, `Lq`, `Ldlt`, `SolveTriangular`.

`NumPy.Qr` returns `(Q, R)`; `NumPy.QrPivoted` returns `(Q, R, P)`;
`NumPy.Lu` returns `(P, L, U)`; `NumPy.Slogdet` returns `[sign, logabsdet]`.
Pivots and permutations are 0-based. `JabrInfo` exposes `Load()`,
`Version`, `HasType(tag)`, `AvailableTags()`, `ScalarSize(tag)` and
`ScalarAlign(tag)`. The high-level API is double precision; other scalar types
are available through the C ABI in `native/include/jabr.h`.

Next: [Full example](examples.md).

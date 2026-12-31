# NumPy-style API (Swift)

The `NumPy` enum provides NumPy-style free functions over the same libjabr
kernels. Pivots and permutations are **0-based**.

## Creation

```swift
import Jabr

let z = NumPy.zeros(2, 3)
let o = NumPy.ones(2, 2)
let id = NumPy.eye(3)
let a = NumPy.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
let b = NumPy.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
```

## Products and reductions

`NumPy.matmul(a, b)`, `NumPy.matmul(a, x)`, `NumPy.dot`, `NumPy.vdot`,
`NumPy.outer`, `NumPy.norm` (vector or matrix) and `NumPy.trace`.

```swift
let c = try NumPy.matmul(a, b)
let v = try NumPy.matmul(a, [1.0, 2.0, 3.0])
print(c[1, 1], v, try NumPy.norm(a), try NumPy.trace(c))
```

## Linear algebra and factorizations

- `solve`, `inv`, `det`, `slogdet` returning `(sign, logabsdet)`.
- `cholesky` (optional `lower` flag).
- `qr` returning `(q, r)`; `qrPivoted` returning `(q, r, p)`.
- `lu` returning `(p, l, u)`; `lq` returning `(l, q)`; `ldlt`.
- `solveTriangular` with `lower:` for matrix or vector right-hand sides.
- `eig` returns an `EigenFactor` (complex parts via `valuesRe()`,
  `valuesIm()` and so on), and `eigvals` returns `(re:, im:)`.
- `eigh(a, lower: true)` returns `(w, v)` with ascending `w`. It reads the
  lower triangle by default, like NumPy's `UPLO="L"`. `eigvalsh` returns `w`.
- `svd(a, fullMatrices: true)` returns `(u, s, vh)` with descending `s`, and
  `svdvals` returns `s`.
- `cond`, `matrixRank(_:tol:)` and `pinv(_:rcond:)` use NumPy's default
  tolerances when `tol`/`rcond` is negative (the default).

```swift
let spd = NumPy.array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
let qr = try NumPy.qr(spd)
let lu = try NumPy.lu(spd)
let slog = try NumPy.slogdet(spd)
let tri = try NumPy.solveTriangular(
    NumPy.array([[2.0, 0.0], [1.0, 4.0]]), [2.0, 5.0], lower: true)
print(qr.q.rows, qr.r.cols, lu.p.rows, slog.logabsdet, tri)
let (w, v) = try NumPy.eigh(spd)
let svd = try NumPy.svd(spd, fullMatrices: false)
print(w, v.rows, svd.s, try NumPy.cond(spd), try NumPy.matrixRank(spd))
```

## Library information

`JabrInfo` exposes `load()`, `version()`, `isLoaded`, `hasType(_:)`,
`availableTags()`, `scalarSize(_:)` and `scalarAlign(_:)`. The high-level
Swift API is double precision; other scalar types are available through the
C ABI in `native/include/jabr.h`.

Next: [Full example](examples.md).

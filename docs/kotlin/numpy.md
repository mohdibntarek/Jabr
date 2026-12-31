# NumPy-style API (Kotlin)

The static `jabr.NumPy` class provides the NumPy-style API over the same
libjabr kernels. All indices, pivots and permutations are **0-based**.

## Creation

```kotlin
import jabr.Matrix
import jabr.NumPy

val zeros = NumPy.zeros(2, 3)
val ones = NumPy.ones(2, 2)
val eye = NumPy.eye(3)
val a = NumPy.array(arrayOf(
    doubleArrayOf(1.0, 2.0, 3.0),
    doubleArrayOf(4.0, 5.0, 6.0)
))
```

## Products and reductions

- `NumPy.matmul(a, b)`, `NumPy.matmul(a, x)` (matrix-matrix and matrix-vector)
- `NumPy.dot(a, b)`, `NumPy.dot(x, y)`
- `NumPy.vdot(x, y)` (conjugating inner product)
- `NumPy.outer(x, y)`, `NumPy.norm(x)` / `norm(a)`, `NumPy.trace(a)`

## Linear algebra

`NumPy.solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr`, `qrPivoted`, `lu`,
`lq`, `ldlt`, `eig`, `eigvals`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `cond`,
`matrixRank`, `pinv` and `solveTriangular` mirror the NumPy names and return
Java arrays, matrices or factor objects:

- `NumPy.qr(a)` returns `Array<Matrix>` `[Q, R]`.
- `NumPy.qrPivoted(a)` returns `[Q, R]`; `NumPy.qrPivotedPermutation(a)`
  returns the 0-based permutation as an `IntArray`.
- `NumPy.lu(a)` returns `[P, L, U]`.
- `NumPy.slogdet(a)` returns `doubleArrayOf(sign, logabsdet)`.
- `NumPy.eig(a)` returns an `EigenFactor` whose complex values and vectors
  are split into real and imaginary parts (`valuesRe()`, `valuesIm()`,
  `vectorsRe()`, `vectorsIm()`). `NumPy.eigvals(a)` returns `[re, im]`.
- `NumPy.eigh(a)` returns a `SymEigenFactor` read from the lower triangle,
  and `NumPy.eigvalsh(a)` returns the ascending eigenvalues.
- `NumPy.svd(a)` returns a full `SVDFactor` (`NumPy.svd(a, false)` is thin),
  and `NumPy.svdvals(a)` returns the descending singular values.

```kotlin
val spd = NumPy.array(arrayOf(
    doubleArrayOf(4.0, 1.0, 0.0),
    doubleArrayOf(1.0, 4.0, 1.0),
    doubleArrayOf(0.0, 1.0, 4.0)
))
val x = NumPy.solve(spd, doubleArrayOf(1.0, 2.0, 3.0))
println("x=${x.contentToString()} det=${NumPy.det(spd)}")
val factors = NumPy.cholesky(spd)
println("L=${factors}")
val (sign, logabs) = NumPy.slogdet(spd).let { it[0] to it[1] }
println("slogdet=$sign $logabs")
val w = NumPy.eigvalsh(spd)
println("eigvalsh=${w.contentToString()} cond=${NumPy.cond(spd)} rank=${NumPy.matrixRank(spd)}")
```

## Library information

`jabr.Jabr` exposes `load()`, `libraryPath()`, `version()`, `hasType(tag)`,
`availableTags()`, `scalarSize(tag)` and `scalarAlign(tag)`. The high-level
API is double precision; other scalar types are available through the C ABI in
`native/include/jabr.h`.

Next: [Full example](examples.md).

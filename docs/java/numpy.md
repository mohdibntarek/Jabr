# NumPy-style API (Java)

The static `jabr.NumPy` class provides NumPy-style functions over the same
libjabr kernels. Pivots and permutations are **0-based**.

## Creation

```java
import jabr.Matrix;
import jabr.NumPy;

Matrix z = NumPy.zeros(2, 3);
Matrix o = NumPy.ones(2, 2);
Matrix id = NumPy.eye(3);
Matrix a = NumPy.array(new double[][] {{1, 2, 3}, {4, 5, 6}});
Matrix b = NumPy.array(new double[][] {{1, 0}, {0, 1}, {1, 1}});
```

## Products and reductions

`NumPy.matmul(a, b)` (matrix-matrix or matrix-vector), `dot`, `vdot`, `outer`,
`norm` (vector or matrix) and `trace`.

```java
Matrix c = NumPy.matmul(a, b);
double[] x = NumPy.matmul(a, new double[] {1, 2, 3});
System.out.println("C11=" + c.get(1, 1) + " x=" + java.util.Arrays.toString(x));
```

## Linear algebra and factorizations

- `solve`, `inv`, `det`, `slogdet` (returns `double[] {sign, logabsdet}`).
- `cholesky` (returns the triangular factor; second argument selects lower).
- `qr` returns `Matrix[] {Q, R}`; `qrPivoted` returns `{Q, R}` and
  `qrPivotedPermutation` returns the 0-based `int[]` permutation.
- `lu` returns `Matrix[] {P, L, U}`; `lq` returns `{L, Q}`; `ldlt` returns an
  `LDLTFactor`.
- `solveTriangular` handles triangular systems with an optional `lower` flag.
- `eig(a)` returns an `EigenFactor`, and `eigvals(a)` returns the complex
  eigenvalues as `double[][] {re, im}`.
- `eigh(a[, lower])` returns a `SymEigenFactor`. It reads the lower triangle
  by default, like NumPy's `UPLO="L"`. `eigvalsh(a[, lower])` returns the
  ascending eigenvalues.
- `svd(a[, fullMatrices])` returns an `SVDFactor` that is full by default
  (`U()`, `S()`, `Vt()`), and `svdvals(a)` returns the descending singular
  values.
- `cond(a)` is the 2-norm condition number (`+Inf` when the smallest singular
  value is exactly zero). `matrixRank(a[, tol])` uses the default tolerance
  `S[0] * max(m, n) * eps`. `pinv(a[, rcond])` is the pseudo-inverse via the
  thin SVD (default `rcond` NumPy's `1e-15`). An explicit `tol` or `rcond`
  must be non-negative (`IllegalArgumentException` otherwise).

```java
Matrix spd = NumPy.array(new double[][] {
    {4, 1, 0}, {1, 4, 1}, {0, 1, 4}
});
Matrix[] qr = NumPy.qr(spd);
Matrix[] lu = NumPy.lu(spd);
double[] slog = NumPy.slogdet(spd);
System.out.println("Q=" + qr[0].rows() + "x" + qr[0].cols()
    + " logabs=" + slog[1]);
double[] w = NumPy.eigvalsh(spd);
SVDFactor svd = NumPy.svd(spd, false);
System.out.println("w=" + java.util.Arrays.toString(w) + " cond=" + NumPy.cond(spd)
    + " rank=" + NumPy.matrixRank(spd));
```

## Library information

`jabr.Jabr` exposes `load()`, `libraryPath()`, `version()`, `hasType(tag)`,
`availableTags()`, `scalarSize(tag)` and `scalarAlign(tag)`. The high-level
API is double precision; other scalar types are available through the C ABI
in `native/include/jabr.h`.

Next: [Full example](examples.md).

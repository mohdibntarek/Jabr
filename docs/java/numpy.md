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

```java
Matrix spd = NumPy.array(new double[][] {
    {4, 1, 0}, {1, 4, 1}, {0, 1, 4}
});
Matrix[] qr = NumPy.qr(spd);
Matrix[] lu = NumPy.lu(spd);
double[] slog = NumPy.slogdet(spd);
System.out.println("Q=" + qr[0].rows() + "x" + qr[0].cols()
    + " logabs=" + slog[1]);
```

## Library information

`jabr.Jabr` exposes `load()`, `libraryPath()`, `version()`, `hasType(tag)`,
`availableTags()`, `scalarSize(tag)` and `scalarAlign(tag)`. The high-level
API is double precision; other scalar types are available through the C ABI
in `native/include/jabr.h`.

Next: [Full example](examples.md).

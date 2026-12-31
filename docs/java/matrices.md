# Matrices and vectors (Java)

`jabr.Matrix` is a dense row-major `double` (`f64`) matrix backed by native
memory for FFM calls. Row and column indices are **0-based**.

## Construction

```java
import jabr.Matrix;

Matrix zeros = new Matrix(2, 3);
Matrix ones = Matrix.ones(2, 2);
Matrix id = Matrix.eye(3);
Matrix a = Matrix.array(new double[][] {{1, 2, 3}, {4, 5, 6}});
Matrix flat = Matrix.fromFlat(new double[] {1, 2, 3, 4}, 2, 2);
```

Factories: `Matrix.zeros(rows, cols)`, `ones`, `eye`, `array` and
`fromFlat(values, rows, cols)`; constructors accept `(rows, cols)` or a
jagged `double[][]`.

## Access, shapes and conversion

- `get(i, j)` / `set(i, j, value)` read and write elements.
- `rows()`, `cols()` and `size()` report dimensions; `flatGet(i)` reads one
  row-major element.
- `toArray()` returns `double[][]`; `toFlat()` returns a row-major `double[]`;
  `cloneMatrix()` returns an independent copy.
- `transpose()`, `adjoint()` and `conjugate()` return new matrices;
  `norm()` computes the Frobenius norm and `trace()` the diagonal sum.

```java
Matrix m = Matrix.array(new double[][] {{1, 2}, {3, 4}});
m.set(0, 1, 9.0);
System.out.println(m.rows() + "x" + m.cols() + ", first=" + m.get(0, 0));
Matrix copy = m.cloneMatrix();
double[] flat = m.toFlat();
Matrix t = m.transpose();
System.out.printf("norm=%.6f trace=%.1f%n", m.norm(), m.trace());
```

## Errors and scalar types

`JabrException` carries `status`, `info`, `isSingular()` and
`isNotPositiveDefinite()`; ABI statuses are `0` (OK) through `6` (not positive
definite). The high-level Java API is double precision; all scalar types
remain available through the C ABI in `native/include/jabr.h`.

Next: [Operations and BLAS](operations.md).

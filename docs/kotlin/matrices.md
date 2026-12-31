# Matrices and vectors (Kotlin)

The Kotlin/JVM binding uses the Java FFM wrapper classes directly. All
high-level matrices are dense, row-major `double` (`f64`) matrices.

## Construction

```kotlin
import jabr.Matrix

val zeros = Matrix.zeros(2, 3)         // 2x3 zero matrix
val ones = Matrix.ones(2, 2)           // 2x2 all-ones matrix
val id = Matrix.eye(3)                 // 3x3 identity
val a = Matrix.array(arrayOf(         // from nested rows
    doubleArrayOf(1.0, 2.0, 3.0),
    doubleArrayOf(4.0, 5.0, 6.0)
))
val flat = Matrix.fromFlat(doubleArrayOf(1.0, 2.0, 3.0, 4.0), 2, 2)
val empty = Matrix(2, 3)               // new Matrix(rows, cols)
```

## Access, shapes and conversion

- `rows()`, `cols()` and `size()` report dimensions and element count.
- `get(i, j)` and `set(i, j, value)` use **0-based** row and column indices.
- `toArray()` returns `Array<DoubleArray>` (nested rows); `toFlat()` returns a
  row-major `DoubleArray`; `flatGet(index)` reads one row-major element.
- `cloneMatrix()` returns an independent copy; `toString()` is useful for
  printing.

```kotlin
val m = Matrix.array(arrayOf(doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, 4.0)))
println("${m.rows()} x ${m.cols()}, first = ${m.get(0, 0)}")
m.set(0, 1, 9.0)
val copy = m.cloneMatrix()
val rows = m.toArray()
val flat = m.toFlat()
```

## Transformations and reductions

- `transpose()`, `adjoint()` and `conjugate()` return new matrices.
- `norm()` computes the Frobenius norm; `trace()` returns the diagonal sum.
- `Matrix.equals`/values and `toString()` are suitable for tests and logging;
  compare floating-point values with a tolerance.

```kotlin
val g = m.transpose()
val h = m.adjoint()
println("norm=${m.norm()} trace=${m.trace()}")
```

## Scalar types and errors

The high-level Kotlin API is double precision (`f64`). Other scalar types
(`f32`, `c32`, `c64`, wider floats) remain available through the C ABI in
`native/include/jabr.h`. Invalid dimensions or native failures throw
`JabrException`, which carries `status`, `info`, `isSingular()` and
`isNotPositiveDefinite()`.

Next: [Operations and BLAS](operations.md).

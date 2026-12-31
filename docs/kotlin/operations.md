# Operations and BLAS (Kotlin)

## Workspace lifecycle

`Workspace` implements `AutoCloseable` and owns a libjabr workspace. Use
`use { ... }` so native resources are released promptly:

```kotlin
import jabr.Matrix
import jabr.Workspace

Workspace(2).use { ws ->
    val a = Matrix.array(arrayOf(
        doubleArrayOf(1.0, 2.0, 3.0),
        doubleArrayOf(4.0, 5.0, 6.0)
    ))
    val b = Matrix.array(arrayOf(
        doubleArrayOf(1.0, 0.0),
        doubleArrayOf(0.0, 1.0),
        doubleArrayOf(1.0, 1.0)
    ))
    println(ws.mul(a, b))
}
```

`Workspace()` or `Workspace(0)` uses available processors (at least 1).
`maxThreads()` reports the limit; `close()` releases it immediately. A
workspace serves one call at a time, so use one per thread for concurrent work.

## LinearAlgebra-style helpers

| Method | Meaning |
|---|---|
| `ws.mul(a, b)` | matrix-matrix or matrix-vector product |
| `ws.solve(a, b)` | dense solve using LU with partial pivoting |
| `ws.inv(a)`, `ws.det(a)` | inverse and determinant |
| `ws.solveTriangular(a, b, lower)` | triangular solve (`lower = true` or `false`) |
| `ws.cholesky(a)`, `ws.lu(a)`, `ws.qr(a, pivot)`, `ws.ldlt(a, unpivoted)`, `ws.lq(a)` | factor constructors |

## BLAS levels 1–3

`Workspace` exposes dense BLAS routines directly:

- **Level 3:** `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`.
- **Level 2:** `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`.
- **Level 1:** `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`,
  `copy`, `swap`, `rot`, `rotg`.

Options are default-valued parameters: `alpha`, `beta`, `Op.N`/`T`/`J`/`C`,
triangle (`U`/`L`), side (`L`/`R`), unit-diagonal flags and `threads`. `Op` is
the `jabr.Op` enum.

```kotlin
val a = Matrix.array(arrayOf(doubleArrayOf(1.0, 2.0), doubleArrayOf(3.0, 4.0)))
val b = Matrix.array(arrayOf(doubleArrayOf(1.0, 0.0), doubleArrayOf(0.0, 1.0)))
val c = Matrix.zeros(2, 2)
Workspace().use { ws ->
    ws.gemm(c, a, b, 1.0, 0.0, jabr.Op.N, jabr.Op.N, 1)
    val x = doubleArrayOf(1.0, 2.0)
    val y = doubleArrayOf(0.0, 0.0)
    ws.gemv(a, x, y, 1.0, 0.0, jabr.Op.N)
    println("dot=${ws.dot(x, x)} nrm2=${ws.nrm2(x)}")
}
```

## Threads and errors

Pass `threads = n` to supported BLAS-3 calls or construct `Workspace(n)`.
Dimension mismatches and invalid options throw `JabrException`; inspect
`status`/`info` for the native status code.

Next: [Dense factorizations](factorizations.md).

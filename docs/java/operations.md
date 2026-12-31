# Operations and BLAS (Java)

## Workspace lifecycle

`Workspace` implements `AutoCloseable`; use try-with-resources so native
memory is released promptly. `new Workspace()` or `new Workspace(0)` uses
available processors (at least 1); `maxThreads()` reports the limit and
`close()` frees it. A workspace serves one call at a time: use one per thread
for concurrent work.

## Products and linear algebra helpers

```java
import jabr.Matrix;
import jabr.Workspace;

try (Workspace ws = new Workspace(2)) {
    Matrix a = Matrix.array(new double[][] {{1, 2, 3}, {4, 5, 6}});
    Matrix b = Matrix.array(new double[][] {{1, 0}, {0, 1}, {1, 1}});
    Matrix c = ws.mul(a, b);
    double[] x = ws.solve(a.transpose(), new double[] {1, 2, 3});
    Matrix inv = ws.inv(Matrix.eye(3));
    double det = ws.det(c);
    System.out.println(c + " det=" + det + " x=" + java.util.Arrays.toString(x));
}
```

Helpers on `Workspace`: `mul`, `solve(Matrix, Matrix)`, `solve(Matrix,
double[])`, `inv`, `det`, `solveTriangular` and the factorization
constructors on the next page. `solve` uses LU with partial pivoting.

## Dense BLAS levels 1–3

- **Level 3:** `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`.
- **Level 2:** `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`.
- **Level 1:** `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`,
  `copy`, `swap`, `rot`, `rotg`.

```java
try (Workspace ws = new Workspace(1)) {
    double[] x = {1, 2, 3};
    double[] y = {4, 5, 6};
    double[] yy = y.clone();
    ws.axpy(2.0, x, yy);
    System.out.println("dot=" + ws.dot(x, y) + " nrm2=" + ws.nrm2(x)
        + " axpy0=" + yy[0]);
}
```

Options are default-valued parameters: `alpha`, `beta`, `Op.N`/`T`/`J`/`C`
(from `jabr.Op`), triangle/side/unit flags and `threads`. Invalid dimensions
or options throw `JabrException`; inspect `status`/`info` for the ABI code.

Next: [Dense factorizations](factorizations.md).

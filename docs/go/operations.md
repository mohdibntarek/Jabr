# Operations and BLAS

Every kernel call goes through a `Workspace[T]`, which owns libjabr's packing
buffers and worker pool for one scalar type. The workspace methods provide
both the Julia `LinearAlgebra`-style conveniences (`Mul`, `Solve`, ...) and
explicit BLAS levels 1–3 with option structs. Package-level NumPy-style
functions use a shared default workspace; see the
[NumPy-style API](numpy.md).

## Workspaces and threads

| API | Behavior |
|---|---|
| `NewWorkspace[T](maxThreads)` | Create a workspace for `T` with at most `maxThreads` workers. |
| `NewWorkspaceDefault[T]()` | Size the workspace from `runtime.GOMAXPROCS(0)` (at least 1). |
| `ws.MaxThreads()` | Report the configured limit. |
| `ws.Close()` | Release libjabr's buffers and threads; safe to call more than once. |

`NewWorkspace` loads `libjabr` (building it if necessary) and rejects a scalar
type that was not compiled into the library. Values below 1 for `maxThreads`
are clamped to 1 by libjabr. Calls on one workspace are serialized with an
internal mutex, so a `Workspace` is safe to share between goroutines, but a
single workspace runs one kernel at a time. Use separate workspaces for
concurrent kernels. Calls after `Close` return `jabr.ClosedError`.

BLAS-3 methods accept a `Threads` field in their options struct; the zero
value (or any value `<= 0`) means one thread, and values larger than
`ws.MaxThreads()` return `StatusInvalidThreadCount`. Level 1 and level 2
kernels are single-threaded.

```go
ws, err := jabr.NewWorkspace[float64](4)
if err != nil {
    panic(err)
}
defer ws.Close()
fmt.Println("max threads:", ws.MaxThreads())

A, _ := jabr.NewMatrixFromSlice([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
B, _ := jabr.NewMatrixFromSlice([]float64{1, 0, 0, 1, 1, 1}, 3, 2)
C, err := ws.Mul(A, B)
if err != nil {
    panic(err)
}
fmt.Println(C.At(0, 0), C.At(1, 1)) // 4 11
```

## Julia `LinearAlgebra`-style conveniences

| Method | Operation |
|---|---|
| `ws.Mul(A, B)` | Dense matrix product `A * B` (GEMM). |
| `ws.Solve(A, B)` | Solve `A * X = B` for a matrix right-hand side using LU with partial pivoting. |
| `ws.SolveVec(A, b)` | Solve `A * x = b` for a vector right-hand side. |
| `ws.Inv(A)` | Inverse of a square matrix via LU. |
| `ws.Det(A)` | Determinant of a square matrix via LU. |
| `ws.Norm(x)` | Euclidean vector norm (`Nrm2`). |

`ws.Mul` accepts row- or column-major matrices and zero-copy transposes. It
uses the Zig GEMM kernel for dense operands; structured and packed kernels are
available through the explicit BLAS methods below. Factorizations are
documented on the [Dense factorizations](factorizations.md) page.

```go
A, _ := jabr.NewMatrixFromSlice([]float64{4, 1, 1, 3}, 2, 2)
b := []float64{1, 2}
x, err := ws.SolveVec(A, b)
if err != nil {
    panic(err)
}
inv, err := ws.Inv(A)
if err != nil {
    panic(err)
}
det, err := ws.Det(A)
if err != nil {
    panic(err)
}
fmt.Println(x, inv.At(0, 0), det)
```

## Explicit BLAS

BLAS method names follow the C ABI (`Gemm`, `Gemv`, `Trsm`, ...). `Op`
constants select the operand transformation: `OpN` (none), `OpT` (transpose),
`OpJ` (conjugate) and `OpC` (conjugate transpose). Options are passed in small
structs; `nil` means the zero-value options, whose defaults are upper triangle,
left side, non-unit diagonal, symmetric rather than Hermitian, and one thread.

### Level 1

| Method | Operation |
|---|---|
| `Dot(x, y)` | Unconjugated dot product `sum(x[k] * y[k])`. |
| `Dotc(x, y)` | Conjugated dot product `sum(conj(x[k]) * y[k])`. |
| `Nrm2(x)` | Overflow-safe Euclidean norm as `float64`. |
| `Asum(x)` | Sum of absolute values (`|re| + |im|` for complex) as `float64`. |
| `Iamax(x)` | **1-based** index of the largest `|re| + |im|`; `0` for an empty slice. |
| `Axpy(alpha, x, y)` | In-place `y = alpha*x + y`. |
| `Axpby(alpha, x, beta, y)` | In-place `y = alpha*x + beta*y`. |
| `Scal(alpha, x)` | In-place `x = alpha*x`. |
| `Copy(x, y)` | Copy `x` into `y`. |
| `Swap(x, y)` | Exchange `x` and `y` in place. |
| `Rot(x, y, c, s)` | Apply a plane rotation `(x, y) <- (c*x + s*y, c*y - conj(s)*x)`. |
| `Rotg(a, b)` | Construct a Givens rotation; returns `(r, c, s)`. |
| `Rotm(x, y, param)` | Apply a modified Givens rotation (real types only). |
| `Rotmg(d1, d2, x1, y1)` | Construct modified Givens parameters `(d1, d2, x1, param)` (real only). |

Vectors are slices and are modified in place where the BLAS operation says so.

### Level 2

| Method | Options and operation |
|---|---|
| `Gemv(A, x, y, alpha, beta, opts)` | `y = alpha*op(A)*x + beta*y`; `GemvOptions{Op}`. |
| `Gbmv(AB, m, kl, ku, x, y, alpha, beta, opts)` | Band matrix-vector product in band storage; `GemvOptions`. |
| `Symv(A, x, y, alpha, beta, opts)` | Symmetric/Hermitian matrix-vector product; `SymvOptions{Lower, Hermitian, ConjA}`. |
| `Sbmv(AB, k, x, y, alpha, beta, opts)` | Symmetric band matrix-vector product; `SymvOptions`. |
| `Spmv(AP, n, x, y, alpha, beta, opts)` | Packed symmetric/Hermitian matrix-vector product; `SymvOptions`. |
| `Trmv(A, x, opts)` | Triangular matrix-vector product in place; `TriVecOptions{Lower, Op, Unit}`. |
| `Trsv(A, x, opts)` | Triangular solve in place; `TriVecOptions`. |
| `Tbmv(AB, k, x, opts)`, `Tbsv(AB, k, x, opts)` | Band triangular product and solve; `TriVecOptions`. |
| `Tpmv(AP, n, x, opts)`, `Tpsv(AP, n, x, opts)` | Packed triangular product and solve; `TriVecOptions`. |
| `Ger(A, x, y, alpha, conjY)` | Rank-1 general update `A += alpha*x*y^T` (or `y^H` when `conjY`). |
| `Syr(A, x, alpha, opts)` | Rank-1 symmetric/Hermitian triangle update; `SymOptions{Lower, Hermitian}`. |
| `Spr(AP, n, x, alpha, opts)` | Packed rank-1 update; `SymOptions`. |
| `Syr2(A, x, y, alpha, opts)`, `Spr2(AP, n, x, y, alpha, opts)` | Rank-2 dense/packed update; `SymOptions`. |

### Level 3

| Method | Options and operation |
|---|---|
| `Gemm(C, A, B, alpha, beta, opts)` | `C = alpha*op(A)*op(B) + beta*C`; `GemmOptions{OpA, OpB, Threads}`. |
| `Gemmt(C, A, B, alpha, beta, opts)` | One triangle of the GEMM product; `GemmtOptions{Lower, OpA, OpB, Threads}`. |
| `RankK(C, A, B, alpha, beta, opts)` | `syrk`/`herk` when `B == nil`, `syr2k`/`her2k` otherwise; `RankKOptions{Lower, Hermitian, OpA, OpB, Threads}`. |
| `Symm(C, A, B, alpha, beta, opts)` | `C = alpha*A*B + beta*C` or `C = alpha*B*A + beta*C` for symmetric/Hermitian `A`; `SymmOptions`. |
| `Trmm(A, X, alpha, opts)` | `X = alpha*op(A)*X` or `X*op(A)` for triangular `A`; `TriMatrixOptions`. |
| `Trsm(A, X, alpha, opts)` | Solve triangular system with matrix right-hand side; `TriMatrixOptions`. |
| `Spmm(AP, n, B, C, alpha, beta, opts)` | Packed symmetric/Hermitian matrix-matrix product; `SpmmOptions`. |
| `Tpmm(AP, n, X, alpha, opts)` | Packed triangular matrix-matrix product; `TriMatrixOptions`. |
| `Tpsm(AP, n, X, alpha, opts)` | Packed triangular matrix-matrix solve; `TriMatrixOptions`. |

`GemmOptions`/`GemmtOptions`/`RankKOptions`/`SymmOptions`/`TriMatrixOptions`
carry a `Threads` field. The side and triangle flags use the same defaults as
the C ABI: `Lower == false` means upper triangle and `SideRight == false` means
the structured matrix is on the left.

```go
A, _ := jabr.NewMatrixFromSlice([]float64{1, 2, 3, 4, 5, 6}, 2, 3)
B, _ := jabr.NewMatrixFromSlice([]float64{1, 0, 0, 1, 1, 1}, 3, 2)
C := jabr.NewMatrix[float64](2, 2)
// C = 2 * A * B + 0 * C, using 2 threads.
if err := ws.Gemm(C, A, B, 2, 0, &jabr.GemmOptions{Threads: 2}); err != nil {
    panic(err)
}
fmt.Println(C.At(0, 0), C.At(1, 1)) // 8 22
```

## Permutations, packed/band inputs and layouts

- Dense matrices may be row- or column-major and may have padded leading
  dimensions. All operations accept zero-copy transposed views from
  `Matrix.Transpose`.
- The packed methods (`Spmv`, `Spr`, `Spr2`, `Spmm`, `Tpmv`, `Tpsv`, `Tpmm`,
  `Tpsm`) take a flat column-packed triangle and its dimension `n`. The array
  must have at least `n*(n+1)/2` elements.
- The band methods (`Gbmv`, `Sbmv`, `Tbmv`, `Tbsv`) take a `Matrix[T]` with
  band storage plus the bandwidth (`k` for symmetric/triangular, `(kl, ku)`
  for general matrices). See the [C ABI conventions](../capi.md#conventions).
- For views, mixed-layout structured operands and the raw strided kernels, use
  `native/include/jabr.h` through cgo or the C ABI.

## Errors and status codes

Errors are returned as `*jabr.Error` with `Op`, `Status`, `Info` and an
optional wrapped `Err`. `Info` is the 1-based failing pivot for factorization
failures (`StatusSingular`, `StatusNotPositiveDefinite`) and `0` otherwise.

| Status | Meaning |
|---|---|
| `StatusOK` | Success. |
| `StatusOutOfMemory` | Allocation failure in libjabr. |
| `StatusDimensionMismatch` | Incompatible operand shapes. |
| `StatusInvalidThreadCount` | Thread count outside `1..ws.MaxThreads()`. |
| `StatusInvalidArgument` | Invalid option, nil matrix, invalid layout, unknown or uncompiled type. |
| `StatusSingular` | Zero pivot during a checked factorization or solve. |
| `StatusNotPositiveDefinite` | Non-positive Cholesky pivot during a checked factorization. |
| `StatusNoConvergence` | An eigenvalue or SVD iteration did not converge. |

Use `jabr.IsSingular(err)`, `jabr.IsNotPositiveDefinite(err)`,
`jabr.IsNoConvergence(err)` or
`errors.Is(err, jabr.ClosedError)`:

```go
A, _ := jabr.NewMatrixFromSlice([]float64{1, 2, 2, 4}, 2, 2)
_, err := ws.Cholesky(A)
if jabr.IsNotPositiveDefinite(err) {
    var je *jabr.Error
    if errors.As(err, &je) {
        fmt.Println("bad pivot:", je.Info) // 1-based
    }
}
```

Factorization options with checks disabled (`NoCheck: true`) return a partial
factor and record the first bad pivot in `Info()` instead of returning an
error; see [Dense factorizations](factorizations.md).

## Why no separate BLAS module?

The Go wrapper exposes the BLAS operations as methods on `Workspace[T]`
rather than a separate namespace. This keeps the scalar type `T` and the
workspace lifetime explicit. For the NumPy-style wrappers over the same
kernels, see [NumPy-style API](numpy.md).

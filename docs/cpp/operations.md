# Operations and BLAS

`Workspace<T>` owns libjabr's packing buffers and worker pool for one scalar
type. Its methods provide explicit BLAS levels 1–3 with default-valued
positional arguments, plus the Julia `LinearAlgebra`-style `mul` conveniences.
`Matrix`/`Vector` operators and free functions use a **per-thread default
workspace** (`thread_local Workspace<T>`) so `A * B`, `A * x` and factor
constructors without an explicit workspace work without setup.

## Workspaces and threads

| API | Behavior |
|---|---|
| `Workspace<T>(max_threads = 0)` | Create a workspace. `0` means `std::thread::hardware_concurrency()` (at least 1). |
| `max_threads()` | Configured worker limit. |
| `handle()`, `api()` | Low-level access to the created workspace and C ABI function table. |
| move construction/assignment | Workspaces are movable but non-copyable; the destructor releases libjabr's buffers and threads. |

`Workspace<T>` does not serialize calls internally. Use one workspace per
concurrent kernel; sharing a workspace between threads without external
synchronization races on its packing buffers. The automatic default workspace
is `thread_local`, so each thread gets its own.

Threaded kernels take a trailing `threads` argument (or the options field in
`GemmOptions`-like structs); `0` is treated as one thread, and a value larger
than `max_threads()` throws `Error` with `Status::InvalidThreadCount`. Level 1
and level 2 kernels are single-threaded.

```cpp
#include <jabr/jabr.hpp>
using namespace jabr;

Workspace<double> ws(4);
std::cout << ws.max_threads() << "\n";

MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
MatrixF64 C = ws.mul(A, B);
std::cout << C(0, 0) << " " << C(1, 1) << "\n"; // 4 11
```

## Julia `LinearAlgebra`-style conveniences

| API | Operation |
|---|---|
| `ws.mul(A, B)` | Dense matrix product `A * B` (GEMM). |
| `ws.mul(A, x)` | Matrix-vector product `A * x` (GEMV). |
| `A * B`, `A * x` | Same products using `default_workspace<T>()`. |
| `A.solve(B)`, `A.solve(b)` | Solve `A * X = B` (matrix or vector right-hand side) via LU. |
| `A.det()`, `A.inv()` | Determinant and inverse via LU. |
| `A.norm()`, `x.norm()` | Frobenius/Euclidean norm via `nrm2`. |
| `solve(A, B)`, `det(A)`, `inv(A)` | Free-function equivalents in namespace `jabr`. |

`ws.mul` uses the dense GEMM/GEMV kernels. Factorizations are documented on
the [Dense factorizations](factorizations.md) page.

```cpp
MatrixF64 A = {{4, 1}, {1, 3}};
VectorF64 b = {1, 2};
VectorF64 x = A.solve(b);
MatrixF64 invA = A.inv();
double d = A.det();
std::cout << x(0) << " " << invA(0, 0) << " " << d << "\n";
```

## Explicit BLAS

`Op` selects the operand transformation: `Op::N` (none), `Op::T` (transpose),
`Op::J` (conjugate) and `Op::C` (conjugate transpose). All trailing flags are
positional arguments with defaults matching the C ABI: upper triangle, left
side, non-unit diagonal, symmetric rather than Hermitian, and one thread.

### Level 1

| Method | Operation |
|---|---|
| `dot(x, y)` | Unconjugated dot product `sum(x(k) * y(k))`. |
| `dotc(x, y)` | Conjugated dot product `sum(conj(x(k)) * y(k))`. |
| `nrm2(x)` | Overflow-safe Euclidean norm as `Real`. |
| `asum(x)` | Sum of absolute values (`|re| + |im|`) as `Real`. |
| `iamax(x)` | **1-based** index of the largest `|re| + |im|`; `0` for an empty vector. |
| `axpy(alpha, x, y)` | In-place `y = alpha*x + y`. |
| `axpby(alpha, x, beta, y)` | In-place `y = alpha*x + beta*y`. |
| `scal(alpha, x)` | In-place `x = alpha*x`. |
| `copy(x, y)` | Copy `x` into `y`. |
| `swap(x, y)` | Exchange `x` and `y` in place. |
| `rot(x, y, c, s)` | Apply a plane rotation. |
| `rotg(a, b, c, s)` | Construct a Givens rotation, updating `a` and filling `c`, `s`. |
| `rotm(x, y, param)` | Apply a modified Givens rotation (`std::array<Real, 5>`); real types only. |
| `rotmg(d1, d2, x1, y1)` | Construct modified Givens parameters; real types only. |

`rotm`/`rotmg` throw `Error` with `Status::InvalidArgument` for complex scalar
types, matching the C ABI.

### Level 2

| Method | Operation |
|---|---|
| `gemv(y, A, x, alpha = 1, beta = 0, opA = Op::N)` | `y = alpha*op(A)*x + beta*y`. |
| `symv(y, A, x, alpha = 1, beta = 0, upper = true, hermitian = false, conjA = false)` | Symmetric/Hermitian matrix-vector product. |
| `trmv(A, x, upper = true, opA = Op::N, unit = false)` | Triangular matrix-vector product in place. |
| `trsv(A, x, upper = true, opA = Op::N, unit = false)` | Triangular solve in place. |
| `ger(A, x, y, alpha = 1, conjY = false)` | Rank-1 update `A += alpha*x*y^T` (or `y^H` when `conjY`). |
| `syr(A, x, alpha = 1, upper = true, hermitian = false)` | Rank-1 symmetric/Hermitian triangle update. |
| `syr2(A, x, y, alpha = 1, upper = true, hermitian = false)` | Rank-2 symmetric/Hermitian triangle update. |

### Level 3

| Method | Operation / options |
|---|---|
| `gemm(C, A, B, alpha = 1, beta = 0, opA = Op::N, opB = Op::N, threads = 1)` | `C = alpha*op(A)*op(B) + beta*C`. |
| `gemmt(C, A, B, alpha = 1, beta = 0, upper = true, opA = Op::N, opB = Op::N, threads = 1)` | One triangle of the GEMM product. |
| `rankk(C, A, B = nullptr, alpha = 1, beta = 0, upper = true, hermitian = false, opA = Op::N, opB = Op::N, threads = 1)` | `syrk`/`herk` when `B == nullptr`, `syr2k`/`her2k` otherwise. |
| `symm(C, A, B, alpha = 1, beta = 0, upper = true, hermitian = false, conjA = false, opB = Op::N, sideLeft = true, threads = 1)` | Symmetric/Hermitian matrix-matrix product on the left or right. |
| `trmm(A, X, alpha = 1, upper = true, opA = Op::N, unit = false, sideLeft = true, threads = 1)` | Triangular matrix-matrix product in place on `X`. |
| `trsm(A, X, alpha = 1, upper = true, opA = Op::N, unit = false, sideLeft = true, threads = 1)` | Triangular solve with matrix right-hand side in place on `X`. |

```cpp
Workspace<double> ws(4);
MatrixF64 A = {{1, 2, 3}, {4, 5, 6}};
MatrixF64 B = {{1, 0}, {0, 1}, {1, 1}};
MatrixF64 C = MatrixF64::zeros(2, 2);
ws.gemm(C, A, B, 2.0, 0.0, Op::N, Op::N, 2);
// C == 2 * A * B

MatrixF64 L = {{2, 0}, {1, 4}};
MatrixF64 X = {{2, 4}, {5, 6}};
ws.trsm(L, X, 1.0, /*upper=*/false, Op::N, /*unit=*/false, /*sideLeft=*/true, 2);
```

## Packed, band and strided operands

The high-level C++ methods cover dense row-major `Matrix<T>` and `Vector<T>`
(and all the dense BLAS operations above). For band storage, packed triangles,
strided vectors, column-major matrices and custom output layouts, use the C ABI
in `native/include/jabr.h` with explicit `jabr_matrix`/`jabr_vector`
descriptors; see the [C ABI conventions](../capi.md#conventions). The C ABI
also exposes the extra routines that the ergonomic wrapper does not wrap
(`gbmv`, `sbmv`, `spmv`, `tbmv`, `tbsv`, `tpmv`, `tpsv`, `spr`, `spr2`,
`spmm`, `tpmm`, `tpsm`).

Symmetric, Hermitian and triangular dense operations are available through the
`upper`/`lower`, `hermitian`, `conjA`, `unit` and `sideLeft` flags of the
`Workspace` methods above.

## Errors and status codes

Kernel and factor failures throw `jabr::Error`, derived from
`std::runtime_error`. It exposes `op()`, `status()`, `info()` (the 1-based
failing pivot where applicable), `is_singular()`,
`is_not_positive_definite()` and `is_no_convergence()`.

| Status | Meaning |
|---|---|
| `Status::Ok` | Success. |
| `Status::OutOfMemory` | Allocation failure in libjabr. |
| `Status::DimensionMismatch` | Incompatible operand shapes. |
| `Status::InvalidThreadCount` | Thread count outside `1..ws.max_threads()`. |
| `Status::InvalidArgument` | Invalid option, unknown or uncompiled type, unsupported operation. |
| `Status::Singular` | Zero pivot during a checked factorization or solve. |
| `Status::NotPositiveDefinite` | Non-positive Cholesky pivot during a checked factorization. |
| `Status::NoConvergence` | An eigenvalue or SVD iteration did not converge. |

Some local shape checks in constructors and operators throw
`std::invalid_argument` before calling libjabr (for example ragged initializer
lists or mismatched `A + B`). Kernel calls and factor constructors throw
`jabr::Error`.

```cpp
try {
    MatrixF64 singular = {{1, 2}, {2, 4}};
    MatrixF64 inv = singular.inv();
} catch (const Error& err) {
    std::cout << err.op() << ": " << err.what() << "\n";
    if (err.is_singular())
        std::cout << "failing pivot: " << err.info() << "\n"; // 1-based
}
```

Factorization constructors with `check = false` return a partial factor with
`success() == false` and `info()` set to the first bad pivot instead of
throwing; see [Dense factorizations](factorizations.md).

The default `Workspace<T>` used by operators is per-thread and runs its
kernels on one thread. For repeated multi-threaded calls, hold an explicit
`Workspace<T>` and pass the desired `threads` argument.

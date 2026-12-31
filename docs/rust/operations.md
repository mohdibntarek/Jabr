# Operations and BLAS

Every kernel call goes through `Workspace<T>`, which owns libjabr's packing
buffers and worker pool for one scalar type. It provides the Julia
`LinearAlgebra`-style conveniences (`mul`, `solve`, `inv`, ...) and explicit
BLAS levels 1–3 with option structs. Root-level NumPy-style free functions use
a fresh default workspace per call; see the [NumPy-style API](numpy.md).

## Workspaces and threads

| API | Behavior |
|---|---|
| `Workspace::<T>::new(max_threads)` | Create a workspace with at most `max_threads` workers (`0` is clamped to 1). |
| `Workspace::<T>::new_default()` | Size the workspace from `std::thread::available_parallelism()` (at least 1). |
| `ws.max_threads()` | Report the configured limit. |

`new` loads `libjabr` and rejects an uncompiled scalar type with a descriptive
`Error`. Dropping the workspace releases libjabr's buffers and threads. Calls
on one workspace are serialized by an internal mutex, so `Workspace<T>` is
`Send + Sync` and safe to share between threads, but a single workspace runs
one kernel at a time. Use one workspace per concurrent kernel.

Threaded operations take a `threads: usize` field in their options struct;
`0` means one thread. A value larger than `ws.max_threads()` returns
`Status::InvalidThreadCount`. Level 1 and level 2 kernels are single-threaded.

```rust
use jabr::{Matrix, Workspace};

let ws = Workspace::<f64>::new(4)?;
println!("max threads: {}", ws.max_threads());

let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
let c = ws.mul(&a, &b)?;
assert_eq!((c.at(0, 0), c.at(1, 1)), (4.0, 11.0));
```

## Julia `LinearAlgebra`-style conveniences

| Method | Operation |
|---|---|
| `ws.mul(a, b)` | Dense matrix product `a * b` (GEMM); accepts any `AsMatrixRef` such as `Matrix`, `&Matrix` or `MatrixView`. |
| `ws.solve(a, b)` | Solve `a * X = b` for a matrix right-hand side via LU with partial pivoting. |
| `ws.solve_vec(a, b)` | Solve `a * x = b` for a vector right-hand side. |
| `ws.inv(a)` | Inverse of a square matrix via LU. |
| `ws.det(a)` | Determinant of a square matrix via LU. |
| `ws.norm(x)` | Euclidean vector norm (`nrm2`). |

`mul` uses the dense GEMM kernel; structured and packed operations are
available through the explicit BLAS methods below. Factorizations are
documented on the [Dense factorizations](factorizations.md) page.

```rust
let a = Matrix::from_slice(&[4.0, 1.0, 1.0, 3.0], 2, 2)?;
let b = [1.0, 2.0];
let x = ws.solve_vec(&a, &b)?;
let inv = ws.inv(&a)?;
let det = ws.det(&a)?;
println!("{x:?} {} {det}", inv.at(0, 0));
```

## Explicit BLAS

BLAS method names use snake_case matching the C ABI (`gemm`, `gemv`,
`trsm`, ...). `Op` selects the operand transformation: `Op::N` (none), `Op::T`
(transpose), `Op::J` (conjugate) and `Op::C` (conjugate transpose). Options
structs implement `Default`; the defaults are upper triangle, left side,
non-unit diagonal, symmetric rather than Hermitian, and one thread.

### Level 1

| Method | Operation |
|---|---|
| `dotu(x, y)` | Unconjugated dot product `sum(x[k] * y[k])`. |
| `dotc(x, y)` | Conjugated dot product `sum(conj(x[k]) * y[k])`. |
| `nrm2(x)` | Overflow-safe Euclidean norm as `T::Real`. |
| `asum(x)` | Sum of absolute values (`|re| + |im|` for complex) as `T::Real`. |
| `iamax(x)` | **1-based** index of the largest `|re| + |im|`; `0` for an empty slice. |
| `axpy(alpha, x, y)` | In-place `y = alpha*x + y`. |
| `axpby(alpha, x, beta, y)` | In-place `y = alpha*x + beta*y`. |
| `scal(alpha, x)` | In-place `x = alpha*x`. |
| `copy(x, y)` | Copy `x` into `y`. |
| `swap(x, y)` | Exchange `x` and `y` in place. |
| `rot(x, y, c, s)` | Apply a plane rotation with real `c: T::Real` and `s: T`. |
| `rotg(a, b)` | Construct a Givens rotation; returns `(r, c, s)`. |
| `rotm(x, y, param)` | Apply a modified Givens rotation (real types only). |
| `rotmg(d1, d2, x1, y1)` | Construct modified Givens parameters (real types only). |

### Level 2

| Method | Options and operation |
|---|---|
| `gemv(a, x, y, alpha, beta, opts)` | `y = alpha*op(a)*x + beta*y`; `GemvOptions{op}`. |
| `gbmv(ab, m, kl, ku, x, y, alpha, beta, opts)` | Band matrix-vector product; `GemvOptions`. |
| `symv(a, x, y, alpha, beta, opts)` | Symmetric/Hermitian matrix-vector product; `SymvOptions{lower, hermitian, conj_a}`. |
| `sbmv(ab, k, x, y, alpha, beta, opts)` | Symmetric band matrix-vector product; `SymvOptions`. |
| `spmv(ap, n, x, y, alpha, beta, opts)` | Packed symmetric/Hermitian matrix-vector product; `SymvOptions`. |
| `trmv(a, x, opts)` | Triangular matrix-vector product in place; `TriVecOptions{lower, op, unit}`. |
| `trsv(a, x, opts)` | Triangular solve in place; `TriVecOptions`. |
| `tbmv(ab, k, x, opts)`, `tbsv(ab, k, x, opts)` | Band triangular product and solve; `TriVecOptions`. |
| `tpmv(ap, n, x, opts)`, `tpsv(ap, n, x, opts)` | Packed triangular product and solve; `TriVecOptions`. |
| `ger(a, x, y, alpha, conj_y)` | Rank-1 general update `A += alpha*x*y^T` (or `y^H` when `conj_y`). |
| `syr(a, x, alpha, opts)` | Rank-1 symmetric/Hermitian triangle update; `SymOptions{lower, hermitian}`. |
| `spr(ap, n, x, alpha, opts)` | Packed rank-1 update; `SymOptions`. |
| `syr2(a, x, y, alpha, opts)`, `spr2(ap, n, x, y, alpha, opts)` | Rank-2 dense/packed update; `SymOptions`. |

### Level 3

| Method | Options and operation |
|---|---|
| `gemm(c, a, b, alpha, beta, opts)` | `C = alpha*op(a)*op(b) + beta*C`; `GemmOptions{op_a, op_b, threads}`. |
| `gemmt(c, a, b, alpha, beta, opts)` | One triangle of the GEMM product; `GemmtOptions{lower, op_a, op_b, threads}`. |
| `rankk(c, a, alpha, beta, opts)` | `syrk`/`herk` update `C = alpha*op(a)*op(a)^T/H + beta*C`; `RankKOptions`. |
| `rank2k(c, a, b, alpha, beta, opts)` | `syr2k`/`her2k` update using two operands; `RankKOptions`. |
| `symm(c, a, b, alpha, beta, opts)` | `C = alpha*A*B + beta*C` or `C = alpha*B*A + beta*C` for symmetric/Hermitian `a`; `SymmOptions`. |
| `trmm(a, x, alpha, opts)` | `X = alpha*op(A)*X` or `X*op(A)` for triangular `a`; `TriMatrixOptions`. |
| `trsm(a, x, alpha, opts)` | Solve a triangular system with matrix right-hand side; `TriMatrixOptions`. |
| `spmm(ap, n, b, c, alpha, beta, opts)` | Packed symmetric/Hermitian matrix-matrix product; `SpmmOptions`. |
| `tpmm(ap, n, x, alpha, opts)` | Packed triangular matrix-matrix product; `TriMatrixOptions`. |
| `tpsm(ap, n, x, alpha, opts)` | Packed triangular matrix-matrix solve; `TriMatrixOptions`. |

`GemmOptions`/`GemmtOptions`/`RankKOptions`/`SymmOptions`/`TriMatrixOptions`
carry a `threads` field. `lower == false` means the upper triangle and
`side_right == false` means the structured matrix is on the left.

```rust
use jabr::{GemmOptions, TriMatrixOptions};

let a = Matrix::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3)?;
let b = Matrix::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 3, 2)?;
let mut c = Matrix::zeros(2, 2);
ws.gemm(&mut c, &a, &b, 2.0, 0.0, GemmOptions {
    threads: 2,
    ..Default::default()
})?;
assert_eq!(c.at(0, 0), 8.0);

let l = Matrix::from_slice(&[2.0, 0.0, 1.0, 4.0], 2, 2)?;
let mut x = Matrix::from_slice(&[2.0, 4.0, 5.0, 6.0], 2, 2)?;
ws.trsm(&l, &mut x, 1.0, TriMatrixOptions {
    lower: true,
    threads: 2,
    ..Default::default()
})?;
```

## Packed, band and strided operands

- Owned `Matrix<T>` is row-major; `MatrixView`/`MatrixViewMut` accept both
  layouts, padded leading dimensions and zero-copy transposes/strides. Workspace
  methods are generic over `AsMatrixRef`/`AsMatrixMut`, so pass a view directly.
- Packed level-2/level-3 methods (`spmv`, `spr`, `spr2`, `spmm`, `tpmv`,
  `tpsv`, `tpmm`, `tpsm`) take a column-packed triangle `&[T]`/`&mut [T]` and
  its dimension `n`; the slice must contain at least `n*(n+1)/2` elements.
- Band methods (`gbmv`, `sbmv`, `tbmv`, `tbsv`) take a matrix or view in band
  storage plus the bandwidth (`k` or `kl, ku`). See the
  [C ABI conventions](../capi.md#conventions) for the exact layouts.
- Strided vectors in the C ABI use an explicit stride; the high-level Rust API
  accepts contiguous slices. For negative-stride vectors, structured views
  beyond matrices, or the raw kernel surface, call `native/include/jabr.h`
  through a small FFI wrapper or use Jabr's C ABI directly.

## Errors and status codes

Errors are returned as `Result<_, Error>`. `Error` has public `op: &'static str`,
`status: Status`, `info: usize` and `message: Option<String>` fields, plus
`is_singular()`, `is_not_positive_definite()` and `is_no_convergence()` helpers. `Info` is the 1-based
failing pivot for factorization failures and `0` otherwise.

| Status | Meaning |
|---|---|
| `Status::Ok` | Success. |
| `Status::OutOfMemory` | Allocation failure in libjabr. |
| `Status::DimensionMismatch` | Incompatible operand shapes. |
| `Status::InvalidThreadCount` | Thread count outside `1..ws.max_threads()`. |
| `Status::InvalidArgument` | Invalid option, invalid layout, unknown or uncompiled type. |
| `Status::Singular` | Zero pivot during a checked factorization or solve. |
| `Status::NotPositiveDefinite` | Non-positive Cholesky pivot during a checked factorization. |
| `Status::NoConvergence` | An eigenvalue or SVD iteration did not converge (`err.is_no_convergence()`). |
| `Status::Unknown(code)` | An unrecognized C ABI status code. |

```rust
let a = Matrix::from_slice(&[1.0, 2.0, 2.0, 4.0], 2, 2)?;
let err = ws.cholesky(&a).unwrap_err();
assert!(err.is_not_positive_definite());
assert_eq!(err.op, "Cholesky");
assert_eq!(err.info, 1);
```

Factorization options with `no_check: true` return a partial factor with
`success() == false` and `info()` set to the first bad pivot instead of
returning an error; see [Dense factorizations](factorizations.md).

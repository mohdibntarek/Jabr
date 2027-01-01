# `Jabr.BLAS`

`jabr.BLAS` wraps the BLAS levels 1–3 routines on Jabr's own Zig kernels
(no host BLAS or LAPACK). Level 1 and 2 functions accept vectors/matrices as
`JabrVector`/`JabrMatrix` objects, nested arrays or typed arrays, and mutate
their output arguments in place; vector results are returned for chaining.

Mixed dtypes promote like the rest of the API (`f32` + `f64` to `f64`, real +
complex to `c32`/`c64`): read-only operands are converted to the common dtype
and allocated results use it. An operand that is updated in place (`y` of
`axpy`/`copy`/`gemv`/`symv`, both vectors of `swap`/`rot`/`rotm`, `x` of
`trmv`/`trsv`/`tbmv`/`tpmv`, `A` of `ger`/`syr`/`syr2`) must already have the
common dtype: a converted copy would leave the caller's array unchanged, so a
mismatch throws `InvalidArgument` asking for an explicit `astype`.

In-place matrix operands (`A` of `ger`/`syr`/`syr2`, `X` of `tpmm`/`tpsm`,
`C` of `spmmInto`) are written directly: a dense matrix or transposed view
works, while a triangular or symmetric view has no dense storage and throws
`InvalidArgument` instead of updating a hidden copy; `spmmInto`'s `C` must
have the packed matrix's dtype. A triangular view passed to `trmv`/`trsv` (or
`BLAS.trmm`/`trsm`) supplies its own triangle and unit flag: an explicit
`uplo`, or `diag: "N"` on a unit-diagonal view, contradicting it throws. A
symmetric/Hermitian view passed to `symv` is mirrored the way the view is, and
`hemv` of a complex symmetric view (or `symv` with a contradicting `herm`)
throws.

Outputs must not share memory with inputs (libjabr requires outputs not to
alias inputs): an output over the same buffer as another argument, such as
`gemv` with `y` equal to `x` or `gemmInto(A, A, B)`, throws `InvalidArgument`
on both the native and the WebAssembly runtime. Only the elementwise
`axpy`/`axpby`/`copy`/`swap` accept exactly the same view for both vectors.
Interleaved but disjoint views of one buffer are fine.

## Level 1

| Call | Operation |
|---|---|
| `BLAS.dot(x, y)` | `Σ conj(x) y` for complex, `Σ x y` for real (`dotc`/`dotu` chosen by dtype) |
| `BLAS.dotu(x, y)`, `BLAS.dotc(x, y)` | unconjugated / conjugated dot product |
| `BLAS.nrm2(x)` | overflow-safe Euclidean norm |
| `BLAS.asum(x)` | `Σ(|re| + |im|)` |
| `BLAS.iamax(x)` | 1-based index of the largest magnitude (0 for empty) |
| `BLAS.axpy(alpha, x, y)` | `y = alpha x + y` |
| `BLAS.axpby(alpha, x, beta, y)` | `y = alpha x + beta y` |
| `BLAS.scal(alpha, x)` | `x = alpha x` |
| `BLAS.copy(x, y)` | copy `x` into `y` |
| `BLAS.swap(x, y)` | swap contents of `x` and `y` |
| `BLAS.rot(x, y, c, s)` | plane rotation |
| `BLAS.rotg(a, b)`, `BLAS.rotm(x, y, param)`, `BLAS.rotmg(d1, d2, x1, y1)` | Givens/modified Givens helpers |

## Level 2

| Call | Operation |
|---|---|
| `BLAS.gemv(op, alpha, A, x, beta = 0, y?)` | `y = alpha op(A) x + beta y` (allocates `y` when omitted) |
| `BLAS.gbmv(op, alpha, AB, m, kl, ku, x, beta = 0, y?)` | banded matrix-vector product |
| `BLAS.ger`, `geru`, `gerc(alpha, x, y, A?)` | rank-1 update (`A += alpha x yᵀ` or `x yᴴ`) |
| `BLAS.symv`, `hemv(A, x, { uplo, alpha, beta, y })` | symmetric/Hermitian matrix-vector product |
| `BLAS.sbmv(alpha, AB, k, x, { uplo, herm, beta, y })` | symmetric/Hermitian band matrix-vector product |
| `BLAS.spmv(alpha, P, x, { beta, y })` | packed symmetric/Hermitian matrix-vector product |
| `BLAS.trmv`, `trsv(A, x, { uplo, trans, diag })` | triangular product/solve in place |
| `BLAS.tbmv`, `tbsv(alpha, AB, k, x, { uplo, trans, diag })` | band triangular product/solve |
| `BLAS.tpmv`, `tpsv(alpha, P, x, { trans, diag })` | packed triangular product/solve |
| `BLAS.syr`, `her(A, alpha, x, { uplo })` | rank-1 triangular update |
| `BLAS.syr2`, `her2(A, alpha, x, y, { uplo })` | rank-2 triangular update |
| `BLAS.spmm(alpha, P, B, { beta, side })`, `spmmInto` | packed symmetric/Hermitian matrix-matrix product |
| `BLAS.tpmm`, `tpsm(alpha, P, X, { side, trans, diag })` | packed triangular matrix-matrix product/solve in place |

Packed functions accept a `PackedSymmetric`/`PackedHermitian`/`PackedTriangular`
object, or a flat packed buffer with `{ n, uplo, dtype, herm }` options.
Options accept `"U"`/`"L"`, `"N"`/`"T"`/`"C"`, and `"N"`/`"U"`, or booleans.

## Level 3

`BLAS.gemm(opA, opB, A, B, alpha = 1, beta = 0)` returns the product
`alpha op(A) op(B)`; `BLAS.symm(side, uplo, alpha, A, B, beta = 0)`,
`BLAS.hemm(...)`, `BLAS.gemmt(opA, opB, alpha, A, B, beta = 0, { uplo })`,
`BLAS.syrk(uplo, trans, alpha, A, beta = 0)`, `BLAS.herk(...)`,
`BLAS.syr2k(...)`, `BLAS.her2k(...)`,
`BLAS.trmm(side, uplo, transa, diag, alpha, A, B)` and
`BLAS.trsm(side, uplo, transa, diag, alpha, A, B)` follow the reference BLAS
argument order. The instance methods `jabr.gemm`, `jabr.syrk`, `jabr.trsm`
and friends are the ergonomic options-object equivalents described in
[Operations](operations.md).

```js
const A = jabr.rowMajor([[1, 2], [3, 4]]);
const x = [1, 1];

console.log(jabr.BLAS.dot(x, [2, 3]));       // 5
console.log(jabr.BLAS.nrm2([3, 4]));        // 5
const y = jabr.BLAS.axpy(2, x, [1, 1]);      // y = [3, 3]
console.log(jabr.BLAS.gemv("N", 1, A, x));   // JabrVector [3, 7]
console.log(jabr.BLAS.gemm("N", "T", A, A).toArray()); // [[5, 11], [11, 25]]
console.log(jabr.BLAS.syrk("L", "N", 1, A).toArray());
```

Threads are controlled by `jabr.BLAS.set_num_threads(n)` /
`get_num_threads()` (default 1), or the `threads` option on sugar calls.

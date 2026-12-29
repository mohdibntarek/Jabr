# Ergonomic matrix API

The low-level kernels in [BLAS-3 kernels](blas3.md) operate on row-major flat
buffers with explicit leading dimensions. The sugar layer adds matrix-shaped
entry points on top of them without replacing or wrapping away the low-level
API. It adds no copies for supported Julia layouts and negligible overhead for
Zig `MatrixView` slices.

LAPACK and dense factorizations remain out of scope: the sugar layer exposes
the BLAS-3 operations only.

## Julia

`using Jabr` exports the matrix API. The low-level row-major kernels remain
available under `Jabr.JuliaBlas3`.

### Mutating functions

```julia
gemm!(C, A, B; alpha=one(eltype(C)), beta=zero(eltype(C)), threads=1, ws=nothing)
gemm!(C, A, B, alpha, beta; threads=1, ws=nothing)
syrk!(C, A; uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=1, ws=nothing)
syrk!(C, A, alpha, beta; uplo=:L, trans=:N, threads=1, ws=nothing)
syr2k!(C, A, B; uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=1, ws=nothing)
herk!(C, A; uplo=:L, trans=:N, alpha=one(real(eltype(C))), beta=zero(real(eltype(C))), threads=1, ws=nothing)
her2k!(C, A, B; uplo=:L, trans=:N, alpha=one(eltype(C)), beta=zero(real(eltype(C))), threads=1, ws=nothing)
symm!(C, A, B; side=:L, uplo=:L, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=1, ws=nothing)
hemm!(C, A, B; side=:L, uplo=:L, alpha=one(eltype(C)), beta=zero(eltype(C)), threads=1, ws=nothing)
trmm!(A, B; side=:L, uplo=:L, transa=:N, diag=:N, alpha=one(eltype(B)), threads=1, ws=nothing)
trsm!(A, B; side=:L, uplo=:L, transa=:N, diag=:N, alpha=one(eltype(B)), threads=1, ws=nothing)
```

Each mutating function also accepts `alpha` (and `beta` where applicable) as
positional arguments. Options are parsed from symbols, characters, or strings
(`:L`/`'L'`/`"L"`, `:N`/`'N'`, `:U`, and so on). `transa` and `trans` accept
`N`/`T`/`C`; `syrk!`/`syr2k!` accept `N`/`T` and `herk!`/`her2k!` accept
`N`/`C` (with `T` accepted as conjugate transpose for Hermitian variants).

`trsm!` and `trmm!` also accept `LowerTriangular`/`UpperTriangular` wrappers
(and their `transpose`/`adjoint` wrappers). The wrapper selects the stored
triangle, and `side`, `transa`, and `diag` compose with it as usual.

### Non-mutating convenience wrappers

`gemm`, `syrk`, `herk`, `syr2k`, `her2k`, `symm`, `hemm`, `trmm`, and `trsm`
allocate the result and call the corresponding mutating function. The rank-k
non-mutating wrappers return a full symmetric/Hermitian matrix by mirroring the
computed triangle.

### Column-major mapping

A column-major `m x n` matrix is a row-major `n x m` matrix (its transpose), so
plain Julia matrices map onto the row-major kernels with a zero-copy layout
swap:

- `gemm!(C, A, B)` on column-major `C` solves `C^T = alpha * B^T * A^T + beta * C^T`
  by swapping the operands and using transposed/descriptor flags.
- `syrk!`, `herk!`, `syr2k!`, and `her2k!` swap the requested triangle
  (`:L <-> :U`) and select the matching low-level orientation. Complex
  conjugate-transpose variants are mapped with conjugation flags where the
  layout permits it.
- `symm!`/`hemm!` swap `side` and triangle and multiply on the transposed
  equation.
- `trmm!`/`trsm!` swap `side`, flip the stored triangle, and keep the
  effective `transa`/`diag` on the transposed equation.

Supported zero-copy operands and results are dense `Matrix` values, unit-stride
`SubArray` views (including padded leading dimensions `stride(X, 2) > size(X, 1)`),
`RowMajorMatrix`/`ColMajorMatrix` wrappers, and `Transpose` wrappers (and real
`Adjoint` wrappers, where conjugation is the identity). A few orientations that
cannot be represented by an `N`/`T`/`C` flag (for example a complex `Adjoint`
of a column-major matrix in a rank-k call) are materialized internally. Other
`AbstractMatrix` types fall back to generic scalar loops without copying; their
`getindex`/`setindex!` methods must be defined.

Dimensions are validated through `size` before any call, and failures throw
`DimensionMismatch` naming the operands (for example `gemm!: C is ... A is ...
B is ...`). Element types of the operands must match, and `threads >= 1` is
required.

### Default workspace and growth policy

When `ws === nothing`, the sugar API uses a workspace cached in
`task_local_storage()` keyed by `(:jabr_workspace, eltype)`. Each Julia task
gets its own workspace, so concurrent `Threads.@spawn` tasks never share
packing buffers. The validated `Workspace{T}` is passed to the low-level
kernel on every call.

The cached workspace grows monotonically: a call with `threads = t` replaces
the task's cache when its current `max_threads < t`, allocating
`JuliaBlas3.Workspace(T, t)`. Calls with smaller thread counts reuse the larger
workspace without shrinking it. Passing an explicit `ws` bypasses the cache;
it must be a `JuliaBlas3.Workspace{T}` with `ws.max_threads >= threads`.

### Zero-copy matrix wrappers and LinearAlgebra integration

`RowMajorMatrix` and `ColMajorMatrix` wrap a flat `AbstractVector` with
`rows`, `cols`, and leading dimension `ld` while implementing `AbstractMatrix`.
They support indexing, `copy`/`Matrix`/`Array` materialization, `parent`, and
`pointer` (the first element of the underlying buffer).

```julia
data = vec(permutedims(A))
rm = rowmajor(data, size(A)...)      # A as a row-major matrix; shares data
cm = colmajor(A)                     # column-major view of A; shares storage
unbox(cm)                            # Array view sharing the same memory
unbox(rm)                            # transpose view sharing the same memory
```

`colmajor` accepts column-major strided matrices/views and `transpose` of a
real `RowMajorMatrix`; `rowmajor` accepts row-major strided matrices/views and
`transpose`/real `adjoint` of column-major storage. Padded wrappers cannot be
reshaped zero-copy by `unbox` (it throws `ArgumentError`; use `Matrix(A)` to
copy). `RowMajorMatrix(A)`/`ColMajorMatrix(A)` construct copies from arbitrary
`AbstractMatrix` values.

For the wrapper types (not for plain `Array` values, to avoid type piracy),
`LinearAlgebra.mul!`, `lmul!`, `rmul!` route to `gemm!`, and `ldiv!`/`rdiv!`
with `LowerTriangular`/`UpperTriangular` wrappers containing a `RowMajorMatrix`
or `ColMajorMatrix` route to `trsm!`. General dense solves still require a
factorization and are intentionally not provided by this BLAS-3 layer.

### Example

```julia
using Jabr
using LinearAlgebra

A = [1.0 2.0 3.0; 4.0 5.0 6.0]
B = [1.0 0.0; 0.0 1.0; 1.0 1.0]
C = zeros(2, 2)

gemm!(C, A, B)                         # C = A * B
gemm!(C, A, transpose(A))              # transposed wrapper, no copy
gemm!(C, A, B, 2.0, -1.0; threads=4)   # alpha/beta and thread count
S = fill(NaN, 2, 2)
syrk!(S, A; uplo=:L)                   # lower triangle only
X = copy(B); L = [2.0 0.0 0.0; 1.0 1.0 0.0; 0.0 3.0 4.0]
trsm!(L, X; side=:L, uplo=:L)          # solve L * X = B in place
```

## Zig

`jabr.MatrixView(T)` and `jabr.ConstMatrixView(T)` wrap row-major slices with
`data: []T` (or `[]const T`), `rows`, `cols`, and `ld`. Construction checks
dimensions and buffer length and returns `error.DimensionMismatch`:

```zig
const V = jabr.MatrixView(f64);
const a_view = try V.init(&a, 2, 3);            // ld = cols
const b_view = try V.initWithLd(&b, 3, 2, 4);   // padded leading dimension
const block = try a_view.sub(1, 0, 1, 3);       // zero-copy submatrix
const ro = a_view.asConst();                    // ConstMatrixView
const x = try block.at(0, 1);                   // checked element access
```

`sub(r0, c0, rows, cols)` keeps the parent's `ld` and returns a view over the
corresponding slice. Out-of-bounds submatrices and too-short buffers return
`error.DimensionMismatch`.

### Sugar entry points and options

Inside `Blas3(T)` the sugar methods accept both mutable and const views for
input operands and require a mutable `MatrixView(T)` for the output/solution.
Every options struct has defaults, so `.{}` is the simplest call:

```zig
try B3.gemm(&ws, c, a, b, .{}); // alpha=1, beta=0, N/N, threads=1
try B3.gemm(&ws, c, a, b, .{ .alpha = 2, .beta = -1, .trans_b = true, .threads = 4 });
try B3.syrk(&ws, s, a, .{ .uplo = .lower, .trans = false });
try B3.trsm(&ws, l, x, .{ .uplo = .lower, .transa = .no, .diag = .non_unit, .alpha = 1 });
try B3.trmm(&ws, l, x, .{ .side = .left, .uplo = .upper });
```

Options structs (nested under `Blas3(T)`):

- `GemmOptions`: `alpha: T = 1`, `beta: T = 0`, `trans_a: bool = false`,
  `trans_b: bool = false`, `threads: usize = 1`.
- `SyrkOptions`: `uplo: Uplo = .lower`, `trans: bool = false`,
  `alpha: T = 1`, `beta: T = 0`, `threads: usize = 1`.
- `TrsmOptions` (and alias `TrmmOptions`): `side: Side = .left`,
  `uplo: Uplo = .lower`, `transa: Trans = .no`, `diag: Diag = .non_unit`,
  `alpha: T = 1`, `threads: usize = 1`.

`trans_a`/`trans_b`/`trans` select the non-conjugated transpose flag; use
`transa: Trans` in `TrsmOptions` for `.no`, `.transpose`, or `.conjugate`.
Dimension and view validation runs before the kernel and returns
`error.DimensionMismatch`; invalid thread counts return
`error.InvalidThreadCount`.

`Workspace.initDefault(allocator, io)` sizes a workspace to
`std.Thread.getCpuCount()` capped at `jabr.max_workers`. The explicit
`Workspace.init(allocator, io, max_threads)` remains available when you want a
specific cap. The low-level row-major entry points (`gemmRaw`, `syrkRaw`,
`trsmRaw`, `gemmNn`, `syrkLower`, `trsmLower`, and the rest) keep their
original names and signatures.

### Example

```zig
const B3 = jabr.f64blas;
var ws = try B3.Workspace.initDefault(init.gpa, init.io);
defer ws.deinit();

var c: [4]f64 = @splat(0);
const a_data = [_]f64{ 1, 2, 3, 4, 5, 6 };
const b_data = [_]f64{ 1, 0, 0, 1, 1, 1 };
const a = try jabr.ConstMatrixView(f64).init(&a_data, 2, 3);
const b = try jabr.ConstMatrixView(f64).init(&b_data, 3, 2);
const c_view = try jabr.MatrixView(f64).init(&c, 2, 2);
try B3.gemm(&ws, c_view, a, b, .{ .threads = @min(4, ws.max_threads) });

var s = [_]f64{ 0, -1, 0, 0 };
const s_view = try jabr.MatrixView(f64).init(&s, 2, 2);
try B3.syrk(&ws, s_view, a, .{ .uplo = .lower });

var x = [_]f64{ 1, 0, 0, 1, 1, 1 };
const l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 };
const l_view = try jabr.ConstMatrixView(f64).init(&l, 3, 3);
const x_view = try jabr.MatrixView(f64).init(&x, 3, 2);
try B3.trsm(&ws, l_view, x_view, .{ .uplo = .lower });
```

## Low-level API

The row-major kernels documented in [BLAS-3 kernels](blas3.md) remain the
primitive layer. Call `Jabr.JuliaBlas3.gemm!(ws, C, ldc, A, lda, B, ldb, m, n,
k, alpha, beta; transa='N', transb='N', threads=...)` in Julia or
`B3.gemmRaw(&ws, transa, transb, c.ptr, ldc, a.ptr, lda, b.ptr, ldb, m, n, k,
alpha, beta, threads)` in Zig for direct control of flat buffers and explicit
leading dimensions.

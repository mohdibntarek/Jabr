# Explicit BLAS calls

This page covers the `MatrixView`-based BLAS-3 sugar in Zig: direct calls to
`gemm`, `syrk`, `trsm`, and `trmm` with default-valued options structs. The
higher-level `Matrix`/view API is described in
[Matrices, vectors and views](matrices.md) and [Operations](operations.md);
the raw flat-buffer kernels are in [Low-level kernels](low-level.md).

The sugar adds negligible overhead for `MatrixView` slices. LAPACK is never
called; dense factorizations live in the dedicated factorization guide.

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

## Sugar entry points and options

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

## Example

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

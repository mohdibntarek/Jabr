# Explicit BLAS calls

This page covers the BLAS-3 sugar in Zig: direct calls to `gemm`, `syrk`,
`trsm`, and `trmm` with default-valued options structs. These are available
on the workspace (`ws.gemm(...)`), in `jabr.api` (`jabr.api.gemm(&ws, ...)`),
and in `jabr.Blas3(T)` (`jabr.f64blas.gemm(&ws, ...)`). The higher-level
view API is described in [Matrices, vectors and views](matrices.md) and
[Operations](operations.md); the raw flat-buffer kernels are in
[Low-level kernels](low-level.md).

The sugar adds negligible overhead. LAPACK is never called; dense
factorizations live in the dedicated [factorizations guide](factorizations.md).

`jabr.rowMajor(data, rows, cols)` and `jabr.colMajor(data, rows, cols)` build
zero-copy shared views (with `initWithLd`-style variants `rowMajorWithLd` /
`colMajorWithLd` for padded buffers). `jabr.MatrixView(T)` and
`jabr.ConstMatrixView(T)` remain as aliases of the row-major matrix types:

```zig
var a = [_]f64{ 1, 2, 3, 4, 5, 6 };
var b = [_]f64{ 1, 0, 0, 1, 1, 1 };
var c: [4]f64 = @splat(0);
const a_view = try jabr.rowMajor(&a, 2, 3);          // ld = cols
const b_view = try jabr.colMajor(&b, 3, 2);          // ld = rows
const c_view = try jabr.colMajor(&c, 2, 2);
var padded_buf = [_]f64{ 1, 2, 3, 99, 4, 5, 6 }; // 2x3 with ld=4
const padded = try jabr.rowMajorWithLd(&padded_buf, 2, 3, 4); // explicit ld
// See "Leading dimension (ld) and padded storage" in matrices.md.
const block = try c_view.sub(0, 0, 1, 1);            // zero-copy submatrix
const ro = a_view.asConst();
const x = try block.at(0, 0);                        // checked element access
```

`sub(r0, c0, rows, cols)` keeps the parent's `ld` and returns a view over the
corresponding slice. Out-of-bounds submatrices and too-short buffers return
`error.DimensionMismatch`.

## Sugar entry points and options

Every sugar call accepts mutable and const matrices/views for input operands
and requires a mutable matrix for the output/solution. Every options struct
has defaults, so `.{}` is the simplest call:

```zig
var ws = try jabr.api.Workspace(f64).initDefault(gpa, io);
defer ws.deinit();

try ws.gemm(c_view, a_view, b_view, .{}); // alpha=1, beta=0, N/N, threads=1
try ws.gemm(c_view, a_view, b_view, .{ .alpha = 2, .beta = -1, .trans_b = true, .threads = 4 });
try ws.syrk(s_view, a_view, .{ .uplo = .lower, .trans = false });
try ws.trsm(l_view, x_view, .{ .uplo = .lower, .transa = .no, .diag = .non_unit, .alpha = 1 });
try ws.trmm(l_view, x_view, .{ .side = .left, .uplo = .upper });
```

The same calls without the `ws.` prefix are `jabr.api.gemm(&ws, ...)`,
`jabr.api.syrk(&ws, ...)`, and so on; `jabr.f64blas.gemm(&ws, ...)` works too.

Options structs (nested under `Blas3(T)` and available through `ws`):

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
var ws = try jabr.api.Workspace(f64).initDefault(init.gpa, init.io);
defer ws.deinit();

var c = [_]f64{ 0, 0, 0, 0 };
var a_data = [_]f64{ 1, 2, 3, 4, 5, 6 };
var b_data = [_]f64{ 1, 0, 0, 1, 1, 1 };
const a = try jabr.rowMajor(&a_data, 2, 3);
const b = try jabr.rowMajor(&b_data, 3, 2);
const c_view = try jabr.rowMajor(&c, 2, 2);
try ws.gemm(c_view, a, b, .{ .threads = @min(4, ws.max_threads) });

var s = [_]f64{ 0, -1, 0, 0 };
const s_view = try jabr.rowMajor(&s, 2, 2);
try ws.syrk(s_view, a, .{ .uplo = .lower });

var x = [_]f64{ 1, 0, 0, 1, 1, 1 };
const l = [_]f64{ 2, 0, 0, 1, 1, 0, 0, 3, 4 };
const l_view = try jabr.rowMajor(&l, 3, 3);
const x_view = try jabr.rowMajor(&x, 3, 2);
try ws.trsm(l_view, x_view, .{ .uplo = .lower });
```

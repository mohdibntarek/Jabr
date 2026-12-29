# BLAS-3 kernels

Both implementations provide the same five operations on row-major flat buffers
with explicit leading dimensions (`ld` in elements):

| Operation | Contract |
|---|---|
| `gemm_nn!` | `C = α·A·B + β·C`, `A` is `m×k`, `B` is `k×n`, `C` is `m×n` |
| `gemm_nt!` | `C = α·A·Bᵀ + β·C`, `A` is `m×k`, `B` is `n×k` |
| `syrk_lower!` | lower triangle of `C = α·A·Aᵀ + β·C`, `A` is `n×k` |
| `trsm_lower!` | solve `L·X = α·B` for lower-triangular `L` |
| `trsm_upper!` | solve `U·X = α·B` for upper-triangular `U` |

Leading dimensions must satisfy `ld >= columns` (and `ldb >= k` for the
transposed operand in `gemm_nt!`). Padding columns are never read or written.

## Algorithm structure

### SIMD path (`Float32`/`Float64`)

Both implementations use Goto/BLIS-style five-loop blocking:

1. Cache blocks `NC = 512`, `KC = 256`, `MC = 96` (`SB = 96` for SYRK).
2. Packed A micro-panels (`MR = 6 × KCP`, `KUNROLL = 4`) and packed B
   micro-panels (`KCP × NR`, `NR = 2·VW`, with `VW = 4` f64 / `8` f32).
3. `6 × (2·VW)` register microkernel (`12` vector accumulators): Julia uses
   `NTuple{VW,T}` accumulators that LLVM vectorizes; Zig uses `@Vector(VW,Real)`
   and `@mulAdd`.
4. `α` is folded into packed A; `β` is applied on the first k-block and later
   k-blocks accumulate. `syrk_lower!` writes only the lower triangle.

`trsm_lower!`/`trsm_upper!` use 64-row blocked substitution plus `gemm_nn!`
trailing updates.

### Generic scalar path

Jabr's Julia implementation supports scalar types closed under `+`, `-`,
`*`, `/` (floating-point, complex, `BigFloat`, dual numbers…) via scalar
fallback loops; integer and `Bool` element types are not supported. It is tested with
`BigFloat`, `Float16`, and `ComplexF64`. Note `syrk_lower!` computes `A·Aᵀ`
(not the Hermitian `A·Aᴴ`) for complex inputs. Zig's `jabr.Blas3(T)` supports any custom scalar at comptime
via `ScalarOps(T)`; the generic microkernel is `4×4` scalar accumulators using
the same packed/blocked driver. Custom Zig types must be commutative (the
kernels reorder products freely; quaternion-like types are not supported) and
implement static methods:

```zig
const MyScalar = struct {
    pub fn zero() MyScalar { ... }
    pub fn one() MyScalar { ... }
    pub fn add(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn sub(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn mul(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn div(a: MyScalar, b: MyScalar) MyScalar { ... }
    pub fn mulAdd(a: MyScalar, b: MyScalar, c: MyScalar) MyScalar { ... }
    pub fn neg(a: MyScalar) MyScalar { ... }
    pub fn isZero(a: MyScalar) bool { ... }
    pub fn isOne(a: MyScalar) bool { ... }
};

const B = jabr.Blas3(MyScalar);
var ws = try B.Workspace.init(allocator, io, 4); // io: concurrency-capable std.Io; 4 = max_threads
try B.gemmNn(&ws, c, ldc, a, lda, b, ldb, m, n, k, MyScalar.one(), MyScalar.zero(), 4);
```

Built-in Zig floats `f16`, `f80`, `f128`, `c_longdouble` work with the same
`jabr.Blas3(T)` entry point without implementing a protocol. The Zig tests
include `f16` and a custom `Dual` type through GEMM, SYRK, and TRSM, plus
compile-time instantiation for wider built-in floats.

## Current limits

- Zig `f32`/`f64` use `@Vector(4,f64)` / `@Vector(8,f32)` SIMD microkernels;
  generic scalar types use the scalar microkernel.
- Julia `Float32`/`Float64` use the SIMD path when every buffer has unit
  stride (a `Vector`, or a unit-stride view of an `Array`); strided
  views, other `AbstractVector`s, and other element types use the much slower
  generic scalar fallback.
- TRSM does not skip zero off-diagonal coefficients, so `0·Inf`/`0·NaN`
  propagate as IEEE arithmetic dictates on every path. Paths differ in
  summation order, so results agree up to rounding (near overflow, one path
  may stay finite where another gives `Inf`).

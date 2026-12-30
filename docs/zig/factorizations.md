# Dense factorizations

The native Zig implementation of dense Cholesky, LDLᵀ (Bunch–Kaufman and
unpivoted), LU, QR and LQ lives in `native/src/factorizations.zig` and is
re-exported as `jabr.factorizations`. It is comptime-generic over the scalar
type and operates on the same strided descriptors (`Blas3(T).MatRef` and
`MatMut`) as the rest of the Zig BLAS-3 layer, so inputs can be row- or
column-major without copies.

For Julia-facing usage see the Julia guide's
[Dense factorizations](../julia/factorizations.md) (`Jabr.cholesky` etc.); the
`Jabr.Zig` family calls the same Zig routines through the C ABI. The C ABI
entry points are listed in the [C ABI reference](../capi.md).

## Factor functions

All factor functions need a workspace created for the scalar type, take the
input through a `MatRef` and write the factor(s) to caller-owned mutable
`MatMut` buffers (which must be column-major). They return `jabr.Error` and
set `info` to `0` on success or to the first bad 1-based pivot position.

```zig
const jabr = @import("jabr");
const F = jabr.factorizations;
const B = jabr.f64blas;

var ws = try B.Workspace.initDefault(allocator, io);
defer ws.deinit();
```

| Function | Outputs |
|---|---|
| `F.choleskyFactor(T, ws, a, l, upper, herm, check, threads, info)` | lower `L` (`L*Lᴴ` / `L*Lᵀ`; `a ≈ L Lᴴ`) |
| `F.luFactor(T, base, ws, a, out, piv, check, threads, info)` | compact `L\U`, pivot rows in `piv` |
| `F.qrFactor(T, base, ws, a, out, tau, piv, pivot, threads, info)` | Householder reflectors/`R`, `tau`, column permutation |
| `F.ldltFactor(T, base, ws, a, l, d, perm, block2, upper, herm, pivot, check, threads, info)` | unit-lower `L` and block-diagonal `D`, 1×1/2×2 pivoting when `pivot` is true, natural permutation otherwise |

`upper` selects the stored triangle of the symmetric/Hermitian input and
`herm` selects Hermitian (`true`) versus symmetric-transpose (`false`)
semantics. `L` is unit lower triangular; `D` is block diagonal (1×1 and 2×2
blocks); `block2` marks the first position of each 2×2 block. QR stores the
Householder vectors in the lower part of `out` and the upper triangle in `R`.

```zig
var a: [4]f64 = .{ 4, 1, 1, 3 };          // column-major 2x2
var l: [4]f64 = undefined;
const a_ref = B.MatRef{ .ptr = &a, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major };
const l_mut = B.MatMut{ .ptr = &l, .rows = 2, .cols = 2, .ld = 2, .layout = .col_major };
var info: usize = 0;
try F.choleskyFactor(f64, &ws, a_ref, l_mut, true, false, true, 1, &info);
```

## Index bases

All pivoted routines (`luFactor`, `qrFactor`, `ldltFactor`) take a comptime
`F.IndexBase`: `.zero` writes 0-based row/column/permutation entries and
`.one` writes 1-based entries. The branch is resolved at comptime, so the
pivot arrays have no runtime conversion overhead. The C ABI exposes both
conventions as `_0b` and `_1b` function suffixes; `Jabr.Zig` uses `_1b` and
1-based Julia arrays.

- LU `piv[k]` is the row swapped with row `k` at step `k`.
- QR `piv[j]` is the original column placed at position `j`.
- LDLᵀ `perm[k]` is the original row/column placed at position `k`.

## Generic scalars

Built-in floats (`f16`, `f32`, `f64`, `f80`, `f128`), their `jabr.Complex`
counterparts and `c_longdouble` implement the required operations
automatically through the scalar-ops protocol and `jabr.factor_ops`. A custom
scalar used with factorizations implements the usual additive/multiplicative
protocol (`zero`, `one`, `add`, `sub`, `mul`, `div`, `mulAdd`, `neg`,
`isZero`, `isOne`) plus the factorization extras:

- `absVal(a) Real` returning the real scalar type (for the default real
  protocol `Real = T`);
- `sqrt(a)` (or `sqrtVal(a)`) on the real scalar type;
- an ordering predicate `lt(a, b) bool` on the real scalar type.

Complex-like custom scalars additionally provide `Base = Real`, `fromReal`,
`conj` and `realPart` as in the BLAS scalar protocol. The native unit tests
include a custom scalar exercising all four factorization families.

## Algorithms

The Zig backend mirrors the Julia-family algorithms and uses the Zig BLAS
kernels for all trailing updates and triangular solves:

- blocked/recursive right-looking Cholesky (`trsmStrided`/`rankkStrided`),
- recursive-panel LU with partial pivoting (`trsmStrided`/`gemmStrided`),
- blocked compact-WY QR plus a blocked column-pivoted QR panel with
  downdated column norms and trailing GEMM updates,
- blocked unpivoted LDLᵀ and blocked Bunch–Kaufman LDLᵀ with 1×1/2×2 pivots,
  partial panel factorization and triangular trailing updates (`gemmtStrided`).

Factorization panel/level-1 helpers use the target architecture's SIMD lane
width (`blas3_config.arch`) for real and complex axpy, scale and dot-product
kernels, with a generic scalar path for custom types. Factorization outputs
are dense column-major matrices, matching the C ABI contract. No host BLAS or
LAPACK kernels are called.

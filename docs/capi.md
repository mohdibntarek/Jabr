# C ABI

`libjabr` exports the whole Zig API through a C ABI, so any language with a C
FFI can call it: C, C++, Julia (this is how `Jabr.Zig` works), Python
`ctypes`, R (through a small C bridge), Go, Rust, C#, Java/Kotlin, Swift,
Fortran, F#, Mojo, TypeScript/JavaScript and others. The header is
`native/include/jabr.h`, and the ABI version is 4 (`jabr_version()`). The
Python package in `python/` wraps this ABI with a NumPy-style API, and the R
package in `r/` wraps it with Julia `LinearAlgebra`-style and NumPy-style APIs;
see the [Python guide](python/index.md) and [R guide](r/index.md). The
TypeScript/JavaScript wrapper also uses this ABI for its native backend and
ships a standalone WASI build for frontend code; see the
[TypeScript guide](typescript/index.md). Ready-made wrappers are documented
for [Go](go/index.md), [Rust](rust/index.md), [C++](cpp/index.md),
[C#/.NET](csharp/index.md), [Java/Kotlin/JVM](java/index.md),
[Swift](swift/index.md), [Fortran](fortran/index.md), [F#](fsharp/index.md)
and [Mojo](mojo/index.md).

```sh
cd native
zig build lib                  # f32 and f64 only; zig-out/lib/libjabr.* and zig-out/include/jabr.h
zig build lib -Dtypes=all      # all scalar types (or a comma-separated tag list)
zig build wasi                 # standalone wasm32-wasi module: zig-out/lib/jabr.wasm
zig build c-example            # builds and runs examples/usage.c against the shared library
```

`-Dtypes=` selects which scalar type APIs are exported (`f16`, `f32`, `f64`,
`f80`, `f128`, `c16`, `c32`, `c64`, `c80`, `c128`, or `all`), separated by
commas or whitespace and matched case-insensitively; the default is
`f32,f64`. Language bindings request `all` scalar types by default when they
automatically build `libjabr`. `jabr_has_type(name)` reports whether a type is
available in a given build.

The library links the system C library, so its worker threads are ordinary
pthreads that coexist with the host's runtime. It installs no signal
handlers.

`zig build wasi` compiles the same C ABI to a single-threaded, import-free
`wasm32-wasi` module (`jabr.wasm`) for the TypeScript/JavaScript frontend. It
exports the same `jabr_<t>_*` functions plus `jabr_wasm_alloc(size)` and
`jabr_wasm_free(ptr, size)` for allocating caller buffers in the module's
linear memory. The native shared library keeps the same ABI version 4.

## Conventions

**Scalar types and prefixes.** Every function exists once per compiled scalar
type, prefixed `jabr_<t>_`:

| `t` | C type | `t` | C type |
|---|---|---|---|
| `f16` | `_Float16` | `c16` | `jabr_c16 {_Float16 re, im}` |
| `f32` | `float` | `c32` | `jabr_c32 {float re, im}` |
| `f64` | `double` | `c64` | `jabr_c64 {double re, im}` |
| `f80` | `jabr_f80` (16 opaque bytes) | `c80` | `jabr_c80` |
| `f128` | `jabr_f128` (16 opaque bytes) | `c128` | `jabr_c128` |

The complex structs are layout-compatible with C99 `_Complex` and Julia's
`Complex{T}`. Scalars (`alpha`, `beta`, ...) are passed by pointer. Functions
whose results are real, such as `nrm2`, `asum`, the cosine of `rot`/`rotg` and
the parameters of `rotm`/`rotmg`, use the real type `R` of `T`.

**Status codes.** Every routine returns `jabr_status`: `JABR_OK` (0),
`JABR_OUT_OF_MEMORY` (1), `JABR_DIMENSION_MISMATCH` (2),
`JABR_INVALID_THREAD_COUNT` (3), `JABR_INVALID_ARGUMENT` (4),
`JABR_SINGULAR` (5), `JABR_NOT_POSITIVE_DEFINITE` (6) and `JABR_NO_CONVERGENCE` (7, an
eigenvalue or SVD iteration hit its limit).
`jabr_status_string(s)` describes a code. Null pointers and invalid flags
return `JABR_INVALID_ARGUMENT`; nothing aborts.

**Matrices.** A `jabr_matrix {data, rows, cols, ld, layout}` describes a
caller-owned buffer in `JABR_ROW_MAJOR` (element `data[i*ld + j]`) or
`JABR_COL_MAJOR` (element `data[j*ld + i]`) layout. Operands of one call may
use any mix of layouts, and nothing is copied. Outputs must not overlap
inputs. A descriptor whose byte span (`(rows-1)*ld + cols` elements for row-major,
`(cols-1)*ld + rows` for column-major) exceeds `PTRDIFF_MAX` returns
`JABR_INVALID_ARGUMENT`. Zero-extent descriptors are checked too: with
`rows == 0` (column-major) or `cols == 0` (row-major) the offset
`(outer-1)*ld` must still be addressable. The same holds for packed storage
whose `n*(n+1)/2` elements exceed `PTRDIFF_MAX` bytes.

**Vectors.** A `jabr_vector {data, len, inc}` has a signed stride with BLAS
semantics. `data` points at the lowest-addressed element; for `inc < 0`,
element `k` lives at `data[(len-1-k)*|inc|]`. `inc` must be nonzero unless
`len == 0`, and the byte span `((len-1)*|inc| + 1)` elements must not exceed
`PTRDIFF_MAX`; otherwise the call returns `JABR_INVALID_ARGUMENT`.

**Operations.** `op_*` arguments take `JABR_OP_N`, `JABR_OP_T`, `JABR_OP_J`
(conjugate) or `JABR_OP_C` (conjugate transpose). Conjugation is the identity
for real types.

**Band storage** (`gbmv`, `sbmv`, `tbmv`, `tbsv`). An `m × n` band matrix with
`kl` sub- and `ku` super-diagonals is a `(kl+ku+1) × n` `jabr_matrix` `ab`
(either layout) with `A(i, j) = ab(ku + i - j, j)`. The symmetric, Hermitian
and triangular forms take `k` diagonals of the `upper` triangle or of the
lower one.

**Packed storage** (`spmv`, `spr`, `spr2`, `tpmv`, `tpsv`, `spmm`, `tpmm`,
`tpsm`). One triangle of an `n × n` matrix, `n(n+1)/2` contiguous elements,
packed column by column: `A(i, j) = ap[i + j(j+1)/2]` (upper, `i ≤ j`) or
`ap[i + (2n-j-1)j/2]` (lower, `i ≥ j`). To use row-by-row packing, pass the
opposite `upper`, toggle `conj_a` for Hermitian matrices, and toggle the
transpose bit of `op_a` for triangular matrices.

**Workspaces and threads.** The level-3 routines and `gemmt` take a
`jabr_workspace *` created per scalar type with
`jabr_<t>_workspace_create(max_threads, &ws)` and released with
`jabr_<t>_workspace_destroy`. A workspace serves one call at a time, so use
one per thread for concurrent calls. `threads` must be in
`1..max_threads`. Levels 1 and 2 and the packed matrix routines need no
workspace and run single-threaded.

## Functions

Level 3 (workspace, multi-threaded):

| Function | Operation |
|---|---|
| `gemm(ws, c, a, op_a, b, op_b, alpha, beta, threads)` | `C = α op(A) op(B) + β C` |
| `gemmt(ws, c, upper, a, op_a, b, op_b, alpha, beta, threads)` | one triangle of the same |
| `rankk(ws, c, upper, herm, a, op_a, b, op_b, alpha, beta, threads)` | SYRK/SYR2K/HERK/HER2K: `b == NULL` selects the rank-k form; Hermitian updates (`herm != 0`) return `JABR_INVALID_ARGUMENT` for a non-real `beta` (or a non-real `alpha` in HERK) |
| `symm(ws, c, a, upper, herm, conj_a, b, op_b, alpha, beta, side_left, threads)` | SYMM/HEMM |
| `trmm(ws, a, upper, op_a, unit, x, alpha, side_left, threads)`, `trsm(...)` | TRMM / TRSM in place |

Levels 1 and 2:

| Function | Operation |
|---|---|
| `dotu(x, y, out)`, `dotc(x, y, out)` | `Σ x y`, `Σ conj(x) y` |
| `nrm2(x, out)`, `asum(x, out)` | Euclidean norm (overflow-safe), `Σ(\|re\| + \|im\|)` |
| `iamax(x, out)` | 1-based index of max `\|re\| + \|im\|`, 0 when empty |
| `axpy(alpha, x, y)`, `axpby(alpha, x, beta, y)`, `scal(alpha, x)` | |
| `copy(x, y)`, `swap(x, y)` | |
| `rot(x, y, c, s)`, `rotg(a, b, c, s)` | plane rotation, Givens construction |
| `rotm(x, y, param)`, `rotmg(d1, d2, x1, y1, param)` | modified Givens (real types only) |
| `gemv(a, op_a, x, y, alpha, beta)`, `gbmv(ab, m, kl, ku, op_a, ...)` | `y = α op(A) x + β y` |
| `symv(a, upper, herm, conj_a, x, y, alpha, beta)`, `sbmv(ab, k, ...)`, `spmv(ap, n, ...)` | symmetric/Hermitian `y = α S x + β y` |
| `trmv(a, upper, op_a, unit, x)`, `trsv(...)`, `tbmv(ab, k, ...)`, `tbsv`, `tpmv(ap, n, ...)`, `tpsv` | triangular product/solve |
| `ger(a, x, y, alpha, conj_y)` | `A += α x yᵀ` (`yᴴ` when `conj_y`) |
| `syr(a, upper, herm, x, alpha)`, `spr(ap, n, ...)` | `S += α x xᵀ` (`x xᴴ` when `herm`; `α` must then be real, a nonzero imaginary part returns `JABR_INVALID_ARGUMENT`) |
| `syr2(a, upper, herm, x, y, alpha)`, `spr2(ap, n, ...)` | symmetric/Hermitian rank-2 update |

Packed matrix-matrix:

| Function | Operation |
|---|---|
| `spmm(ap, n, upper, herm, conj_a, b, c, alpha, beta, side_left)` | `C = α S B + β C` or `α B S + β C` |
| `tpmm(ap, n, upper, op_a, unit, x, alpha, side_left)`, `tpsm(...)` | packed triangular product / solve in place; `α = 0` zero-fills `X` without reading `ap` or `X` |

Dense factorizations (workspace, multi-threaded):

| Function | Operation |
|---|---|
| `cholesky_factor(ws, a, l, upper, herm, check, threads, info)` | lower Cholesky factor `L` of `A` (triangle `upper`; Hermitian when `herm != 0`) |
| `lu_factor_0b` / `lu_factor_1b(ws, a, out, piv, check, threads, info)` | compact LU with partial pivoting; `piv` has `min(rows, cols)` entries |
| `qr_factor_0b` / `qr_factor_1b(ws, a, out, tau, piv, pivot, threads, info)` | Householder QR; `tau` has `min(rows, cols)` entries, `piv` has `cols` entries |
| `ldlt_factor_0b` / `ldlt_factor_1b(ws, a, l, d, perm, block2, upper, herm, check, threads, info)` | Bunch–Kaufman LDLᵀ (`L` unit lower, `D` 1×1/2×2 block diagonal, `block2` marks 2×2 starts) |
| `ldlt_unpivoted_factor_0b` / `_1b(...)` | unpivoted LDLᵀ with the natural permutation |
| `eigen_sym(ws, a, values, vectors, upper, herm, threads, info)` | dense symmetric/Hermitian eigenpairs; `values` gets a real `n`-vector, `vectors` is an optional column-major `n×n` output |
| `eigen_general(ws, a, values, vectors, threads, info)` | dense general eigenpairs (complex scalar types, and real `f32`/`f64` with complex `jabr_c32`/`jabr_c64` outputs); `vectors` may be NULL for eigenvalues only |
| `svd_factor(ws, a, u, s, vt, full, threads, info)` | dense SVD; `s` gets real `min(rows, cols)` singular values, `u`/`vt` are optional column-major outputs (`full` selects full or thin factors) |
| `ldlt_factor_compact_0b` / `_1b(ws, a, l, ddiag, dsub, perm, block2, upper, herm, check, threads, info)` | pivoted LDLᵀ returning `D` as `ddiag` (diagonal) and `dsub` (lower off-diagonal `D[i+1,i]` of each 2×2 block, zero elsewhere) instead of a dense `d`; no n×n D or scratch is formed for any scalar type (the Julia package uses it; the other language bindings still call the dense `ldlt_factor`) |

Factor inputs may be row- or column-major; factor outputs `l`, `d` and `out`
must be column-major and must not overlap `a` (nor may the compact LDLT
`ddiag`/`dsub` arrays, which are zeroed before `a` is read). Spectral outputs (`vectors`,
`u`, `vt`) are column-major; passing NULL for `vectors` (or both `u` and
`vt`) computes only eigenvalues/singular values. `piv`/`perm` are 1-based in the
`_1b` entry points and 0-based in `_0b`; `info` is a `size_t *` receiving the
1-based bad pivot on `JABR_SINGULAR` / `JABR_NOT_POSITIVE_DEFINITE` (0 on
success). `check != 0` turns the first bad pivot into an error; with
`check == 0` the partial factor is returned and `info` reports it. The
factorization routines are also exposed individually as
`jabr_<t>_cholesky_factor` and so on, with the exact signatures declared by
`JABR_DECLARE_FACTORIZATIONS` and `JABR_DECLARE_SPECTRAL_*` in `jabr.h`;
`Jabr.Zig` calls the `_1b` forms. The `eigen_sym` `values` and `svd_factor`
`s` arrays hold the real type (`double` for `c64`, `float` for `c32`), while
`eigen_general` always writes complex `values` (and vectors): complex `T`
for complex inputs, and `c32`/`c64` for real `f32`/`f64` inputs.
`eigen_general` does not balance the matrix first (LAPACK's `xGEBAL`, which
`numpy.linalg.eig` applies), so eigenvalues of strongly non-normal inputs,
such as triangular matrices with a wide range of entries, can be less
accurate than NumPy's even though the backward error is small.

`f80`/`f128` helpers let languages without these types reproduce Zig's
arithmetic exactly. Each takes `t = f80` or `t = f128`:

- conversions: `jabr_<t>_from_f64`, `to_f64`, `from_i64`, `to_i64`
- arithmetic: `add`, `sub`, `mul`, `div`, `rem`, `fma`, `sqrt`
- rounding: `trunc`, `floor`, `ceil`, `round`
- comparison: `cmp`
- text: `parse`, `format` (shortest round-trip decimal)

`jabr_scalar_size(name)` and `jabr_scalar_align(name)` report the size and
alignment of a scalar type by name. `jabr_has_type(name)` returns nonzero if
the scalar type's kernel API is compiled into the library.

## Sparse factorizations

Sparse direct factorizations take a compressed sparse column (CSC) matrix and
return an opaque factor handle for repeated solves. Like the rest of the ABI
they exist once per compiled scalar type, prefixed `jabr_<t>_`. For `f64` in
native builds they run the optimized sparse kernels (fill-reducing
orderings, supernodal and multifrontal factorizations, and block triangular
KLU-style LU); the other scalar types and the WebAssembly build use the
generic kernels of the Zig `jabr.sparse` module. Every language binding wraps
these functions.

**Descriptor.** A `jabr_sparse_csc {data, colptr, rowval, rows, cols, nnz}`
borrows caller-owned arrays for the duration of the call; factors keep no
reference to them and never modify the values. Indices are 0-based `size_t`:

- `colptr` has `cols + 1` entries, starts at `colptr[0] == 0`, never
  decreases, and ends at `colptr[cols] == nnz`; column `j` occupies
  positions `colptr[j]` to `colptr[j+1] - 1` of `rowval` and `data`.
- `rowval` holds `nnz` row indices, each `< rows` and strictly ascending
  within a column (sorted, no duplicates).
- `data` holds `nnz` values of the scalar type `T`.
- `rowval` and `data` may be NULL when `nnz == 0`; `colptr` may not.

Any violation, or a NaN/Inf value in `data`, returns `JABR_INVALID_ARGUMENT`
before factorization starts.
Explicitly stored zeros are allowed, but duplicate entries must be summed by
the caller.

| Function | Operation |
|---|---|
| `sparse_cholesky_factor(a, check, out, info)` | Cholesky `L Lᴴ` of a symmetric/Hermitian positive definite `A` |
| `sparse_ldlt_factor(a, out, info)` | unpivoted `L D Lᴴ` of a symmetric/Hermitian `A` |
| `sparse_lu_factor(a, out, info)` | LU with row pivoting of a square `A` |
| `sparse_qr_factor(a, out, info)` | Householder QR for least-squares solves (minimum-norm solves when wide, see below) |
| `sparse_factor_solve(factor, b, x)` | solve with any of the factors above |
| `sparse_factor_free(factor)` | release a factor handle (NULL is ignored) |

The exact signatures are declared by `JABR_DECLARE_SPARSE_FACTORIZATIONS` in
`jabr.h`. Each constructor writes the new handle to `*out` (NULL on error)
and a `size_t` to `*info`. Cholesky, LDLᵀ and LU need a square matrix and
return `JABR_DIMENSION_MISMATCH` otherwise.

**Lower triangle.** Cholesky and LDLᵀ read only the lower triangle (diagonal
included) of `a` as a symmetric/Hermitian matrix, so either the lower
triangle or the full matrix may be passed; strictly-upper entries are
ignored. An input with strictly-upper but no strictly-lower entries
(upper-triangle storage) returns `JABR_INVALID_ARGUMENT` instead of silently
factoring its diagonal. LDLᵀ does no 2×2 or symmetric pivoting, so a zero
pivot returns `JABR_SINGULAR` even for a nonsingular indefinite matrix.

**Status and `info`.** `info` is 0 on success. With `check != 0`, a
non-positive Cholesky pivot returns `JABR_NOT_POSITIVE_DEFINITE`. As for the
dense Cholesky, `check == 0` replaces a non-positive pivot `d` by `sqrt(|d|)`
and returns `JABR_OK` with `info` set to the 1-based column of `a` (original
numbering, not the permuted one) holding the first such pivot; the handle is
then not a Cholesky factor of `a` and its solves are meaningless, so test
`info`. A zero pivot in LDLᵀ or LU (including structurally singular
matrices) and an exactly zero `R` pivot in QR return `JABR_SINGULAR`. QR is
not rank revealing: numerically rank-deficient inputs are not detected.

**QR shapes.** For `rows >= cols` the QR solve returns the least-squares
solution. The minimum-norm solution of a wide system (`rows < cols`) is only
available for `f64` in native (non-WebAssembly) builds; other types and the
WebAssembly build return `JABR_DIMENSION_MISMATCH` for wide input. The
language bindings expose only tall or square sparse QR (`rows >= cols`).

**Solves.** `b` has `rows` entries and `x` has `cols` entries of `T` (both
`n` for the square factors). Square solves may pass `b == x` to solve in
place; otherwise `b` and `x` must not overlap. Either pointer may be NULL
when its length is zero.

**Threads.** The sparse functions take no workspace or thread count and run
single-threaded. Different matrices may be factored concurrently from
different threads, and solves on one handle may run concurrently; freeing a
handle must not race with its solves. Native `f64` builds cache symbolic
analyses by exact sparsity pattern (`colptr`, `rowval` and dimensions), so
refactoring a matrix with the same pattern and new values skips the ordering
work; value-dependent choices such as pivots are always recomputed.

```c
/* A = [4 1 0; 1 4 1; 0 1 4], lower triangle only */
size_t colptr[] = {0, 2, 4, 5}, rowval[] = {0, 1, 1, 2, 2};
double vals[] = {4, 1, 4, 1, 4}, b[] = {1, 2, 3}, x[3];
jabr_sparse_csc A = {vals, colptr, rowval, 3, 3, 5};
void *f;
size_t info;
if (jabr_f64_sparse_cholesky_factor(&A, 1, &f, &info) == JABR_OK) {
    jabr_f64_sparse_factor_solve(f, b, x);
    jabr_f64_sparse_factor_free(f);
}
```

## Example

```c
#include "jabr.h"

double ap[] = {1, 2, 3};                 /* S = [1 2; 2 3], upper, packed */
double x[] = {1, 1}, y[2];
jabr_vector X = {x, 2, 1}, Y = {y, 2, 1};
double one = 1, zero = 0;
jabr_f64_spmv(ap, 2, 1, 0, 0, &X, &Y, &one, &zero);   /* y = [3, 5] */

jabr_workspace *ws;
jabr_f64_workspace_create(4, &ws);
jabr_matrix A = {a, m, k, k, JABR_ROW_MAJOR}, B = {b, k, n, k, JABR_COL_MAJOR};
jabr_matrix C = {c, m, n, m, JABR_COL_MAJOR};
jabr_f64_gemm(ws, &C, &A, JABR_OP_N, &B, JABR_OP_N, &one, &zero, 4);
jabr_f64_workspace_destroy(ws);
```

`native/examples/usage.c` is a complete C program. It compiles with
`-Wall -Wextra -Werror` against the header, and `zig build c-example` runs it
in CI. `python/examples/usage.py` is the Python wrapper example and is tested
in CI as well.

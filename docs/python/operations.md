# Operations and BLAS

Top-level functions follow NumPy naming and array conventions, while the
`jabr.blas` module (also re-exported at package level) exposes explicit BLAS
levels 1–3 and the packed/band routines. All wrappers call the Zig kernels in
`libjabr`; no host BLAS or LAPACK library is used.

## NumPy-style operations

| Function | Meaning |
|---|---|
| `jabr.matmul(a, b, out=None, alpha=1, beta=0, threads=None, workspace=None)` | `alpha * a @ b + beta * out`; 1-D/2-D NumPy matmul rules plus batched broadcasting (2-D slices run on Zig GEMM/GEMV). |
| `a @ b` | Available on `jabr.ndarray` (from `jabr.array` / `jabr.asarray`); same as `jabr.matmul`. |
| `jabr.dot(a, b, out=None)` | NumPy `dot` (no conjugation); vector products use Zig `dotu`, matrices use GEMM/GEMV. |
| `jabr.vdot(a, b, out=None)` | Conjugating flattened inner product (Zig `dotc`). |
| `jabr.outer(a, b, out=None)` | Outer product computed with Zig `ger`. |
| `jabr.norm(x, ord=None, axis=None, keepdims=False)` | Vector 2-norm and matrix Frobenius norm via Zig `nrm2`; 1/-1/infinity/-infinity, vector p-norms, ord=0 and axis-wise norms use NumPy elementwise reductions (no host BLAS/LAPACK). Spectral (`2`/`-2`) and nuclear (`'nuc'`) matrix norms use Jabr's singular values. |
| `jabr.normalize(x, ord=None, axis=None)` | `x / norm(x, ...)`. |
| `jabr.opnorm(a, p=2)` | Operator norm for `p` in 2 (largest singular value)/1/-1/infinity/-infinity/'fro'. |
| `jabr.tr(a)` | Trace of a square matrix. |
| `jabr.solve(a, b, assume_a=None, lower=False, ...)` | Solve `a x = b` with LU, or Cholesky when `assume_a` is `'pos'`/`'spd'`; preserves 1-D/2-D `b`. |
| `jabr.inv(a)`, `jabr.det(a)`, `jabr.slogdet(a)` | Derived from the LU factorization. |
| `jabr.solve_triangular(a, b, lower=False, trans="N", unit_diagonal=False, ...)` | Triangular solve with a 1-D or 2-D RHS via Zig TRSM. |

`out=` is written in place by libjabr and returned. It must have exactly the
result dtype (NumPy's `same_kind` casting is not applied: a float64 result is
never narrowed into a float32 `out`), a layout the C ABI can describe (see
[Arrays and interop](arrays.md#interoperability-with-other-libraries)) and
must not overlap an input; otherwise `jabr.InvalidArgument` is raised before
anything is written. A structured view (`Triangular`, `Symmetric`, ...) has no
dense storage of its values, so passing one as `out=` raises too. `alpha` and `beta` accept Python or
NumPy scalars (a complex scalar promotes real inputs to complex).

### In-place operations and right solves

Python identifiers cannot contain `!`, so the Julia-style `mul!`, `ldiv!` and
`rdiv!` operations are spelled without it:

| Function | Operation |
|---|---|
| `jabr.mul(c, a, b, alpha=1, beta=0)` | `C <- alpha*A*B + beta*C` in place on writable `c`; returns `c`. |
| `jabr.ldiv(a, b, out=None, alpha=1, trans="N")` | Solve `op(A) X = alpha B`; `out=None` overwrites `b`, otherwise writes `out` (of the solution's exact dtype). |
| `jabr.rdiv(x, a, out=None, alpha=1, trans="N")` | Solve `X op(A) = alpha X` (right division); `out=None` overwrites `x`. |
| `jabr.solve_triangular(a, b, lower=False, trans="N", unit_diagonal=False)` | Triangular solve; also accepts `Triangular`/`PackedTriangular` views (their own triangle is used; an explicit `lower`/`unit_diagonal` contradicting the view raises). |

Triangular views dispatch to TRSM/TPSM, symmetric/Hermitian views to LDLT, and
dense matrices to LU (transposed/conjugated `trans=` is supported). `lmul` and
`rmul` live in `jabr.LinearAlgebra` (scalars and `Triangular` views only: an
in-place product with a general matrix would need a hidden temporary and
raises); see the
[Julia `LinearAlgebra`-inspired API page](linearalgebra.md).

Structured and packed operands are accepted by `matmul`/`@`: `Symmetric`/
`Hermitian` dispatch to SYMM/HEMM, triangular views to TRMM/TRSM, packed views
to SPMM/TPMM, with the corresponding matrix-vector kernels for 1-D operands.

```python
import numpy as np
import jabr

A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
B = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
C = jabr.matmul(A, B, alpha=2.0)
assert np.allclose(C, 2.0 * (A @ B))

x = np.array([1.0, 2.0, 3.0])
assert np.isclose(jabr.dot(x, x), 14.0)
assert np.isclose(jabr.norm(x), np.linalg.norm(x))
```

## BLAS level 1 (`jabr.blas`)

| Function | Operation |
|---|---|
| `dot(x, y)`, `dotu(x, y)` | `sum(x*y)` (no conjugation). |
| `dotc(x, y)` | `sum(conj(x)*y)`. |
| `nrm2(x)` | Overflow-safe Euclidean norm. |
| `asum(x)` | `sum(|re| + |im|)`. |
| `iamax(x)` | **0-based** index of the largest `|re|+|im|`; `-1` when empty. |
| `axpy(alpha, x, y)` | `y <- alpha*x + y` in place, returns `y`. |
| `axpby(alpha, x, beta, y)` | `y <- alpha*x + beta*y`. |
| `scal(alpha, x)` | `x <- alpha*x`. |
| `copy(x, y=None)` | Copy to `y`, or return a new vector when `y` is omitted. |
| `swap(x, y)` | In-place swap. |
| `rot(x, y, c, s)`, `rotg(a, b)` | Plane rotation and Givens construction (`rotg` returns `(r, c, s)`). |
| `rotm(x, y, param)`, `rotmg(d1, d2, x1, y1)` | Modified Givens (real types only); `rotmg` returns `(d1, d2, x1, param)`. |

In-place vector functions mutate NumPy/Jabr arrays directly (including
strided and negative-stride views); read-only or list inputs return a new
result array. `asum` follows BLAS semantics (`|re|+|im|`), not NumPy's complex
1-norm (`|z|`).

## BLAS level 2 (`jabr.blas`)

| Function | Operation / options |
|---|---|
| `gemv(a, x, alpha=1, beta=0, y=None, trans="N")` | `y <- alpha*op(A)*x + beta*y`. |
| `gbmv(ab, m, kl, ku, x, ...)` | Band matrix-vector product (see [band storage](../capi.md#conventions)). |
| `symv(a, x, uplo="U", hermitian=None, ...)`, `hemv(...)` | Symmetric/Hermitian matrix-vector product; `hermitian` defaults to true for complex arrays, and to the view's kind for a `Symmetric`/`Hermitian` view (a contradicting `hermitian`, e.g. `hemv` of a complex `Symmetric` view, raises `InvalidArgument`). |
| `sbmv(ab, k, x, ...)`, `spmv(ap, n, x, ...)` | Band/packed symmetric matrix-vector product. |
| `trmv(a, x, uplo=None, trans="N", diag=None)` | Triangular product in place. Dense `a` defaults to `uplo="U"`, `diag="N"`; a `Triangular` view supplies its own triangle and unit flag (an explicit `uplo`, or `diag="N"` on a unit-diagonal view, contradicting it raises `InvalidArgument`; `diag="U"` treats the diagonal as ones). |
| `trsv(a, x, ...)` | Triangular solve in place (same `uplo`/`diag` rules as `trmv`). |
| `tbmv(ab, k, x, ...)`, `tbsv(...)` | Band triangular product/solve. |
| `tpmv(ap, n, x, ...)`, `tpsv(...)` | Packed triangular product/solve. |
| `ger(a, x, y, alpha=1, conj_y=False)`, `geru`, `gerc` | `A <- A + alpha*x*y.T` (`y.H` with `conj_y`/`gerc`). |
| `syr(a, x, alpha=1, uplo="U", hermitian=False)`, `her` | Rank-1 triangle update. |
| `spr(ap, n, x, ...)`, `herp` | Packed rank-1 update of `ap` in place. |
| `syr2(a, x, y, alpha=1, ...)`, `her2` | Rank-2 triangle update. |
| `spr2(ap, n, x, y, ...)`, `her2p` | Packed rank-2 update of `ap` in place. |

Rank updates write only the selected `uplo` triangle. Hermitian rank-1
updates require a real `alpha`; complex Hermitian updates conjugate as
specified by BLAS.
An operand updated in place (`y` of `axpy`/`axpby`/`copy` and of
`gemv`/`gbmv`/`symv`/`sbmv`/`spmv` when passed, both vectors of
`swap`/`rot`/`rotm`, `x` of `scal` and the triangular `*mv`/`*sv` routines,
`a` of `ger`/`syr`/`syr2`, `ap` of `spr`/`spr2`) must already be a
native-byte-order array of the dtype the operands, `alpha`/`beta` and
`dtype=` promote to: converting it would either lose the update or narrow
the result (float64 into float32, complex into real), so a mismatch raises
`InvalidArgument` and leaves the array untouched (convert it first, e.g.
`y.astype("float64")`, and use the returned array). Lists, tuples and
read-only arrays have no caller storage to update; a new array of the
promoted dtype is returned. A structured view has no dense storage of its
values either, but silently updating a copy of it would look in place, so it
raises `InvalidArgument`. The in-place operand must not share memory with
another operand (libjabr requires outputs not to alias inputs, so e.g.
`gemv(a, x, y=x)` or a `y` that is a row of `a` raises `InvalidArgument`);
only the elementwise `axpy`/`axpby`/`copy`/`swap` accept exactly the same
view for both vectors (`axpy(alpha, y, y)`).

## BLAS level 3 (`jabr.blas`)

| Function | Operation / options |
|---|---|
| `gemm(a, b, alpha=1, beta=0, trans_a="N", trans_b="N", out=None)` | `C <- alpha*op(A)*op(B) + beta*C`. |
| `gemmt(a, b, alpha=1, beta=0, trans_a="N", trans_b="N", uplo="U", out=None)` | One triangle of the product. |
| `syrk(a, alpha=1, beta=0, trans="N", uplo="U", out=None)` | Symmetric rank-k: `C <- alpha*op(A)*op(A).T + beta*C`. |
| `herk(a, alpha=1, beta=0, trans="N", uplo="U", out=None)` | Hermitian rank-k (real `alpha`/`beta`). |
| `syr2k(a, b, alpha=1, beta=0, trans_a="N", trans_b="N", uplo="U", out=None)` | Symmetric rank-2k. |
| `her2k(a, b, alpha=1, beta=0, trans_a="N", trans_b="N", uplo="U", out=None)` | Hermitian rank-2k (real `beta`, complex `alpha` allowed). |
| `symm(a, b, side="L", uplo="U", hermitian=None, ...)`, `hemm` | Symmetric/Hermitian matrix-matrix product; `hermitian` defaults to false for dense input and to the view's kind for a `Symmetric`/`Hermitian` view (a contradicting value, e.g. `hemm` of a complex `Symmetric` view, raises `InvalidArgument`). |
| `trmm(a, x, side="L", uplo=None, trans_a="N", diag=None, alpha=1, out=None)` | Triangular matrix-matrix product; returns a new array unless `out` aliases `x`. |
| `trsm(a, x, ...)` | Triangular solve with matrix RHS; returns a new array unless `out` is supplied. `trmm`/`trsm` follow the `uplo`/`diag` rules of `trmv`. |
| `spmm(ap, n, b, uplo="U", hermitian=False, ...)` | Packed symmetric/Hermitian matrix-matrix product. |
| `tpmm(ap, n, x, ...)`, `tpsm(ap, n, x, ...)` | Packed triangular product/solve. |

`gemm`, `gemmt`, `syrk`/`herk`/`syr2k`/`her2k`, `symm`/`hemm` accept
`workspace=` and `threads=`. `syrk`/`herk`/`syr2k`/`her2k` allocate a full
square output when `out is None` (zeros outside the selected triangle), so
only the selected triangle is written; passing `out=` preserves the other
triangle. Packed/band storage follows the layouts documented in the
[C ABI reference](../capi.md#conventions).

```python
import numpy as np
import jabr

A = np.random.default_rng(0).normal(size=(4, 3))
C = jabr.syrk(A)                         # upper triangle of A @ A.T
assert np.allclose(np.triu(C), np.triu(A @ A.T))

x = np.arange(5.0)[::-1]
y = np.zeros(5)
jabr.axpy(2.0, x, y)                     # in-place BLAS level 1
assert np.allclose(y, 2.0 * x)

# In-place mul/ldiv/rdiv and norm variants.
B = np.eye(4)
jabr.mul(B, np.eye(4), np.eye(4))
v = np.array([1.0, 2.0, 3.0])
assert np.isclose(jabr.norm(v, 3), (1 + 8 + 27) ** (1 / 3))
assert np.allclose(jabr.normalize(v), v / np.linalg.norm(v))
```

The default Python package build includes every scalar type (`JABR_TYPES=all`),
so complex arrays work out of the box unless the build was restricted (for
example `JABR_TYPES=f32,f64` or `f32,f64,c32,c64`).

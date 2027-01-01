# NumPy-style API

Every loaded `Jabr` instance exposes a NumPy-style namespace at `jabr.numpy`
(alias `jabr.np`) in addition to the Julia `LinearAlgebra`-style methods and
the `jabr.LinearAlgebra` namespace. Both APIs call the same Zig kernels and
select the same frontend WASI or backend native runtime.

NumPy-style functions accept nested JavaScript arrays, typed arrays,
`JabrMatrix`/`JabrVector` objects and views, use **0-based** indices and
pivots, and return row-major matrices/vectors by default. Arrays are 1-D or
2-D; 0-D scalar arrays and N-D broadcasting are not supported (paired
1-D/2-D `matmul` rules follow NumPy). Output matrices are `JabrMatrix`
(exported as `ndarray`), vectors are `JabrVector`.

## Arrays and creation

| Call | Meaning |
|---|---|
| `np.array(obj, { dtype, copy = true, order })` | array-like conversion, copying by default |
| `np.asarray(obj, { dtype, copy, order })` | like NumPy `asarray`; shares typed-array/matrix storage when possible (`copy: false` rejects conversions and materializing views) |
| `np.zeros`, `np.ones`, `np.empty`, `np.full(shape, fill)` | allocate 1-D (`[n]`/`n`) or 2-D (`[rows, cols]`/`rows, cols`) arrays |
| `np.zeros_like`, `np.ones_like`, `np.empty_like`, `np.full_like` | allocate with another array's shape/dtype |
| `np.eye(n, m?, k = 0, opts?)`, `np.identity` | identity/offset-diagonal matrix |
| `np.arange(start, stop?, step = 1, opts?)` | range vector |
| `np.linspace(start, stop, num = 50, opts?)` | evenly spaced vector |

`shape` is `[n]` for vectors and `[rows, cols]` for matrices. `options.dtype`
selects `f32`, `f64`, `c32` or `c64` (complex requires a build with complex
kernels), and `options.order = "C"`/`"row"` (default) or `"F"`/`"col"`
controls matrix layout (any other `order` throws). Option objects are
validated throughout `jabr.numpy`: an unknown key (say `fullMatrices` for
`full_matrices`) or a non-boolean flag throws `InvalidArgument` instead of
being ignored. Common helpers are also available directly on the
instance: `jabr.array(...)`, `jabr.asarray(...)`, `jabr.zeros(...)`,
`jabr.ones(...)`, `jabr.eye(...)` and `jabr.vector(...)`.

```js
const np = jabr.numpy;
const A = np.array([[1, 2], [3, 4]]);
const B = np.asarray(A);              // shares A's memory
const f = np.array([[1, 2], [3, 4]], { dtype: "f32", order: "F" }); // col-major
const v = np.array([1, 2, 3]);        // JabrVector
np.zeros([2, 2], { dtype: "f64" });   // shape [2, 2]
np.eye(3, 4, 1);                      // 3×4 with ones on superdiagonal 1
np.arange(0, 1, 0.25);                // [0, 0.25, 0.5, 0.75]
```

Array-like methods shared by `JabrMatrix`/`JabrVector`: `shape`, `ndim`,
`size`, `T`, `H`, `tolist()`/`toArray()`, `astype(dtype)`, `copy()`,
`storage()`, `ravel()`, `flatten()`, `dot(other)`, `matmul(other)`,
`transpose()`, `adjoint()`, `conj()`/`conjugate()` and `reshape(...)` via
`np.reshape`.

## Products and element operations

| Call | Meaning |
|---|---|
| `np.matmul(a, b, outOrOpts?)` | NumPy 1-D/2-D `matmul`: scalar for 1-D·1-D, vector for 1-D·2-D / 2-D·1-D, matrix for 2-D·2-D |
| `np.dot(a, b, out?)` | NumPy `dot` (no conjugation; same as `matmul` for 1-D/2-D) |
| `np.vdot(a, b)` | conjugating flattened inner product (`sum(conj(a) * b)`) |
| `np.inner(a, b)` | contracts the last axis of each operand: dot product of vectors, `a @ b.T` for matrices, `b @ a` / `a @ b` for vector-matrix / matrix-vector |
| `np.outer(a, b, out?)` | flatten both and form the outer product |
| `np.norm(x, ord?, axis?, keepdims?)`, `np.linalg.norm(...)` | vector/matrix norms (see below) |
| `np.transpose(a, axes?)` | transpose view (`axes` `[1, 0]` or `[0, 1]`) |
| `np.conj(a)` / `np.conjugate(a)` | elementwise conjugate copy |
| `np.reshape(a, shape)` / `np.reshape(a, rows, cols)` | reshape without changing row-major element order |
| `np.ravel(a)`, `np.flatten(a)` | flatten to a 1-D vector copy |
| `np.trace(a, offset = 0)` | sum of a diagonal |
| `np.diag(a, k = 0)` | diagonal vector from a matrix, or diagonal matrix from a vector |
| `np.triu(a, k = 0)`, `np.tril(a, k = 0)` | upper/lower triangular copy |
| `np.astype(a, dtype)` | dtype conversion copy |

`matmul` options: `{ alpha = 1, beta = 0, out, threads, ws }`. `alpha`
scales the product; `beta` and `out` follow `out = alpha * a @ b + beta * out`
(without `out`, `beta` is ignored). `out` must be a `JabrVector`/`JabrMatrix`
of the expected shape (a `Float64Array`/`Float32Array` is also accepted for
vector results), is written directly by GEMM/GEMV and returned. Its dtype must
equal the result dtype exactly: Jabr never casts results (no narrowing of
`f64` into `f32`), so a mismatch throws `InvalidArgument` before anything is
written. Third positional argument `out` (a matrix or
vector) is accepted as shorthand for `{ out }`.

```js
const A = np.array([[1, 2], [3, 4]]);
const v = np.array([1, 2]);
np.matmul(A, v).toArray();              // [5, 11]
np.matmul(v, A).toArray();              // [7, 10]
np.matmul(v, v);                        // 5 (scalar)
np.dot(A, A).toArray();                 // [[7, 10], [15, 22]]
np.vdot([1, 2], [3, 4]);                // 11
np.outer(v, [3, 4]).toArray();          // [[3, 4], [6, 8]]
const out = np.zeros([2, 2]);
np.matmul(A, A, { out, beta: 1 });      // writes 7,10,15,22 into out
```

### Norms

`norm` follows NumPy's `linalg.norm`:

- Vector `ord`: `null`/`2` (Zig `nrm2`, overflow-safe), `1`, `Infinity`,
  `-Infinity`, `0`, or finite `p` (`(Σ |xᵢ|^p)^(1/p)`).
- Matrix `ord`: `null`/`"fro"`/`"f"` (Frobenius via `nrm2`), `1` (max column
  sum), `-1` (min column sum), `Infinity` (max row sum), `-Infinity` (min row
  sum), `2`/`-2` (largest/smallest singular value), `"nuc"` (sum of singular
  values).
- `axis: 0` or `1` (or `-2`/`-1`) computes column/row vector norms;
  `keepdims = true` returns a 1×n or m×1 matrix for a matrix input. A
  vector accepts `axis: 0` or `-1`.
- `keepdims = true` without `axis` keeps the reduced axes, as NumPy: a
  length-1 vector for a vector input, a 1×1 matrix for a matrix input.
- Results are real (`f32`/`f64`) for complex input.
- Empty reductions follow NumPy 2: an empty vector has norm `0` for `p > 0`
  (including `Infinity`) and `Infinity` for `p < 0`; max-type matrix orders
  (`1`, `Infinity`, `2`, `"nuc"`, `"fro"`) give `0`, while min-type orders
  (`-Infinity` on an empty vector, matrix `-1`/`-Infinity`/`-2` over an empty
  axis) throw `InvalidArgument` (a min has no identity). `linalg.cond` of an
  empty matrix throws for every `p`.

## `jabr.numpy.linalg`

| Call | Result |
|---|---|
| `linalg.solve(a, b, { assume_a, trans, lower, check, threads, ws })` | solves `op(a) @ x = b` (`trans` is `"N"`, `"T"`, `"C"` or `"J"`, applied as a zero-copy view) for a 1-D vector or 2-D matrix `b`; `assume_a` defaults to general LU, `"pos"`/`"spd"` uses Cholesky, `"sym"` uses symmetric and `"her"` Hermitian LDLᵀ (reading the `lower` or upper triangle) |
| `linalg.inv(a, { dtype, check, threads, ws })` | inverse matrix via LU solve (`dtype` is the working dtype, as in Python) |
| `linalg.det(a, opts?)` | determinant via LU (scalar, `{ re, im }` for complex) |
| `linalg.slogdet(a, { check = false, ... })` | `[sign, logabsdet]`; for a singular matrix returns `[0, -Infinity]` (`check: true` throws `SingularError`, as in Python) |
| `linalg.cholesky(a, { lower = true, upper, uplo = "U", check, threads, ws })` | dense lower `L` (or upper `U = Lᴴ` with `upper: true` as in NumPy 2, or `lower: false`; contradictory values raise) array with the unused triangle zeroed |
| `linalg.qr(a, { mode = "reduced", pivot = false, ... })` | `[Q, R]` for `mode: "reduced"`/`"complete"` (plus `p` when `pivot: true`); `mode: "r"` returns `R` (or `[R, p]` when pivoted) |
| `linalg.lu(a, opts?)` | `[P, L, U]` with `a ≈ P @ L @ U`, 0-based pivots |
| `linalg.lq(a, opts?)` | `[L, Q]` with `a ≈ L @ Q` |
| `linalg.ldlt(a, { uplo = "U", pivot = true, ... })`, `linalg.ldl` | `[L, D, p]` with 0-based `p` and `a[p,p] ≈ L @ D @ Lᴴ` (`Lᵀ` for complex symmetric input) |
| `linalg.solve_triangular(a, b, { lower = false, trans = "N", unit_diagonal = false, ... })` | TRSM triangular solve for vector/matrix `b` (`trans` is `"N"`, `"T"`, `"C"` or SciPy's `0`, `1`, `2`); a triangular view uses its own triangle, and an explicit `lower`/`unit_diagonal: false` contradicting it throws |
| `linalg.lu_factor(a, opts?)` | `[lu, piv]` (compact `L\U`, 0-based pivot swaps) |
| `linalg.lu_solve([lu, piv], b, { trans = "N", ... })` | solve from `lu_factor`, with `trans` `"N"`, `"T"` or `"C"` (or `0`, `1`, `2`; anything else is an `InvalidArgument`); `piv` must hold `n` integer pivots with `i <= piv[i] < n`; a transposed/conjugated view of `lu` is used as its logical value (zero-copy) |
| `linalg.cho_factor(a, { lower = false, ... })` | `[c, lower]` for `cho_solve` |
| `linalg.cho_solve([c, lower], b, ...)` | solve from `cho_factor`; a transposed/conjugated view of `c` is used as its logical value (zero-copy) |
| `linalg.matrix_rank(a, tol?)` or `(a, { tol, ... })` | numerical rank: singular values above `tol` (NumPy's default `S[0]*max(m, n)*eps`) |
| `linalg.eig(a, opts?)` / `linalg.eigvals(a, opts?)` | general eigenpairs `[w, v]` / eigenvalues (complex, also for real input, as in NumPy >= 2.6) |
| `linalg.eigh(a, { UPLO = "L", ... })` / `linalg.eigvalsh(a, ...)` | symmetric/Hermitian eigenpairs / eigenvalues from the `UPLO` triangle (a symmetric/Hermitian view uses its own triangle instead): real ascending `w`, orthonormal `v` |
| `linalg.svd(a, { full_matrices = true, compute_uv = true, ... })` / `linalg.svdvals(a)` | `[U, S, Vh]` (thin with `full_matrices: false`), or the descending singular values |
| `linalg.cond(a, p?)`, `linalg.pinv(a, rcond?)` or `(a, { rcond, ... })` | condition number (`Infinity` when the smallest singular value is exactly zero or, for other `p`, the matrix is exactly singular) and pseudo-inverse from Jabr's SVD (NumPy's default `rcond = 1e-15`) |

`linalg.norm` is also available here and behaves like top-level `np.norm`.
`eig`/`eigh`/`svd` and the functions built on them (`cond`, `pinv`,
`matrix_rank`, spectral norms) call Jabr's own eigen/SVD kernels.

```js
const A = np.array([[2, 1, 3], [4, 2, 1], [3, 5, 2]]);
const b = np.array([1, 2, 3]);
const x = np.linalg.solve(A, b);
console.log(np.matmul(A, x).toArray());              // approximately [1, 2, 3]

const [Q, R] = np.linalg.qr(A);
const [P, L, U] = np.linalg.lu(A);                  // P @ L @ U ≈ A
const sign = np.linalg.slogdet(A)[0];
const S = np.array([[4, 1], [1, 3]]);
const M = np.linalg.cholesky(S);                    // lower Cholesky factor
const [Ld, Dd, p] = np.linalg.ldlt(S);              // S[p,p] ≈ Ld @ Dd @ Ld^T
```

For a complex matrix a plain dense input is read as Hermitian by
`cholesky`/`ldlt`; wrap a complex symmetric matrix with `jabr.symmetric` or
use `jabr.ldlt(jabr.symmetric(A))`.

## Julia `LinearAlgebra` API vs NumPy API

The Julia `LinearAlgebra`-style surface lives directly on `jabr` and in `jabr.LinearAlgebra`
(see [Operations](operations.md)): matrix types + views, `mul`/`mulInto`,
`ldiv`/`rdiv`, factor objects (`jabr.cholesky(A).L`, `jabr.lu(A).solve(b)`),
`jabr.BLAS`, `norm`, `inv`, `det`, `tr`, `diag`, `diagm`, `triu`, `tril`,
`issymmetric`, `ishermitian`, `istriu`, `istril`, `isdiag`, `isposdef` and
`normalize`.

Key naming differences to keep in mind:

| Julia-style | NumPy-style |
|---|---|
| `jabr.mul(A, B)` / `A.mul(B)` | `jabr.numpy.matmul(A, B)` / `A.matmul(B)` |
| `jabr.dot(x, y)` — conjugates the first complex argument (inner product) | `jabr.numpy.dot(x, y)` — no conjugation; matrix product for 2-D; `jabr.numpy.vdot` conjugates first argument |
| `jabr.cholesky(A)` returns a `CholeskyFactor` object | `jabr.numpy.linalg.cholesky(A)` returns a dense array |
| `jabr.lu(A)` returns a `LUFactor` object | `jabr.numpy.linalg.lu(A)` returns `[P, L, U]` arrays; `lu_factor`/`lu_solve` are SciPy-style |
| `jabr.qr(A)` returns a `QRFactor` object | `jabr.numpy.linalg.qr(A)` returns `[Q, R]` (or `[Q, R, p]`) |
| `jabr.ldiv(A, B)` / `jabr.solve(A, B)` | `jabr.numpy.linalg.solve(A, B)` |
| `jabr.BLAS.*` | same kernels; `jabr.numpy` defines array-style functions |

All functions from both styles are implemented from scratch over Jabr's own
Zig kernels. The Julia-style API follows Jabr's Julia/Zig API and Julia's
`LinearAlgebra` conventions; the NumPy-style namespace uses NumPy's
array-function conventions for familiarity and array interoperability.

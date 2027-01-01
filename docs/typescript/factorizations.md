# Dense and sparse factorizations, eigen/SVD

Jabr provides dense Cholesky, LDLᵀ (unpivoted and Bunch–Kaufman), LU (partial
pivoting), QR (optionally column-pivoted) and LQ factorizations, plus
symmetric/Hermitian and general eigendecompositions and singular value
decompositions. They work on
the frontend WASI and backend native kernels identically and return factor
objects with Julia-like accessors, solves, reconstruction and determinants.
All pivots/permutations exposed to JavaScript are **0-based** arrays.

## Entry points

| Call | Result |
|---|---|
| `jabr.cholesky(A, { uplo, upper, check, threads, ws })` | `CholeskyFactor` (`A ≈ L Lᴴ`, lower factor stored) |
| `jabr.ldlt(A, { uplo, upper, pivot = true, check, threads, ws })` | `LDLTFactor` (`A[p,p] ≈ L D Lᴴ`, Bunch–Kaufman by default) |
| `jabr.bunchkaufman(A, opts)` | alias for `ldlt(A, { ...opts, pivot: true })` (`pivot: false` is an `InvalidArgument`) |
| `jabr.lu(A, { check, threads, ws })` | `LUFactor` (`A[p,:] ≈ L U`) |
| `jabr.qr(A, { full = false, pivot = false, threads, ws })` | `QRFactor` (`A[:,p] ≈ Q R`) |
| `jabr.lq(A, { threads, ws })` | `LQFactor` (`A ≈ L Q`) |
| `jabr.factorize(A, opts)` | shorthand for `lu` |
| `jabr.eigen(A, { uplo, hermitian, threads, ws })` | `EigenFactor` (`A V ≈ V diag(values)`) |
| `jabr.eigvals(A, { uplo, hermitian, threads, ws })` | eigenvalues only |
| `jabr.svd(A, { full = false, threads, ws })` | `SVDFactor` (`A ≈ U diag(S) Vt`, `S` descending) |
| `jabr.svdvals(A, { threads, ws })` | singular values only, descending |

`uplo` selects the triangle read from a dense matrix (`"U"` default, `"L"`);
`upper: true`/`false` is an alternative spelling (a contradictory `uplo`
throws). LU is always partially pivoted, so `lu(A, { pivot: false })` throws.
Every option object is validated: an unknown key or a non-boolean flag throws
`InvalidArgument` rather than being ignored (the core API spells the workspace
`ws`).
Wrapping `A` in `jabr.symmetric(A, uplo)` or `jabr.hermitian(A, uplo)` uses the
wrapper's triangle and symmetry; a plain dense matrix is read as Hermitian.
Cholesky needs a Hermitian matrix: a complex *symmetric* wrapper throws
`InvalidArgument` (use `ldlt` instead). `check: true` (default) throws
`PosDefError` or `SingularError` on the first bad 1-based pivot; with
`check: false` the partial factor is returned and its `.info` records that
pivot. `F.issuccess` is `F.info === 0`.

## Solves

Every factor supports `.solve(B)` for a vector or matrix right-hand side and
in-place/output-first `.ldivInto(B)` / `.solveInto(B)`. The in-place forms
need a `JabrVector`/`JabrMatrix` of the factor's dtype: another dtype (or a
plain array, which has no storage to update) throws `InvalidArgument` instead
of narrowing the solution:

```js
const A = jabr.rowMajor([
  [4, 1, 0],
  [1, 4, 1],
  [0, 1, 4],
]);
const b = jabr.vector([1, 2, 3]);
const F = jabr.cholesky(A);
const x = F.solve(b);                 // vector
closeTo(A.mul(x).toArray(), b.toArray());

const B = jabr.rowMajor([[1, 0], [0, 1], [1, 1]]);
const X = jabr.cholesky(A).ldiv(B);    // matrix RHS -> matrix solution
F.ldivInto(b);                         // in-place on the vector/matrix
console.log(F.info, F.issuccess);      // 0, true
```

## Reconstruction, accessors and determinants

| Factor | Accessors and methods |
|---|---|
| `CholeskyFactor` | `L`, `U`, `factors`, `uplo`, `info`, `issuccess`, `reconstruct()`, `det()`, `logabsdet()`, `logdet()`, `solve`/`ldivInto` |
| `LDLTFactor` | `L`, `D`, `Dmat`, `Lmat`, `p`/`perm`, `block2`, `herm`, `uplo`, `info`, `reconstruct()`, `det()`, `logabsdet()`, `solve`/`ldivInto` |
| `LUFactor` | `L`, `U`, `p`, `ipiv`, `factors`, `info`, `reconstruct()`, `det()`, `logabsdet()`, `solve`/`ldivInto` |
| `QRFactor` | `Q`, `R`, `p`/`perm`, `tau`, `factors`, `full`, `pivoted`, `info`, `reconstruct()`, `det()`, `logabsdet()`, `solve`/`ldivInto` |
| `LQFactor` | `L`, `Q`, `p`/`perm`, `tau`, `qr`, `factors`, `info`, `reconstruct()`, `det()`, `logabsdet()`, `solve`/`ldivInto` |

`reconstruct()` returns a dense matrix approximating the original matrix
(including unpermuting pivoted factors). `L`, `U` and `LDLTFactor.L` are
triangular views where applicable (a rectangular `m × n` LU returns its
trapezoidal `m × k` `L` and `k × n` `U`, `k = min(m, n)`, as dense
matrices); `Q` and `R` are dense factor matrices
with the thin/full convention for QR (`full = true` gives an `m × m` `Q` and
`m × n` `R`). `.tau` is an array of Householder scalars; `.p`/`.perm` and
`.ipiv` are 0-based arrays; Bunch–Kaufman `.block2` marks the start of each
2×2 pivot block. The top-level `jabr.det(F)`, `jabr.logabsdet(F)` and
`jabr.logdet(F)` functions mirror the factor methods; `jabr.det(A)`,
`jabr.logabsdet(A)` and `jabr.logdet(A)` also accept a square dense matrix
and factorize with LU internally. As in Julia, a singular matrix has
`det` 0, `logabsdet` `[-Infinity, 0]` and `logdet` `-Infinity`; `logdet` of a
complex matrix is complex, and `logdet` of a real matrix with a negative
determinant throws `InvalidArgument`. Array-returning NumPy-style variants
(`jabr.numpy.linalg.cholesky`, `qr`, `lu`, `lq`, `ldlt`, `solve`, `inv`,
`det`, `slogdet`, plus SciPy-style `lu_factor`/`lu_solve` and
`cho_factor`/`cho_solve`) are documented in the
[NumPy-style API](numpy.md). Complex factor
determinants return `{ re, im }`; `logabsdet()` returns `[logabs, sign]`
where `sign` is a real sign or complex phase.

```js
const Fq = jabr.qr(jabr.rowMajor([[2, 1, 0], [4, 3, 1], [1, 0, -4]]), {
  pivot: true,
});
console.log(Fq.p, Fq.R.toArray());       // 0-based permutation, R
Fq.reconstruct();                         // ≈ original A
console.log(Fq.det(), Fq.logabsdet());

const H = jabr.ldlt(jabr.rowMajor([[0, 1, 0], [1, 0, 0], [0, 0, 1]]));
console.log(H.block2, H.p);
H.reconstruct();                          // ≈ H matrix
```

## Errors

`PosDefError` (non-positive/NaN Cholesky pivot) and `SingularError` (zero LU
or LDLT pivot) extend `LinAlgError` and `JabrError`, carry `.info`, and are
exported from the package alongside the factor classes.

## Eigenvalues and singular values

`eigen` uses the Hermitian solver for `jabr.symmetric`/`jabr.hermitian`
wrappers (and packed symmetric/Hermitian matrices) or `hermitian: true`: the
values are real numbers in ascending order and the vectors are orthonormal.
Other matrices use the general solver, whose values are `{ re, im }` complex
numbers and whose vectors are a complex (`c32`/`c64`) matrix, also for real
input. `svd` returns thin factors (`U` is `m × k`, `Vt` is `k × n`,
`k = min(m, n)`) unless `full: true`.

```js
const S = jabr.rowMajor([
  [2, 1],
  [1, 2],
]);
const E = jabr.eigen(jabr.symmetric(S));
console.log(E.values);                 // [1, 3]
const [values, vectors] = E;           // destructuring

const G = jabr.eigen(jabr.rowMajor([[0, -1], [1, 0]]));
console.log(G.values);                 // [{ re: 0, im: 1 }, { re: 0, im: -1 }]

const F = jabr.svd(jabr.rowMajor([[3, 0], [4, 5]]));
console.log(F.S);                      // [6.708..., 2.236...]
console.log(F.reconstruct().toArray());
```

| Factor | Accessors and methods |
|---|---|
| `EigenFactor` | `values`, `vectors` (columns), `hermitian`, `info`, `issuccess`, `reconstruct()`; iterable as `[values, vectors]` |
| `SVDFactor` | `U`, `S`, `Vt`, `V` (`Vt` adjoint), `full`, `info`, `issuccess`, `reconstruct()`; iterable as `[U, S, Vt]` |

An iteration that does not converge throws `ConvergenceError` (a
`LinAlgError`).

## Sparse factorizations

`jabr.sparseCholesky(S, { check })`, `jabr.sparseLdlt(S)`, `jabr.sparseLU(S)`
and `jabr.sparseQR(S)` (aliases `sparseLDLT`, `sparseLu`, `sparseQr`) factor a
sparse matrix once into an opaque native handle and then solve any number of
right-hand sides, on the frontend WASI and backend native targets alike.

**Input.** Build a `SparseMatrixCSC` (exported as `SparseCSC` too) with
`jabr.sparse(rows, cols, colptr, rowval, values, options)`, the Julia-style
`jabr.sparse(colptr, rowval, values, rows, cols)`, an object
`{ rows, cols, colptr, rowval, values }`, or `jabr.sparse(denseMatrix)` (its
nonzeros). The factor functions also accept these inputs directly. Indices are
**0-based**; pass `{ oneBased: true }` (or `{ indexBase: 1 }`) for 1-based
`colptr`/`rowval`. `colptr` has `cols + 1` entries ending at `nnz` and every
row index must be in range. Row indices must be strictly ascending within each
column: unsorted or duplicate rows throw `InvalidArgument` naming
`jabr.canonicalizeCSC(rows, cols, colptr, rowval, values, options)`, which
returns a new canonical 0-based matrix (each column sorted, duplicate rows
summed; it accepts the same `oneBased`/`indexBase` options).
0-based `Uint32Array` indices with values in the dtype's typed array
(`Float64Array` for `"f64"`/`"c64"`) are wrapped by `SparseMatrixCSC` without
copying (do not modify them while the matrix is used).

Copies are the documented exceptions to zero-copy here:

- **Plain arrays, other index types and 1-based input** are converted once,
  when the `SparseMatrixCSC` is built, the same convention as dense matrices.
  Pass `Uint32Array` indices and the dtype's typed array to avoid it.
- **Each factorization call** hands the arrays to libjabr through the backend's
  ABI. The WebAssembly backend copies `colptr`, `rowval` and the values into
  the module's linear memory, because WebAssembly code can only read its own
  memory. The native (Koffi) backend widens the 32-bit indices to the
  platform's `size_t`. Both copies are O(nnz) per call and are released when
  the call returns; the factor never keeps a reference to your arrays.

`options.dtype` is `"f32"`, `"f64"`, `"c32"` or `"c64"` (complex values are
`{ re, im }`; inferred from the values otherwise).

| Call | Factorization | Input |
|---|---|---|
| `jabr.sparseCholesky(S, { check = true })` | `A = L Lᴴ` | square Hermitian positive definite; reads only the lower triangle (diagonal included), so the full matrix or its lower triangle may be passed; upper-triangle-only storage throws `InvalidArgument` |
| `jabr.sparseLdlt(S)` | `A = L D Lᴴ`, unpivoted | square symmetric/Hermitian, lower triangle as for Cholesky; no 2×2 or symmetric pivoting, so a zero pivot throws `SingularError` even for a nonsingular indefinite matrix |
| `jabr.sparseLU(S)` | `A = P L U` | square, partial pivoting |
| `jabr.sparseQR(S)` | Householder QR | `rows >= cols`; tall systems are solved in the least-squares sense (not rank revealing) |

`F.solve(b)` (alias `F.ldiv(b)`) takes a vector (array, typed array or
`JabrVector`) or a matrix (solved column by column); `F.ldivInto(b)` (alias
`solveInto`) writes the solution into a `JabrVector` or matrix `b` in place (a
tall QR fills its first `cols` rows). `F.free()` (aliases `delete()`, `dispose()`,
`Symbol.dispose`) releases the handle; closing the owning `Jabr` instance
releases all its factors, and solving a freed factor throws `InvalidArgument`.
Failures throw `PosDefError` (checked Cholesky), `SingularError`,
`DimensionMismatch` or `InvalidArgument`; NaN or `Infinity` values throw `InvalidArgument`.
With `{ check: false }`, Cholesky
replaces non-positive pivots instead of failing: `F.info` is the 1-based column
of the first such pivot and `F.issuccess` is `false`; such a factor does not
represent `A` and its solves are meaningless.

```js
// Lower triangle of [[4, 1, 0], [1, 4, 1], [0, 1, 4]], 0-based CSC.
const S = jabr.sparse(3, 3, [0, 2, 4, 5], [0, 1, 1, 2, 2], [4, 1, 4, 1, 4]);
const F = jabr.sparseCholesky(S);
console.log(F.solve([1, 2, 3]).toArray()); // [0.1786, 0.2857, 0.6786]
F.free();

const T = jabr.sparse(4, 2, [0, 4, 7], [0, 1, 2, 3, 1, 2, 3], [1, 1, 1, 1, 1, 2, 3]);
const Q = jabr.sparseQR(T);
console.log(Q.solve([1, 2, 2, 4]).toArray()); // least squares: [0.9, 0.9]
Q.free();

const U = jabr.sparseCholesky(jabr.sparse(2, 2, [0, 1, 2], [0, 1], [1, -1]), { check: false });
console.log(U.info, U.issuccess); // 2, false
U.free();
```

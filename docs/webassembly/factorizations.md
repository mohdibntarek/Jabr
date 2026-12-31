# Dense factorizations

This page documents the WebAssembly frontend (`loadJabr({ target: "frontend" })`). The API is identical to the JavaScript wrapper; see the [WebAssembly quick start](index.md) for building and loading `jabr.wasm`.


Jabr provides dense Cholesky, LDLᵀ (unpivoted and Bunch–Kaufman), LU (partial
pivoting), QR (optionally column-pivoted) and LQ factorizations. They work on
the frontend WASI and backend native kernels identically and return factor
objects with Julia-like accessors, solves, reconstruction and determinants.
All pivots/permutations exposed to JavaScript are **0-based** arrays.

## Entry points

| Call | Result |
|---|---|
| `jabr.cholesky(A, { uplo, check, threads, ws })` | `CholeskyFactor` (`A ≈ L Lᴴ`, lower factor stored) |
| `jabr.ldlt(A, { uplo, pivot = true, check, threads, ws })` | `LDLTFactor` (`A[p,p] ≈ L D Lᴴ`, Bunch–Kaufman by default) |
| `jabr.bunchkaufman(A, opts)` | alias for `ldlt(A, { ...opts, pivot: true })` |
| `jabr.lu(A, { check, threads, ws })` | `LUFactor` (`A[p,:] ≈ L U`) |
| `jabr.qr(A, { full = false, pivot = false, check, threads, ws })` | `QRFactor` (`A[:,p] ≈ Q R`) |
| `jabr.lq(A, { threads, ws })` | `LQFactor` (`A ≈ L Q`) |
| `jabr.factorize(A, opts)` | shorthand for `lu` |

`uplo` selects the triangle read from a dense matrix (`"U"` default, `"L"`).
Wrapping `A` in `jabr.symmetric(A, uplo)` or `jabr.hermitian(A, uplo)` uses the
wrapper's triangle and symmetry; a plain dense matrix is read as Hermitian.
Cholesky needs a Hermitian matrix: a complex *symmetric* wrapper throws
`InvalidArgument` (use `ldlt` instead). `check: true` (default) throws
`PosDefError` or `SingularError` on the first bad 1-based pivot; with
`check: false` the partial factor is returned and its `.info` records that
pivot. `F.issuccess` is `F.info === 0`.

## Solves

Every factor supports `.solve(B)` for a vector or matrix right-hand side and
in-place/output-first `.ldivInto(B)` / `.solveInto(B)`:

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
triangular views where applicable; `Q` and `R` are dense factor matrices
with the thin/full convention for QR (`full = true` gives an `m × m` `Q` and
`m × n` `R`). `.tau` is an array of Householder scalars; `.p`/`.perm` and
`.ipiv` are 0-based arrays; Bunch–Kaufman `.block2` marks the start of each
2×2 pivot block. The top-level `jabr.det(F)`, `jabr.logabsdet(F)` and
`jabr.logdet(F)` functions mirror the factor methods; `jabr.det(A)`,
`jabr.logabsdet(A)` and `jabr.logdet(A)` also accept a square dense matrix
and factorize with LU internally. Array-returning NumPy-style variants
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

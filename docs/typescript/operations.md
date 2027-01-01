# Operations

## Products and solves

The high-level API mirrors Julia's `*`, `\` and `/` through named methods
(JavaScript has no operator overloading):

```js
const A = jabr.rowMajor([[1, 2, 3], [4, 5, 6]]);
const B = jabr.rowMajor([[1, 0], [0, 1], [1, 1]]);

const C = A.mul(B);          // or jabr.mul(A, B) -> 2×2 matrix
jabr.mulInto(C, A, B, 2, 1); // C = 2 A B + C (in place)

const v = jabr.vector([1, 1, 1]);
A.mul(v);                    // GEMV -> vector [6, 15]
C.ldiv(jabr.rowMajor([[1], [2]]));     // solve C \ B (LU for dense square, TRSM for triangular)
```

| Call | Meaning |
|---|---|
| `A.mul(B)`, `jabr.mul(A, B, opts)` | product `A * B` (matrix or vector) |
| `jabr.mulInto(C, A, B, alpha=1, beta=0, opts)` | `C = alpha A B + beta C` in place |
| `jabr.lmul(A, B)`, `jabr.rmul(B, A)` | in-place `B = A B` or `B = B A` with a triangular view `A` (TRMM); a general `A` would need a hidden temporary and throws `InvalidArgument` |
| `A.ldiv(B)`, `jabr.ldiv(A, B, opts)` | solve `A \ B` (triangular TRSM or dense LU solve) |
| `jabr.ldivInto(A, B, opts)` | in-place/output solve into `B` (a `JabrVector`/`JabrMatrix` of the solution dtype; otherwise `InvalidArgument`) |
| `B.rdiv(A)`, `jabr.rdiv(B, A, opts)` | solve `X A = B` (TRSM for triangular `A`; transpose solve for dense) |
| `jabr.rdivInto(B, A, opts)` | in-place right solve into `B` (a `JabrMatrix` of the solution dtype; otherwise `InvalidArgument`) |

`mul` accepts mixed layouts, transposes/adjoints and structured views. The
result uses the layout of the first operand and the promoted dtype. Dense
products call the Zig GEMM kernel; symmetric/Hermitian operands use SYMM/HEMM;
triangular operands use TRMM; triangular solves use TRSM. Dense square `\`
factorizes with LU (and returns a vector when the right-hand side is a
vector); complex and real factorizations live in [Factorizations](factorizations.md).
Operations accept nested arrays/typed arrays for vectors where noted;
matrices should be created with `rowMajor`/`colMajor`/`zeros`/`eye` (or
exports) and attached to the `Jabr` instance for method calls.

`mulInto` uses the C ABI's strong-zero `beta == 0` semantics and performs a
single kernel call for dense operands; for structured operands or view
destinations it computes the product and combines it into `C`. `alpha` and
`beta` may be numbers or `{ re, im }` complex values matching the promoted
type.

## Two high-level API styles

The same loaded `Jabr` instance exposes two API styles over the same kernels:

- **Julia `LinearAlgebra`-style** — the methods on `jabr` and on matrices
  (`jabr.mul`, `mulInto`, `ldiv`, `rdiv`, `lu`, `cholesky`, factor objects,
  `jabr.BLAS`, views, `jabr.LinearAlgebra` namespace). Top-level helpers
  mirror Julia names: `jabr.dot` is the **conjugating** inner product
  (`sum(conj(x) y)` for vectors/matrices), `jabr.norm`, `jabr.inv`, `jabr.tr`,
  `jabr.diag`, `jabr.diagm`, `jabr.triu`, `jabr.tril`, `jabr.issymmetric`,
  `jabr.ishermitian`, `jabr.istriu`, `jabr.istril`, `jabr.isdiag`,
  `jabr.isposdef`, `jabr.normalize`, plus matrix overloads of `jabr.det`,
  `jabr.logdet` and `jabr.logabsdet`.
- **NumPy-style** — `jabr.numpy` (alias `jabr.np`): `array`, `asarray`,
  `zeros`, `ones`, `eye`, `arange`, `linspace`, `matmul`, `dot`, `vdot`,
  `outer`, `inner`, `norm`, `trace`, `diag`, `triu`, `tril`, `transpose`,
  `conj`, `reshape`, `ravel`, `astype`, and `jabr.numpy.linalg` (see
  [NumPy-style API](numpy.md)). `jabr.numpy.dot` is NumPy's non-conjugating
  dot/matrix product; for complex vectors use `jabr.numpy.vdot` (which
  conjugates the first argument, like `jabr.dot` and Julia `dot`).

`jabr.LinearAlgebra` is a namespace object exposing the Julia `LinearAlgebra`-style functions
(`mul`, `mulInto`, `ldiv`, `rdiv`, `dot`, `norm`, `inv`, `det`, `tr`,
`cholesky`, `lu`, `qr`, `lq`, `ldlt`, `eigen`, `eigvals`, `svd`, `svdvals`,
`factorize`, `BLAS`, ...). Matrix
methods such as `A.mul(B)`, `A.matmul(B)`, `A.T` and `A.tolist()` are bound
to the instance that created the matrix.


## Explicit BLAS-3 sugar

The instance has `gemm`, `gemmt`, `syrk`, `syr2k`, `herk`, `her2k`, `symm`,
`hemm`, `trmm` and `trsm` (plus `...Into` in-place variants) with an options
object, matching the Julia sugar:

```js
const A = jabr.rowMajor([[1, 2], [3, 4]]);
const B = jabr.rowMajor([[1, 0], [0, 1]]);

// Allocating wrappers.
const C = jabr.gemm(A, B, { alpha: 2 });
const S = jabr.syrk(A, { uplo: "L" }); // lower triangle only written
const T = jabr.trmm(jabr.lower(A), B, { side: "L", uplo: "L" });

// Output-first in-place versions.
const Cs = jabr.zeros(2, 2);
jabr.gemmInto(Cs, A, B, { alpha: 1, beta: 0 });
jabr.syrkInto(Cs, A, { uplo: "L" });
jabr.trsmInto(jabr.lower(A), B, { side: "L", uplo: "L", transa: "N", diag: "N" });
```

Options:

- `alpha`, `beta` — scalars (defaults 1 and 0).
- `uplo` — `"U"`/`"L"` (accepts lower-case strings or booleans): the
  triangle of `A` as you see it (a transposed view's upper triangle is its
  base's lower one). `transa` then applies `op` to that triangular matrix, so
  `trmm(A, B, { uplo: "U", transa: "T" })` is `triu(A)ᵀ B`. Triangular views
  carry their own triangle and unit flag: an explicit `uplo` (or `diag: "N"`
  on a unit-diagonal view) contradicting the view throws `InvalidArgument`;
  `diag: "U"` treats a view's diagonal as ones.
- `trans`, `transa`, `transb` — `"N"`, `"T"` or `"C"` (conjugate transpose).
- `side` — `"L"` or `"R"` for `symm`, `hemm`, `trmm`, `trsm`.
- `diag` — `"N"` or `"U"` (unit diagonal).
- `threads` — worker count for this call (default `jabr.BLAS.get_num_threads()`).
- `ws` — an explicit `Workspace`.

Each wrapper accepts only the options that apply to it (`gemm`: `alpha`, `beta`,
`transa`, `transb`, `threads`, `ws`); an unknown key throws `InvalidArgument`.

`gemmt` updates only the selected triangle of `C = alpha A B + beta C`.
`herk`/`her2k` use Hermitian rank-k updates and force real diagonal entries.
All kernels validate dimensions and return `DimensionMismatch` /
`InvalidArgument` errors; outputs must not overlap inputs.

## Threads and workspaces

Level 1/2 kernels are single-threaded. BLAS-3 kernels and factorizations use
the thread count from `jabr.BLAS.get_num_threads()` (default `1`) or an
explicit `threads` option:

```js
jabr.BLAS.set_num_threads(4);
console.log(jabr.BLAS.get_num_threads());

const ws = new jabr.Workspace("f64", 4); // instance-bound workspace class
jabr.gemmInto(C, A, B, { threads: 4, ws });
ws.close();
```

The frontend WASI module is compiled single-threaded (`single_threaded =
true`): passing `threads > 1` up to the workspace's `max_threads` is accepted
for API compatibility but still executes on one thread. The backend loads the
regular native `libjabr` build (`zig build lib`, not WASI, libc/pthreads):
its workspaces spawn real OS worker threads, so `threads: 4` or
`jabr.BLAS.set_num_threads(4)` runs BLAS-3/factorization updates in parallel.
A cached workspace per scalar type grows monotonically when a larger thread
count is requested; passing `ws` bypasses the cache. `threads` must satisfy
`1 <= threads <= ws.maxThreads`.

## Errors

All exceptions derive from `JabrError`:

| Class | Cause |
|---|---|
| `DimensionMismatch` | incompatible matrix/vector dimensions |
| `InvalidArgument` | invalid option, missing type, unsupported operand or closed workspace |
| `InvalidThreadCount` | thread count outside `1..workspace.maxThreads` |
| `OutOfMemory` | allocation failure in libjabr/wasm |
| `SingularError` | zero pivot in a factorization with `check: true`; `.info` is the 1-based pivot |
| `PosDefError` | non-positive-definite Cholesky pivot; `.info` is the 1-based pivot |
| `LinAlgError` | base class for factor failures |

With `check: false`, factorization constructors return a partial factor with
`.info` set to the first bad 1-based pivot instead of throwing;
`F.issuccess` is `info === 0`.

## JavaScript interoperability

All inputs may be nested JavaScript arrays, typed arrays, `JabrVector`s, or
`JabrMatrix`/view objects; results have `.toArray()`, `.toTypedArray()`,
`.get()`/`.set()` and `.storage()` for reading back in JavaScript. The
package works from plain JavaScript (ESM or CommonJS) exactly as from
TypeScript; TypeScript declarations are included in the package types.

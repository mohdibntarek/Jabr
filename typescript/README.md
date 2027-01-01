# Jabr for TypeScript and JavaScript

A TypeScript/JavaScript wrapper for **Jabr**, the self-contained Zig matrix
algebra library. It has two interchangeable backends selected when loading:

- **Frontend (`target: "frontend"`)**: the standalone WASI-compiled
  `jabr.wasm` module. It has **zero host imports** and runs in browsers, web
  workers, Node.js, Bun, Deno and any JavaScript runtime with WebAssembly
  SIMD, on any CPU architecture.
- **Backend (`target: "backend"`)**: the native `libjabr` shared library
  through its C ABI (using Koffi on Node.js). It uses native memory without
  copying typed arrays and can use real OS worker threads.

```sh
# Any JavaScript package manager works; from the repository root:
npm install .                 # or: pnpm add ., yarn add ., bun add .
# or build a tarball and install it anywhere:
npm pack
npm install ./jabr-0.1.0.tgz

# Rebuild the WASM module and native libjabr with the pinned Zig (downloaded
# once), and the JS/TS bundles and declarations (the checked-in artifacts are
# kept only with JABR_ZIG_DOWNLOAD=0 and no Zig 0.17+ on PATH):
npm run build
```

TypeScript declarations ship with the package; plain JavaScript ESM and
CommonJS projects import it the same way:

```js
import { loadJabr } from "jabr";

// Frontend/WASI (default in browsers): works with no Zig and no native lib.
const jabr = await loadJabr({ target: "frontend" });
const A = jabr.rowMajor([[1, 2, 3], [4, 5, 6]]);
const B = jabr.rowMajor([[1, 0], [0, 1], [1, 1]]);
console.log(A.mul(B).toArray()); // [[4, 5], [10, 11]]

// Backend/native C ABI (Node/Bun/Deno): uses libjabr.so/.dylib/.dll.
const native = await loadJabr({ target: "backend" });
```

`target` can be `"frontend"`, `"backend"` or `"auto"`. One package carries both
backends: `frontend` is the standalone single-threaded WASI module, while
`backend` loads the regular native `libjabr` build (not WASI) with a real
pthread worker pool for multithreaded BLAS-3/factorization work. In `"auto"`
mode, browsers/workers use the bundled WASI module, while server runtimes
prefer the native library and fall back to WASI when none is found or Koffi
is missing (other errors, such as an invalid `JABR_*` setting, are thrown). If
backend mode cannot find libjabr, it builds it automatically (`zig build lib`,
with the pinned Zig release, downloaded once and checked against its SHA-256)
just like Julia's `compile_zig` preference; a failed build or download is an
error, not a WASI fallback; set `autoBuild: false` or `library: "/path/to/libjabr.so"` (or `JABR_LIB`) to
control it. Environment variables mirror the other wrappers:
`JABR_TYPES`, `JABR_ZIG`, `JABR_ZIG_DOWNLOAD=0`, `JABR_LIB`, `JABR_AUTO_BUILD=0`,
`JABR_REBUILD=1`, `JABR_NATIVE_DIR`, and `JABR_LIB_DIR`. Rebuild both the
WASI module and native library later with
`jabr-build --types all` (or `npm run jabr-build -- --types all`). In bundler-based frontends, pass the WASM asset explicitly:

```js
import wasmUrl from "jabr/wasm?url";
const jabr = await loadJabr({ target: "frontend", wasm: wasmUrl });
```

The wrapper exposes **both** a Julia `LinearAlgebra`-style API and a NumPy-style
API over the same instance:

```js
// Julia LinearAlgebra style
const A = jabr.rowMajor([[1, 2], [3, 4]]);
console.log(A.mul(A).toArray());
console.log(jabr.norm(A), jabr.inv(A).toArray(), jabr.LinearAlgebra.tr(A));
const F = jabr.cholesky(jabr.rowMajor([[4, 1], [1, 3]])); // factor object
console.log(F.L.toArray(), F.solve(jabr.vector([1, 2])).toArray());

// NumPy style
const np = jabr.numpy; // alias: jabr.np
const N = np.array([[4, 1], [1, 3]]);
console.log(np.matmul(N, np.array([1, 2])).toArray());
console.log(np.linalg.det(N), np.linalg.solve(N, [1, 2]).toArray());
const [Q, R] = np.linalg.qr(N);
```

`rowMajor`/`colMajor` matrices, zero-copy views (`transpose`, `adjoint`,
`lower`, `upper`, `symmetric`, `hermitian`), vectors, packed matrices,
`mul`/`ldiv`/`rdiv` and in-place variants, `Jabr.BLAS` levels 1–3,
`gemm`/`syrk`/`trsm` & co. sugar, Cholesky, LDLᵀ, LU, QR and LQ
factorizations with solves, determinants and reconstruction, sparse CSC
Cholesky/LDLᵀ/LU/QR factors, and `eigen`/`eigvals`/`svd`/`svdvals` are
available in the Julia-style API. The NumPy-style namespace adds `array`/`asarray`,
`matmul`/`dot`/`vdot`/`outer`, `norm`, `diag`/`trace`/`triu`/`tril`,
`reshape`/`ravel` and `numpy.linalg` (`solve`, `inv`, `det`, `slogdet`,
`cholesky`, `qr`, `lu`, `lq`, `ldlt`/`ldl`, `solve_triangular`,
`matrix_rank`, `lu_factor`/`lu_solve`, `cho_factor`/`cho_solve`, `eig`/`eigh`,
`eigvals`/`eigvalsh`, `svd`/`svdvals`, `cond`, `pinv`).

Sparse direct factorizations use the `SparseMatrixCSC` (`SparseCSC`) class or
`jabr.sparse(...)` with 0-based compressed sparse columns (`colptr`, strictly
ascending `rowval` per column, `values`); unsorted or duplicate row indices
throw, naming `jabr.canonicalizeCSC(...)` (which sorts and sums duplicates),
as do invalid indices and mismatched lengths. Pass `{ oneBased: true }` (or
`{ indexBase: 1 }`) to normalize Julia-style 1-based CSC input. `Uint32Array`
indices with the dtype's typed array are wrapped without copying; plain arrays
are converted once, and each factorization copies the arrays into WebAssembly
memory (or widens indices for the native backend), as described in the
[factorizations guide](../docs/typescript/factorizations.md):

```js
// A = [[4, 1, 0], [1, 3, 1], [0, 1, 2]]
const S = jabr.sparse(
  3, 3,
  [0, 2, 5, 7],
  [0, 1, 0, 1, 2, 1, 2],
  [4, 1, 1, 3, 1, 1, 2],
);
const F = jabr.sparseCholesky(S); // also sparseLDLT/sparseLU/sparseQR
console.log(F.solve([1, 2, 3]).toArray()); // repeated solves supported
console.log(F.solve([[1, 0], [0, 1], [1, 1]]).toArray()); // matrix RHS by columns
F.free(); // aliases: delete(), dispose(), Symbol.dispose (using)
```

`SparseCholeskyFactor` accepts `{ check: false }` to defer non-positive pivots
(the default throws `PosDefError`). Sparse Cholesky and LDLᵀ read only the
lower triangle (diagonal included); strictly-upper entries are ignored. NaN or
`Infinity` values throw `InvalidArgument`. All
four sparse factor classes, plus the
`SparseMatrixCSC`/`SparseCSC` input type, are exported from the package root;
factor handles are also released when the owning `Jabr` instance is closed.

See the [TypeScript docs](https://mohdibntarek.github.io/Jabr/typescript/index.html)
for guides, the API overview and how to use it from plain JavaScript.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](LICENSE)).

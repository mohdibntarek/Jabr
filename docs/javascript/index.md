# JavaScript quick start

The **jabr** package wraps Jabr for plain JavaScript with no build step. It
ships ESM and CommonJS bundles, TypeScript declarations, and the standalone
WASI WebAssembly module `jabr.wasm`. Two interchangeable backends are chosen
when loading:

| Backend | What it loads | Use it for |
|---|---|---|
| `frontend` | `jabr.wasm`, the standalone WASI-compiled Zig module | Browsers, web workers, Deno, Bun, Node.js, and any JavaScript runtime with WebAssembly SIMD. It has no host imports and works on any architecture. |
| `backend` | native `libjabr` (`libjabr.so`/`.dylib`/`.dll`) through the C ABI | Node.js backend code and runtimes that load the optional Koffi FFI package. It uses OS worker threads and typed-array zero-copy calls. |
| `auto` | native backend when available, otherwise the bundled WASI module | Default when no target is passed. |

## Install

```sh
# Any JavaScript package manager works:
npm install /path/to/Jabr
# pnpm add /path/to/Jabr
# yarn add /path/to/Jabr
# bun add /path/to/Jabr

# Or install a packed tarball:
npm pack
npm install ./jabr-0.1.0.tgz
```

## Load and run

ESM:

```js
import { loadJabr } from "jabr";

const jabr = await loadJabr({ target: "frontend" }); // or "backend" / "auto"

const A = jabr.rowMajor([[1, 2, 3], [4, 5, 6]]);   // 2×3
const B = jabr.rowMajor([[1, 0], [0, 1], [1, 1]]); // 3×2
console.log(A.mul(B).toArray());                  // [[4, 5], [10, 11]]

const F = jabr.cholesky(jabr.rowMajor([[4, 1], [1, 3]]));
console.log(F.L.toArray(), F.det());              // [[2, 0], [0.5, 1.658...]], 11

const np = jabr.numpy;
const N = np.array([[4, 1], [1, 3]]);
console.log(np.linalg.det(N), np.linalg.solve(N, [1, 2]).toArray());
```

CommonJS:

```js
const { loadJabr } = require("jabr");

(async () => {
  const jabr = await loadJabr({ target: "frontend" });
  console.log(jabr.rowMajor([[1, 2], [3, 4]]).mul(jabr.eye(2)).toArray());
})();
```

In bundler-based frontends, pass the WASM asset explicitly:

```js
import wasmUrl from "jabr/wasm?url";
import { loadJabr } from "jabr";

const jabr = await loadJabr({ target: "frontend", wasm: wasmUrl });
```

The backend loads the native library through Koffi. Installing the package
builds `libjabr` (when Koffi is installed) with the Zig release Jabr pins,
downloaded once into the user cache, and a backend load rebuilds it when it is
missing or stale. Disable that with
`autoBuild: false`, point to a library with `library`/`JABR_LIB`, or choose
scalar types with `types`/`JABR_TYPES`.

## API styles

Every loaded `Jabr` instance exposes both styles over the same kernels:

- **Julia `LinearAlgebra`-style:** `jabr.mul`, `mulInto`, `ldiv`, `rdiv`,
  factor objects, `jabr.BLAS`, views and the `jabr.LinearAlgebra` namespace
  (`jabr.dot` conjugates for complex values, `jabr.norm`, `jabr.det`, ...).
- **NumPy-style:** `jabr.numpy` (alias `jabr.np`) with `array`, `asarray`,
  `zeros`, `ones`, `eye`, `matmul`, `dot`, `vdot`, `outer`, `norm`,
  `linalg` factorizations/solves and 0-based pivots.

## Scalar types and availability

`f64`/`c64` are the default double/complex types; `f32`/`c32` are supported
when compiled into the loaded library or `jabr.wasm`. Requests for an
uncompiled type throw an error explaining how to rebuild with `types` /
`JABR_TYPES` (or `zig build lib -Dtypes=...` / `zig build wasi -Dtypes=...`).

## Errors and workspaces

Errors are instances of `JabrError` subclasses (`DimensionMismatch`,
`InvalidArgument`, `InvalidThreadCount`, `OutOfMemory`, `LinAlgError`,
`SingularError`, `PosDefError`). `Workspace` objects are explicit handles for
threaded BLAS-3 work and should be closed with `ws.close()`; a workspace serves
one call at a time.

## Learn the API

- [Matrices, views and vectors](matrices.md): constructors, layouts, views,
  typed-array interop, packed matrices and element types.
- [Operations](operations.md): `mul`/`ldiv`/`rdiv`, in-place updates, threads,
  workspaces and the Julia `LinearAlgebra` helpers.
- [NumPy-style API](numpy.md): arrays, `matmul`/`dot`, `numpy.linalg`, and
  Julia-vs-NumPy naming.
- [BLAS](blas.md) and [dense and sparse factorizations](factorizations.md): explicit BLAS
  levels 1–3, Cholesky, LDLᵀ, LU, QR and LQ factors, and eigen/SVD.
- [Full example](examples.md): one complete runnable program.
- [TypeScript quick start](../typescript/index.md): the same API with
  TypeScript declarations and types.

## License

Jabr and the `jabr` package are MIT-licensed (see
[LICENSE](../../typescript/LICENSE)).

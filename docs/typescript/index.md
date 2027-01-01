# TypeScript quick start

The **jabr** package wraps Jabr for TypeScript. Plain JavaScript projects use
the same package; see the [JavaScript quick start](../javascript/index.md).
One package provides one high-level API and two interchangeable backends,
chosen when the library is loaded:

| Backend | What it loads | Use it for |
|---|---|---|
| `frontend` | `jabr.wasm`, the standalone WASI-compiled Zig module | Browsers, web workers, Deno, Bun, Node.js, and any JavaScript runtime with WebAssembly SIMD. It has **no host imports** and works on **any CPU architecture**. |
| `backend` | native `libjabr` (`libjabr.so`/`.dylib`/`.dll`) through the C ABI | Node.js backend/server code (and any runtime that can load the optional Koffi FFI package). This is the **regular native Zig build** (`zig build lib`, not WASI): it links libc/pthreads, owns a real OS worker-thread pool, supports multiple threads through workspaces/`threads`/`BLAS.set_num_threads`, and passes typed arrays to native code without copying. |
| `auto` | native backend when a library is available, otherwise the bundled WASI module | Default when no target is passed. Browsers/workers always use the frontend. |

The package ships TypeScript declarations, ESM and CommonJS builds, and the
prebuilt WASI module, so it works from both TypeScript and plain JavaScript
projects without a TypeScript compiler or build step. Plain JavaScript can
use `import { loadJabr } from "jabr"` (ESM) or
`const { loadJabr } = require("jabr")` (CommonJS) exactly as shown
below.

## Install with any package manager

From the repository root (or from a packed tarball):

```sh
# Any JavaScript package manager works:
npm install /path/to/Jabr
# pnpm add /path/to/Jabr
# yarn add /path/to/Jabr
# bun add /path/to/Jabr

# Or pack a tarball once and install it anywhere:
npm pack
npm install ./jabr-0.1.0.tgz

# From the repository root itself:
npm install .
```

The package name is `jabr`. (The unscoped `jabr` name on the public npm
registry is currently held by an unrelated package; local path/tarball
installation works with this name, while registry publication would need a
scope or coordination.)

```js
// ESM (JavaScript or TypeScript)
import { loadJabr } from "jabr";

// CommonJS
const { loadJabr } = require("jabr");
```

The only runtime dependency is the optional `koffi` package for the native
backend on Node.js; frontend/WASI mode needs no native dependency at all.

Installing needs nothing beyond Node.js and its package manager. When Koffi is
installed, the package's `postinstall` step builds the native `libjabr` with
the Zig release Jabr pins (about 55 MB, or 100 MB on Windows; downloaded once into the user cache (or `JABR_CACHE_DIR`, a directory
only you can write to) and checked against its SHA-256 in `native/tools/zig-pins.txt`), so the
backend is ready on first use. Set `JABR_ZIG` to use your own Zig 0.17+,
`JABR_ZIG_DOWNLOAD=0` to use the `zig` on `PATH`, or `JABR_AUTO_BUILD=0` to
skip the build. Package managers that do not run dependency install scripts
by default (pnpm, Bun, Yarn Berry, or npm with `allowScripts`) need the `jabr`
package's scripts allowed (for example `pnpm approve-builds`); otherwise the
first backend load builds the library instead. When Koffi is installed, a
build that cannot run (offline, or `JABR_ZIG_DOWNLOAD=0` without a `zig` on
`PATH`) fails the install; set `JABR_AUTO_BUILD=0` to install for WASI only.
The prebuilt `jabr.wasm` targets `wasm32-wasi` with SIMD, links no libc and
has no imports, so the same module runs in browsers, workers and server
runtimes on x86-64, arm64, wasm and any other architecture.

## Choose frontend or backend when loading

`loadJabr(options)` is async and returns a `Jabr` instance. Select the
backend explicitly with `target: "frontend"` or `target: "backend"`:

```js
import { loadJabr } from "jabr";

// WASI WebAssembly: runs anywhere WebAssembly runs, including browsers.
const web = await loadJabr({ target: "frontend" });

// Native C ABI via libjabr: Node.js/backend code.
const native = await loadJabr({
  target: "backend",
  // library: "/path/to/libjabr.so", // or set JABR_LIB
});
```

`target: "auto"` (the default) uses the WASI module in browsers/workers and
tries the native library in server runtimes, falling back to WASI only when
no library exists and none can be built (no Jabr `native/` tree is found, or
there is no Zig: `JABR_ZIG_DOWNLOAD=0` and no `zig` on `PATH`) or Koffi is not
installed (a `NativeUnavailable` error). A native library that is found but reports a
different C ABI version raises a `JabrError` instead of falling back, as does
any other error, such as an invalid `JABR_*` setting, a library that fails to
load, a failed build, or a failed download of the pinned Zig (for example
offline; load with `target: "frontend"` to use WASI there). `mode` is
accepted as an alias for `target`.

### Backend: native C ABI (not WASI), multithreaded

The two backends are two builds of the same Zig library:

- `frontend` loads `jabr.wasm`, compiled with target `wasm32-wasi` and
  `single_threaded = true`. It has no host imports; `threads > 1` is accepted
  up to workspace `max_threads` but executes single-threaded.
- `backend` loads the regular host `libjabr` shared library built by
  `zig build lib` (native Linux/macOS/Windows target, libc/pthreads, **not**
  `single_threaded`). Its BLAS-3 and factorization workspaces spawn a real OS
  worker pool; request threads with `{ threads: n }`,
  `jabr.BLAS.set_num_threads(n)`, or `new jabr.Workspace(dtype, maxThreads)`.
  `jabr.isNative` is true and `jabr.libraryPath` reports the loaded library;
  on the WASI frontend `jabr.isWasi` is true and `libraryPath` is undefined.

One package carries both backends so the same `loadJabr({ target })` call
selects either; there is no separate frontend/backend package to install.

Backend mode searches for `libjabr` in this order:

1. `options.library`
2. the `JABR_LIB` environment variable
3. `native/zig-out/lib/` of the package's own `native/` (next to
   `typescript/dist`; never the working directory or other parent
   directories, where anyone could plant a `native/` tree) or of
   `JABR_NATIVE_DIR`, and `JABR_LIB_DIR`
4. the system loader paths

If the library is missing or older than its sources, `loadJabr` runs
`zig build lib` automatically in the repository's `native/` directory (with the
pinned Zig, downloaded on first use), just like Julia's `compile_zig`
preference. The build targets the host architecture
automatically, so the same command works on x86-64, arm64, macOS, Linux and
Windows. Disable this with `autoBuild: false`, choose a Zig binary with
`zig`/`JABR_ZIG`, and choose scalar types with

```js
const native = await loadJabr({
  target: "backend",
  types: "all", // passed as -Dtypes=all (default: all; JABR_TYPES can restrict)
});
```

The checked-in `typescript/jabr.wasm` and native build artifacts are rebuilt
with the repository's build script:

```sh
npm install              # installs dev tools and optional koffi
npm run build            # zig build wasi + zig build lib + TS bundles (pinned Zig, downloaded once)
npm run build:js         # only regenerate dist/ declarations and ESM/CJS bundles
npm run build:wasm       # zig build wasi (default -Dtypes=all; copy to typescript/jabr.wasm)
npm run build:zig -- --types=f32,f64   # rebuild WASM and native lib for selected types
JABR_TYPES=f32,f64 npm run build       # same, via environment
```

`npm run build` uses the pinned Zig (downloaded once, like the install step);
a failed download fails the build. Only with `JABR_ZIG_DOWNLOAD=0` and no Zig
0.17+ on `PATH` does it keep the checked-in WASI module and rebuild just the
JavaScript/TypeScript output. `JABR_ZIG` selects a Zig executable by path. TypeScript/JavaScript sources are formatted with Prettier
(`npm run format`, checked in CI by `npm run format:check`). The WASI build uses Zig's `wasm32-wasi` target with
`single_threaded = true`; the native build uses `zig build lib` and produces
`libjabr.so`/`libjabr.dylib`/`libjabr.dll` for the host.

The package also installs a `jabr-build` command (also
`npm run jabr-build -- ...`) for rebuilding the Zig artifacts without the
JS/TS build dependencies:

```sh
jabr-build --types all            # rebuild WASI module + native libjabr
jabr-build --wasi-only            # only typescript/jabr.wasm
jabr-build --lib-only             # only native/zig-out/lib/libjabr.*
jabr-build --types f64 --force    # libjabr with exactly f64
```

Without `--force`, the native library also keeps the types its existing build
recorded, so a narrower `--types` never drops types other bindings sharing
`native/zig-out` rely on.

Every native build (automatic, `jabr-build`, `npm run build`) holds the lock
file `native/zig-out/.jabr-build.lock`, which all Jabr bindings share, so
concurrent builds from any language run one at a time (a waiting process
prints `jabr: waiting for another build in ...`). Worker threads in one
process also take `.jabr-build-threads.lock` there. Node has no file-lock
API, so building the native library needs Koffi, as the native backend does.

Environment variables mirror the Julia and Python workflows:

- `JABR_TYPES` — comma-separated scalar tags or `all` (build default: `all`;
  every scalar type exported by the Zig C ABI)
- `JABR_ZIG` — Zig executable (default: the pinned Zig, downloaded once; `zig` on `PATH` with `JABR_ZIG_DOWNLOAD=0`)
- `JABR_LIB` — explicit prebuilt shared library path
- `JABR_AUTO_BUILD=0` — disable automatic backend building at load time
- `JABR_REBUILD=1` — force a rebuild on load from a source checkout
- `JABR_NATIVE_DIR` — override the repository's `native/` directory
- `JABR_LIB_DIR` — extra directory searched for `libjabr`

`zig build lib` records the compiled scalar types in
`native/zig-out/lib/libjabr.types`; `jabr.hasTypes` / `jabr.hasType(tag)` report
what the loaded library exports.

## Install WASM for a bundler-based frontend

In browser builds with Vite, Webpack, Rollup, Parcel or Bun, pass the WASM
asset explicitly (bundlers copy it next to the JS chunk):

```js
import wasmUrl from "jabr/wasm?url"; // Vite; use your bundler's asset URL
import { loadJabr } from "jabr";

const jabr = await loadJabr({ target: "frontend", wasm: wasmUrl });
```

`wasm` accepts a URL or path string, `URL`, `Response`, `ArrayBuffer`,
`Uint8Array` or a precompiled `WebAssembly.Module`; `instance` accepts an
already-instantiated `WebAssembly.Instance`. In plain Node.js, Deno and Bun
the bundled `jabr.wasm` is located automatically, and in browsers served over
HTTP the default fetch resolves relative to the module URL.

## First program

```js
import { loadJabr } from "jabr";

const jabr = await loadJabr({ target: "frontend" });

const A = jabr.rowMajor([
  [1, 2, 3],
  [4, 5, 6],
]); // 2×3, f64 by default
const B = jabr.rowMajor([
  [1, 0],
  [0, 1],
  [1, 1],
]); // 3×2

const C = A.mul(B); // or jabr.mul(A, B)
console.log(C.toArray()); // [[4, 5], [10, 11]]

// Dense Cholesky factorization and solve.
const M = jabr.rowMajor([
  [4, 1],
  [1, 3],
]);
const F = jabr.cholesky(M);
console.log(F.L.toArray(), F.det()); // [[2, 0], [0.5, 1.658...]], 11
console.log(F.solve(jabr.vector([1, 2])).toArray());
```

JavaScript arrays, typed arrays and nested arrays are accepted as inputs, and
`toArray()` / `get()` / `set()` keep the API natural from plain JavaScript.
See the [full example](examples.md) for a complete runnable program.

## Scalar types and availability

The JS/TS wrapper exposes `f32`, `f64`, `c32` and `c64`. By default the
package build compiles all Zig C ABI scalar types (`-Dtypes=all`, matching the
Python wrapper), and the bundled `jabr.wasm` includes `f32`, `f64`, `c32` and
`c64` so complex kernels are available out of the box; set `JABR_TYPES` or
`--types` (e.g. `f32,f64,c32,c64` or `f32,f64`) to restrict a rebuild. Check
at runtime:

```js
console.log(jabr.hasTypes); // e.g. ["f32", "f64"]
if (jabr.hasType("c64")) {
  const H = jabr.rowMajor(
    [
      [{ re: 2, im: 0 }, { re: 1, im: 1 }],
      [{ re: 1, im: -1 }, { re: 3, im: 0 }],
    ],
    { dtype: "c64" },
  );
}
```

Complex values are `{ re, im }` objects (or `[re, im]` pairs); matrices store
complex data interleaved in a `Float32Array`/`Float64Array`. Requests for an
uncompiled type throw an error explaining how to rebuild.

## Next steps

1. [Matrices, views and vectors](matrices.md): constructors, layouts, padded
   buffers, lazy views, packed storage and typed-array interop.
2. [Operations](operations.md): `mul`/`ldiv`/`rdiv`, structured dispatch,
   in-place updates, threads and workspaces.
3. [BLAS](blas.md): the `Jabr.BLAS` namespace and the explicit BLAS-3 sugar.
4. [NumPy-style API](numpy.md): arrays, `matmul`/`dot`, `numpy.linalg`, and
   Julia vs NumPy differences.
5. [Dense and sparse factorizations](factorizations.md): Cholesky, LDLᵀ, LU, QR and LQ,
   eigen and SVD.
6. [Full example](examples.md): one complete runnable program.

## License

This wrapper and Jabr are MIT-licensed (see [LICENSE](../../typescript/LICENSE)).

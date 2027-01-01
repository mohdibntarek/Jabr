# WebAssembly quick start

Jabr's **WebAssembly** frontend is the standalone, import-free
`wasm32-wasi` build of `libjabr`, shipped as `jabr.wasm`. It targets
WebAssembly with SIMD enabled, links no libc and imports nothing from the
host, so the same module runs in browsers, web workers, Node.js, Deno, Bun
and other WebAssembly runtimes on any CPU architecture.

It is single-threaded by design: matrix kernels execute on one thread, while
the public API stays the same as the native backend. It is bundled and loaded
by the [JS/TS wrapper](https://github.com/mohdibntarek/Jabr/blob/main/typescript/README.md);
see the [JS/TS page](../typescript/index.md) for the full API. For OS-backed
worker threads and native code, use the TypeScript/JavaScript `backend` target
described in the [TypeScript quick start](../typescript/index.md).

## Build `jabr.wasm`

Building from source requires **Zig 0.17+**:

```sh
cd native
zig build wasi -Dtypes=all
# Output: zig-out/lib/jabr.wasm
```

`-Dtypes=` selects the scalar types to include, for example
`-Dtypes=f32,f64,c32,c64` or `all`. The checked-in
`typescript/jabr.wasm` is the same module bundled by the `jabr` npm package;
rebuild it with:

```sh
npm run build:wasm
```

The module exports the C ABI functions plus `jabr_wasm_alloc` and
`jabr_wasm_free` for allocating matrix and vector buffers in its linear
memory.

## Load it

The `jabr` package loads the module through the `frontend` target:

```sh
npm install /path/to/Jabr
```

```js
import { loadJabr } from "jabr";

const jabr = await loadJabr({ target: "frontend" });

const A = jabr.rowMajor([[1, 2, 3], [4, 5, 6]]);
const B = jabr.rowMajor([[1, 0], [0, 1], [1, 1]]);
console.log(A.mul(B).toArray()); // [[4, 5], [10, 11]]
```

When you already have the module bytes or URL, pass them directly to avoid
the default relative fetch:

```js
const jabr = await loadJabr({ target: "frontend", wasm: wasmUrl });
```

In bundler-based frontends such as Vite, import the asset URL explicitly:

```js
import wasmUrl from "jabr/wasm?url";
import { loadJabr } from "jabr";

const jabr = await loadJabr({ target: "frontend", wasm: wasmUrl });
```

## API

The WebAssembly and native backends expose the same JavaScript API:

- Julia `LinearAlgebra`-style methods and factor objects: `mul`, `ldiv`,
  `rdiv`, `cholesky`, `lu`, `qr`, `lq`, `ldlt`, `solve`, `inv`, `det`,
  `jabr.BLAS`.
- NumPy-style API: `jabr.numpy` / `jabr.np`, including `array`, `matmul`,
  `dot`, `norm`, and `numpy.linalg` factorizations.
- Array, typed-array, nested-array, view and packed-matrix support.

Detailed pages:

- [Matrices and views](matrices.md): arrays, views, packed matrices and
  element types.
- [Operations](operations.md): products, solves, views, structured dispatch,
  workspaces and threads.
- [Dense and sparse factorizations](factorizations.md): Cholesky, LDLT, LU, QR, LQ, eigen and SVD
  factors, solves and determinants.
- [BLAS](blas.md): explicit levels 1–3 on the WASM kernels.
- [NumPy-style API](numpy.md): array helpers and `numpy.linalg`.
- [Full example](examples.md): one complete runnable program.

See also the [JavaScript quick start](../javascript/index.md), the
[JS/TS page](../typescript/index.md), and the
[JS/TS wrapper README](https://github.com/mohdibntarek/Jabr/blob/main/typescript/README.md)
for the shared API, dtype rules, factor objects and BLAS calls.

## Threading and types

The WASI module is compiled with `single_threaded = true`: requesting
`threads > 1` up to a workspace's `max_threads` is accepted for API
compatibility but executes on one thread. Scalar types are fixed at build
time; calling a kernel for an uncompiled type throws an error explaining how
to rebuild the module.

## License

Jabr and `jabr.wasm` are MIT-licensed (see [LICENSE](../../LICENSE)).

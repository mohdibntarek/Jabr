# Full WebAssembly example

This page documents the WebAssembly frontend (`loadJabr({ target: "frontend" })`). The API is identical to the JavaScript wrapper; see the [WebAssembly quick start](index.md) for building and loading `jabr.wasm`.


The complete runnable example is `typescript/examples/usage.mjs`. It runs on
the frontend WASI module by default and uses the native backend when
`JABR_TARGET=backend` is set. From the repository root, after installing
dependencies and building:

```sh
npm install
npm run build
node typescript/examples/usage.mjs
JABR_TARGET=backend node typescript/examples/usage.mjs
```

```js
// Jabr usage example (WebAssembly frontend).
// From the repository root (after `npm install` and `npm run build`):
//   node typescript/examples/usage.mjs
// Set JABR_TARGET=backend to run the same program on the native C ABI.
import { loadJabr } from "jabr";

const target = process.env.JABR_TARGET ?? "frontend";
const jabr = await loadJabr({ target });
console.log(
  `Running on the ${jabr.target} (${jabr.target === "frontend" ? "WASI WebAssembly" : "native C ABI"}) backend (ABI v${jabr.version}, types: ${jabr.hasTypes.join(", ")})`,
);

// Row- or column-major matrices built from nested arrays, typed arrays, or
// zero-copy flat buffers. Layouts can be mixed in any operation.
const A = jabr.rowMajor([
  [1, 2, 3],
  [4, 5, 6],
]); // 2x3
const B = jabr.rowMajor([
  [1, 0],
  [0, 1],
  [1, 1],
]); // 3x2
const C = jabr.mul(A, B);
console.log("A * B =", C.toArray());

// Views are lazy and zero-copy.
const G = A.mul(A.transpose());
console.log("A * A^T =", G.toArray());

// In-place BLAS-3: C = 2 * A * B + C.
jabr.mulInto(C, A, B, 2, 1);
console.log("2 A B + C =", C.toArray());

// Triangular solves use the stored triangle directly.
const L = jabr.lower(
  jabr.rowMajor([
    [2, 0, 0],
    [1, 1, 0],
    [0, 3, 4],
  ]),
);
const X = jabr.ldiv(
  L,
  jabr.rowMajor([
    [1, 0],
    [0, 1],
    [1, 1],
  ]),
);
console.log("L \\ B =", X.toArray());

// Dense factorizations: Cholesky, LDL^T, LU, QR and LQ; eigen and SVD below.
const M = jabr.rowMajor([
  [4, 1],
  [1, 3],
]);
const b = jabr.vector([1, 2]);
const F = jabr.cholesky(M);
console.log("cholesky L =", F.L.toArray(), "det =", F.det());
console.log("M \\ b =", F.solve(b).toArray());
const Flu = jabr.lu(M);
console.log("LU reconstruct =", Flu.reconstruct().toArray());
const Fqr = jabr.qr(
  jabr.rowMajor([
    [1, 2, 3],
    [4, 5, 6],
  ]),
);
console.log("QR reconstruct =", Fqr.reconstruct().toArray());

// Eigenvalues and singular values.
const Fe = jabr.eigen(jabr.symmetric(M));
console.log("eigvals =", Fe.values, "eigen reconstruct =", Fe.reconstruct().toArray());
const Fs = jabr.svd(
  jabr.rowMajor([
    [3, 0],
    [4, 5],
  ]),
);
console.log("singular values =", Fs.S, "SVD reconstruct =", Fs.reconstruct().toArray());

// Jabr.BLAS mirrors BLAS levels 1-3.
const x = [1, 2, 3];
const y = [1, 1, 1];
console.log("dot =", jabr.BLAS.dot(x, y), "nrm2 =", jabr.BLAS.nrm2([3, 4]));
console.log("gemv =", jabr.BLAS.gemv("N", 1, A, [1, 1, 1]).toArray());

// Packed symmetric rank update (SPR): P += x x^T.
const P = jabr.packedSymmetric(
  [
    [4, 1],
    [1, 3],
  ],
  { uplo: "L" },
);
jabr.rankUpdate(P, [1, 2]);
console.log("packed P =", P.toArray());

// NumPy-style API: array creation, matmul/dot, and numpy.linalg.
const np = jabr.numpy;
const N = np.array([
  [1, 2, 3],
  [4, 5, 6],
]);
const M2 = np.array([
  [1, 0],
  [0, 1],
  [1, 1],
]);
console.log("np.matmul =", np.matmul(N, M2).toArray());
console.log("np.linalg.norm =", np.linalg.norm(N), "det =", np.linalg.det(M));
const [Qn, Rn] = np.linalg.qr(N);
console.log("np.linalg.qr reconstruct =", np.matmul(Qn, Rn).toArray());
console.log("np.linalg.solve =", np.linalg.solve(M, np.array([1, 2])).toArray());

// Julia LinearAlgebra-style namespace and helpers.
console.log("LinearAlgebra.norm =", jabr.LinearAlgebra.norm(M), "tr =", jabr.tr(M));
console.log("LinearAlgebra.inv =", jabr.inv(M).toArray());
```

# Matrices, views and vectors

## Dense matrices

Create row- or column-major dense matrices through the loaded `jabr`
instance so they are attached to its kernels:

```js
const R = jabr.rowMajor([[1, 2, 3], [4, 5, 6]]); // 2×3 row-major
const C = jabr.colMajor([[1, 2, 3], [4, 5, 6]]); // 2×3 column-major
```

The `RowMajorMatrix` and `ColMajorMatrix` classes are also exported; the
factories accept the same inputs and attach the matrix to the instance.
Matrices are 0-based: `A.get(i, j)` / `A.set(i, j, value)` use JavaScript
indexing. `shape`, `rows`, `cols`, `dtype`, `layout` (`0` row / `1` column),
`ld` and `storage()` are available.

### Constructors and flat buffers

```js
// Allocate a zero-filled matrix.
const Z = jabr.zeros(3, 4, { dtype: "f64", layout: "row" });
const I = jabr.eye(3);
const O = jabr.ones(2, 2);

// Wrap a typed array without copying. A padded leading dimension (`ld`) is
// supported; the buffer must contain (rows-1)*ld + cols elements for row-major
// or (cols-1)*ld + rows for column-major.
const buf = new Float64Array([
  1, 2, 3, 0, // row 1, padding at index 3
  4, 5, 6,    // row 2
]);
const P = jabr.rowMajor(buf, 2, 3, { ld: 4 });
P.storage().buffer === buf.buffer; // true (no copy)
P.get(1, 0); // 4

// Column-major 2×3 matrix with ld = 3.
const cbuf = new Float64Array([1, 4, 0, 2, 5, 0, 3, 6]);
const CP = jabr.colMajor(cbuf, 2, 3, { ld: 3 });

// Pass { copy: true } to copy a flat typed array instead of wrapping it.
const copy = jabr.rowMajor(buf, 2, 3, { ld: 4, copy: true });
```

Nested arrays are copied into tightly packed storage; typed arrays are
wrapped zero-copy unless `copy: true` (or a dtype conversion is required).
`jabr.matrix(source, { layout: "col", dtype: "f32" })` is a shorthand that
accepts nested arrays, typed arrays, or `{ data, rows, cols, ld }` objects.
`storage()` returns a view of the stored span including padding slots;
`toArray()` returns nested JavaScript arrays; `toTypedArray()` returns a
tightly packed row-major copy; `copy()` returns a fresh dense matrix in the
same layout.

### Element types

| `dtype` | JS storage | Components per element |
|---|---|---|
| `f32` | `Float32Array` | 1 |
| `f64` | `Float64Array` (default) | 1 |
| `c32` | `Float32Array`, `[re, im]` interleaved | 2 |
| `c64` | `Float64Array`, `[re, im]` interleaved | 2 |

For complex matrices, `get()` returns `{ re, im }`; `set()` accepts a
`{ re, im }` object, a `[re, im]` pair, or a real number. Complex kernels are
included in the default build (`-Dtypes=all`, matching the Python wrapper);
`JABR_TYPES` can restrict the build, and `jabr.hasType(tag)` checks what the
loaded WASM/native library exports. Mixed element types in an operation
promote `f32` + `f64` to `f64` and real + complex to `c32`/`c64`.

## NumPy-style arrays

The instance exposes a NumPy-style namespace at `jabr.numpy` (alias
`jabr.np`) and common creation helpers directly on the instance
(`jabr.array`, `jabr.asarray`). A 2-D array is a `JabrMatrix` (exported as
the type/runtime alias `ndarray`), and a 1-D array is a `JabrVector`; both
carry `shape`, `ndim`, `size`, `dtype`, `tolist()`/`toArray()`,
`astype(dtype)`, `copy()` and `storage()`.

```js
const np = jabr.numpy;
const A = np.array([[1, 2], [3, 4]]);      // copies (NumPy array semantics)
const B = np.asarray(A);                   // shares memory
const C = np.asarray(new Float64Array([1, 2, 3])); // zero-copy 1-D f64
A.T.toArray();                             // transpose view
A.H.toArray();                             // conjugate transpose view
np.asarray(A, { dtype: "f32" }).dtype;     // "f32"
const v = np.array([1, 2]);                // 1-D JabrVector
v.dot(A);                                  // NumPy matmul; A.dot(v) also works
np.transpose(A).toArray();                 // [[1, 3], [2, 4]]
np.conj(A).toArray();                      // elementwise conjugate copy
np.reshape(np.arange(4), 2, 2).toArray();  // [[0, 1], [2, 3]]
np.ravel(A).toArray();                     // [1, 2, 3, 4]
```

`np.array(obj, { dtype, copy, order })` and
`np.asarray(obj, { dtype, copy, order })` accept nested arrays, typed
arrays, `JabrMatrix`/`JabrVector` and matrix views. `order: "F"`/`"col"`
constructs column-major storage; `order: "C"`/`"row"` is the default for
nested arrays. `ndarray` methods `T`, `H`, `dot`, `matmul`, `tolist`,
`astype`, `ravel`, `flatten` and `conjugate` are available on every dense
matrix view and vector as well.


## Lazy views

Views share the underlying buffer and never copy:

```js
const A = jabr.rowMajor([[1, 2], [3, 4]]);

A.transpose().toArray(); // [[1, 3], [2, 4]]
A.adjoint().toArray();   // conjugate transpose (same for real)
A.conj().toArray();      // elementwise conjugate
jabr.lower(A).toArray(); // [[1, 0], [3, 4]]
jabr.upper(A).toArray(); // [[1, 2], [0, 4]]
jabr.unitlower(A);       // unit diagonal implied
jabr.unitupper(A);

const S = jabr.symmetric(A, "U");  // read only A's upper triangle
const H = jabr.hermitian(A, "L");  // Hermitian view, real diagonal
```

`transpose()`, `adjoint()` and `conj()` compose lazily and are passed as C ABI
flags where possible. `lower()`/`upper()` and their `unit` forms produce
triangular views usable by products, solves and `trmm`/`trsm`. `symmetric()`
and `hermitian()` take `"U"`/`"L"` (or a boolean, default upper) and read only
the selected triangle; the other triangle is mirrored (conjugated for
Hermitian views). Views support `get`, `set`, `toArray`, `copy` (materializes
a dense matrix), and all operations accept them wherever a matrix is
accepted.

## Vectors

```js
const x = jabr.vector([1, 2, 3]);            // f64
const f = jabr.vector(new Float32Array(4), { dtype: "f32" });
x.get(1);            // 2
x.set(1, 5);
x.toArray();         // [1, 5, 3]
x.length;            // 3
```

Vectors work with `A.mul(x)`, `A.ldiv(x)`, `A.rdiv(x)`, `jabr.mul(A, x)`,
factor `.solve(x)` and BLAS level-1/2 methods. A plain JavaScript array or
typed array of numbers is accepted as a vector in those places too. Vectors
store a contiguous typed array with `dtype` and support complex `{ re, im }`
entries.

## Packed matrices

Packed matrices store one triangle of an `n × n` matrix in `n(n+1)/2`
column-packed BLAS order:

```js
import { packedLength } from "jabr";

const P = jabr.packedSymmetric([[4, 1], [1, 3]], { uplo: "L" });
const H = jabr.packedHermitian([[2, { re: 1, im: 1 }], [{ re: 1, im: -1 }, 3]], {
  dtype: "c64",
  uplo: "U",
});
const T = jabr.packedTriangular([[1, 2], [0, 3]], { uplo: "U" });
const U = jabr.packedTriangular([[1, 2], [0, 3]], { uplo: "U", unit: true });

packedLength(2);          // 3
P.storage().length;       // 3
P.toArray();              // [[4, 1], [1, 3]]
P.get(1, 0);              // mirrored from the stored triangle
```

The constructors accept nested arrays, a flat typed array with `n`, or an
existing packed matrix. `PackedSymmetric`, `PackedHermitian` and
`PackedTriangular` are exported classes; the instance factories are
`jabr.packedSymmetric`, `jabr.packedHermitian` and `jabr.packedTriangular`.
Reading outside the stored triangle mirrors (and conjugates for Hermitian);
writing outside it throws. `toMatrix()` materializes a dense column-major
matrix (`copy()` does the same for operations).

`jabr.rankUpdate(P, x, alpha)` updates the stored triangle in place with a
rank-1 update `P += alpha x xᵀ` (or `x xᴴ` for Hermitian) using BLAS
SPR/HPR; `P.mul(B)` and `A.mul(P)` multiply by a dense matrix or vector. Pass a second vector `rankUpdate(P, x, y, alpha)` for the rank-2
update SPR2/HPR2, or use `{ alpha }` as the options argument. `P` must be
packed symmetric or Hermitian (a `PackedTriangular` throws), a Hermitian
rank-1 update needs a real `alpha`, and a `JabrVector`/typed array of a wider
dtype than `P` (f64 into f32, complex into real) throws instead of being
narrowed; plain arrays adopt `P`'s dtype:

```js
jabr.rankUpdate(P, [1, 2]);              // P += x x^T
jabr.rankUpdate(P, [1, 2], [2, 1], 0.5); // P += 0.5 (x y^T + y x^T)
jabr.rankUpdate(P, [1, 2], { alpha: 1 });
```

Packed matrices can be passed to `mul`, `ldiv`, `rdiv` and BLAS functions;
where a packed kernel is not available they materialize the dense matrix.

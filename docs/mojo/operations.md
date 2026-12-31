# Operations and BLAS (Mojo)

## Workspace

`Workspace` owns a libjabr workspace and releases it in `__deinit__`:
`Workspace(max_threads=1)` creates one with a thread limit; `max_threads()`
reports it. A workspace is single-caller: use one per thread for concurrent
work.

```mojo
from jabr import Workspace, array

var ws = Workspace(2)
var a = array([[1.0, 2.0], [3.0, 4.0]])
var b = array([[1.0, 0.0], [0.0, 1.0]])
print(ws.mul(a, b))
print(ws.max_threads())
```

## LinearAlgebra-style helpers

`Workspace` provides `mul` (matrix-matrix), `solve`, `solve_vec`, `inv`,
`det`, `cholesky`, `lu`, `qr`, `ldlt`, `lq`, `eigen_sym`, `eigvals_sym`,
`eigen`, `eigvals`, `svd`, `svdvals`, `solve_triangular` and
`solve_triangular_vec`. The module `jabr_numpy` provides free-function
equivalents (see [NumPy-style API](numpy.md)).

## BLAS routines

- **Level 3:** `gemm`/`mul`, `trmm`, `trsm` (and workspace helpers for the
  same kernels).
- **Level 2:** `gemv`.
- **Level 1:** `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`,
  `scal`, `rotg`.

```mojo
var x = List[Float64]([1.0, 2.0, 3.0])
var y = List[Float64]([4.0, 5.0, 6.0])
var ws = Workspace(1)
print(ws.dot(x, y), ws.nrm2(x), ws.iamax(List[Float64]([1.0, -5.0, 3.0])))
var yy = ws.axpy(2.0, x, y)
var scaled = ws.scal(2.0, x)
var rot = ws.rotg(3.0, 4.0)
```

## Errors

Dimension mismatches, invalid arguments and native failures raise Mojo
`Error`. `mojo/run.py` handles library discovery/building and linker flags;
set `JABR_LIB` to point at a prebuilt shared library.

Next: [Dense factorizations](factorizations.md).

Next: [Factorizations](factorizations.md).

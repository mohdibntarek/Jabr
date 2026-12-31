# NumPy-style API (Mojo)

Module `jabr_numpy` provides NumPy-style free functions over the same
libjabr kernels. All pivots and permutations are **0-based**.

## Creation

```mojo
from jabr_numpy import zeros, ones, eye, array, array_flat, matmul

var z = zeros(2, 3)
var o = ones(2, 2)
var id = eye(3)
var a = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
var b = array_flat(List[Float64]([1.0, 0.0, 0.0, 1.0, 1.0, 1.0]), 3, 2)
print(matmul(a, b))
```

## Products and reductions

- `matmul(a, b)`, `matmul_vec(a, x)`
- `dot_mat(a, b)`, `dot(x, y)`, `vdot(x, y)`
- `outer(x, y)`, `norm(x)`, `norm_mat(a)`, `trace(a)`

## Linear algebra

- `solve`, `solve_vec`, `inv`, `det`, `slogdet` (returns `(sign, logabsdet)`)
- `cholesky`, `qr`, `qr_pivoted`, `lu`, `lq`, `ldlt`
- `solve_triangular`, `solve_triangular_vec`
- `eig(a)` returns an `EigenFactor`; `eigvals(a)` returns `(re, im)` lists
- `eigh(a)` returns `(w, v)` with ascending `w`; `eigvalsh(a)` returns `w`.
  Both read the **lower** triangle by default like NumPy (`UPLO="L"`); pass
  `False` to read the upper triangle
- `svd(a)` returns `(u, s, vh)` with square `u`/`vh` (`full_matrices=True`);
  `svd(a, False)` is the thin SVD. `svdvals(a)` returns the descending `s`
- `cond(a)` (2-norm, `+inf` when the smallest singular value is exactly zero), `matrix_rank(a, tol=-1.0)`
  (a negative `tol` selects `s[0]*max(m, n)*eps`) and `pinv(a, rcond=-1.0)`
  (a negative `rcond` selects NumPy's default `1e-15`)

```mojo
from jabr_numpy import *
from jabr import array

var spd = array([[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]])
var x = solve_vec(spd, List[Float64]([1.0, 2.0, 3.0]))
print(x, det(spd), trace(spd))
var slog = slogdet(spd)
print(slog[0], slog[1])
var q, r = qr(spd)
var p, l, u = lu(spd)
var ld = ldlt(spd)
print(ld.success())
var wv = eigh(spd)
print(wv[0], svdvals(spd), cond(spd), matrix_rank(spd))
var usv = svd(spd)
print(usv[1], pinv(spd))
```

The high-level Mojo API uses `Float64`; other scalar types are available
through the C ABI in `native/include/jabr.h`. Invalid dimensions or native
failures raise Mojo `Error`.

Next: [Full example](examples.md).

Next: [Examples](examples.md).

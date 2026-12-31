# NumPy-style API (C# / .NET)

The static `Jabr.NumPy` class provides NumPy-style functions over the same
libjabr kernels. Pivots and permutations are **0-based**.

## Creation

```csharp
using Jabr;

var z = NumPy.Zeros(2, 3);
var o = NumPy.Ones(2, 2);
var id = NumPy.Eye(3);
var a = NumPy.Array(new[] { new[] { 1.0, 2.0, 3.0 }, new[] { 4.0, 5.0, 6.0 } });
var b = NumPy.Array(new[] { new[] { 1.0, 0.0 }, new[] { 0.0, 1.0 }, new[] { 1.0, 1.0 } });
```

## Products and reductions

`NumPy.Matmul(a, b)` (matrix-matrix or matrix-vector), `Dot`, `Vdot`, `Outer`,
`Norm` (vector or matrix) and `Trace`.

```csharp
var c = NumPy.Matmul(a, b);
var x = NumPy.Matmul(a, new[] { 1.0, 2.0, 3.0 });
Console.WriteLine($"C11={c[1, 1]}, x={string.Join(", ", x)}");
```

## Linear algebra and factorizations

- `Solve`, `Inv`, `Det`, `Slogdet` (returns `[sign, logabsdet]`).
- `Cholesky`, `Qr` (returns `(Q, R)`), `QrPivoted` (returns `(Q, R, P)`),
  `Lu` (returns `(P, L, U)`), `Lq`, `Ldlt`, `SolveTriangular`.
- `Eig` returns `(Complex[] W, Complex[,] V)`, and `Eigvals` returns the
  complex eigenvalues.
- `Eigh(a, lower: true)` returns `(double[] W, Matrix V)` with ascending `W`.
  It reads the lower triangle by default, like NumPy's `UPLO="L"`. `Eigvalsh`
  returns `W` only.
- `Svd(a, fullMatrices: true)` returns `(Matrix U, double[] S, Matrix Vh)`
  with descending `S`, and `Svdvals` returns `S` only.
- `Cond(a)` is the 2-norm condition number. `MatrixRank(a, tol: -1)` uses the
  default tolerance `S[0] * max(m, n) * eps` when `tol` is negative.
  `Pinv(a, rcond: -1)` is the pseudo-inverse via the thin SVD (a negative
  `rcond` selects NumPy's default `1e-15`).

```csharp
var spd = NumPy.Array(new[] {
    new[] { 4.0, 1.0, 0.0 },
    new[] { 1.0, 4.0, 1.0 },
    new[] { 0.0, 1.0, 4.0 }
});
var (q, r) = NumPy.Qr(spd);
var (p, l, u) = NumPy.Lu(spd);
var ldlt = NumPy.Ldlt(spd);
var slog = NumPy.Slogdet(spd);
Console.WriteLine($"qr=({q.Rows}x{q.Cols}), ldlt={ldlt.Success}, logabs={slog[1]:F6}");
var (w, v) = NumPy.Eigh(spd);
var (uu, s, vh) = NumPy.Svd(spd, fullMatrices: false);
Console.WriteLine($"w0={w[0]:F6}, cond={NumPy.Cond(spd):F6}, rank={NumPy.MatrixRank(spd)}");
```

## Library information

`JabrInfo` exposes `Load()`, `Version`, `LibraryPath`, `HasType(tag)`,
`AvailableTags()`, `ScalarSize(tag)` and `ScalarAlign(tag)`. The high-level
API is double precision; other scalar types are available through the C ABI.

Next: [Full example](examples.md).

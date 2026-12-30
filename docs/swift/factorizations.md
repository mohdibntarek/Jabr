# Dense factorizations (Swift)

Workspace constructors return the factor structs:

- `CholeskyFactor`: `L()`, `U()`, `factors()`, `solve(Matrix)` /
  `solve([Double])`, `reconstruct()`, `det()`, `success`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `factors()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`,
  `pivoted()`, `solve(...)`, `reconstruct()`, `det()`; pass
  `ws.qr(a, pivot: true)` for column pivoting.
- `LDLTFactor`: `L()`, `D()`, `P()`, `block2()`, `hermitian`, `solve(...)`,
  `reconstruct()`, `det()`; pass `ws.ldlt(a, unpivoted: true)` for unpivoted.
- `LQFactor`: `L()`, `Q()`, `factors()`, `qrFactor()`, `solve(...)`,
  `reconstruct()`, `det()`.

`ws.solve(a, b)` uses LU with partial pivoting and throws `JabrError` for
dimension errors. Pivots and permutations are 0-based.

Next: [NumPy-style API](numpy.md).

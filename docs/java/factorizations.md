# Dense factorizations (Java / JVM)

Workspace constructors return the factor objects:

- `CholeskyFactor`: `L()`, `U()`, `factors()`, `solve(Matrix)` /
  `solve(double[])`, `reconstruct()`, `det()`, `success()`, `info()`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `factors()`, `solve(...)`,
  `reconstruct()`, `det()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `tau()`, `factors()`,
  `pivoted()`, `solve(...)`, `reconstruct()`, `det()`; pass
  `ws.qr(a, true)` for column pivoting.
- `LDLTFactor`: `L()`, `D()`, `P()`, `block2()`, `hermitian()`, `solve(...)`,
  `reconstruct()`, `det()`; pass `ws.ldlt(a, true)` for unpivoted.
- `LQFactor`: `L()`, `Q()`, `factors()`, `qr()`, `solve(...)`,
  `reconstruct()`, `det()`.

`ws.solve(a, b)` uses LU with partial pivoting and throws `JabrException` for
dimension errors. `qr(a, true)` and `ldlt(a, true)` select the pivoted and
unpivoted variants; pivots and permutations are 0-based.

Next: [NumPy-style API](numpy.md).

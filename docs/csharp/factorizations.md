# Dense factorizations (C# / .NET)

Workspace constructors return the factor objects:

- `CholeskyFactor`: `L()`, `U()`, `Factors()`, `Solve(Matrix)` /
  `Solve(double[])`, `Reconstruct()`, `Det()`, `Success`, `Info`.
- `LUFactor`: `L()`, `U()`, `P()`, `IPiv()`, `Factors()`, `Solve(...)`,
  `Reconstruct()`, `Det()`.
- `QRFactor`: `Q()`, `QFull()`, `R()`, `P()`, `Tau()`, `Factors()`,
  `Pivoted`, `Solve(...)`, `Reconstruct()`, `Det()`; pass
  `ws.Qr(a, true)` for column pivoting.
- `LDLTFactor`: `L()`, `D()`, `P()`, `Block2()`, `Hermitian`, `Solve(...)`,
  `Reconstruct()`, `Det()`; pass `ws.Ldlt(a, true)` for unpivoted.
- `LQFactor`: `L()`, `Q()`, `Factors()`, `Qr`, `Solve(...)`,
  `Reconstruct()`, `Det()`.

`ws.Solve(a, b)` uses LU with partial pivoting and throws `JabrException` for
dimension errors; factor constructors also throw on invalid input or
factorization failure. Pivots and permutations are 0-based.

Next: [NumPy-style API](numpy.md).

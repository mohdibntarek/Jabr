# Dense factorizations (F#)

- `CholeskyFactor`: `L`, `U`, `Factors`, `Solve`, `Reconstruct`, `Det`.
- `LUFactor`: `L`, `U`, `P`, `IPiv`, `Factors`, `Solve`, `Reconstruct`, `Det`.
- `QRFactor`: `Q`, `QFull`, `R`, `P`, `Tau`, `Factors`, `Pivoted`, `Solve`,
  `Reconstruct`, `Det`; `ws.Qr(a, true)` selects column pivoting.
- `LDLTFactor`: `L`, `D`, `P`, `Block2`, `Hermitian`, `Solve`, `Reconstruct`,
  `Det`; `ws.Ldlt(a, true)` selects unpivoted.
- `LQFactor`: `L`, `Q`, `Factors`, `Qr`, `Solve`, `Reconstruct`, `Det`.

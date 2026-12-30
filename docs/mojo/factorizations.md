# Dense factorizations (Mojo)

- `CholeskyFactor`: `l`, `u`, `factors`, `solve_mat`, `solve_vec`,
  `reconstruct`, `det`, `success`.
- `LUFactor`: `l`, `u`, `p`, `ipiv`, `factors`, `solve_mat`, `solve_vec`,
  `reconstruct`, `det`.
- `QRFactor`: `q`, `q_full`, `r`, `p`, `tau`, `factors`, `solve_mat`,
  `solve_vec`, `reconstruct`, `det`; `ws.qr(a, True)` enables pivoting.
- `LDLTFactor`: `l`, `d_matrix`, `p`, `block2`, `solve_mat`, `solve_vec`,
  `reconstruct`, `det`; `ws.ldlt(a, True)` selects unpivoted.
- `LQFactor`: `l`, `q`, `solve_mat`, `solve_vec`, `reconstruct`, `det`.

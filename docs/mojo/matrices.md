# Matrices and vectors (Mojo)

- `Matrix` is a dense row-major `Float64` matrix with `rows`, `cols`,
  `data: List[Float64]`, `get`/`set`, indexing `m[i, j]`, `flat`, `size`,
  `copy`, `transpose`, `adjoint`, `conjugate`, `norm`, `trace`.
- Creation helpers: `zeros`, `ones`, `eye`, `array` (nested row lists),
  `from_flat`.
- Library helpers: `load`, `jabr_version`, `jabr_has_type`,
  `jabr_scalar_size`, `jabr_scalar_align`.

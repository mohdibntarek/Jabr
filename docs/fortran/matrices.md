# Matrices and vectors (Fortran)

- Fortran arrays are column-major and use `real(c_double)` elements. Inputs
  and outputs are assumed-shape arrays; the wrapper copies through contiguous
  buffers where the C ABI needs a raw pointer.
- Matrix and vector helpers come from the C ABI and arrays: `matmul` (in
  `jabr_numpy`), `transpose` (intrinsic), and the factor/workspace operations
  described on the next pages. The high-level API is double precision; other
  scalar types are available through the C ABI in `native/include/jabr.h`.
- Library information in module `jabr`: `jabr_version()`,
  `jabr_has_type(tag)`, `jabr_scalar_size(tag)`, `jabr_scalar_align(tag)`,
  `jabr_status_string(status)`, plus public status/op/layout constants.
- Invalid dimensions or workspace calls print the status and terminate with
  `error stop`; check `factor%success()` after a factorization to handle
  indefiniteness yourself.

Next: [Operations and BLAS](operations.md).

# Operations and BLAS (Fortran)

- Module `jabr` provides `workspace` with `init([max_threads])`, `destroy()`,
  `is_initialized()` and `max_threads()`. `max_threads` defaults to 1; pass the
  desired thread count to `init`.
- BLAS levels 1–3 (type-bound methods):
  - Level 3: `gemm`, `gemmt`, `rankk`, `symm`, `trmm`, `trsm`.
  - Level 2: `gemv`, `symv`, `trmv`, `trsv`, `ger`, `syr`, `syr2`.
  - Level 1: `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`, `scal`,
    `copy`, `swap`, `rot`, `rotg`.
- Scalar, operation (`JABR_OP_N/T/J/C`) and logical flag arguments are
  optional where they have natural defaults. `workspace` methods copy
  assumed-shape arrays into contiguous buffers for the C ABI.
- LinearAlgebra-style helpers on `workspace`: `mul`, `cholesky`, `lu`, `qr`,
  `ldlt`, `lq`, `solve`, `inv`, `det`, `solve_triangular` (factor objects are
  covered on the next page).

Next: [Dense factorizations](factorizations.md).

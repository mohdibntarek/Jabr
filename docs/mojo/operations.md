# Operations and BLAS (Mojo)

- `Workspace` owns a libjabr workspace: `max_threads`, `gemm`/`mul`, `gemv`,
  `trsm`, `trmm`, `dot`, `dotc`, `nrm2`, `asum`, `iamax`, `axpy`, `axpby`,
  `scal`, `rotg`, `solve`, `solve_vec`, `inv`, `det`, `cholesky`, `lu`, `qr`,
  `ldlt`, `lq`, `solve_triangular`, `solve_triangular_vec`.
- Functions raise Mojo `Error` on invalid dimensions or native status failures.
- Mojo calls the C ABI via `std.ffi.external_call`; `mojo/run.py` resolves or
  builds `libjabr` (default `-Dtypes=all`) and supplies linker flags.

! Solving with an unchecked sparse Cholesky of an indefinite matrix (status
! OK, nonzero info) must stop with an error instead of returning a
! meaningless solution (CTest checks the output).
program test_failed_sparse_solve
  use, intrinsic :: iso_c_binding, only: c_double, c_size_t
  use jabr
  implicit none
  type(sparse_csc) :: d
  type(sparse_factor) :: f
  real(c_double), allocatable :: x(:)
  d%rows = 2; d%cols = 2; d%nnz = 2
  d%colptr = [0_c_size_t, 1_c_size_t, 2_c_size_t]
  d%rowval = [0_c_size_t, 1_c_size_t]
  d%data = [1.0_c_double, -1.0_c_double]
  f = jabr_sparse_cholesky(d, check=.false.)
  x = f%solve([1.0_c_double, 1.0_c_double])
  print *, "unreachable: solve with a failed sparse factor returned", x
end program test_failed_sparse_solve

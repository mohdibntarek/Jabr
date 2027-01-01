! Solving with an unchecked LU of a singular matrix (status OK, nonzero info)
! must stop with an error instead of returning infinities (CTest checks the
! output).
program test_failed_factor_solve
  use, intrinsic :: iso_c_binding, only: c_double
  use jabr
  implicit none
  type(workspace) :: ws
  type(lu_factor) :: f
  real(c_double), allocatable :: x(:)
  call ws%init(1)
  f = ws%lu(reshape([1.0_c_double, 2.0_c_double, 2.0_c_double, 4.0_c_double], [2, 2]), &
            check=.false.)
  x = f%solve([1.0_c_double, 1.0_c_double])
  print *, "unreachable: solve with a failed factor returned", x
end program test_failed_factor_solve

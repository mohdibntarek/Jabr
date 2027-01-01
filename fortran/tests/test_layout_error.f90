! A doubly-strided section cannot be described by the C ABI: the wrapper must
! stop with an explicit message instead of copying (CTest checks the output).
program test_layout_error
  use, intrinsic :: iso_c_binding, only: c_double
  use jabr
  implicit none
  type(workspace) :: ws
  real(c_double) :: a(4, 4), b(2, 2), c(2, 2)
  call ws%init(1)
  a = 1.0_c_double
  b = 1.0_c_double
  c = 0.0_c_double
  call ws%gemm(c, a(1:4:2, 1:4:2), b)
  print *, "unreachable: strided section was accepted"
end program test_layout_error

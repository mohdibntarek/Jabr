program jabr_numpy_usage
  use, intrinsic :: iso_c_binding, only: c_double
  use jabr_numpy
  implicit none

  real(c_double), allocatable :: a(:,:), b(:,:), q(:,:), r(:,:), x(:)
  real(c_double), allocatable :: u(:,:), s(:), vh(:,:)

  a = array([1.0_c_double, 4.0_c_double, 2.0_c_double, &
             5.0_c_double, 3.0_c_double, 6.0_c_double], 2, 3)
  b = array([1.0_c_double, 0.0_c_double, 1.0_c_double, &
             0.0_c_double, 1.0_c_double, 1.0_c_double], 3, 2)
  print *, "matmul(A, B) =", matmul(a, b)
  print *, "norm(A) =", norm(a)
  call qr(a, q, r)
  print *, "QR shapes:", size(q), size(r)
  x = solve(array([4.0_c_double, 1.0_c_double, 1.0_c_double, 4.0_c_double], 2, 2), &
            [1.0_c_double, 2.0_c_double])
  print *, "solve =", x
  call svd(a, u, s, vh, full_matrices=.false.)
  print *, "singular values =", s, "rank =", matrix_rank(a)
  print *, "eigvalsh =", eigvalsh(array([2.0_c_double, 1.0_c_double, 1.0_c_double, &
                                         2.0_c_double], 2, 2))
end program jabr_numpy_usage

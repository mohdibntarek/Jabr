program test_numpy
  use, intrinsic :: iso_c_binding, only: c_double, c_double_complex
  use jabr_numpy
  implicit none

  real(c_double), allocatable :: a(:,:), b(:,:), c(:,:), q(:,:), r(:,:), l(:,:), u(:,:), p(:,:)
  real(c_double), allocatable :: spd(:,:), inva(:,:), sol(:), x(:), y(:), outer_m(:,:)
  real(c_double), allocatable :: tri_sol(:), tri_msol(:,:)
  integer, allocatable :: perm(:)
  type(ldlt_factor) :: ldlt_f
  real(c_double), allocatable :: w(:), v(:,:), s(:), vh(:,:), ap(:,:), sym(:,:), rot(:,:)
  complex(c_double_complex), allocatable :: cw(:), cv(:,:)
  real(c_double) :: sgn, logdet
  integer :: i, j

  a = array([1.0_c_double, 4.0_c_double, 2.0_c_double, 5.0_c_double, &
             3.0_c_double, 6.0_c_double], 2, 3)
  b = array([1.0_c_double, 0.0_c_double, 1.0_c_double, &
             0.0_c_double, 1.0_c_double, 1.0_c_double], 3, 2)
  c = matmul(a, b)
  call check(c(1,1) == 4.0_c_double .and. c(2,2) == 11.0_c_double, "matmul")
  x = [1.0_c_double, 2.0_c_double, 3.0_c_double]
  x = [1.0_c_double, 2.0_c_double, 3.0_c_double]
  y = matmul(b, [1.0_c_double, 2.0_c_double])
  call check(abs(y(1) - 1.0_c_double) < 1.0e-12_c_double .and. &
             abs(y(2) - 2.0_c_double) < 1.0e-12_c_double .and. &
             abs(y(3) - 3.0_c_double) < 1.0e-12_c_double, "matmul vec")
  call check(dot(x, [4.0_c_double, 5.0_c_double, 6.0_c_double]) == 32.0_c_double, "dot vec")
  c = dot(a, b)
  call check(c(2,2) == 11.0_c_double, "dot mat")
  call check(vdot(x, x) == 14.0_c_double, "vdot")
  outer_m = outer(x, [4.0_c_double, 5.0_c_double, 6.0_c_double])
  call check(outer_m(2,3) == 12.0_c_double, "outer")
  call check(abs(norm(x) - sqrt(14.0_c_double)) < 1.0e-12_c_double, "norm vec")
  call check(abs(norm(a) - sqrt(91.0_c_double)) < 1.0e-12_c_double, "norm mat")
  spd = zeros(3, 3)
  spd = array([4.0_c_double, 1.0_c_double, 0.0_c_double, &
               1.0_c_double, 4.0_c_double, 1.0_c_double, &
               0.0_c_double, 1.0_c_double, 4.0_c_double], 3, 3)
  call check(trace(spd) == 12.0_c_double, "trace")
  call check(all(eye(3) == reshape([1.0_c_double,0.0_c_double,0.0_c_double, &
                                    0.0_c_double,1.0_c_double,0.0_c_double, &
                                    0.0_c_double,0.0_c_double,1.0_c_double], [3,3])), "eye")
  call check(all(ones(2,2) == 1.0_c_double), "ones")
  sol = solve(spd, [1.0_c_double, 2.0_c_double, 3.0_c_double])
  c = matmul(spd, reshape(sol, [3, 1]))
  call check(abs(c(1,1) - 1.0_c_double) < 1.0e-10_c_double, "solve vec")
  inva = inv(spd)
  c = matmul(spd, inva)
  call check(abs(c(1,1) - 1.0_c_double) < 1.0e-10_c_double, "inv")
  call check(abs(det(spd) - 56.0_c_double) < 1.0e-10_c_double, "det")
  call slogdet(spd, sgn, logdet)
  call check(abs(sgn - 1.0_c_double) < 1.0e-10_c_double .and. &
             abs(logdet - log(56.0_c_double)) < 1.0e-10_c_double, "slogdet")
  c = cholesky(spd)
  call check(abs(c(1,1) - 2.0_c_double) < 1.0e-10_c_double, "cholesky")
  call qr(a, q, r)
  call check(size(q, 1) == 2 .and. size(r, 2) == 3, "qr shapes")
  c = matmul(q, r)
  do j = 1, 3
    do i = 1, 2
      call check(abs(c(i,j) - a(i,j)) < 1.0e-10_c_double, "qr reconstruct")
    end do
  end do
  call qr_pivoted(a, q, r, perm)
  call check(size(perm) == 3, "qr pivoted permutation")
  call lu(spd, p, l, u)
  c = matmul(matmul(p, l), u)
  call check(abs(c(2,2) - 4.0_c_double) < 1.0e-10_c_double, "lu")
  call lq(a, l, q)
  c = matmul(l, q)
  do j = 1, 3
    do i = 1, 2
      call check(abs(c(i,j) - a(i,j)) < 1.0e-10_c_double, "lq reconstruct")
    end do
  end do
  ldlt_f = ldlt(spd)
  call check(ldlt_f%success(), "ldlt")
  b = array([2.0_c_double, 1.0_c_double, 0.0_c_double, 4.0_c_double], 2, 2)
  tri_sol = solve_triangular(b, [2.0_c_double, 5.0_c_double], lower=.true.)
  call check(abs(tri_sol(1) - 1.0_c_double) < 1.0e-12_c_double .and. &
             abs(tri_sol(2) - 1.0_c_double) < 1.0e-12_c_double, "solve_triangular vec")
  tri_msol = solve_triangular(b, reshape([2.0_c_double, 5.0_c_double], [2, 1]), lower=.true.)
  call check(abs(tri_msol(1,1) - 1.0_c_double) < 1.0e-12_c_double, "solve_triangular mat")

  ! Spectral functions.
  sym = array([2.0_c_double, 1.0_c_double, 0.0_c_double, 1.0_c_double, 3.0_c_double, &
               1.0_c_double, 0.0_c_double, 1.0_c_double, 4.0_c_double], 3, 3)
  call eigh(sym, w, v)
  call check(size(w) == 3 .and. w(1) <= w(3) .and. size(v, 1) == 3, "eigh")
  call check(maxval(abs(eigvalsh(sym) - w)) < 1.0e-12_c_double, "eigvalsh")
  rot = array([0.0_c_double, -1.0_c_double, 1.0_c_double, 0.0_c_double], 2, 2)
  call eig(rot, cw, cv)
  call check(abs(aimag(cw(1)) - 1.0_c_double) < 1.0e-12_c_double .and. size(cv, 2) == 2, "eig")
  call check(size(eigvals(rot)) == 2, "eigvals")
  a = array([3.0_c_double, 2.0_c_double, 2.0_c_double, 3.0_c_double, 2.0_c_double, &
             -2.0_c_double], 2, 3)
  call svd(a, u, s, vh)
  call check(size(u, 1) == 2 .and. size(s) == 2 .and. size(vh, 1) == 3, "svd full_matrices")
  call svd(a, u, s, vh, full_matrices=.false.)
  call check(size(vh, 1) == 2, "thin svd")
  call check(maxval(abs(svdvals(a) - s)) < 1.0e-12_c_double, "svdvals")
  call check(abs(cond(a) - 5.0_c_double / 3.0_c_double) < 1.0e-12_c_double, "cond")
  call check(matrix_rank(array([1.0_c_double, 2.0_c_double, 2.0_c_double, 4.0_c_double], &
                               2, 2)) == 1, "matrix_rank")
  ap = pinv(a)
  call check(maxval(abs(matmul(matmul(a, ap), a) - a)) < 1.0e-10_c_double, "pinv")

  print *, "All Fortran NumPy-style tests passed."

contains

  subroutine check(ok, msg)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: msg
    if (.not. ok) then
      print *, "assertion failed: ", trim(msg)
      error stop 1
    end if
  end subroutine check

end program test_numpy

program test_linalg
  use, intrinsic :: iso_c_binding, only: c_double, c_double_complex
  use jabr
  implicit none

  type(workspace) :: ws
  real(c_double), allocatable :: a(:,:), b(:,:), c(:,:), gram(:,:), spd(:,:)
  real(c_double), allocatable :: chol_sol(:), lu_sol(:), ld_sol(:), qr_sol(:), lq_sol(:)
  real(c_double), allocatable :: x(:), y(:), xx(:), yy(:), rec(:,:), inva(:,:)
  real(c_double), allocatable :: lower_sol(:), lower_msol(:,:), tmp_vec(:)
  integer :: imax
  type(cholesky_factor) :: chol
  type(lu_factor) :: lu
  type(qr_factor) :: qr, qrp
  type(ldlt_factor) :: ldlt
  type(lq_factor) :: lq
  type(sym_eigen_factor) :: seig
  type(eigen_factor) :: geig
  type(svd_factor) :: sv, svf
  real(c_double), allocatable :: sym(:,:), rot(:,:), wsym(:), svals(:)
  complex(c_double_complex), allocatable :: wgen(:), crec(:,:)
  integer :: i, j
  real(c_double) :: r, co, so

  call ws%init(2)
  call check(jabr_version() == 4, "ABI version")
  call check(jabr_has_type("f64"), "f64 compiled")
  call check(ws%is_initialized(), "workspace initialized")
  call check(ws%max_threads() == 2, "max_threads")

  allocate(a(2, 3), b(3, 2))
  a = reshape([1.0_c_double, 4.0_c_double, 2.0_c_double, 5.0_c_double, 3.0_c_double, 6.0_c_double], [2, 3])
  b = reshape([1.0_c_double, 0.0_c_double, 1.0_c_double, 0.0_c_double, 1.0_c_double, 1.0_c_double], [3, 2])
  c = ws%mul(a, b)
  call check(c(1,1) == 4.0_c_double .and. c(1,2) == 5.0_c_double .and. &
             c(2,1) == 10.0_c_double .and. c(2,2) == 11.0_c_double, "mul")
  gram = ws%mul(a, transpose(a))
  call check(gram(1,1) == 14.0_c_double .and. gram(1,2) == 32.0_c_double .and. &
             gram(2,2) == 77.0_c_double, "gram")

  allocate(x(3), y(3))
  x = [1.0_c_double, 2.0_c_double, 3.0_c_double]
  y = [4.0_c_double, 5.0_c_double, 6.0_c_double]
  call ws%dot(x, y, r)
  call check(r == 32.0_c_double, "dot")
  call ws%dotc(x, y, r)
  call check(r == 32.0_c_double, "dotc")
  call ws%nrm2(x, r)
  call check(abs(r - sqrt(14.0_c_double)) < 1.0e-12_c_double, "nrm2")
  call ws%asum(x, r)
  call check(r == 6.0_c_double, "asum")
  allocate(tmp_vec(3))
  tmp_vec = [1.0_c_double, -5.0_c_double, 3.0_c_double]
  call ws%iamax(tmp_vec, imax)
  call check(imax == 2, "iamax")
  yy = y
  call ws%axpy(2.0_c_double, x, yy)
  call check(yy(1) == 6.0_c_double .and. yy(3) == 12.0_c_double, "axpy")
  call ws%axpby(2.0_c_double, x, 0.5_c_double, yy)
  call check(abs(yy(1) - 5.0_c_double) < 1.0e-12_c_double, "axpby")
  deallocate(yy)
  allocate(xx(2), yy(2))
  xx = [1.0_c_double, 2.0_c_double]; yy = [3.0_c_double, 4.0_c_double]
  call ws%scal(2.0_c_double, xx)
  call check(xx(1) == 2.0_c_double, "scal")
  call ws%copy(xx, yy)
  call check(yy(1) == 2.0_c_double, "copy")
  call ws%swap(xx, yy)
  call check(xx(1) == 2.0_c_double .and. yy(1) == 2.0_c_double, "swap")
  call ws%rot(xx, yy, 0.6_c_double, 0.8_c_double)
  call check(abs(xx(1) - 2.8_c_double) < 1.0e-12_c_double, "rot")
  r = 3.0_c_double
  call ws%rotg(r, 4.0_c_double, co, so)
  call check(abs(r - 5.0_c_double) < 1.0e-12_c_double .and. &
             abs(co - 0.6_c_double) < 1.0e-12_c_double .and. &
             abs(so - 0.8_c_double) < 1.0e-12_c_double, "rotg")

  call ws%gemv(a, x, yy, alpha=1.0_c_double, beta=0.0_c_double)
  call check(abs(yy(1) - 14.0_c_double) < 1.0e-12_c_double, "gemv")
  yy = [0.0_c_double, 0.0_c_double]
  call ws%ger(gram, x(1:2), x(1:2), alpha=0.0_c_double)
  call check(gram(1,1) == 14.0_c_double, "ger")

  ! Cholesky, LU, LDLT, QR, LQ factorizations.
  allocate(spd(3, 3))
  spd = reshape([4.0_c_double, 1.0_c_double, 0.0_c_double, &
                 1.0_c_double, 4.0_c_double, 1.0_c_double, &
                 0.0_c_double, 1.0_c_double, 4.0_c_double], [3, 3])
  chol = ws%cholesky(spd)
  call check(chol%success(), "cholesky")
  call check(abs(chol%det() - 56.0_c_double) < 1.0e-10_c_double, "chol det")
  chol_sol = chol%solve([1.0_c_double, 2.0_c_double, 3.0_c_double])
  call check(abs(4.0_c_double * chol_sol(1) + chol_sol(2) - 1.0_c_double) < 1.0e-10_c_double, "chol solve")
  rec = chol%reconstruct()
  call check(abs(rec(2,2) - 4.0_c_double) < 1.0e-10_c_double, "chol reconstruct")
  c = chol%l()
  rec = chol%u()
  call check(abs(c(1,1) - 2.0_c_double) < 1.0e-10_c_double .and. rec(1,1) == c(1,1), "chol factors")

  lu = ws%lu(spd)
  call check(lu%success(), "lu")
  call check(abs(lu%det() - 56.0_c_double) < 1.0e-10_c_double, "lu det")
  lu_sol = lu%solve([1.0_c_double, 2.0_c_double, 3.0_c_double])
  call check(abs(4.0_c_double * lu_sol(1) + lu_sol(2) - 1.0_c_double) < 1.0e-10_c_double, "lu solve")
  rec = lu%reconstruct()
  call check(abs(rec(3,3) - 4.0_c_double) < 1.0e-10_c_double, "lu reconstruct")
  b = reshape([1.0_c_double, 2.0_c_double, 3.0_c_double, &
               4.0_c_double, 5.0_c_double, 6.0_c_double], [3, 2])
  c = lu%solve(b)
  call check(size(c, 1) == 3 .and. size(c, 2) == 2, "lu solve matrix")

  ldlt = ws%ldlt(spd)
  call check(ldlt%success(), "ldlt")
  ld_sol = ldlt%solve([1.0_c_double, 2.0_c_double, 3.0_c_double])
  call check(abs(4.0_c_double * ld_sol(1) + ld_sol(2) - 1.0_c_double) < 1.0e-10_c_double, "ldlt solve")
  call check(abs(ldlt%det() - 56.0_c_double) < 1.0e-10_c_double, "ldlt det")
  rec = ldlt%reconstruct()
  call check(abs(rec(2,2) - 4.0_c_double) < 1.0e-10_c_double, "ldlt reconstruct")

  deallocate(a)
  allocate(a(4, 2))
  a = reshape([1.0_c_double, 1.0_c_double, 1.0_c_double, 1.0_c_double, &
               0.0_c_double, 1.0_c_double, 2.0_c_double, 3.0_c_double], [4, 2])
  qr = ws%qr(a)
  call check(qr%success(), "qr")
  c = qr%q()
  call check(size(c, 1) == 4 .and. size(c, 2) == 2, "qr Q shape")
  rec = qr%reconstruct()
  do j = 1, 2
    do i = 1, 4
      call check(abs(rec(i,j) - a(i,j)) < 1.0e-10_c_double, "qr reconstruct")
    end do
  end do
  qr_sol = qr%solve([1.0_c_double, 2.0_c_double, 3.0_c_double, 4.0_c_double])
  call check(abs(qr_sol(1) - 1.0_c_double) < 1.0e-10_c_double .and. &
             abs(qr_sol(2) - 1.0_c_double) < 1.0e-10_c_double, "qr solve")

  deallocate(a)
  allocate(a(2, 3))
  a = reshape([1.0_c_double, 4.0_c_double, 2.0_c_double, 5.0_c_double, 3.0_c_double, 6.0_c_double], [2, 3])
  qrp = ws%qr(a, .true.)
  call check(size(qrp%p()) == 3, "qr pivot permutation")
  rec = qrp%reconstruct()
  do j = 1, 3
    do i = 1, 2
      call check(abs(rec(i,j) - a(i,j)) < 1.0e-10_c_double, "qr pivoted reconstruct")
    end do
  end do
  lq = ws%lq(a)
  call check(lq%success(), "lq")
  rec = lq%reconstruct()
  do j = 1, 3
    do i = 1, 2
      call check(abs(rec(i,j) - a(i,j)) < 1.0e-10_c_double, "lq reconstruct")
    end do
  end do
  lq_sol = lq%solve([1.0_c_double, 2.0_c_double])
  do i = 1, 2
    r = 0.0_c_double
    do j = 1, 3
      r = r + a(i,j) * lq_sol(j)
    end do
    call check(abs(r - real(i, c_double)) < 1.0e-10_c_double, "lq solve residual")
  end do

  deallocate(x, y)
  allocate(x(3), y(4))
  spd = reshape([4.0_c_double, 1.0_c_double, 0.0_c_double, &
                 1.0_c_double, 4.0_c_double, 1.0_c_double, &
                 0.0_c_double, 1.0_c_double, 4.0_c_double], [3, 3])
  x = ws%solve(spd, [1.0_c_double, 2.0_c_double, 3.0_c_double])
  y(1:3) = spd(:, 1) * x(1) + spd(:, 2) * x(2) + spd(:, 3) * x(3)
  call check(abs(y(1) - 1.0_c_double) < 1.0e-10_c_double, "solve vec")
  inva = ws%inv(spd)
  rec = ws%mul(spd, inva)
  call check(abs(rec(1,1) - 1.0_c_double) < 1.0e-10_c_double, "inv")
  call check(abs(ws%det(spd) - 56.0_c_double) < 1.0e-10_c_double, "det")
  ! Singular: the unchecked LU runs to completion, so the determinant is 0.
  call check(ws%det(reshape([1.0_c_double, 2.0_c_double, 2.0_c_double, 4.0_c_double], [2, 2])) &
             == 0.0_c_double, "det singular")
  ! A checked LU of a singular matrix stops at the zero pivot; its det is 0.
  lu = ws%lu(reshape([1.0_c_double, 2.0_c_double, 2.0_c_double, 4.0_c_double], [2, 2]))
  call check(lu%det() == 0.0_c_double, "checked lu det singular")
  deallocate(a)
  allocate(a(2, 2))
  a = reshape([2.0_c_double, 1.0_c_double, 0.0_c_double, 4.0_c_double], [2, 2])
  lower_sol = ws%solve_triangular(a, [2.0_c_double, 5.0_c_double], lower=.true.)
  call check(abs(lower_sol(1) - 1.0_c_double) < 1.0e-12_c_double .and. &
             abs(lower_sol(2) - 1.0_c_double) < 1.0e-12_c_double, "solve_triangular vec")
  lower_msol = ws%solve_triangular(a, reshape([2.0_c_double, 5.0_c_double], [2, 1]), lower=.true.)
  call check(abs(lower_msol(1,1) - 1.0_c_double) < 1.0e-12_c_double, "solve_triangular mat")

  ! Eigen and singular value decompositions.
  sym = reshape([2.0_c_double, 1.0_c_double, 0.0_c_double, 1.0_c_double, 3.0_c_double, &
                 1.0_c_double, 0.0_c_double, 1.0_c_double, 4.0_c_double], [3, 3])
  seig = ws%eigen_sym(sym)
  call check(seig%success() .and. seig%hermitian(), "eigen_sym success")
  wsym = seig%values()
  call check(wsym(1) <= wsym(2) .and. wsym(2) <= wsym(3), "eigen_sym ascending")
  call check(maxval(abs(seig%reconstruct() - sym)) < 1.0e-10_c_double, "eigen_sym reconstruct")
  call check(maxval(abs(ws%eigvals_sym(sym, lower=.true.) - wsym)) < 1.0e-12_c_double, &
             "eigvals_sym")
  rot = reshape([0.0_c_double, 1.0_c_double, -1.0_c_double, 0.0_c_double], [2, 2])
  geig = ws%eigen(rot)
  call check(geig%success() .and. .not. geig%hermitian(), "eigen success")
  wgen = geig%values()
  call check(abs(wgen(1) - (0.0_c_double, 1.0_c_double)) < 1.0e-12_c_double .and. &
             abs(wgen(2) - (0.0_c_double, -1.0_c_double)) < 1.0e-12_c_double, "eigen pair order")
  crec = geig%reconstruct()
  call check(maxval(abs(crec - cmplx(rot, kind=c_double_complex))) < 1.0e-10_c_double, &
             "eigen reconstruct")
  call check(size(ws%eigvals(rot)) == 2, "eigvals")
  deallocate(a)
  allocate(a(2, 3))
  a = reshape([3.0_c_double, 2.0_c_double, 2.0_c_double, 3.0_c_double, 2.0_c_double, &
               -2.0_c_double], [2, 3])
  sv = ws%svd(a)
  call check(sv%success() .and. .not. sv%full(), "svd success")
  call check(size(sv%u(), 2) == 2 .and. size(sv%vt(), 1) == 2, "thin svd shapes")
  svals = sv%s()
  call check(abs(svals(1) - 5.0_c_double) < 1.0e-12_c_double .and. &
             abs(svals(2) - 3.0_c_double) < 1.0e-12_c_double, "svd values")
  call check(maxval(abs(sv%reconstruct() - a)) < 1.0e-10_c_double, "svd reconstruct")
  svf = ws%svd(a, full=.true.)
  call check(size(svf%vt(), 1) == 3 .and. size(svf%v(), 2) == 3, "full svd shapes")
  call check(maxval(abs(svf%reconstruct() - a)) < 1.0e-10_c_double, "full svd reconstruct")
  svals = ws%svdvals(a)
  call check(size(svals) == 2 .and. abs(svals(1) - 5.0_c_double) < 1.0e-12_c_double, "svdvals")
  seig = ws%eigen_sym(a)
  call check(seig%status() == JABR_DIMENSION_MISMATCH, "eigen_sym non-square status")

  ! Non-positive-definite input returns a failed factor without aborting.
  a = reshape([1.0_c_double, 2.0_c_double, 2.0_c_double, 1.0_c_double], [2, 2])
  chol = ws%cholesky(a)
  call check(.not. chol%success(), "cholesky failure reported")
  call check(chol%status() /= JABR_OK, "cholesky failure status")

  call ws%destroy()
  call check(.not. ws%is_initialized(), "workspace destroyed")
  print *, "All Fortran LinearAlgebra tests passed."

contains

  subroutine check(ok, msg)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: msg
    if (.not. ok) then
      print *, "assertion failed: ", trim(msg)
      error stop 1
    end if
  end subroutine check

end program test_linalg

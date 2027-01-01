program test_linalg
  use, intrinsic :: iso_c_binding, only: c_double, c_double_complex, c_size_t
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
  type(sparse_csc) :: spc, spc_tall, spu, spk
  type(sparse_factor) :: sp_chol, sp_ldlt, sp_lu, sp_qr, sp_copy
  real(c_double), allocatable :: sym(:,:), rot(:,:), wsym(:), svals(:)
  real(c_double), allocatable :: sp_rhs(:), sp_sol(:), sp_sol2(:), sp_res(:)
  real(c_double), allocatable :: sp_b(:,:), sp_sol_mat(:,:)
  real(c_double), allocatable :: sp_tall(:,:), sp_rhs4(:), sp_x2(:), sp_res4(:)
  complex(c_double_complex), allocatable :: wgen(:), crec(:,:)
  integer :: i, j
  real(c_double) :: r, co, so
  real(c_double), allocatable :: big(:,:), cbig(:,:), vbig(:)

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
  ! Unchecked: status OK but a nonzero info, so the factor is not a success
  ! (its solves are rejected; see test_failed_factor_solve.f90), though det()
  ! still reads the complete factor.
  lu = ws%lu(reshape([1.0_c_double, 2.0_c_double, 2.0_c_double, 4.0_c_double], [2, 2]), &
             check=.false.)
  call check(lu%status() == JABR_OK .and. lu%info() == 2 .and. .not. lu%success(), &
             "unchecked singular lu is not a success")
  call check(lu%det() == 0.0_c_double, "unchecked lu det singular")
  ! Zero-size factors keep their logical shapes (no padding to 1).
  deallocate(a)
  allocate(a(0, 3))
  qr = ws%qr(a)
  call check(all(shape(qr%r()) == [0, 3]), "qr 0x3 R shape")
  call check(all(shape(qr%reconstruct()) == [0, 3]), "qr 0x3 reconstruct")
  lq = ws%lq(a)
  call check(all(shape(lq%l()) == [0, 0]) .and. all(shape(lq%q()) == [0, 3]), "lq 0x3 shapes")
  call check(all(shape(lq%reconstruct()) == [0, 3]), "lq 0x3 reconstruct")
  lu = ws%lu(a)
  call check(all(shape(lu%l()) == [0, 0]) .and. all(shape(lu%u()) == [0, 3]), "lu 0x3 shapes")
  call check(all(shape(lu%reconstruct()) == [0, 3]), "lu 0x3 reconstruct")
  deallocate(a)
  allocate(a(3, 0))
  qr = ws%qr(a)
  call check(all(shape(qr%r()) == [0, 0]), "qr 3x0 R shape")
  call check(all(shape(qr%reconstruct()) == [3, 0]), "qr 3x0 reconstruct")
  lq = ws%lq(a)
  call check(all(shape(lq%l()) == [3, 0]) .and. all(shape(lq%q()) == [0, 0]), "lq 3x0 shapes")
  call check(all(shape(lq%reconstruct()) == [3, 0]), "lq 3x0 reconstruct")
  lu = ws%lu(a)
  call check(all(shape(lu%l()) == [3, 0]) .and. all(shape(lu%u()) == [0, 0]), "lu 3x0 shapes")
  call check(all(shape(lu%reconstruct()) == [3, 0]), "lu 3x0 reconstruct")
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

  ! Sparse direct factorizations via 0-based CSC descriptors.
  spd = reshape([4.0_c_double, 1.0_c_double, 0.0_c_double, &
                 1.0_c_double, 4.0_c_double, 1.0_c_double, &
                 0.0_c_double, 1.0_c_double, 4.0_c_double], [3, 3])
  spc = jabr_sparse_from_dense(spd)
  call check(spc%rows == 3 .and. spc%cols == 3 .and. spc%nnz == 7, "sparse CSC conversion")
  call check(size(spc%colptr) == 4 .and. spc%colptr(1) == 0 .and. &
             spc%colptr(4) == 7 .and. size(spc%rowval) == 7, "sparse CSC layout")
  allocate(sp_rhs(3), sp_sol(3), sp_sol2(3), sp_res(3))
  sp_rhs = [1.0_c_double, 2.0_c_double, 3.0_c_double]

  sp_chol = jabr_sparse_cholesky(spc)
  call check(sp_chol%success(), "sparse cholesky")
  sp_sol = sp_chol%solve(sp_rhs)
  sp_res = matmul(spd, sp_sol) - sp_rhs
  call check(maxval(abs(sp_res)) < 1.0e-10_c_double, "sparse cholesky residual")
  sp_sol2 = jabr_sparse_solve(sp_chol, [2.0_c_double, -1.0_c_double, 4.0_c_double])
  sp_res = matmul(spd, sp_sol2) - [2.0_c_double, -1.0_c_double, 4.0_c_double]
  call check(maxval(abs(sp_res)) < 1.0e-10_c_double, "sparse cholesky repeated solve")
  allocate(sp_b(3, 2), sp_sol_mat(3, 2))
  sp_b(:, 1) = sp_rhs
  sp_b(:, 2) = [2.0_c_double, -1.0_c_double, 4.0_c_double]
  sp_sol_mat = sp_chol%solve(sp_b)
  call check(maxval(abs(matmul(spd, sp_sol_mat(:, 1)) - sp_b(:, 1))) < 1.0e-10_c_double, &
             "sparse cholesky matrix solve 1")
  call check(maxval(abs(matmul(spd, sp_sol_mat(:, 2)) - sp_b(:, 2))) < 1.0e-10_c_double, &
             "sparse cholesky matrix solve 2")
  call jabr_sparse_free(sp_chol)
  call check(.not. sp_chol%success(), "sparse cholesky freed")
  call sp_chol%free()

  sp_ldlt = jabr_sparse_ldlt(spc)
  call check(sp_ldlt%success(), "sparse ldlt")
  sp_sol = sp_ldlt%solve(sp_rhs)
  sp_res = matmul(spd, sp_sol) - sp_rhs
  call check(maxval(abs(sp_res)) < 1.0e-10_c_double, "sparse ldlt residual")
  sp_sol2 = sp_ldlt%solve([2.0_c_double, -1.0_c_double, 4.0_c_double])
  sp_res = matmul(spd, sp_sol2) - [2.0_c_double, -1.0_c_double, 4.0_c_double]
  call check(maxval(abs(sp_res)) < 1.0e-10_c_double, "sparse ldlt repeated solve")
  sp_sol_mat = sp_ldlt%solve(sp_b)
  call check(maxval(abs(matmul(spd, sp_sol_mat) - sp_b)) < 1.0e-10_c_double, &
             "sparse ldlt matrix solve")
  call sp_ldlt%free()
  call check(.not. sp_ldlt%success(), "sparse ldlt freed")
  call sp_ldlt%free()
  ! A copy shares the handle: freeing one frees it for both, once.
  sp_ldlt = jabr_sparse_ldlt(spc)
  sp_copy = sp_ldlt
  call check(sp_copy%success(), "sparse copy before free")
  call sp_ldlt%free()
  call check(.not. sp_copy%success(), "sparse copy freed with the original")
  call sp_copy%free()

  sp_lu = jabr_sparse_lu(spc)
  call check(sp_lu%success(), "sparse lu")
  sp_sol = sp_lu%solve(sp_rhs)
  sp_res = matmul(spd, sp_sol) - sp_rhs
  call check(maxval(abs(sp_res)) < 1.0e-10_c_double, "sparse lu residual")
  sp_sol2 = sp_lu%solve([2.0_c_double, -1.0_c_double, 4.0_c_double])
  sp_res = matmul(spd, sp_sol2) - [2.0_c_double, -1.0_c_double, 4.0_c_double]
  call check(maxval(abs(sp_res)) < 1.0e-10_c_double, "sparse lu repeated solve")
  call jabr_sparse_free(sp_lu)
  call check(.not. sp_lu%success(), "sparse lu freed")

  sp_qr = jabr_sparse_qr(spc)
  call check(sp_qr%success(), "sparse qr")
  sp_sol = sp_qr%solve(sp_rhs)
  sp_res = matmul(spd, sp_sol) - sp_rhs
  call check(maxval(abs(sp_res)) < 1.0e-10_c_double, "sparse qr residual")
  call sp_qr%free()
  call check(.not. sp_qr%success(), "sparse qr freed")

  allocate(sp_tall(4, 2))
  sp_tall = reshape([1.0_c_double, 1.0_c_double, 1.0_c_double, 1.0_c_double, &
                     0.0_c_double, 1.0_c_double, 2.0_c_double, 3.0_c_double], [4, 2])
  spc_tall = jabr_sparse_from_dense(sp_tall)
  call check(spc_tall%rows == 4 .and. spc_tall%cols == 2 .and. spc_tall%nnz == 7, &
             "sparse tall CSC conversion")
  sp_qr = jabr_sparse_qr(spc_tall)
  call check(sp_qr%success(), "sparse tall qr")
  allocate(sp_rhs4(4), sp_x2(2), sp_res4(4))
  sp_rhs4 = [1.0_c_double, 2.0_c_double, 3.0_c_double, 4.0_c_double]
  sp_x2 = sp_qr%solve(sp_rhs4)
  call check(size(sp_x2) == 2 .and. maxval(abs(sp_x2 - [1.0_c_double, 1.0_c_double])) < &
             1.0e-10_c_double, "sparse tall qr solve")
  sp_res4 = matmul(sp_tall, sp_x2) - sp_rhs4
  call check(maxval(abs(sp_res4)) < 1.0e-10_c_double, "sparse tall qr residual")
  sp_x2 = sp_qr%solve([2.0_c_double, 3.0_c_double, 4.0_c_double, 5.0_c_double])
  call check(maxval(abs(sp_x2 - [2.0_c_double, 1.0_c_double])) < 1.0e-10_c_double, &
             "sparse tall qr repeated solve")
  call sp_qr%free()
  call check(.not. sp_qr%success(), "sparse tall qr freed")

  ! Non-canonical rows (unsorted or duplicate) are rejected; the explicit
  ! jabr_sparse_canonicalize sorts and sums into a copy that factors.
  spu%rows = 2
  spu%cols = 2
  spu%nnz = 4
  spu%colptr = [0_c_size_t, 2_c_size_t, 4_c_size_t]
  spu%rowval = [1_c_size_t, 0_c_size_t, 1_c_size_t, 0_c_size_t]
  spu%data = [1.0_c_double, 4.0_c_double, 3.0_c_double, 1.0_c_double]
  sp_lu = jabr_sparse_lu(spu)
  call check(.not. sp_lu%success() .and. sp_lu%status() == JABR_INVALID_ARGUMENT, &
             "sparse unsorted rows rejected")
  spu%rowval = [1_c_size_t, 1_c_size_t, 1_c_size_t, 0_c_size_t]
  sp_lu = jabr_sparse_lu(spu)
  call check(.not. sp_lu%success() .and. sp_lu%status() == JABR_INVALID_ARGUMENT, &
             "sparse duplicate rows rejected")
  spu%nnz = 5
  spu%colptr = [0_c_size_t, 3_c_size_t, 5_c_size_t]
  spu%rowval = [1_c_size_t, 0_c_size_t, 0_c_size_t, 1_c_size_t, 0_c_size_t]
  spu%data = [1.0_c_double, 3.0_c_double, 1.0_c_double, 3.0_c_double, 1.0_c_double]
  spk = jabr_sparse_canonicalize(spu)
  call check(spk%nnz == 4 .and. all(spk%colptr == [0_c_size_t, 2_c_size_t, 4_c_size_t]) .and. &
             all(spk%rowval == [0_c_size_t, 1_c_size_t, 0_c_size_t, 1_c_size_t]) .and. &
             all(spk%data == [4.0_c_double, 1.0_c_double, 1.0_c_double, 3.0_c_double]) .and. &
             spu%rowval(1) == 1_c_size_t, "sparse canonicalize sorts and sums")
  sp_lu = jabr_sparse_lu(spk)
  call check(sp_lu%success(), "sparse canonicalized lu")
  sp_sol = sp_lu%solve([5.0_c_double, 4.0_c_double])
  call check(abs(4.0_c_double * sp_sol(1) + sp_sol(2) - 5.0_c_double) < 1.0e-12_c_double .and. &
             abs(sp_sol(1) + 3.0_c_double * sp_sol(2) - 4.0_c_double) < 1.0e-12_c_double, &
             "sparse canonicalized solve")
  call sp_lu%free()
  ! Lower-only input equals the full matrix; upper-only is rejected.
  spu%nnz = 3
  spu%colptr = [0_c_size_t, 2_c_size_t, 3_c_size_t]
  spu%rowval = [0_c_size_t, 1_c_size_t, 1_c_size_t]
  spu%data = [4.0_c_double, 1.0_c_double, 3.0_c_double]
  sp_chol = jabr_sparse_cholesky(spu)
  call check(sp_chol%success(), "sparse lower-only cholesky")
  sp_sol = sp_chol%solve([5.0_c_double, 4.0_c_double])
  call check(abs(4.0_c_double * sp_sol(1) + sp_sol(2) - 5.0_c_double) < 1.0e-12_c_double .and. &
             abs(sp_sol(1) + 3.0_c_double * sp_sol(2) - 4.0_c_double) < 1.0e-12_c_double, &
             "sparse lower-only cholesky solve")
  call sp_chol%free()
  spu%colptr = [0_c_size_t, 1_c_size_t, 3_c_size_t]
  spu%rowval = [0_c_size_t, 0_c_size_t, 1_c_size_t]
  sp_chol = jabr_sparse_cholesky(spu)
  call check(sp_chol%status() == JABR_INVALID_ARGUMENT, "sparse upper-only rejected")
  ! Unchecked Cholesky of an indefinite matrix: OK status, info = bad column.
  spu%nnz = 2
  spu%colptr = [0_c_size_t, 1_c_size_t, 2_c_size_t]
  spu%rowval = [0_c_size_t, 1_c_size_t]
  spu%data = [1.0_c_double, -1.0_c_double]
  sp_chol = jabr_sparse_cholesky(spu, check=.false.)
  call check(sp_chol%status() == JABR_OK .and. sp_chol%info() == 2 .and. &
             .not. sp_chol%success(), "sparse unchecked cholesky info")
  call sp_chol%free()

  ! Zero-copy array sections: a column block of a larger matrix is described
  ! with its leading dimension and updated in place; vector sections map to
  ! a signed stride (including reversed sections).
  allocate(big(5, 4), cbig(4, 3), vbig(6))
  a = reshape([1.0_c_double, 4.0_c_double, 2.0_c_double, 5.0_c_double, 3.0_c_double, 6.0_c_double], [2, 3])
  b = reshape([1.0_c_double, 0.0_c_double, 1.0_c_double, 0.0_c_double, 1.0_c_double, 1.0_c_double], [3, 2])
  x = [1.0_c_double, 2.0_c_double, 3.0_c_double]
  big = 0.0_c_double
  big(2:3, 2:4) = a
  cbig = -1.0_c_double
  cbig(2:3, 1:2) = 0.0_c_double
  call ws%gemm(cbig(2:3, 1:2), big(2:3, 2:4), b)
  call check(all(cbig(2:3, 1:2) == matmul(a, b)), "gemm on array sections")
  call check(all(cbig(1, :) == -1.0_c_double) .and. all(cbig(4, :) == -1.0_c_double) &
             .and. all(cbig(:, 3) == -1.0_c_double), "gemm leaves the rest untouched")
  vbig = 0.0_c_double
  call ws%axpy(1.0_c_double, x, vbig(6:2:-2))
  call check(vbig(6) == x(1) .and. vbig(4) == x(2) .and. vbig(2) == x(3) .and. &
             vbig(1) == 0.0_c_double .and. vbig(3) == 0.0_c_double, "axpy on a reversed section")
  big = 0.0_c_double
  call ws%ger(big(1:1, 1:3:2), [2.0_c_double], x(1:2))
  call check(big(1, 1) == 2.0_c_double .and. big(1, 3) == 4.0_c_double .and. &
             big(1, 2) == 0.0_c_double, "ger on a row section")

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

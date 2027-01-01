! NumPy-style free-function API for Jabr's f64 Fortran wrapper.
!
! Use this module instead of `jabr` when you prefer NumPy names such as
! `matmul`, `dot`, `outer`, `qr`, `lu`, `cholesky`, `eig`, `eigh`, `svd`,
! `solve`, `inv`, `slogdet` and `solve_triangular`.
module jabr_numpy
  use, intrinsic :: iso_c_binding, only: c_double, c_double_complex
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_negative_inf, ieee_is_nan, &
    ieee_is_finite, ieee_quiet_nan
  use jabr
  implicit none
  private

  public :: workspace, cholesky_factor, lu_factor, qr_factor, ldlt_factor, lq_factor
  public :: sym_eigen_factor, eigen_factor, svd_factor
  public :: zeros, ones, eye, array
  public :: matmul, dot, vdot, outer, norm, trace
  public :: solve, inv, det, slogdet
  public :: cholesky, qr, qr_pivoted, lu, lq, ldlt
  public :: eig, eigvals, eigh, eigvalsh, svd, svdvals, cond, matrix_rank, pinv
  public :: solve_triangular

  interface matmul
    module procedure numpy_matmul_mat, numpy_matmul_vec
  end interface matmul

  interface dot
    module procedure numpy_dot_mat, numpy_dot_vec
  end interface dot

  interface norm
    module procedure numpy_norm_vec, numpy_norm_mat
  end interface norm

  interface solve
    module procedure numpy_solve_mat, numpy_solve_vec
  end interface solve

  interface solve_triangular
    module procedure numpy_solve_triangular_mat, numpy_solve_triangular_vec
  end interface solve_triangular

contains

  function zeros(rows, cols) result(a)
    integer, intent(in) :: rows, cols
    real(c_double), allocatable :: a(:,:)
    allocate(a(rows, cols))
    a = 0.0_c_double
  end function zeros

  function ones(rows, cols) result(a)
    integer, intent(in) :: rows, cols
    real(c_double), allocatable :: a(:,:)
    allocate(a(rows, cols))
    a = 1.0_c_double
  end function ones

  function eye(n) result(a)
    integer, intent(in) :: n
    real(c_double), allocatable :: a(:,:)
    integer :: i
    allocate(a(n, n))
    a = 0.0_c_double
    do i = 1, n
      a(i, i) = 1.0_c_double
    end do
  end function eye

  function array(values, rows, cols) result(a)
    real(c_double), intent(in) :: values(:)
    integer, intent(in) :: rows, cols
    real(c_double), allocatable :: a(:,:)
    integer :: i, j
    if (size(values) /= rows * cols) then
      print *, "jabr_numpy.array: data length does not match rows*cols"
      error stop 1
    end if
    allocate(a(rows, cols))
    do j = 1, cols
      do i = 1, rows
        a(i, j) = values(i + (j - 1) * rows)
      end do
    end do
  end function array

  function numpy_matmul_mat(a, b) result(c)
    real(c_double), intent(in) :: a(:,:), b(:,:)
    real(c_double), allocatable :: c(:,:)
    type(workspace) :: ws
    call ws%init(1)
    c = ws%mul(a, b)
    call ws%destroy()
  end function numpy_matmul_mat

  function numpy_matmul_vec(a, x) result(y)
    real(c_double), intent(in) :: a(:,:), x(:)
    real(c_double), allocatable :: y(:)
    type(workspace) :: ws
    allocate(y(size(a, 1)))
    y = 0.0_c_double
    call ws%init(1)
    call ws%gemv(a, x, y)
    call ws%destroy()
  end function numpy_matmul_vec

  function numpy_dot_mat(a, b) result(c)
    real(c_double), intent(in) :: a(:,:), b(:,:)
    real(c_double), allocatable :: c(:,:)
    c = numpy_matmul_mat(a, b)
  end function numpy_dot_mat

  real(c_double) function numpy_dot_vec(x, y) result(v)
    real(c_double), intent(in) :: x(:), y(:)
    type(workspace) :: ws
    call ws%init(1)
    call ws%dot(x, y, v)
    call ws%destroy()
  end function numpy_dot_vec

  real(c_double) function vdot(x, y) result(v)
    real(c_double), intent(in) :: x(:), y(:)
    type(workspace) :: ws
    call ws%init(1)
    call ws%dotc(x, y, v)
    call ws%destroy()
  end function vdot

  function outer(x, y) result(a)
    real(c_double), intent(in) :: x(:), y(:)
    real(c_double), allocatable :: a(:,:)
    integer :: i, j
    allocate(a(size(x), size(y)))
    do j = 1, size(y)
      do i = 1, size(x)
        a(i, j) = x(i) * y(j)
      end do
    end do
  end function outer

  real(c_double) function numpy_norm_vec(x) result(v)
    real(c_double), intent(in) :: x(:)
    type(workspace) :: ws
    call ws%init(1)
    call ws%nrm2(x, v)
    call ws%destroy()
  end function numpy_norm_vec

  real(c_double) function numpy_norm_mat(a) result(v)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable :: flat(:)
    integer :: i, j, k
    allocate(flat(size(a)))
    k = 0
    do j = 1, size(a, 2)
      do i = 1, size(a, 1)
        k = k + 1
        flat(k) = a(i, j)
      end do
    end do
    v = numpy_norm_vec(flat)
  end function numpy_norm_mat

  real(c_double) function trace(a) result(s)
    real(c_double), intent(in) :: a(:,:)
    integer :: i
    if (size(a, 1) /= size(a, 2)) then
      print *, "jabr_numpy.trace: matrix must be square"
      error stop 1
    end if
    s = 0.0_c_double
    do i = 1, size(a, 1)
      s = s + a(i, i)
    end do
  end function trace

  function numpy_solve_mat(a, b) result(x)
    real(c_double), intent(in) :: a(:,:), b(:,:)
    real(c_double), allocatable :: x(:,:)
    type(workspace) :: ws
    call ws%init(1)
    x = ws%solve(a, b)
    call ws%destroy()
  end function numpy_solve_mat

  function numpy_solve_vec(a, b) result(x)
    real(c_double), intent(in) :: a(:,:), b(:)
    real(c_double), allocatable :: x(:)
    type(workspace) :: ws
    call ws%init(1)
    x = ws%solve(a, b)
    call ws%destroy()
  end function numpy_solve_vec

  function inv(a) result(x)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable :: x(:,:)
    type(workspace) :: ws
    call ws%init(1)
    x = ws%inv(a)
    call ws%destroy()
  end function inv

  real(c_double) function det(a) result(d)
    real(c_double), intent(in) :: a(:,:)
    type(workspace) :: ws
    call ws%init(1)
    d = ws%det(a)
    call ws%destroy()
  end function det

  subroutine slogdet(a, sign, logabsdet)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), intent(out) :: sign, logabsdet
    type(workspace) :: ws
    type(lu_factor) :: f
    real(c_double), allocatable :: factors(:,:)
    integer, allocatable :: perm(:)
    integer :: i, j, parity, n
    real(c_double) :: d
    logical :: zero
    if (size(a, 1) /= size(a, 2)) then
      print *, "jabr_numpy.slogdet: matrix must be square"
      error stop 1
    end if
    n = size(a, 1)
    call ws%init(1)
    ! No singularity check: the LU runs past a zero pivot, so every pivot is
    ! inspected and a NaN pivot wins over a zero one (as in Julia).
    f = ws%lu(a, check=.false.)
    call ws%destroy()
    ! A singular matrix leaves a complete factor with status JABR_OK and a
    ! nonzero info (success() is then false); only another status is an error.
    if (f%status() /= JABR_OK) then
      print *, "jabr_numpy.slogdet: ", trim(jabr_status_string(f%status()))
      error stop 1
    end if
    factors = f%factors()
    sign = 1.0_c_double
    logabsdet = 0.0_c_double
    zero = .false.
    do i = 1, n
      d = factors(i, i)
      ! A NaN pivot (NaN input) has an undefined sign and log-determinant.
      if (ieee_is_nan(d)) then
        sign = d
        logabsdet = d
        return
      end if
      if (d == 0.0_c_double) then
        zero = .true.
        cycle
      end if
      logabsdet = logabsdet + log(abs(d))
      if (d < 0.0_c_double) sign = -sign
    end do
    if (zero) then
      ! A zero pivot with an infinite one is NaN too (-Inf + Inf, as in Julia).
      if (.not. ieee_is_finite(logabsdet)) then
        sign = ieee_value(1.0_c_double, ieee_quiet_nan)
        logabsdet = sign
        return
      end if
      sign = 0.0_c_double
      logabsdet = ieee_value(1.0_c_double, ieee_negative_inf)
      return
    end if
    parity = 0
    perm = f%p()
    do i = 1, n
      do j = i + 1, n
        if (perm(i) > perm(j)) parity = 1 - parity
      end do
    end do
    if (parity /= 0) sign = -sign
  end subroutine slogdet

  function cholesky(a, lower) result(out)
    real(c_double), intent(in) :: a(:,:)
    logical, intent(in), optional :: lower
    real(c_double), allocatable :: out(:,:)
    type(workspace) :: ws
    type(cholesky_factor) :: f
    logical :: lo
    lo = .true.; if (present(lower)) lo = lower
    call ws%init(1)
    f = ws%cholesky(a)
    call ws%destroy()
    if (.not. f%success()) then
      print *, "jabr_numpy.cholesky: factorization failed"
      error stop 1
    end if
    if (lo) then
      out = f%l()
    else
      out = f%u()
    end if
  end function cholesky

  subroutine qr(a, q, r)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable, intent(out) :: q(:,:), r(:,:)
    type(workspace) :: ws
    type(qr_factor) :: f
    call ws%init(1)
    f = ws%qr(a)
    call ws%destroy()
    if (.not. f%success()) then
      print *, "jabr_numpy.qr: factorization failed"
      error stop 1
    end if
    q = f%q()
    r = f%r()
  end subroutine qr

  subroutine qr_pivoted(a, q, r, p)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable, intent(out) :: q(:,:), r(:,:)
    integer, allocatable, intent(out) :: p(:)
    type(workspace) :: ws
    type(qr_factor) :: f
    call ws%init(1)
    f = ws%qr(a, .true.)
    call ws%destroy()
    if (.not. f%success()) then
      print *, "jabr_numpy.qr_pivoted: factorization failed"
      error stop 1
    end if
    q = f%q()
    r = f%r()
    p = f%p()
  end subroutine qr_pivoted

  subroutine lu(a, p, l, u)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable, intent(out) :: p(:,:), l(:,:), u(:,:)
    type(workspace) :: ws
    type(lu_factor) :: f
    integer :: i
    integer, allocatable :: perm(:)
    call ws%init(1)
    f = ws%lu(a)
    call ws%destroy()
    if (.not. f%success()) then
      print *, "jabr_numpy.lu: factorization failed"
      error stop 1
    end if
    allocate(p(size(a, 1), size(a, 1)))
    p = 0.0_c_double
    perm = f%p()
    do i = 1, size(a, 1)
      p(perm(i) + 1, i) = 1.0_c_double
    end do
    l = f%l()
    u = f%u()
  end subroutine lu

  subroutine lq(a, l, q)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable, intent(out) :: l(:,:), q(:,:)
    type(workspace) :: ws
    type(lq_factor) :: f
    call ws%init(1)
    f = ws%lq(a)
    call ws%destroy()
    if (.not. f%success()) then
      print *, "jabr_numpy.lq: factorization failed"
      error stop 1
    end if
    l = f%l()
    q = f%q()
  end subroutine lq

  function ldlt(a) result(f)
    real(c_double), intent(in) :: a(:,:)
    type(ldlt_factor) :: f
    type(workspace) :: ws
    call ws%init(1)
    f = ws%ldlt(a)
    call ws%destroy()
  end function ldlt

  function numpy_solve_triangular_mat(a, b, lower, op, unit) result(x)
    real(c_double), intent(in) :: a(:,:), b(:,:)
    logical, intent(in), optional :: lower, unit
    integer, intent(in), optional :: op
    real(c_double), allocatable :: x(:,:)
    type(workspace) :: ws
    call ws%init(1)
    x = ws%solve_triangular(a, b, lower=lower, op=op, unit=unit)
    call ws%destroy()
  end function numpy_solve_triangular_mat

  function numpy_solve_triangular_vec(a, b, lower, op, unit) result(x)
    real(c_double), intent(in) :: a(:,:), b(:)
    logical, intent(in), optional :: lower, unit
    integer, intent(in), optional :: op
    real(c_double), allocatable :: x(:)
    type(workspace) :: ws
    call ws%init(1)
    x = ws%solve_triangular(a, b, lower=lower, op=op, unit=unit)
    call ws%destroy()
  end function numpy_solve_triangular_vec

  ! General eigenpairs: complex eigenvalues `w` and unit-norm complex
  ! eigenvectors in the columns of `v` (numpy.linalg.eig).
  subroutine eig(a, w, v)
    real(c_double), intent(in) :: a(:,:)
    complex(c_double_complex), allocatable, intent(out) :: w(:), v(:,:)
    type(workspace) :: ws
    type(eigen_factor) :: f
    call ws%init(1)
    f = ws%eigen(a)
    call ws%destroy()
    w = f%values()
    v = f%vectors()
  end subroutine eig

  ! Complex eigenvalues of a general square matrix (numpy.linalg.eigvals).
  function eigvals(a) result(w)
    real(c_double), intent(in) :: a(:,:)
    complex(c_double_complex), allocatable :: w(:)
    type(workspace) :: ws
    call ws%init(1)
    w = ws%eigvals(a)
    call ws%destroy()
  end function eigvals

  ! Symmetric eigenpairs with real ascending `w`; reads the lower triangle
  ! unless `lower = .false.` (numpy.linalg.eigh, UPLO="L").
  subroutine eigh(a, w, v, lower)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable, intent(out) :: w(:), v(:,:)
    logical, intent(in), optional :: lower
    type(workspace) :: ws
    type(sym_eigen_factor) :: f
    logical :: lo
    lo = .true.; if (present(lower)) lo = lower
    call ws%init(1)
    f = ws%eigen_sym(a, lower=lo)
    call ws%destroy()
    w = f%values()
    v = f%vectors()
  end subroutine eigh

  ! Real ascending eigenvalues of a symmetric matrix (numpy.linalg.eigvalsh).
  function eigvalsh(a, lower) result(w)
    real(c_double), intent(in) :: a(:,:)
    logical, intent(in), optional :: lower
    real(c_double), allocatable :: w(:)
    type(workspace) :: ws
    logical :: lo
    lo = .true.; if (present(lower)) lo = lower
    call ws%init(1)
    w = ws%eigvals_sym(a, lower=lo)
    call ws%destroy()
  end function eigvalsh

  ! SVD factors with a == u(:, 1:k) * diag(s) * vh(1:k, :); square `u` and
  ! `vh` unless `full_matrices = .false.` (numpy.linalg.svd).
  subroutine svd(a, u, s, vh, full_matrices)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable, intent(out) :: u(:,:), s(:), vh(:,:)
    logical, intent(in), optional :: full_matrices
    type(workspace) :: ws
    type(svd_factor) :: f
    logical :: full
    full = .true.; if (present(full_matrices)) full = full_matrices
    call ws%init(1)
    f = ws%svd(a, full=full)
    call ws%destroy()
    u = f%u()
    s = f%s()
    vh = f%vt()
  end subroutine svd

  ! Singular values in descending order (numpy.linalg.svdvals).
  function svdvals(a) result(s)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable :: s(:)
    type(workspace) :: ws
    call ws%init(1)
    s = ws%svdvals(a)
    call ws%destroy()
  end function svdvals

  ! 2-norm condition number s(1) / s(k); +Inf when s(k) is exactly zero (numpy.linalg.cond).
  real(c_double) function cond(a) result(c)
    use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable :: s(:)
    s = svdvals(a)
    if (size(s) == 0) then
      print *, "jabr_numpy.cond: empty matrix"
      error stop 1
    end if
    if (s(size(s)) == 0.0_c_double) then
      c = ieee_value(c, ieee_positive_inf)
    else
      c = s(1) / s(size(s))
    end if
  end function cond

  ! Number of singular values above `tol` (default s(1) * max(m, n) * eps)
  ! (numpy.linalg.matrix_rank). An explicit `tol` must be non-negative.
  integer function matrix_rank(a, tol) result(r)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), intent(in), optional :: tol
    real(c_double), allocatable :: s(:)
    real(c_double) :: t
    if (present(tol)) then
      if (.not. (tol >= 0.0_c_double)) then
        print *, "jabr_numpy.matrix_rank: tol must be non-negative"
        error stop 1
      end if
    end if
    s = svdvals(a)
    r = 0
    if (size(s) == 0) return
    if (present(tol)) then
      t = tol
    else
      t = s(1) * real(max(size(a, 1), size(a, 2)), c_double) * epsilon(1.0_c_double)
    end if
    r = count(s > t)
  end function matrix_rank

  ! Moore-Penrose pseudo-inverse via the thin SVD; singular values at or below
  ! rcond * s(1) (default rcond = 1e-15, as in NumPy) are dropped
  ! (numpy.linalg.pinv). An explicit `rcond` must be non-negative.
  function pinv(a, rcond) result(x)
    real(c_double), intent(in) :: a(:,:)
    real(c_double), intent(in), optional :: rcond
    real(c_double), allocatable :: x(:,:)
    type(workspace) :: ws
    type(svd_factor) :: f
    real(c_double), allocatable :: v(:,:), s(:)
    real(c_double) :: rc, cutoff
    integer :: j
    if (present(rcond)) then
      if (.not. (rcond >= 0.0_c_double)) then
        print *, "jabr_numpy.pinv: rcond must be non-negative"
        error stop 1
      end if
      rc = rcond
    else
      rc = 1.0e-15_c_double
    end if
    call ws%init(1)
    f = ws%svd(a, full=.false.)
    s = f%s()
    v = f%v()
    cutoff = 0.0_c_double
    if (size(s) > 0) cutoff = rc * s(1)
    do j = 1, size(s)
      if (s(j) > cutoff) then
        v(:, j) = v(:, j) / s(j)
      else
        v(:, j) = 0.0_c_double
      end if
    end do
    x = ws%mul(v, transpose(f%u()))
    call ws%destroy()
  end function pinv

end module jabr_numpy

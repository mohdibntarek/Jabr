! Fortran bindings to Jabr's native Zig library (libjabr), f64 API.
!
! The module provides a Julia LinearAlgebra-style workspace API with factor
! objects (`chol = ws%cholesky(a)`, `x = chol%solve(b)`) and lower-level BLAS
! kernels.  The companion module `jabr_numpy` provides a NumPy-style API.
module jabr
  use, intrinsic :: iso_c_binding
  use jabr_c, only: c_jabr_matrix, c_jabr_vector, c_jabr_sparse_csc, &
                    JABR_OK, JABR_OUT_OF_MEMORY, JABR_DIMENSION_MISMATCH, &
                    JABR_INVALID_THREAD_COUNT, JABR_INVALID_ARGUMENT, &
                    JABR_SINGULAR, JABR_NOT_POSITIVE_DEFINITE, &
                    JABR_NO_CONVERGENCE, &
                    JABR_ROW_MAJOR, JABR_COL_MAJOR, &
                    JABR_OP_N, JABR_OP_T, JABR_OP_J, JABR_OP_C, &
                    c_ws_create => jabr_f64_workspace_create, &
                    c_ws_destroy => jabr_f64_workspace_destroy, &
                    c_ws_max_threads => jabr_f64_workspace_max_threads, &
                    c_gemm => jabr_f64_gemm, c_rankk => jabr_f64_rankk, &
                    c_rankk_null => jabr_f64_rankk_null, &
                    c_symm => jabr_f64_symm, c_trmm => jabr_f64_trmm, &
                    c_trsm => jabr_f64_trsm, c_gemmt => jabr_f64_gemmt, &
                    c_dotu => jabr_f64_dotu, c_dotc => jabr_f64_dotc, &
                    c_nrm2 => jabr_f64_nrm2, c_asum => jabr_f64_asum, &
                    c_iamax => jabr_f64_iamax, c_axpy => jabr_f64_axpy, &
                    c_axpby => jabr_f64_axpby, c_scal => jabr_f64_scal, &
                    c_copy => jabr_f64_copy, c_swap => jabr_f64_swap, &
                    c_rot => jabr_f64_rot, c_rotg => jabr_f64_rotg, &
                    c_gemv => jabr_f64_gemv, c_symv => jabr_f64_symv, &
                    c_trmv => jabr_f64_trmv, c_trsv => jabr_f64_trsv, &
                    c_ger => jabr_f64_ger, c_syr => jabr_f64_syr, &
                    c_syr2 => jabr_f64_syr2, &
                    c_cholesky => jabr_f64_cholesky_factor, &
                    c_lu => jabr_f64_lu_factor_0b, &
                    c_qr => jabr_f64_qr_factor_0b, &
                    c_ldlt => jabr_f64_ldlt_factor_0b, &
                    c_ldlt_unpivoted => jabr_f64_ldlt_unpivoted_factor_0b, &
                    c_eigen_sym => jabr_f64_eigen_sym, &
                    c_eigen_general => jabr_f64_eigen_general, &
                    c_svd => jabr_f64_svd_factor, &
                    c_sparse_cholesky => jabr_f64_sparse_cholesky_factor, &
                    c_sparse_ldlt => jabr_f64_sparse_ldlt_factor, &
                    c_sparse_lu => jabr_f64_sparse_lu_factor, &
                    c_sparse_qr => jabr_f64_sparse_qr_factor, &
                    c_sparse_solve => jabr_f64_sparse_factor_solve, &
                    c_sparse_free => jabr_f64_sparse_factor_free, &
                    c_version => jabr_version, c_has_type => jabr_has_type, &
                    c_scalar_size => jabr_scalar_size, &
                    c_scalar_align => jabr_scalar_align, &
                    c_status_string => jabr_status_string
  implicit none
  private

  public :: workspace, cholesky_factor, lu_factor, qr_factor, ldlt_factor, lq_factor
  public :: sym_eigen_factor, eigen_factor, svd_factor
  public :: sparse_csc, sparse_factor
  public :: jabr_sparse_from_dense
  public :: jabr_sparse_cholesky, jabr_sparse_ldlt, jabr_sparse_lu, jabr_sparse_qr
  public :: jabr_sparse_canonicalize
  public :: jabr_sparse_solve, jabr_sparse_free
  public :: jabr_version, jabr_has_type, jabr_scalar_size, jabr_scalar_align
  public :: jabr_status_string
  public :: JABR_OK, JABR_OUT_OF_MEMORY, JABR_DIMENSION_MISMATCH
  public :: JABR_INVALID_THREAD_COUNT, JABR_INVALID_ARGUMENT, JABR_SINGULAR
  public :: JABR_NOT_POSITIVE_DEFINITE, JABR_NO_CONVERGENCE
  public :: JABR_ROW_MAJOR, JABR_COL_MAJOR
  public :: JABR_OP_N, JABR_OP_T, JABR_OP_J, JABR_OP_C

  type :: workspace
    private
    type(c_ptr) :: ptr = c_null_ptr
    logical :: open = .false.
    integer :: configured_threads = 1
  contains
    procedure :: init => ws_init
    procedure :: destroy => ws_destroy
    procedure :: is_initialized => ws_is_initialized
    procedure :: max_threads => ws_max_threads
    procedure :: gemm => ws_gemm
    procedure :: gemmt => ws_gemmt
    procedure :: rankk => ws_rankk
    procedure :: symm => ws_symm
    procedure :: trmm => ws_trmm
    procedure :: trsm => ws_trsm
    procedure :: dot => ws_dot
    procedure :: dotc => ws_dotc
    procedure :: nrm2 => ws_nrm2
    procedure :: asum => ws_asum
    procedure :: iamax => ws_iamax
    procedure :: axpy => ws_axpy
    procedure :: axpby => ws_axpby
    procedure :: scal => ws_scal
    procedure :: copy => ws_copy
    procedure :: swap => ws_swap
    procedure :: rot => ws_rot
    procedure :: rotg => ws_rotg
    procedure :: gemv => ws_gemv
    procedure :: symv => ws_symv
    procedure :: trmv => ws_trmv
    procedure :: trsv => ws_trsv
    procedure :: ger => ws_ger
    procedure :: syr => ws_syr
    procedure :: syr2 => ws_syr2
    procedure :: mul => ws_mul
    procedure :: cholesky => ws_cholesky
    procedure :: lu => ws_lu
    procedure :: qr => ws_qr
    procedure :: ldlt => ws_ldlt
    procedure :: lq => ws_lq
    procedure :: eigen => ws_eigen
    procedure :: eigen_sym => ws_eigen_sym
    procedure :: svd => ws_svd
    procedure :: eigvals => ws_eigvals
    procedure :: eigvals_sym => ws_eigvals_sym
    procedure :: svdvals => ws_svdvals
    procedure :: solve_mat => ws_solve_mat
    procedure :: solve_vec => ws_solve_vec
    generic :: solve => solve_mat, solve_vec
    procedure :: inv => ws_inv
    procedure :: det => ws_det
    procedure :: solve_triangular_mat => ws_solve_triangular_mat
    procedure :: solve_triangular_vec => ws_solve_triangular_vec
    generic :: solve_triangular => solve_triangular_mat, solve_triangular_vec
  end type workspace

  type :: cholesky_factor
    private
    integer :: n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    real(c_double), allocatable :: factor(:,:)
  contains
    procedure :: l => chol_l
    procedure :: u => chol_u
    procedure :: factors => chol_factors
    procedure :: solve_mat => chol_solve_mat
    procedure :: solve_vec => chol_solve_vec
    generic :: solve => solve_mat, solve_vec
    procedure :: reconstruct => chol_reconstruct
    procedure :: det => chol_det
    procedure :: success => chol_success
    procedure :: info => chol_info
    procedure :: status => cholesky_status
  end type cholesky_factor

  type :: lu_factor
    private
    integer :: m = 0, n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    real(c_double), allocatable :: factor(:,:)
    integer, allocatable :: piv(:), perm(:)
  contains
    procedure :: l => lu_l
    procedure :: u => lu_u
    procedure :: factors => lu_factors
    procedure :: p => lu_p
    procedure :: ipiv => lu_ipiv
    procedure :: solve_mat => lu_solve_mat
    procedure :: solve_vec => lu_solve_vec
    generic :: solve => solve_mat, solve_vec
    procedure :: reconstruct => lu_reconstruct
    procedure :: det => lu_det
    procedure :: success => lu_success
    procedure :: info => lu_info
    procedure :: status => lu_status
  end type lu_factor

  type :: qr_factor
    private
    integer :: m = 0, n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    logical :: pivoted = .false.
    real(c_double), allocatable :: factor(:,:), tau(:)
    integer, allocatable :: piv(:)
  contains
    procedure :: q => qr_q
    procedure :: q_full => qr_q_full
    procedure :: r => qr_r
    procedure :: factors => qr_factors
    procedure :: tau_vec => qr_tau
    procedure :: p => qr_p
    procedure :: solve_mat => qr_solve_mat
    procedure :: solve_vec => qr_solve_vec
    generic :: solve => solve_mat, solve_vec
    procedure :: reconstruct => qr_reconstruct
    procedure :: det => qr_det
    procedure :: success => qr_success
    procedure :: info => qr_info
    procedure :: status => qr_status
  end type qr_factor

  type :: ldlt_factor
    private
    integer :: n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    real(c_double), allocatable :: l_data(:,:), d_data(:,:)
    integer, allocatable :: perm(:)
    logical, allocatable :: block2(:)
  contains
    procedure :: l => ldlt_l
    procedure :: d_matrix => ldlt_d
    procedure :: p => ldlt_p
    procedure :: block2_vec => ldlt_block2
    procedure :: solve_mat => ldlt_solve_mat
    procedure :: solve_vec => ldlt_solve_vec
    generic :: solve => solve_mat, solve_vec
    procedure :: reconstruct => ldlt_reconstruct
    procedure :: det => ldlt_det
    procedure :: success => ldlt_success
    procedure :: info => ldlt_info
    procedure :: status => ldlt_status
  end type ldlt_factor

  type :: lq_factor
    private
    integer :: m = 0, n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    type(qr_factor) :: qr
  contains
    procedure :: l => lq_l
    procedure :: q => lq_q
    procedure :: factors => lq_factors
    procedure :: solve_mat => lq_solve_mat
    procedure :: solve_vec => lq_solve_vec
    generic :: solve => solve_mat, solve_vec
    procedure :: reconstruct => lq_reconstruct
    procedure :: det => lq_det
    procedure :: success => lq_success
    procedure :: info => lq_info
    procedure :: status => lq_status
  end type lq_factor

  ! Symmetric eigendecomposition A = V * diag(w) * V^T (real ascending w).
  type :: sym_eigen_factor
    private
    integer :: n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    logical :: has_vectors = .false.
    real(c_double), allocatable :: w(:), v(:,:)
  contains
    procedure :: values => seig_values
    procedure :: vectors => seig_vectors
    procedure :: hermitian => seig_hermitian
    procedure :: reconstruct => seig_reconstruct
    procedure :: success => seig_success
    procedure :: info => seig_info
    procedure :: status => seig_status
  end type sym_eigen_factor

  ! General eigendecomposition A = V * diag(w) * inv(V) with complex w and V.
  type :: eigen_factor
    private
    integer :: n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    logical :: has_vectors = .false.
    complex(c_double_complex), allocatable :: w(:), v(:,:)
  contains
    procedure :: values => geig_values
    procedure :: vectors => geig_vectors
    procedure :: hermitian => geig_hermitian
    procedure :: reconstruct => geig_reconstruct
    procedure :: success => geig_success
    procedure :: info => geig_info
    procedure :: status => geig_status
  end type eigen_factor

  ! Singular value decomposition A = U * diag(S) * Vt (descending S).
  type :: svd_factor
    private
    integer :: m = 0, n = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    logical :: is_full = .false., has_vectors = .false.
    real(c_double), allocatable :: u_data(:,:), s_data(:), vt_data(:,:)
  contains
    procedure :: u => svd_u
    procedure :: s => svd_s
    procedure :: vt => svd_vt
    procedure :: v => svd_v
    procedure :: full => svd_full
    procedure :: reconstruct => svd_reconstruct
    procedure :: success => svd_success
    procedure :: info => svd_info
    procedure :: status => svd_status
  end type svd_factor

  ! Compressed sparse column matrix using the C ABI layout: `colptr` has
  ! `cols + 1` entries starting at 0, and `rowval` holds 0-based row indices
  ! strictly ascending within each column (canonical form). The factor
  ! constructors pass the arrays to libjabr in place (no copy); non-canonical
  ! input (unsorted or duplicate rows) gives status JABR_INVALID_ARGUMENT and a
  ! solve error naming `jabr_sparse_canonicalize`, which returns a sorted copy
  ! with duplicates summed.
  type :: sparse_csc
    integer :: rows = 0
    integer :: cols = 0
    integer :: nnz = 0
    integer(c_size_t), allocatable :: colptr(:)
    integer(c_size_t), allocatable :: rowval(:)
    real(c_double), allocatable :: data(:)
  end type sparse_csc

  ! The native handle, shared by every copy of a sparse_factor: assignment
  ! (g = f) copies only the pointer, so freeing through any copy clears it for
  ! all of them, and no copy can solve with or free the handle again. The
  ! small box itself is never deallocated (another copy may still point to it).
  type :: sparse_handle
    type(c_ptr) :: p = c_null_ptr
  end type sparse_handle

  ! Opaque handle to a native sparse direct factorization.
  type :: sparse_factor
    private
    type(sparse_handle), pointer :: handle => null()
    integer :: rows = 0
    integer :: cols = 0
    integer(c_int) :: raw_status = JABR_OK
    integer(c_size_t) :: info_count = 0
    logical :: noncanonical = .false.
    logical :: rejected = .false.
  contains
    procedure :: solve_vec => sparse_solve_vec
    procedure :: solve_mat => sparse_solve_mat
    generic :: solve => solve_vec, solve_mat
    procedure :: free => sparse_factor_free_method
    procedure :: success => sparse_success
    procedure :: info => sparse_info
    procedure :: status => sparse_status
  end type sparse_factor

  interface jabr_sparse_solve
    module procedure jabr_sparse_solve_vec, jabr_sparse_solve_mat
  end interface jabr_sparse_solve

contains

  ! ------------------------------------------------------------------
  ! Library information
  ! ------------------------------------------------------------------

  integer(c_int) function jabr_version() result(v)
    v = c_version()
  end function jabr_version

  logical function jabr_has_type(tag) result(yes)
    character(len=*), intent(in) :: tag
    yes = c_has_type(c_string(tag)) /= 0
  end function jabr_has_type

  integer function jabr_scalar_size(tag) result(n)
    character(len=*), intent(in) :: tag
    n = int(c_scalar_size(c_string(tag)))
  end function jabr_scalar_size

  integer function jabr_scalar_align(tag) result(n)
    character(len=*), intent(in) :: tag
    n = int(c_scalar_align(c_string(tag)))
  end function jabr_scalar_align

  function jabr_status_string(status) result(msg)
    integer(c_int), intent(in) :: status
    character(len=:), allocatable :: msg
    select case (status)
    case (JABR_OK)
      msg = "ok"
    case (JABR_OUT_OF_MEMORY)
      msg = "out of memory"
    case (JABR_DIMENSION_MISMATCH)
      msg = "dimension mismatch"
    case (JABR_INVALID_THREAD_COUNT)
      msg = "invalid thread count"
    case (JABR_INVALID_ARGUMENT)
      msg = "invalid argument"
    case (JABR_SINGULAR)
      msg = "singular matrix"
    case (JABR_NOT_POSITIVE_DEFINITE)
      msg = "matrix is not positive definite"
    case (JABR_NO_CONVERGENCE)
      msg = "iteration did not converge"
    case default
      msg = "unknown status"
    end select
  end function jabr_status_string

  ! ------------------------------------------------------------------
  ! Workspace lifecycle and low-level descriptors
  ! ------------------------------------------------------------------

  subroutine ws_init(self, max_threads, status)
    class(workspace), intent(inout) :: self
    integer, intent(in), optional :: max_threads
    integer(c_int), intent(out), optional :: status
    integer :: n
    type(c_ptr) :: p
    integer(c_int) :: st

    if (self%open) call self%destroy()
    n = 1
    if (present(max_threads)) n = max(1, max_threads)
    st = c_ws_create(int(n, c_size_t), p)
    if (st /= JABR_OK) then
      if (present(status)) then
        status = st
        return
      end if
      call fail("workspace init", st)
    end if
    self%ptr = p
    self%open = .true.
    self%configured_threads = n
    if (present(status)) status = JABR_OK
  end subroutine ws_init

  subroutine ws_destroy(self)
    class(workspace), intent(inout) :: self
    if (self%open) then
      call c_ws_destroy(self%ptr)
      self%ptr = c_null_ptr
      self%open = .false.
    end if
  end subroutine ws_destroy

  logical function ws_is_initialized(self) result(yes)
    class(workspace), intent(in) :: self
    yes = self%open
  end function ws_is_initialized

  integer function ws_max_threads(self) result(n)
    class(workspace), intent(in) :: self
    call require_open(self, "max_threads")
    n = int(c_ws_max_threads(self%ptr))
  end function ws_max_threads

  subroutine require_open(self, op)
    class(workspace), intent(in) :: self
    character(len=*), intent(in) :: op
    if (.not. self%open) call fail(op, JABR_INVALID_ARGUMENT)
  end subroutine require_open

  subroutine fail(op, status, info)
    character(len=*), intent(in) :: op
    integer(c_int), intent(in) :: status
    integer(c_size_t), intent(in), optional :: info
    print *, "jabr: ", trim(op), " failed with status ", status, &
      " (", trim(jabr_status_string(status)), ")"
    if (present(info)) then
      if (info /= 0) print *, "jabr: pivot/info = ", info
    end if
    error stop 1
  end subroutine fail

  subroutine check_status(op, status, info)
    character(len=*), intent(in) :: op
    integer(c_int), intent(in) :: status
    integer(c_size_t), intent(in), optional :: info
    if (status /= JABR_OK) then
      if (present(info)) then
        call fail(op, status, info)
      else
        call fail(op, status)
      end if
    end if
  end subroutine check_status

  function c_string(tag) result(buf)
    character(len=*), intent(in) :: tag
    character(kind=c_char, len=len(tag)+1) :: buf
    integer :: i
    do i = 1, len(tag)
      buf(i:i) = tag(i:i)
    end do
    buf(len(tag)+1:len(tag)+1) = c_null_char
  end function c_string

  ! Address of one array element (the dummy has TARGET, so the address is
  ! that of the caller's storage).
  integer(c_intptr_t) function elem_addr(x) result(addr)
    real(c_double), target, intent(in) :: x
    addr = transfer(c_loc(x), 0_c_intptr_t)
  end function elem_addr

  ! Describe a caller matrix in place (zero copy). `data` is assumed-shape
  ! without the CONTIGUOUS attribute, so a section such as a(1:m, 2:n) arrives
  ! as a descriptor of the caller's storage: no copy-in happens. Its element
  ! strides are read from element addresses. One dimension must have unit
  ! stride (column-major with leading dimension = column stride, or row-major
  ! for a pointer with unit column stride); anything else (e.g. a(1:m:2, :),
  ! or reversed sections) cannot be described by the C ABI and stops with an
  ! explicit message instead of being copied.
  subroutine matrix_desc(data, desc, op, what)
    real(c_double), target, intent(in) :: data(:,:)
    type(c_jabr_matrix), intent(out) :: desc
    character(len=*), intent(in), optional :: op, what
    integer(c_intptr_t) :: base, rs, cs
    integer(c_intptr_t), parameter :: es = c_sizeof(0.0_c_double)
    integer(c_size_t) :: rows, cols
    rows = int(size(data, 1), c_size_t)
    cols = int(size(data, 2), c_size_t)
    desc%rows = rows
    desc%cols = cols
    desc%ld = max(rows, 1_c_size_t)
    desc%layout = JABR_COL_MAJOR
    if (size(data) == 0) then
      desc%data = c_null_ptr
      return
    end if
    base = elem_addr(data(1, 1))
    rs = es; cs = int(rows, c_intptr_t) * es
    if (rows > 1) rs = elem_addr(data(2, 1)) - base
    if (cols > 1) cs = elem_addr(data(1, 2)) - base
    desc%data = c_loc(data(1, 1))
    if (rs == es .and. (cols == 1 .or. (cs > 0 .and. mod(cs, es) == 0 .and. &
        cs / es >= int(rows, c_intptr_t)))) then
      desc%layout = JABR_COL_MAJOR
      desc%ld = max(rows, 1_c_size_t)
      if (cols > 1) desc%ld = int(cs / es, c_size_t)
    else if (cs == es .and. (rows == 1 .or. (rs > 0 .and. mod(rs, es) == 0 .and. &
             rs / es >= int(cols, c_intptr_t)))) then
      desc%layout = JABR_ROW_MAJOR
      desc%ld = max(cols, 1_c_size_t)
      if (rows > 1) desc%ld = int(rs / es, c_size_t)
    else
      call layout_fail(op, what, rs / es, cs / es)
    end if
  end subroutine matrix_desc

  subroutine layout_fail(op, what, rs, cs)
    character(len=*), intent(in), optional :: op, what
    integer(c_intptr_t), intent(in) :: rs, cs
    character(len=64) :: name, arg
    name = "jabr"; if (present(op)) name = op
    arg = "matrix"; if (present(what)) arg = what
    print '(5a,i0,a,i0,a)', "jabr: ", trim(name), ": argument ", trim(arg), &
      " is an array section with element strides (", rs, ", ", cs, &
      ") that libjabr cannot describe"
    print '(a)', "jabr: one dimension must have unit stride and the other a positive " // &
      "stride >= that extent (e.g. a(1:m, 2:n) is fine; a(1:m:2, :) or reversed " // &
      "sections are not)."
    print '(a)', "jabr: Jabr never copies silently; copy the section into a " // &
      "contiguous array explicitly (tmp = a(...)), pass tmp and copy results back."
    call fail(trim(name), JABR_INVALID_ARGUMENT)
  end subroutine layout_fail

  ! Describe a caller vector in place (zero copy): any element stride of an
  ! array section, including negative ones, maps to the signed `inc`.
  subroutine vector_desc(data, desc)
    real(c_double), target, intent(in) :: data(:)
    type(c_jabr_vector), intent(out) :: desc
    integer(c_intptr_t), parameter :: es = c_sizeof(0.0_c_double)
    integer(c_intptr_t) :: inc
    integer :: n
    n = size(data)
    desc%len = int(n, c_size_t)
    desc%inc = 1
    if (n == 0) then
      desc%data = c_null_ptr
      return
    end if
    desc%data = c_loc(data(1))
    if (n > 1) then
      inc = (elem_addr(data(2)) - elem_addr(data(1))) / es
      desc%inc = inc
      ! The C ABI wants the lowest-addressed element for a negative stride.
      if (inc < 0) desc%data = c_loc(data(n))
    end if
  end subroutine vector_desc

  ! Whether a vector occupies contiguous, ascending storage (for C entry points
  ! that take a plain pointer, such as the sparse solve).
  logical function vector_contiguous(data) result(ok)
    real(c_double), target, intent(in) :: data(:)
    ok = .true.
    if (size(data) > 1) ok = elem_addr(data(2)) - elem_addr(data(1)) == &
      c_sizeof(0.0_c_double)
  end function vector_contiguous

  ! ------------------------------------------------------------------
  ! Level 3 BLAS and high-level workspace API
  ! ------------------------------------------------------------------

  subroutine ws_gemm(self, c, a, b, alpha, beta, op_a, op_b, threads)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: c(:,:)
    real(c_double), intent(in), target :: a(:,:), b(:,:)
    real(c_double), intent(in), optional :: alpha, beta
    integer, intent(in), optional :: op_a, op_b, threads
    type(c_jabr_matrix) :: ad, bd, cd
    real(c_double) :: al, be
    integer :: oa, ob, th
    integer(c_int) :: st

    call require_open(self, "gemm")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    be = 0.0_c_double; if (present(beta)) be = beta
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    ob = JABR_OP_N; if (present(op_b)) ob = op_b
    th = 1; if (present(threads)) th = threads
    call matrix_desc(a, ad, "gemm", "a")
    call matrix_desc(b, bd, "gemm", "b")
    call matrix_desc(c, cd, "gemm", "c")
    st = c_gemm(self%ptr, cd, ad, int(oa, c_int), bd, int(ob, c_int), al, be, &
                int(th, c_size_t))
    call check_status("gemm", st)
  end subroutine ws_gemm

  subroutine ws_gemmt(self, c, a, b, alpha, beta, upper, op_a, op_b, threads)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: c(:,:)
    real(c_double), intent(in), target :: a(:,:), b(:,:)
    real(c_double), intent(in), optional :: alpha, beta
    logical, intent(in), optional :: upper
    integer, intent(in), optional :: op_a, op_b, threads
    type(c_jabr_matrix) :: ad, bd, cd
    real(c_double) :: al, be
    integer :: oa, ob, th, up
    integer(c_int) :: st

    call require_open(self, "gemmt")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    be = 0.0_c_double; if (present(beta)) be = beta
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    ob = JABR_OP_N; if (present(op_b)) ob = op_b
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    th = 1; if (present(threads)) th = threads
    call matrix_desc(a, ad, "gemmt", "a")
    call matrix_desc(b, bd, "gemmt", "b")
    call matrix_desc(c, cd, "gemmt", "c")
    st = c_gemmt(self%ptr, cd, int(up, c_int), ad, int(oa, c_int), bd, &
                 int(ob, c_int), al, be, int(th, c_size_t))
    call check_status("gemmt", st)
  end subroutine ws_gemmt

  subroutine ws_rankk(self, c, a, b, alpha, beta, upper, hermitian, op_a, op_b, threads)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: c(:,:)
    real(c_double), intent(in), target :: a(:,:)
    real(c_double), intent(in), target, optional :: b(:,:)
    real(c_double), intent(in), optional :: alpha, beta
    logical, intent(in), optional :: upper, hermitian
    integer, intent(in), optional :: op_a, op_b, threads
    type(c_jabr_matrix) :: ad, bd, cd
    real(c_double) :: al, be
    integer :: oa, ob, th, up, herm
    integer(c_int) :: st

    call require_open(self, "rankk")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    be = 0.0_c_double; if (present(beta)) be = beta
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    ob = JABR_OP_N; if (present(op_b)) ob = op_b
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    herm = 0; if (present(hermitian)) then; if (hermitian) herm = 1; end if
    th = 1; if (present(threads)) th = threads
    call matrix_desc(a, ad, "rankk", "a")
    call matrix_desc(c, cd, "rankk", "c")
    if (present(b)) then
      call matrix_desc(b, bd, "rankk", "b")
      st = c_rankk(self%ptr, cd, int(up, c_int), int(herm, c_int), ad, &
                   int(oa, c_int), bd, int(ob, c_int), al, be, int(th, c_size_t))
    else
      st = c_rankk_null(self%ptr, cd, int(up, c_int), int(herm, c_int), ad, &
                        int(oa, c_int), c_null_ptr, int(ob, c_int), al, be, &
                        int(th, c_size_t))
    end if
    call check_status("rankk", st)
  end subroutine ws_rankk

  subroutine ws_symm(self, c, a, b, alpha, beta, upper, hermitian, conj_a, op_b, &
                     side_left, threads)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: c(:,:)
    real(c_double), intent(in), target :: a(:,:), b(:,:)
    real(c_double), intent(in), optional :: alpha, beta
    logical, intent(in), optional :: upper, hermitian, conj_a, side_left
    integer, intent(in), optional :: op_b, threads
    type(c_jabr_matrix) :: ad, bd, cd
    real(c_double) :: al, be
    integer :: ob, th, up, herm, ca, sl
    integer(c_int) :: st

    call require_open(self, "symm")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    be = 0.0_c_double; if (present(beta)) be = beta
    ob = JABR_OP_N; if (present(op_b)) ob = op_b
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    herm = 0; if (present(hermitian)) then; if (hermitian) herm = 1; end if
    ca = 0; if (present(conj_a)) then; if (conj_a) ca = 1; end if
    sl = 1; if (present(side_left)) then; if (.not. side_left) sl = 0; end if
    th = 1; if (present(threads)) th = threads
    call matrix_desc(a, ad, "symm", "a")
    call matrix_desc(b, bd, "symm", "b")
    call matrix_desc(c, cd, "symm", "c")
    st = c_symm(self%ptr, cd, ad, int(up, c_int), int(herm, c_int), &
                int(ca, c_int), bd, int(ob, c_int), al, be, int(sl, c_int), &
                int(th, c_size_t))
    call check_status("symm", st)
  end subroutine ws_symm

  subroutine ws_trmm(self, a, x, alpha, upper, op_a, unit, side_left, threads)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    real(c_double), intent(inout), target :: x(:,:)
    real(c_double), intent(in), optional :: alpha
    logical, intent(in), optional :: upper, unit, side_left
    integer, intent(in), optional :: op_a, threads
    type(c_jabr_matrix) :: ad, xd
    real(c_double) :: al
    integer :: oa, th, up, un, sl
    integer(c_int) :: st

    call require_open(self, "trmm")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    un = 0; if (present(unit)) then; if (unit) un = 1; end if
    sl = 1; if (present(side_left)) then; if (.not. side_left) sl = 0; end if
    th = 1; if (present(threads)) th = threads
    call matrix_desc(a, ad, "trmm", "a")
    call matrix_desc(x, xd, "trmm", "x")
    st = c_trmm(self%ptr, ad, int(up, c_int), int(oa, c_int), int(un, c_int), &
                xd, al, int(sl, c_int), int(th, c_size_t))
    call check_status("trmm", st)
  end subroutine ws_trmm

  subroutine ws_trsm(self, a, x, alpha, upper, op_a, unit, side_left, threads)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    real(c_double), intent(inout), target :: x(:,:)
    real(c_double), intent(in), optional :: alpha
    logical, intent(in), optional :: upper, unit, side_left
    integer, intent(in), optional :: op_a, threads
    type(c_jabr_matrix) :: ad, xd
    real(c_double) :: al
    integer :: oa, th, up, un, sl
    integer(c_int) :: st

    call require_open(self, "trsm")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    un = 0; if (present(unit)) then; if (unit) un = 1; end if
    sl = 1; if (present(side_left)) then; if (.not. side_left) sl = 0; end if
    th = 1; if (present(threads)) th = threads
    call matrix_desc(a, ad, "trsm", "a")
    call matrix_desc(x, xd, "trsm", "x")
    st = c_trsm(self%ptr, ad, int(up, c_int), int(oa, c_int), int(un, c_int), &
                xd, al, int(sl, c_int), int(th, c_size_t))
    call check_status("trsm", st)
  end subroutine ws_trsm

  subroutine ws_dot(self, x, y, out)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: x(:), y(:)
    real(c_double), intent(out) :: out
    type(c_jabr_vector) :: xd, yd
    integer(c_int) :: st
    call require_open(self, "dot")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_dotu(xd, yd, out)
    call check_status("dot", st)
  end subroutine ws_dot

  subroutine ws_dotc(self, x, y, out)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: x(:), y(:)
    real(c_double), intent(out) :: out
    type(c_jabr_vector) :: xd, yd
    integer(c_int) :: st
    call require_open(self, "dotc")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_dotc(xd, yd, out)
    call check_status("dotc", st)
  end subroutine ws_dotc

  subroutine ws_nrm2(self, x, out)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: x(:)
    real(c_double), intent(out) :: out
    type(c_jabr_vector) :: xd
    integer(c_int) :: st
    call require_open(self, "nrm2")
    call vector_desc(x, xd)
    st = c_nrm2(xd, out)
    call check_status("nrm2", st)
  end subroutine ws_nrm2

  subroutine ws_asum(self, x, out)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: x(:)
    real(c_double), intent(out) :: out
    type(c_jabr_vector) :: xd
    integer(c_int) :: st
    call require_open(self, "asum")
    call vector_desc(x, xd)
    st = c_asum(xd, out)
    call check_status("asum", st)
  end subroutine ws_asum

  subroutine ws_iamax(self, x, out)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: x(:)
    integer, intent(out) :: out
    type(c_jabr_vector) :: xd
    integer(c_size_t) :: tmp
    integer(c_int) :: st
    call require_open(self, "iamax")
    call vector_desc(x, xd)
    st = c_iamax(xd, tmp)
    call check_status("iamax", st)
    out = int(tmp)
  end subroutine ws_iamax

  subroutine ws_axpy(self, alpha, x, y)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: alpha, x(:)
    real(c_double), intent(inout), target :: y(:)
    type(c_jabr_vector) :: xd, yd
    integer(c_int) :: st
    call require_open(self, "axpy")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_axpy(alpha, xd, yd)
    call check_status("axpy", st)
  end subroutine ws_axpy

  subroutine ws_axpby(self, alpha, x, beta, y)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: alpha, beta, x(:)
    real(c_double), intent(inout), target :: y(:)
    type(c_jabr_vector) :: xd, yd
    integer(c_int) :: st
    call require_open(self, "axpby")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_axpby(alpha, xd, beta, yd)
    call check_status("axpby", st)
  end subroutine ws_axpby

  subroutine ws_scal(self, alpha, x)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: alpha
    real(c_double), intent(inout), target :: x(:)
    type(c_jabr_vector) :: xd
    integer(c_int) :: st
    call require_open(self, "scal")
    call vector_desc(x, xd)
    st = c_scal(alpha, xd)
    call check_status("scal", st)
  end subroutine ws_scal

  subroutine ws_copy(self, x, y)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: x(:)
    real(c_double), intent(inout), target :: y(:)
    type(c_jabr_vector) :: xd, yd
    integer(c_int) :: st
    call require_open(self, "copy")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_copy(xd, yd)
    call check_status("copy", st)
  end subroutine ws_copy

  subroutine ws_swap(self, x, y)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: x(:), y(:)
    type(c_jabr_vector) :: xd, yd
    integer(c_int) :: st
    call require_open(self, "swap")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_swap(xd, yd)
    call check_status("swap", st)
  end subroutine ws_swap

  subroutine ws_rot(self, x, y, c, s)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: x(:), y(:)
    real(c_double), intent(in) :: c, s
    type(c_jabr_vector) :: xd, yd
    integer(c_int) :: st
    call require_open(self, "rot")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_rot(xd, yd, c, s)
    call check_status("rot", st)
  end subroutine ws_rot

  subroutine ws_rotg(self, a, b, c, s)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout) :: a
    real(c_double), intent(in) :: b
    real(c_double), intent(out) :: c, s
    integer(c_int) :: st
    call require_open(self, "rotg")
    st = c_rotg(a, b, c, s)
    call check_status("rotg", st)
  end subroutine ws_rotg

  subroutine ws_gemv(self, a, x, y, alpha, beta, op_a)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:), x(:)
    real(c_double), intent(inout), target :: y(:)
    real(c_double), intent(in), optional :: alpha, beta
    integer, intent(in), optional :: op_a
    type(c_jabr_matrix) :: ad
    type(c_jabr_vector) :: xd, yd
    real(c_double) :: al, be
    integer :: oa
    integer(c_int) :: st
    call require_open(self, "gemv")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    be = 0.0_c_double; if (present(beta)) be = beta
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    call matrix_desc(a, ad, "gemv", "a")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_gemv(ad, int(oa, c_int), xd, yd, al, be)
    call check_status("gemv", st)
  end subroutine ws_gemv

  subroutine ws_symv(self, a, x, y, alpha, beta, upper, hermitian, conj_a)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:), x(:)
    real(c_double), intent(inout), target :: y(:)
    real(c_double), intent(in), optional :: alpha, beta
    logical, intent(in), optional :: upper, hermitian, conj_a
    type(c_jabr_matrix) :: ad
    type(c_jabr_vector) :: xd, yd
    real(c_double) :: al, be
    integer :: up, herm, ca
    integer(c_int) :: st
    call require_open(self, "symv")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    be = 0.0_c_double; if (present(beta)) be = beta
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    herm = 0; if (present(hermitian)) then; if (hermitian) herm = 1; end if
    ca = 0; if (present(conj_a)) then; if (conj_a) ca = 1; end if
    call matrix_desc(a, ad, "symv", "a")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_symv(ad, int(up, c_int), int(herm, c_int), int(ca, c_int), xd, yd, al, be)
    call check_status("symv", st)
  end subroutine ws_symv

  subroutine ws_trmv(self, a, x, upper, op_a, unit)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    real(c_double), intent(inout), target :: x(:)
    logical, intent(in), optional :: upper, unit
    integer, intent(in), optional :: op_a
    type(c_jabr_matrix) :: ad
    type(c_jabr_vector) :: xd
    integer :: up, oa, un
    integer(c_int) :: st
    call require_open(self, "trmv")
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    un = 0; if (present(unit)) then; if (unit) un = 1; end if
    call matrix_desc(a, ad, "trmv", "a")
    call vector_desc(x, xd)
    st = c_trmv(ad, int(up, c_int), int(oa, c_int), int(un, c_int), xd)
    call check_status("trmv", st)
  end subroutine ws_trmv

  subroutine ws_trsv(self, a, x, upper, op_a, unit)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    real(c_double), intent(inout), target :: x(:)
    logical, intent(in), optional :: upper, unit
    integer, intent(in), optional :: op_a
    type(c_jabr_matrix) :: ad
    type(c_jabr_vector) :: xd
    integer :: up, oa, un
    integer(c_int) :: st
    call require_open(self, "trsv")
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    oa = JABR_OP_N; if (present(op_a)) oa = op_a
    un = 0; if (present(unit)) then; if (unit) un = 1; end if
    call matrix_desc(a, ad, "trsv", "a")
    call vector_desc(x, xd)
    st = c_trsv(ad, int(up, c_int), int(oa, c_int), int(un, c_int), xd)
    call check_status("trsv", st)
  end subroutine ws_trsv

  subroutine ws_ger(self, a, x, y, alpha, conj_y)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: a(:,:)
    real(c_double), intent(in), target :: x(:), y(:)
    real(c_double), intent(in), optional :: alpha
    logical, intent(in), optional :: conj_y
    type(c_jabr_matrix) :: ad
    type(c_jabr_vector) :: xd, yd
    real(c_double) :: al
    integer :: cy
    integer(c_int) :: st
    call require_open(self, "ger")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    cy = 0; if (present(conj_y)) then; if (conj_y) cy = 1; end if
    call matrix_desc(a, ad, "ger", "a")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_ger(ad, xd, yd, al, int(cy, c_int))
    call check_status("ger", st)
  end subroutine ws_ger

  subroutine ws_syr(self, a, x, alpha, upper, hermitian)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: a(:,:)
    real(c_double), intent(in), target :: x(:)
    real(c_double), intent(in), optional :: alpha
    logical, intent(in), optional :: upper, hermitian
    type(c_jabr_matrix) :: ad
    type(c_jabr_vector) :: xd
    real(c_double) :: al
    integer :: up, herm
    integer(c_int) :: st
    call require_open(self, "syr")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    herm = 0; if (present(hermitian)) then; if (hermitian) herm = 1; end if
    call matrix_desc(a, ad, "syr", "a")
    call vector_desc(x, xd)
    st = c_syr(ad, int(up, c_int), int(herm, c_int), xd, al)
    call check_status("syr", st)
  end subroutine ws_syr

  subroutine ws_syr2(self, a, x, y, alpha, upper, hermitian)
    class(workspace), intent(in) :: self
    real(c_double), intent(inout), target :: a(:,:)
    real(c_double), intent(in), target :: x(:), y(:)
    real(c_double), intent(in), optional :: alpha
    logical, intent(in), optional :: upper, hermitian
    type(c_jabr_matrix) :: ad
    type(c_jabr_vector) :: xd, yd
    real(c_double) :: al
    integer :: up, herm
    integer(c_int) :: st
    call require_open(self, "syr2")
    al = 1.0_c_double; if (present(alpha)) al = alpha
    up = 1; if (present(upper)) then; if (.not. upper) up = 0; end if
    herm = 0; if (present(hermitian)) then; if (hermitian) herm = 1; end if
    call matrix_desc(a, ad, "syr2", "a")
    call vector_desc(x, xd)
    call vector_desc(y, yd)
    st = c_syr2(ad, int(up, c_int), int(herm, c_int), xd, yd, al)
    call check_status("syr2", st)
  end subroutine ws_syr2

  function ws_mul(self, a, b) result(c)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:), b(:,:)
    real(c_double), allocatable :: c(:,:)
    allocate(c(size(a, 1), size(b, 2)))
    c = 0.0_c_double
    call self%gemm(c, a, b)
  end function ws_mul

  function ws_cholesky(self, a) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    type(cholesky_factor) :: f

    real(c_double), allocatable, target :: raw(:,:)
    type(c_jabr_matrix) :: ad, fd
    integer :: n
    integer(c_size_t) :: info
    integer(c_int) :: st

    call require_open(self, "cholesky")
    n = size(a, 1)
    f%n = n
    allocate(f%factor(max(1, n), max(1, n)))
    f%factor = 0.0_c_double
    if (size(a, 1) /= size(a, 2)) then
      f%raw_status = JABR_DIMENSION_MISMATCH
      f%factor = 0.0_c_double
      return
    end if
    allocate(raw(n, n))
    raw = 0.0_c_double
    call matrix_desc(a, ad, "cholesky", "a")
    call matrix_desc(raw, fd)
    st = c_cholesky(self%ptr, ad, fd, 1_c_int, 1_c_int, 1_c_int, &
                    1_c_size_t, info)
    f%raw_status = st
    f%info_count = info
    f%factor(1:n, 1:n) = raw
  end function ws_cholesky

  function ws_lu(self, a, check) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    !> With check = .false. a singular matrix is factored to completion and
    !> reported through info() instead of status JABR_SINGULAR. Either way the
    !> factor is complete, so det() of a singular matrix is 0 (or NaN when a
    !> pivot is NaN, or a zero pivot meets an infinite one).
    logical, intent(in), optional :: check
    type(lu_factor) :: f
    integer(c_int) :: check_flag

    real(c_double), allocatable, target :: raw(:,:)
    integer(c_size_t), allocatable :: cpiv(:)
    type(c_jabr_matrix) :: ad, od
    integer :: m, n, k, i, q
    integer(c_size_t) :: info
    integer(c_int) :: st

    call require_open(self, "lu")
    m = size(a, 1); n = size(a, 2); k = min(m, n)
    f%m = m; f%n = n
    allocate(f%factor(max(1, m), max(1, n)))
    f%factor = 0.0_c_double
    allocate(f%piv(max(1, k)), f%perm(m))
    f%piv = 0
    do i = 1, m
      f%perm(i) = i - 1
    end do
    allocate(raw(m, n), cpiv(max(1, k)))
    raw = 0.0_c_double
    cpiv = 0
    call matrix_desc(a, ad, "lu", "a")
    call matrix_desc(raw, od)
    check_flag = 1_c_int
    if (present(check)) then
      if (.not. check) check_flag = 0_c_int
    end if
    ! Always factor to completion (libjabr's checked LU stops at the first
    ! zero pivot); a requested check reports that pivot as JABR_SINGULAR, as
    ! libjabr would, but det() still reads the full factor.
    st = c_lu(self%ptr, ad, od, cpiv, 0_c_int, 1_c_size_t, info)
    if (st == JABR_OK .and. check_flag /= 0_c_int .and. info /= 0_c_size_t) st = JABR_SINGULAR
    f%raw_status = st
    f%info_count = info
    f%factor(1:m, 1:n) = raw
    do i = 1, k
      f%piv(i) = int(cpiv(i))
      q = f%piv(i)
      if (q >= 0 .and. q < m) then
        q = f%perm(i)
        f%perm(i) = f%perm(f%piv(i) + 1)
        f%perm(f%piv(i) + 1) = q
      end if
    end do
  end function ws_lu

  function ws_qr(self, a, pivot) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    logical, intent(in), optional :: pivot
    type(qr_factor) :: f

    real(c_double), allocatable, target :: raw(:,:), ctau(:)
    integer(c_size_t), allocatable :: cpiv(:)
    type(c_jabr_matrix) :: ad, od
    integer :: m, n, k, i
    integer(c_size_t) :: info
    integer(c_int) :: st
    logical :: piv

    call require_open(self, "qr")
    piv = .false.; if (present(pivot)) piv = pivot
    m = size(a, 1); n = size(a, 2); k = min(m, n)
    f%m = m; f%n = n; f%pivoted = piv
    allocate(f%factor(max(1, m), max(1, n)), f%tau(max(1, k)), f%piv(max(1, n)))
    f%factor = 0.0_c_double; f%tau = 0.0_c_double; f%piv = 0
    allocate(raw(m, n), ctau(max(1, k)), cpiv(max(1, n)))
    raw = 0.0_c_double; ctau = 0.0_c_double; cpiv = 0
    call matrix_desc(a, ad, "qr", "a")
    call matrix_desc(raw, od)
    st = c_qr(self%ptr, ad, od, ctau, cpiv, merge(1_c_int, 0_c_int, piv), &
              1_c_size_t, info)
    f%raw_status = st
    f%info_count = info
    f%factor(1:m, 1:n) = raw
    do i = 1, k
      f%tau(i) = ctau(i)
    end do
    do i = 1, n
      f%piv(i) = int(cpiv(i))
    end do
  end function ws_qr

  function ws_ldlt(self, a, unpivoted) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    logical, intent(in), optional :: unpivoted
    type(ldlt_factor) :: f

    real(c_double), allocatable, target :: lraw(:,:), draw(:,:)
    integer(c_size_t), allocatable :: cperm(:)
    integer(c_signed_char), allocatable :: cblock(:)
    type(c_jabr_matrix) :: ad, ld, dd
    integer :: n, i
    integer(c_size_t) :: info
    integer(c_int) :: st
    logical :: unpiv

    call require_open(self, "ldlt")
    unpiv = .false.; if (present(unpivoted)) unpiv = unpivoted
    n = size(a, 1)
    f%n = n
    allocate(f%l_data(max(1, n), max(1, n)), f%d_data(max(1, n), max(1, n)))
    allocate(f%perm(max(1, n)), f%block2(max(1, n)))
    f%l_data = 0.0_c_double; f%d_data = 0.0_c_double
    f%perm = 0; f%block2 = .false.
    if (size(a, 1) /= size(a, 2)) then
      f%raw_status = JABR_DIMENSION_MISMATCH
      return
    end if
    allocate(lraw(n, n), draw(n, n), cperm(max(1, n)), cblock(max(1, n)))
    lraw = 0.0_c_double; draw = 0.0_c_double; cperm = 0; cblock = 0
    call matrix_desc(a, ad, "ldlt", "a")
    call matrix_desc(lraw, ld)
    call matrix_desc(draw, dd)
    if (unpiv) then
      st = c_ldlt_unpivoted(self%ptr, ad, ld, dd, cperm, cblock, 1_c_int, &
                            0_c_int, 1_c_int, 1_c_size_t, info)
    else
      st = c_ldlt(self%ptr, ad, ld, dd, cperm, cblock, 1_c_int, 0_c_int, &
                  1_c_int, 1_c_size_t, info)
    end if
    f%raw_status = st
    f%info_count = info
    f%l_data(1:n, 1:n) = lraw
    f%d_data(1:n, 1:n) = draw
    do i = 1, n
      f%perm(i) = int(cperm(i))
      f%block2(i) = cblock(i) /= 0
    end do
  end function ws_ldlt

  function ws_lq(self, a) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:)
    type(lq_factor) :: f
    call require_open(self, "lq")
    f%m = size(a, 1); f%n = size(a, 2)
    f%qr = self%qr(transpose(a), .false.)
    f%raw_status = f%qr%raw_status
    f%info_count = f%qr%info_count
  end function ws_lq

  ! ------------------------------------------------------------------
  ! Spectral decompositions
  ! ------------------------------------------------------------------

  ! Symmetric eigendecomposition reading the upper triangle unless `lower`.
  ! `vectors = .false.` computes eigenvalues only.
  function ws_eigen_sym(self, a, lower, vectors) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    logical, intent(in), optional :: lower, vectors
    type(sym_eigen_factor) :: f

    real(c_double), allocatable, target :: vraw(:,:)
    type(c_jabr_matrix), target :: ad, vd
    type(c_ptr) :: vp
    integer :: n
    integer(c_size_t) :: info
    logical :: lo

    call require_open(self, "eigen_sym")
    lo = .false.; if (present(lower)) lo = lower
    f%has_vectors = .true.; if (present(vectors)) f%has_vectors = vectors
    n = size(a, 1)
    f%n = n
    allocate(f%w(n))
    f%w = 0.0_c_double
    if (size(a, 1) /= size(a, 2)) then
      f%raw_status = JABR_DIMENSION_MISMATCH
      return
    end if
    call matrix_desc(a, ad, "eigen_sym", "a")
    vp = c_null_ptr
    if (f%has_vectors) then
      allocate(vraw(n, n))
      vraw = 0.0_c_double
      call matrix_desc(vraw, vd)
      vp = c_loc(vd)
    end if
    f%raw_status = c_eigen_sym(self%ptr, ad, f%w, vp, merge(0_c_int, 1_c_int, lo), &
                               1_c_int, 1_c_size_t, info)
    f%info_count = info
    if (f%has_vectors) call move_alloc(vraw, f%v)
  end function ws_eigen_sym

  ! General eigendecomposition with complex eigenvalues and eigenvectors.
  function ws_eigen(self, a, vectors) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    logical, intent(in), optional :: vectors
    type(eigen_factor) :: f
    complex(c_double_complex), allocatable, target :: vraw(:,:)
    type(c_jabr_matrix), target :: ad, vd
    type(c_ptr) :: vp
    integer :: n
    integer(c_size_t) :: info

    call require_open(self, "eigen")
    f%has_vectors = .true.; if (present(vectors)) f%has_vectors = vectors
    n = size(a, 1)
    f%n = n
    allocate(f%w(n))
    f%w = (0.0_c_double, 0.0_c_double)
    if (size(a, 1) /= size(a, 2)) then
      f%raw_status = JABR_DIMENSION_MISMATCH
      return
    end if
    call matrix_desc(a, ad, "eigen", "a")
    vp = c_null_ptr
    if (f%has_vectors) then
      allocate(vraw(n, n))
      vraw = (0.0_c_double, 0.0_c_double)
      vd%rows = int(n, c_size_t); vd%cols = vd%rows; vd%ld = vd%rows
      vd%layout = JABR_COL_MAJOR
      vd%data = c_null_ptr
      if (n > 0) vd%data = c_loc(vraw(1, 1))
      vp = c_loc(vd)
    end if
    f%raw_status = c_eigen_general(self%ptr, ad, f%w, vp, 1_c_size_t, info)
    f%info_count = info
    if (f%has_vectors) call move_alloc(vraw, f%v)
  end function ws_eigen

  ! Singular value decomposition; thin unless `full`, values only when
  ! `vectors = .false.`.
  function ws_svd(self, a, full, vectors) result(f)
    class(workspace), intent(in) :: self
    real(c_double), intent(in), target :: a(:,:)
    logical, intent(in), optional :: full, vectors
    type(svd_factor) :: f

    real(c_double), allocatable, target :: uraw(:,:), vraw(:,:)
    type(c_jabr_matrix), target :: ad, ud, vd
    type(c_ptr) :: up, vp
    integer :: m, n, k
    integer(c_size_t) :: info

    call require_open(self, "svd")
    f%is_full = .false.; if (present(full)) f%is_full = full
    f%has_vectors = .true.; if (present(vectors)) f%has_vectors = vectors
    m = size(a, 1); n = size(a, 2); k = min(m, n)
    f%m = m; f%n = n
    allocate(f%s_data(k))
    f%s_data = 0.0_c_double
    call matrix_desc(a, ad, "svd", "a")
    up = c_null_ptr; vp = c_null_ptr
    if (f%has_vectors) then
      allocate(uraw(m, merge(m, k, f%is_full)), vraw(merge(n, k, f%is_full), n))
      uraw = 0.0_c_double; vraw = 0.0_c_double
      call matrix_desc(uraw, ud)
      call matrix_desc(vraw, vd)
      up = c_loc(ud); vp = c_loc(vd)
    end if
    f%raw_status = c_svd(self%ptr, ad, up, f%s_data, vp, merge(1_c_int, 0_c_int, f%is_full), &
                         1_c_size_t, info)
    f%info_count = info
    if (f%has_vectors) then
      call move_alloc(uraw, f%u_data)
      call move_alloc(vraw, f%vt_data)
    end if
  end function ws_svd

  ! Complex eigenvalues of a general square matrix.
  function ws_eigvals(self, a) result(w)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:)
    complex(c_double_complex), allocatable :: w(:)
    type(eigen_factor) :: f
    f = self%eigen(a, vectors=.false.)
    w = f%values()
  end function ws_eigvals

  ! Real ascending eigenvalues of a symmetric matrix.
  function ws_eigvals_sym(self, a, lower) result(w)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:)
    logical, intent(in), optional :: lower
    real(c_double), allocatable :: w(:)
    type(sym_eigen_factor) :: f
    f = self%eigen_sym(a, lower=lower, vectors=.false.)
    w = f%values()
  end function ws_eigvals_sym

  ! Singular values in descending order.
  function ws_svdvals(self, a) result(s)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable :: s(:)
    type(svd_factor) :: f
    f = self%svd(a, vectors=.false.)
    s = f%s()
  end function ws_svdvals

  function ws_solve_mat(self, a, b) result(x)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:), b(:,:)
    real(c_double), allocatable :: x(:,:)
    type(lu_factor) :: f
    f = self%lu(a)
    x = f%solve(b)
  end function ws_solve_mat

  function ws_solve_vec(self, a, b) result(x)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:), b(:)
    real(c_double), allocatable :: x(:)
    type(lu_factor) :: f
    f = self%lu(a)
    x = f%solve(b)
  end function ws_solve_vec

  function ws_inv(self, a) result(x)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:)
    real(c_double), allocatable :: x(:,:)
    integer :: n, i
    n = size(a, 1)
    allocate(x(n, n))
    x = 0.0_c_double
    do i = 1, n
      x(i, i) = 1.0_c_double
    end do
    x = self%solve(a, x)
  end function ws_inv

  function ws_det(self, a) result(d)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:)
    real(c_double) :: d
    type(lu_factor) :: f
    ! Unchecked, so a singular matrix is factored to completion (a NaN in a
    ! later pivot still gives NaN) and its determinant is read from the result.
    f = self%lu(a, check=.false.)
    d = f%det()
  end function ws_det

  function ws_solve_triangular_mat(self, a, b, lower, op, unit) result(x)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:), b(:,:)
    logical, intent(in), optional :: lower, unit
    integer, intent(in), optional :: op
    real(c_double), allocatable :: x(:,:)
    logical :: lo, un
    integer :: o
    lo = .false.; if (present(lower)) lo = lower
    un = .false.; if (present(unit)) un = unit
    o = JABR_OP_N; if (present(op)) o = op
    allocate(x(size(b, 1), size(b, 2)))
    x = b
    call self%trsm(a, x, upper=.not. lo, op_a=o, unit=un, side_left=.true., threads=1)
  end function ws_solve_triangular_mat

  function ws_solve_triangular_vec(self, a, b, lower, op, unit) result(x)
    class(workspace), intent(in) :: self
    real(c_double), intent(in) :: a(:,:), b(:)
    logical, intent(in), optional :: lower, unit
    integer, intent(in), optional :: op
    real(c_double), allocatable :: x(:)
    real(c_double), allocatable :: work(:,:)
    logical :: lo, un
    integer :: o, i, n
    lo = .false.; if (present(lower)) lo = lower
    un = .false.; if (present(unit)) un = unit
    o = JABR_OP_N; if (present(op)) o = op
    n = size(a, 1)
    if (size(a, 2) /= n) call fail("solve_triangular", JABR_DIMENSION_MISMATCH)
    if (size(b) /= n) call fail("solve_triangular", JABR_DIMENSION_MISMATCH)
    allocate(work(n, 1))
    do i = 1, n
      work(i, 1) = b(i)
    end do
    call self%trsm(a, work, upper=.not. lo, op_a=o, unit=un, side_left=.true., threads=1)
    allocate(x(n))
    x = work(:, 1)
  end function ws_solve_triangular_vec

  ! ------------------------------------------------------------------
  ! Factor helpers
  ! ------------------------------------------------------------------

  integer function cholesky_status(self) result(st)
    class(cholesky_factor), intent(in) :: self
    st = self%raw_status
  end function cholesky_status

  integer function lu_status(self) result(st)
    class(lu_factor), intent(in) :: self
    st = self%raw_status
  end function lu_status

  integer function qr_status(self) result(st)
    class(qr_factor), intent(in) :: self
    st = self%raw_status
  end function qr_status

  integer function ldlt_status(self) result(st)
    class(ldlt_factor), intent(in) :: self
    st = self%raw_status
  end function ldlt_status

  integer function lq_status(self) result(st)
    class(lq_factor), intent(in) :: self
    st = self%raw_status
  end function lq_status

  logical function chol_success(self) result(ok)
    class(cholesky_factor), intent(in) :: self
    ! A nonzero info (an unchecked factor past a zero pivot) is a failed
    ! factor too: it does not represent A and its solves are meaningless.
    ok = self%raw_status == JABR_OK .and. self%info_count == 0
  end function chol_success

  integer function chol_info(self) result(n)
    class(cholesky_factor), intent(in) :: self
    n = int(self%info_count)
  end function chol_info

  logical function lu_success(self) result(ok)
    class(lu_factor), intent(in) :: self
    ! A nonzero info (an unchecked factor past a zero pivot) is a failed
    ! factor too: it does not represent A and its solves are meaningless.
    ok = self%raw_status == JABR_OK .and. self%info_count == 0
  end function lu_success

  integer function lu_info(self) result(n)
    class(lu_factor), intent(in) :: self
    n = int(self%info_count)
  end function lu_info

  logical function qr_success(self) result(ok)
    class(qr_factor), intent(in) :: self
    ! A nonzero info (an unchecked factor past a zero pivot) is a failed
    ! factor too: it does not represent A and its solves are meaningless.
    ok = self%raw_status == JABR_OK .and. self%info_count == 0
  end function qr_success

  integer function qr_info(self) result(n)
    class(qr_factor), intent(in) :: self
    n = int(self%info_count)
  end function qr_info

  logical function ldlt_success(self) result(ok)
    class(ldlt_factor), intent(in) :: self
    ! A nonzero info (an unchecked factor past a zero pivot) is a failed
    ! factor too: it does not represent A and its solves are meaningless.
    ok = self%raw_status == JABR_OK .and. self%info_count == 0
  end function ldlt_success

  integer function ldlt_info(self) result(n)
    class(ldlt_factor), intent(in) :: self
    n = int(self%info_count)
  end function ldlt_info

  logical function lq_success(self) result(ok)
    class(lq_factor), intent(in) :: self
    ! A nonzero info (an unchecked factor past a zero pivot) is a failed
    ! factor too: it does not represent A and its solves are meaningless.
    ok = self%raw_status == JABR_OK .and. self%info_count == 0
  end function lq_success

  integer function lq_info(self) result(n)
    class(lq_factor), intent(in) :: self
    n = int(self%info_count)
  end function lq_info

  subroutine require_success(self, op)
    class(*), intent(in) :: self
    character(len=*), intent(in) :: op
    select type (self)
    ! A factorization with a nonzero info (e.g. an unchecked LU of a singular
    ! matrix, whose status stays JABR_OK) is rejected like a failed one.
    type is (cholesky_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
      if (self%info_count /= 0) call fail(op, JABR_NOT_POSITIVE_DEFINITE, self%info_count)
    type is (lu_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
      if (self%info_count /= 0) call fail(op, JABR_SINGULAR, self%info_count)
    type is (qr_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
      if (self%info_count /= 0) call fail(op, JABR_SINGULAR, self%info_count)
    type is (ldlt_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
      if (self%info_count /= 0) call fail(op, JABR_SINGULAR, self%info_count)
    type is (lq_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
      if (self%info_count /= 0) call fail(op, JABR_SINGULAR, self%info_count)
    type is (sym_eigen_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
    type is (eigen_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
    type is (svd_factor)
      if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
    end select
  end subroutine require_success

  ! ------------------------------------------------------------------
  ! Cholesky factor
  ! ------------------------------------------------------------------

  function chol_factors(self) result(out)
    class(cholesky_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    out = self%factor(1:self%n, 1:self%n)
  end function chol_factors

  function chol_l(self) result(out)
    class(cholesky_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    integer :: i, j
    allocate(out(self%n, self%n))
    out = 0.0_c_double
    do j = 1, self%n
      do i = j, self%n
        out(i, j) = self%factor(i, j)
      end do
    end do
  end function chol_l

  function chol_u(self) result(out)
    class(cholesky_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    out = transpose(self%l())
  end function chol_u

  function chol_solve_mat(self, b) result(x)
    class(cholesky_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:,:)
    real(c_double), allocatable :: x(:,:)
    type(workspace) :: ws
    real(c_double), allocatable :: lmat(:,:)
    call require_success(self, "cholesky.solve")
    if (size(b, 1) /= self%n) call fail("cholesky.solve", JABR_DIMENSION_MISMATCH)
    allocate(x(self%n, size(b, 2)))
    x = b
    lmat = self%l()
    call ws%init(1)
    call ws%trsm(lmat, x, upper=.false., op_a=JABR_OP_N, unit=.false., &
                 side_left=.true., threads=1)
    call ws%trsm(lmat, x, upper=.false., op_a=JABR_OP_T, unit=.false., &
                 side_left=.true., threads=1)
    call ws%destroy()
  end function chol_solve_mat

  function chol_solve_vec(self, b) result(x)
    class(cholesky_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:)
    real(c_double), allocatable :: x(:)
    real(c_double), allocatable :: bm(:,:), xm(:,:)
    integer :: i
    if (size(b) /= self%n) call fail("cholesky.solve", JABR_DIMENSION_MISMATCH)
    allocate(bm(self%n, 1))
    do i = 1, self%n
      bm(i, 1) = b(i)
    end do
    xm = self%solve_mat(bm)
    allocate(x(self%n))
    x = xm(:, 1)
  end function chol_solve_vec

  function chol_reconstruct(self) result(out)
    class(cholesky_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    type(workspace) :: ws
    real(c_double), allocatable :: lmat(:,:)
    lmat = self%l()
    call ws%init(1)
    out = ws%mul(lmat, transpose(lmat))
    call ws%destroy()
  end function chol_reconstruct

  real(c_double) function chol_det(self) result(d)
    class(cholesky_factor), intent(in) :: self
    integer :: i
    d = 1.0_c_double
    do i = 1, self%n
      d = d * self%factor(i, i)
    end do
    d = d * d
  end function chol_det

  ! ------------------------------------------------------------------
  ! LU factor
  ! ------------------------------------------------------------------

  function lu_factors(self) result(out)
    class(lu_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    out = self%factor(1:self%m, 1:self%n)
  end function lu_factors

  function lu_p(self) result(out)
    class(lu_factor), intent(in) :: self
    integer, allocatable :: out(:)
    out = self%perm
  end function lu_p

  function lu_ipiv(self) result(out)
    class(lu_factor), intent(in) :: self
    integer, allocatable :: out(:)
    out = self%piv(1:min(self%m, self%n))
  end function lu_ipiv

  function lu_l(self) result(out)
    class(lu_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    integer :: i, j, k
    k = min(self%m, self%n)
    allocate(out(self%m, k))
    out = 0.0_c_double
    do j = 1, k
      out(j, j) = 1.0_c_double
      do i = j + 1, self%m
        out(i, j) = self%factor(i, j)
      end do
    end do
  end function lu_l

  function lu_u(self) result(out)
    class(lu_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    integer :: i, j, k
    k = min(self%m, self%n)
    allocate(out(k, self%n))
    out = 0.0_c_double
    do j = 1, self%n
      do i = 1, min(j, k)
        out(i, j) = self%factor(i, j)
      end do
    end do
  end function lu_u

  function lu_solve_mat(self, b) result(x)
    class(lu_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:,:)
    real(c_double), allocatable :: x(:,:)
    type(workspace) :: ws
    integer :: i, j, q, n
    real(c_double) :: tmp
    call require_success(self, "lu.solve")
    if (self%m /= self%n) call fail("lu.solve", JABR_DIMENSION_MISMATCH)
    if (size(b, 1) /= self%n) call fail("lu.solve", JABR_DIMENSION_MISMATCH)
    n = self%n
    allocate(x(n, size(b, 2)))
    x = b
    do i = 1, n
      q = self%piv(i)
      if (q /= i - 1) then
        if (q < 0 .or. q >= n) call fail("lu.solve", JABR_INVALID_ARGUMENT)
        do j = 1, size(x, 2)
          tmp = x(i, j)
          x(i, j) = x(q + 1, j)
          x(q + 1, j) = tmp
        end do
      end if
    end do
    call ws%init(1)
    call ws%trsm(self%factor(1:n, 1:n), x, upper=.false., op_a=JABR_OP_N, &
                 unit=.true., side_left=.true., threads=1)
    call ws%trsm(self%factor(1:n, 1:n), x, upper=.true., op_a=JABR_OP_N, &
                 unit=.false., side_left=.true., threads=1)
    call ws%destroy()
  end function lu_solve_mat

  function lu_solve_vec(self, b) result(x)
    class(lu_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:)
    real(c_double), allocatable :: x(:)
    real(c_double), allocatable :: bm(:,:), xm(:,:)
    integer :: i
    if (self%m /= self%n) call fail("lu.solve", JABR_DIMENSION_MISMATCH)
    if (size(b) /= self%n) call fail("lu.solve", JABR_DIMENSION_MISMATCH)
    allocate(bm(self%n, 1))
    do i = 1, self%n
      bm(i, 1) = b(i)
    end do
    xm = self%solve_mat(bm)
    allocate(x(self%n))
    x = xm(:, 1)
  end function lu_solve_vec

  function lu_reconstruct(self) result(out)
    class(lu_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    type(workspace) :: ws
    real(c_double), allocatable :: lu(:,:)
    integer :: i, j
    call ws%init(1)
    lu = ws%mul(self%l(), self%u())
    call ws%destroy()
    allocate(out(self%m, self%n))
    do j = 1, self%n
      do i = 1, self%m
        out(self%perm(i) + 1, j) = lu(i, j)
      end do
    end do
  end function lu_reconstruct

  real(c_double) function lu_det(self) result(d)
    class(lu_factor), intent(in) :: self
    integer :: i, j, parity
    if (self%m /= self%n) call fail("lu.det", JABR_DIMENSION_MISMATCH)
    ! ws%lu always factors to completion, so a JABR_SINGULAR factor (a zero
    ! pivot found by a requested check) is complete too and its pivots give
    ! the determinant: 0, or NaN with a NaN pivot. Any other failure leaves
    ! no factor to read.
    if (self%raw_status /= JABR_OK .and. self%raw_status /= JABR_SINGULAR) &
      call fail("lu.det", self%raw_status, self%info_count)
    d = 1.0_c_double
    do i = 1, self%n
      d = d * self%factor(i, i)
    end do
    parity = 0
    do i = 1, self%m
      do j = i + 1, self%m
        if (self%perm(i) > self%perm(j)) parity = 1 - parity
      end do
    end do
    if (parity /= 0) d = -d
  end function lu_det

  ! ------------------------------------------------------------------
  ! QR factor
  ! ------------------------------------------------------------------

  function qr_factors(self) result(out)
    class(qr_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    out = self%factor(1:self%m, 1:self%n)
  end function qr_factors

  function qr_tau(self) result(out)
    class(qr_factor), intent(in) :: self
    real(c_double), allocatable :: out(:)
    out = self%tau(1:min(self%m, self%n))
  end function qr_tau

  function qr_p(self) result(out)
    class(qr_factor), intent(in) :: self
    integer, allocatable :: out(:)
    out = self%piv(1:self%n)
  end function qr_p

  function qr_r(self) result(out)
    class(qr_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    integer :: i, j, k
    k = min(self%m, self%n)
    allocate(out(k, self%n))
    out = 0.0_c_double
    do j = 1, self%n
      do i = 1, min(j, k)
        out(i, j) = self%factor(i, j)
      end do
    end do
  end function qr_r

  subroutine apply_reflector(y, idx, data, tau)
    real(c_double), intent(inout) :: y(:,:)
    integer, intent(in) :: idx
    real(c_double), intent(in) :: data(:,:), tau(:)
    real(c_double), allocatable :: v(:), w(:)
    integer :: nr, i, j, r, c, m
    real(c_double) :: t, s
    t = tau(idx)
    if (t == 0.0_c_double) return
    m = size(data, 1)
    nr = m - (idx - 1)
    if (nr <= 0) return
    allocate(v(nr), w(size(y, 2)))
    v(1) = 1.0_c_double
    do i = 2, nr
      v(i) = data(idx - 1 + i, idx)
    end do
    do j = 1, size(y, 2)
      s = 0.0_c_double
      do i = 1, nr
        r = idx - 1 + i
        if (r <= size(y, 1)) s = s + v(i) * y(r, j)
      end do
      w(j) = t * s
    end do
    do j = 1, size(y, 2)
      do i = 1, nr
        r = idx - 1 + i
        if (r <= size(y, 1)) y(r, j) = y(r, j) - v(i) * w(j)
      end do
    end do
  end subroutine apply_reflector

  function qr_q_cols(self, cols) result(q)
    class(qr_factor), intent(in) :: self
    integer, intent(in) :: cols
    real(c_double), allocatable :: q(:,:)
    integer :: i, idx, k
    allocate(q(self%m, cols))
    q = 0.0_c_double
    do i = 1, min(cols, self%m)
      q(i, i) = 1.0_c_double
    end do
    k = min(self%m, self%n)
    do idx = k, 1, -1
      call apply_reflector(q, idx, self%factor, self%tau)
    end do
  end function qr_q_cols

  function qr_q(self) result(q)
    class(qr_factor), intent(in) :: self
    real(c_double), allocatable :: q(:,:)
    q = qr_q_cols(self, min(self%m, self%n))
  end function qr_q

  function qr_q_full(self) result(q)
    class(qr_factor), intent(in) :: self
    real(c_double), allocatable :: q(:,:)
    q = qr_q_cols(self, self%m)
  end function qr_q_full

  function qr_solve_mat(self, b) result(x)
    class(qr_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:,:)
    real(c_double), allocatable :: x(:,:)
    real(c_double), allocatable :: work(:,:), top(:,:), rmat(:,:), tmp(:,:)
    type(workspace) :: ws
    integer :: idx, i, j, p
    call require_success(self, "qr.solve")
    if (self%m < self%n) call fail("qr.solve", JABR_DIMENSION_MISMATCH)
    if (size(b, 1) /= self%m) call fail("qr.solve", JABR_DIMENSION_MISMATCH)
    allocate(work(self%m, size(b, 2)))
    work = b
    do idx = 1, self%n
      call apply_reflector(work, idx, self%factor, self%tau)
    end do
    allocate(top(self%n, size(b, 2)))
    top = work(1:self%n, :)
    allocate(rmat(self%n, self%n))
    rmat = 0.0_c_double
    do j = 1, self%n
      do i = 1, j
        rmat(i, j) = self%factor(i, j)
      end do
    end do
    call ws%init(1)
    call ws%trsm(rmat, top, upper=.true., op_a=JABR_OP_N, unit=.false., &
                 side_left=.true., threads=1)
    call ws%destroy()
    if (self%pivoted) then
      allocate(tmp(self%n, size(b, 2)))
      tmp = 0.0_c_double
      do i = 1, self%n
        p = self%piv(i)
        if (p < 0 .or. p >= self%n) call fail("qr.solve", JABR_INVALID_ARGUMENT)
        tmp(p + 1, :) = top(i, :)
      end do
      x = tmp
    else
      x = top
    end if
  end function qr_solve_mat

  function qr_solve_vec(self, b) result(x)
    class(qr_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:)
    real(c_double), allocatable :: x(:)
    real(c_double), allocatable :: bm(:,:), xm(:,:)
    integer :: i
    if (size(b) /= self%m) call fail("qr.solve", JABR_DIMENSION_MISMATCH)
    allocate(bm(self%m, 1))
    do i = 1, self%m
      bm(i, 1) = b(i)
    end do
    xm = self%solve_mat(bm)
    allocate(x(self%n))
    x = xm(:, 1)
  end function qr_solve_vec

  function qr_reconstruct(self) result(out)
    class(qr_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    type(workspace) :: ws
    real(c_double), allocatable :: qmat(:,:), rmat(:,:), a(:,:)
    integer :: i, j, k
    k = min(self%m, self%n)
    call ws%init(1)
    qmat = qr_q_cols(self, k)
    rmat = self%r()
    a = ws%mul(qmat, rmat)
    call ws%destroy()
    if (.not. self%pivoted) then
      out = a
      return
    end if
    allocate(out(self%m, self%n))
    out = 0.0_c_double
    do j = 1, self%n
      do i = 1, self%m
        out(i, self%piv(j) + 1) = a(i, j)
      end do
    end do
  end function qr_reconstruct

  real(c_double) function qr_det(self) result(d)
    class(qr_factor), intent(in) :: self
    integer :: i, j, parity
    logical :: neg
    if (self%m /= self%n) call fail("qr.det", JABR_DIMENSION_MISMATCH)
    d = 1.0_c_double
    neg = .false.
    do i = 1, self%n
      d = d * self%factor(i, i)
      if (self%tau(i) /= 0.0_c_double) neg = .not. neg
    end do
    if (self%pivoted) then
      parity = 0
      do i = 1, self%n
        do j = i + 1, self%n
          if (self%piv(i) > self%piv(j)) parity = 1 - parity
        end do
      end do
      if (parity /= 0) neg = .not. neg
    end if
    if (neg) d = -d
  end function qr_det

  ! ------------------------------------------------------------------
  ! LDLT factor
  ! ------------------------------------------------------------------

  function ldlt_l(self) result(out)
    class(ldlt_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    integer :: i, j
    allocate(out(self%n, self%n))
    out = 0.0_c_double
    do j = 1, self%n
      out(j, j) = 1.0_c_double
      do i = j + 1, self%n
        out(i, j) = self%l_data(i, j)
      end do
    end do
  end function ldlt_l

  function ldlt_d(self) result(out)
    class(ldlt_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    out = self%d_data(1:self%n, 1:self%n)
  end function ldlt_d

  function ldlt_p(self) result(out)
    class(ldlt_factor), intent(in) :: self
    integer, allocatable :: out(:)
    out = self%perm(1:self%n)
  end function ldlt_p

  function ldlt_block2(self) result(out)
    class(ldlt_factor), intent(in) :: self
    logical, allocatable :: out(:)
    out = self%block2(1:self%n)
  end function ldlt_block2

  subroutine ldlt_solve_d(self, work)
    class(ldlt_factor), intent(in) :: self
    real(c_double), intent(inout) :: work(:,:)
    integer :: k, j
    real(c_double) :: a, b, c, pp, qq, den, t, y1, y2
    k = 1
    do while (k <= self%n)
      if (self%block2(k)) then
        a = self%d_data(k, k)
        c = self%d_data(k + 1, k + 1)
        b = self%d_data(k + 1, k)
        if (b == 0.0_c_double) then
          if (a == 0.0_c_double .or. c == 0.0_c_double) &
            call fail("ldlt.solve", JABR_SINGULAR, int(k, c_size_t))
          work(k, :) = work(k, :) / a
          work(k + 1, :) = work(k + 1, :) / c
        else
          pp = a / b
          qq = c / b
          den = pp * qq - 1.0_c_double
          if (den == 0.0_c_double) &
            call fail("ldlt.solve", JABR_SINGULAR, int(k, c_size_t))
          t = 1.0_c_double / den
          do j = 1, size(work, 2)
            y1 = work(k, j)
            y2 = work(k + 1, j)
            work(k, j) = t * (qq * (y1 / b) - y2 / b)
            work(k + 1, j) = t * (pp * (y2 / b) - y1 / b)
          end do
        end if
        k = k + 2
      else
        if (self%d_data(k, k) == 0.0_c_double) &
          call fail("ldlt.solve", JABR_SINGULAR, int(k, c_size_t))
        work(k, :) = work(k, :) / self%d_data(k, k)
        k = k + 1
      end if
    end do
  end subroutine ldlt_solve_d

  function ldlt_solve_mat(self, b) result(x)
    class(ldlt_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:,:)
    real(c_double), allocatable :: x(:,:), work(:,:), pw(:,:)
    type(workspace) :: ws
    real(c_double), allocatable :: lmat(:,:)
    logical :: permuted
    integer :: i, j, n
    call require_success(self, "ldlt.solve")
    if (size(b, 1) /= self%n) call fail("ldlt.solve", JABR_DIMENSION_MISMATCH)
    n = self%n
    allocate(work(n, size(b, 2)))
    work = b
    permuted = .false.
    do i = 1, n
      if (self%perm(i) /= i - 1) permuted = .true.
    end do
    if (permuted) then
      allocate(pw(n, size(b, 2)))
      do j = 1, size(b, 2)
        do i = 1, n
          pw(i, j) = work(self%perm(i) + 1, j)
        end do
      end do
      work = pw
    end if
    lmat = self%l()
    call ws%init(1)
    call ws%trsm(lmat, work, upper=.false., op_a=JABR_OP_N, unit=.true., &
                 side_left=.true., threads=1)
    call ldlt_solve_d(self, work)
    call ws%trsm(lmat, work, upper=.false., op_a=JABR_OP_T, unit=.true., &
                 side_left=.true., threads=1)
    call ws%destroy()
    if (permuted) then
      allocate(x(n, size(b, 2)))
      do j = 1, size(b, 2)
        do i = 1, n
          x(self%perm(i) + 1, j) = work(i, j)
        end do
      end do
    else
      x = work
    end if
  end function ldlt_solve_mat

  function ldlt_solve_vec(self, b) result(x)
    class(ldlt_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:)
    real(c_double), allocatable :: x(:)
    real(c_double), allocatable :: bm(:,:), xm(:,:)
    integer :: i
    if (size(b) /= self%n) call fail("ldlt.solve", JABR_DIMENSION_MISMATCH)
    allocate(bm(self%n, 1))
    do i = 1, self%n
      bm(i, 1) = b(i)
    end do
    xm = self%solve_mat(bm)
    allocate(x(self%n))
    x = xm(:, 1)
  end function ldlt_solve_vec

  function ldlt_reconstruct(self) result(out)
    class(ldlt_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    type(workspace) :: ws
    real(c_double), allocatable :: lmat(:,:), ld(:,:), a(:,:)
    integer :: i, j, n
    n = self%n
    lmat = self%l()
    call ws%init(1)
    ld = ws%mul(lmat, self%d_data(1:n, 1:n))
    a = ws%mul(ld, transpose(lmat))
    call ws%destroy()
    allocate(out(n, n))
    do j = 1, n
      do i = 1, n
        out(self%perm(i) + 1, self%perm(j) + 1) = a(i, j)
      end do
    end do
  end function ldlt_reconstruct

  real(c_double) function ldlt_det(self) result(d)
    class(ldlt_factor), intent(in) :: self
    integer :: k
    real(c_double) :: a, b, c, b2
    d = 1.0_c_double
    k = 1
    do while (k <= self%n)
      if (self%block2(k)) then
        a = self%d_data(k, k)
        c = self%d_data(k + 1, k + 1)
        b = self%d_data(k + 1, k)
        b2 = self%d_data(k, k + 1)
        d = d * (a * c - b * b2)
        k = k + 2
      else
        d = d * self%d_data(k, k)
        k = k + 1
      end if
    end do
  end function ldlt_det

  ! ------------------------------------------------------------------
  ! LQ factor
  ! ------------------------------------------------------------------

  function lq_factors(self) result(out)
    class(lq_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    out = self%qr%factors()
  end function lq_factors

  function lq_l(self) result(out)
    class(lq_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    real(c_double), allocatable :: rmat(:,:)
    integer :: i, j, k
    k = min(self%m, self%n)
    rmat = self%qr%r()
    allocate(out(self%m, k))
    out = 0.0_c_double
    do j = 1, k
      do i = j, self%m
        out(i, j) = rmat(j, i)
      end do
    end do
  end function lq_l

  function lq_q(self) result(out)
    class(lq_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    real(c_double), allocatable :: qt(:,:)
    integer :: i, j, k
    k = min(self%m, self%n)
    qt = self%qr%q_full()
    allocate(out(k, self%n))
    do j = 1, self%n
      do i = 1, k
        out(i, j) = qt(j, i)
      end do
    end do
  end function lq_q

  function lq_solve_mat(self, b) result(x)
    class(lq_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:,:)
    real(c_double), allocatable :: x(:,:), work(:,:), top(:,:), lmat(:,:), rmat(:,:)
    type(workspace) :: ws
    integer :: i, j, k, idx
    call require_success(self, "lq.solve")
    if (self%m > self%n) call fail("lq.solve", JABR_DIMENSION_MISMATCH)
    if (size(b, 1) /= self%m) call fail("lq.solve", JABR_DIMENSION_MISMATCH)
    k = self%m
    allocate(work(self%n, size(b, 2)))
    work = 0.0_c_double
    work(1:self%m, :) = b
    rmat = self%qr%r()
    allocate(lmat(k, k))
    lmat = 0.0_c_double
    do j = 1, k
      do i = j, k
        lmat(i, j) = rmat(j, i)
      end do
    end do
    allocate(top(k, size(b, 2)))
    top = work(1:k, :)
    call ws%init(1)
    call ws%trsm(lmat, top, upper=.false., op_a=JABR_OP_N, unit=.false., &
                 side_left=.true., threads=1)
    call ws%destroy()
    work(1:k, :) = top
    do idx = k, 1, -1
      call apply_reflector(work, idx, self%qr%factor, self%qr%tau)
    end do
    x = work
  end function lq_solve_mat

  function lq_solve_vec(self, b) result(x)
    class(lq_factor), intent(in) :: self
    real(c_double), intent(in) :: b(:)
    real(c_double), allocatable :: x(:)
    real(c_double), allocatable :: bm(:,:), xm(:,:)
    integer :: i
    if (size(b) /= self%m) call fail("lq.solve", JABR_DIMENSION_MISMATCH)
    allocate(bm(self%m, 1))
    do i = 1, self%m
      bm(i, 1) = b(i)
    end do
    xm = self%solve_mat(bm)
    allocate(x(self%n))
    x = xm(:, 1)
  end function lq_solve_vec

  function lq_reconstruct(self) result(out)
    class(lq_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    type(workspace) :: ws
    call ws%init(1)
    out = ws%mul(self%l(), self%q())
    call ws%destroy()
  end function lq_reconstruct

  real(c_double) function lq_det(self) result(d)
    class(lq_factor), intent(in) :: self
    real(c_double), allocatable :: lmat(:,:), tau(:)
    integer :: i
    logical :: neg
    if (self%m /= self%n) call fail("lq.det", JABR_DIMENSION_MISMATCH)
    lmat = self%l()
    tau = self%qr%tau_vec()
    d = 1.0_c_double
    neg = .false.
    do i = 1, self%n
      d = d * lmat(i, i)
      if (tau(i) /= 0.0_c_double) neg = .not. neg
    end do
    if (neg) d = -d
  end function lq_det

  ! ------------------------------------------------------------------
  ! Symmetric eigen factor
  ! ------------------------------------------------------------------

  integer function seig_status(self) result(st)
    class(sym_eigen_factor), intent(in) :: self
    st = self%raw_status
  end function seig_status

  logical function seig_success(self) result(ok)
    class(sym_eigen_factor), intent(in) :: self
    ok = self%raw_status == JABR_OK
  end function seig_success

  integer function seig_info(self) result(n)
    class(sym_eigen_factor), intent(in) :: self
    n = int(self%info_count)
  end function seig_info

  logical function seig_hermitian(self) result(yes)
    class(sym_eigen_factor), intent(in) :: self
    yes = .true.
  end function seig_hermitian

  function seig_values(self) result(out)
    class(sym_eigen_factor), intent(in) :: self
    real(c_double), allocatable :: out(:)
    call require_success(self, "eigen_sym.values")
    out = self%w
  end function seig_values

  function seig_vectors(self) result(out)
    class(sym_eigen_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    call require_success(self, "eigen_sym.vectors")
    if (.not. self%has_vectors) call fail("eigen_sym.vectors", JABR_INVALID_ARGUMENT)
    out = self%v
  end function seig_vectors

  function seig_reconstruct(self) result(out)
    class(sym_eigen_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    real(c_double), allocatable :: v(:,:), vd(:,:)
    type(workspace) :: ws
    integer :: j
    v = self%vectors()
    vd = v
    do j = 1, self%n
      vd(:, j) = vd(:, j) * self%w(j)
    end do
    call ws%init(1)
    out = ws%mul(vd, transpose(v))
    call ws%destroy()
  end function seig_reconstruct

  ! ------------------------------------------------------------------
  ! General eigen factor
  ! ------------------------------------------------------------------

  integer function geig_status(self) result(st)
    class(eigen_factor), intent(in) :: self
    st = self%raw_status
  end function geig_status

  logical function geig_success(self) result(ok)
    class(eigen_factor), intent(in) :: self
    ok = self%raw_status == JABR_OK
  end function geig_success

  integer function geig_info(self) result(n)
    class(eigen_factor), intent(in) :: self
    n = int(self%info_count)
  end function geig_info

  logical function geig_hermitian(self) result(yes)
    class(eigen_factor), intent(in) :: self
    yes = .false.
  end function geig_hermitian

  function geig_values(self) result(out)
    class(eigen_factor), intent(in) :: self
    complex(c_double_complex), allocatable :: out(:)
    call require_success(self, "eigen.values")
    out = self%w
  end function geig_values

  function geig_vectors(self) result(out)
    class(eigen_factor), intent(in) :: self
    complex(c_double_complex), allocatable :: out(:,:)
    call require_success(self, "eigen.vectors")
    if (.not. self%has_vectors) call fail("eigen.vectors", JABR_INVALID_ARGUMENT)
    out = self%v
  end function geig_vectors

  ! Rebuilds V * diag(w) * inv(V) by solving V^T X^T = (V diag(w))^T with
  ! partially pivoted Gaussian elimination in complex arithmetic (the f64
  ! Fortran wrapper has no complex libjabr workspace).
  function geig_reconstruct(self) result(out)
    class(eigen_factor), intent(in) :: self
    complex(c_double_complex), allocatable :: out(:,:)
    complex(c_double_complex), allocatable :: m(:,:), rhs(:,:), row(:)
    complex(c_double_complex) :: factor
    integer :: n, i, j, p
    m = transpose(self%vectors())
    n = self%n
    allocate(rhs(n, n))
    do j = 1, n
      rhs(j, :) = self%v(:, j) * self%w(j)
    end do
    do j = 1, n
      p = j - 1 + maxloc(abs(m(j:n, j)), dim=1)
      if (abs(m(p, j)) == 0.0_c_double) call fail("eigen.reconstruct", JABR_SINGULAR)
      if (p /= j) then
        row = m(j, :); m(j, :) = m(p, :); m(p, :) = row
        row = rhs(j, :); rhs(j, :) = rhs(p, :); rhs(p, :) = row
      end if
      do i = j + 1, n
        factor = m(i, j) / m(j, j)
        m(i, j:n) = m(i, j:n) - factor * m(j, j:n)
        rhs(i, :) = rhs(i, :) - factor * rhs(j, :)
      end do
    end do
    do j = n, 1, -1
      if (j < n) rhs(j, :) = rhs(j, :) - matmul(m(j, j+1:n), rhs(j+1:n, :))
      rhs(j, :) = rhs(j, :) / m(j, j)
    end do
    out = transpose(rhs)
  end function geig_reconstruct

  ! ------------------------------------------------------------------
  ! SVD factor
  ! ------------------------------------------------------------------

  integer function svd_status(self) result(st)
    class(svd_factor), intent(in) :: self
    st = self%raw_status
  end function svd_status

  logical function svd_success(self) result(ok)
    class(svd_factor), intent(in) :: self
    ok = self%raw_status == JABR_OK
  end function svd_success

  integer function svd_info(self) result(n)
    class(svd_factor), intent(in) :: self
    n = int(self%info_count)
  end function svd_info

  logical function svd_full(self) result(yes)
    class(svd_factor), intent(in) :: self
    yes = self%is_full
  end function svd_full

  function svd_s(self) result(out)
    class(svd_factor), intent(in) :: self
    real(c_double), allocatable :: out(:)
    call require_success(self, "svd.s")
    out = self%s_data
  end function svd_s

  function svd_u(self) result(out)
    class(svd_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    call require_success(self, "svd.u")
    if (.not. self%has_vectors) call fail("svd.u", JABR_INVALID_ARGUMENT)
    out = self%u_data
  end function svd_u

  function svd_vt(self) result(out)
    class(svd_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    call require_success(self, "svd.vt")
    if (.not. self%has_vectors) call fail("svd.vt", JABR_INVALID_ARGUMENT)
    out = self%vt_data
  end function svd_vt

  function svd_v(self) result(out)
    class(svd_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    out = transpose(self%vt())
  end function svd_v

  function svd_reconstruct(self) result(out)
    class(svd_factor), intent(in) :: self
    real(c_double), allocatable :: out(:,:)
    real(c_double), allocatable :: us(:,:), vt(:,:)
    type(workspace) :: ws
    integer :: j, k
    k = min(self%m, self%n)
    us = self%u()
    vt = self%vt()
    us = us(:, 1:k)
    do j = 1, k
      us(:, j) = us(:, j) * self%s_data(j)
    end do
    call ws%init(1)
    out = ws%mul(us, vt(1:k, :))
    call ws%destroy()
  end function svd_reconstruct

  ! ------------------------------------------------------------------
  ! Sparse direct factorizations
  ! ------------------------------------------------------------------

  function jabr_sparse_from_dense(a) result(s)
    real(c_double), intent(in) :: a(:,:)
    type(sparse_csc) :: s
    integer :: m, n, i, j, k, nnz

    m = size(a, 1)
    n = size(a, 2)
    nnz = 0
    do j = 1, n
      do i = 1, m
        if (a(i, j) /= 0.0_c_double) nnz = nnz + 1
      end do
    end do
    s%rows = m
    s%cols = n
    s%nnz = nnz
    allocate(s%colptr(n + 1))
    if (nnz > 0) allocate(s%rowval(nnz), s%data(nnz))
    s%colptr(1) = 0
    k = 0
    do j = 1, n
      do i = 1, m
        if (a(i, j) /= 0.0_c_double) then
          k = k + 1
          s%rowval(k) = int(i - 1, c_size_t)
          s%data(k) = a(i, j)
        end if
      end do
      s%colptr(j + 1) = int(k, c_size_t)
    end do
  end function jabr_sparse_from_dense

  logical function valid_sparse_csc(a) result(ok)
    type(sparse_csc), intent(in) :: a
    ok = .false.
    if (a%rows < 0 .or. a%cols < 0 .or. a%nnz < 0) return
    if (.not. allocated(a%colptr)) return
    if (size(a%colptr) /= a%cols + 1) return
    if (a%nnz == 0) then
      if (allocated(a%rowval)) then
        if (size(a%rowval) /= 0) return
      end if
      if (allocated(a%data)) then
        if (size(a%data) /= 0) return
      end if
    else
      if (.not. allocated(a%rowval) .or. .not. allocated(a%data)) return
      if (size(a%rowval) /= a%nnz .or. size(a%data) /= a%nnz) return
    end if
    ok = .true.
  end function valid_sparse_csc

  subroutine sparse_csc_desc(a, desc)
    type(sparse_csc), target, intent(in) :: a
    type(c_jabr_sparse_csc), intent(out) :: desc
    desc%data = c_null_ptr
    desc%colptr = c_null_ptr
    desc%rowval = c_null_ptr
    desc%rows = int(a%rows, c_size_t)
    desc%cols = int(a%cols, c_size_t)
    desc%nnz = int(a%nnz, c_size_t)
    if (allocated(a%data)) then
      if (size(a%data) > 0) desc%data = c_loc(a%data(1))
    end if
    if (allocated(a%colptr)) then
      if (size(a%colptr) > 0) desc%colptr = c_loc(a%colptr(1))
    end if
    if (allocated(a%rowval)) then
      if (size(a%rowval) > 0) desc%rowval = c_loc(a%rowval(1))
    end if
  end subroutine sparse_csc_desc

  function jabr_sparse_cholesky(a, check) result(f)
    type(sparse_csc), target, intent(in) :: a
    logical, intent(in), optional :: check
    type(sparse_factor) :: f
    logical :: chk
    chk = .true.
    if (present(check)) chk = check
    call sparse_factor_construct(a, 1, chk, f)
  end function jabr_sparse_cholesky

  function jabr_sparse_ldlt(a) result(f)
    type(sparse_csc), target, intent(in) :: a
    type(sparse_factor) :: f
    call sparse_factor_construct(a, 2, .false., f)
  end function jabr_sparse_ldlt

  function jabr_sparse_lu(a) result(f)
    type(sparse_csc), target, intent(in) :: a
    type(sparse_factor) :: f
    call sparse_factor_construct(a, 3, .false., f)
  end function jabr_sparse_lu

  function jabr_sparse_qr(a) result(f)
    type(sparse_csc), target, intent(in) :: a
    type(sparse_factor) :: f
    call sparse_factor_construct(a, 4, .false., f)
  end function jabr_sparse_qr

  ! Returns a canonical copy of `a`: each column's rows sorted ascending
  ! (values permuted along) and duplicate rows summed. `a` is not modified. A
  ! structurally invalid `a` (bad sizes, colptr or row range) is an error.
  function jabr_sparse_canonicalize(a) result(s)
    type(sparse_csc), intent(in) :: a
    type(sparse_csc) :: s
    integer :: j, p, q, cs, ce, nz
    integer(c_size_t) :: cs8, ce8
    integer(c_size_t), allocatable :: r(:)
    real(c_double), allocatable :: v(:)

    if (.not. valid_sparse_csc(a)) call fail("jabr_sparse_canonicalize", JABR_INVALID_ARGUMENT)
    if (a%colptr(1) /= 0 .or. a%colptr(a%cols + 1) /= a%nnz) &
      call fail("jabr_sparse_canonicalize", JABR_INVALID_ARGUMENT)
    s%rows = a%rows
    s%cols = a%cols
    allocate(s%colptr(a%cols + 1), r(a%nnz), v(a%nnz))
    s%colptr(1) = 0
    nz = 0
    do j = 1, a%cols
      ! Compare at full width before narrowing: int() would wrap a huge
      ! column pointer into range.
      cs8 = a%colptr(j)
      ce8 = a%colptr(j + 1)
      if (ce8 < cs8 .or. ce8 > a%nnz) call fail("jabr_sparse_canonicalize", JABR_INVALID_ARGUMENT)
      cs = int(cs8)
      ce = int(ce8)
      if (ce > cs) then
        if (any(a%rowval(cs + 1:ce) < 0) .or. any(a%rowval(cs + 1:ce) >= a%rows)) &
          call fail("jabr_sparse_canonicalize", JABR_INVALID_ARGUMENT)
        r(nz + 1:nz + ce - cs) = a%rowval(cs + 1:ce)
        v(nz + 1:nz + ce - cs) = a%data(cs + 1:ce)
        if (ce - cs > 1) call sparse_heapsort(r(nz + 1:nz + ce - cs), v(nz + 1:nz + ce - cs))
        ! Sum runs of equal rows in place.
        p = nz + 1
        do q = nz + 2, nz + ce - cs
          if (r(q) == r(p)) then
            v(p) = v(p) + v(q)
          else
            p = p + 1
            r(p) = r(q)
            v(p) = v(q)
          end if
        end do
        nz = p
      end if
      s%colptr(j + 1) = int(nz, c_size_t)
    end do
    s%nnz = nz
    s%rowval = r(1:nz)
    s%data = v(1:nz)
  end function jabr_sparse_canonicalize

  ! True when every column of a structurally valid `a` has strictly ascending
  ! row indices.
  logical function sparse_is_canonical(a) result(ok)
    type(sparse_csc), intent(in) :: a
    integer :: j, p
    integer(c_size_t) :: cs, ce
    ok = .true.
    do j = 1, a%cols
      cs = a%colptr(j)
      ce = a%colptr(j + 1)
      if (cs < 0 .or. ce < cs .or. ce > a%nnz) return
      do p = int(cs) + 2, int(ce)
        if (a%rowval(p) <= a%rowval(p - 1)) then
          ok = .false.
          return
        end if
      end do
    end do
  end function sparse_is_canonical

  ! In-place heapsort of `r` ascending, applying the same moves to `v`.
  subroutine sparse_heapsort(r, v)
    integer(c_size_t), intent(inout) :: r(:)
    real(c_double), intent(inout) :: v(:)
    integer :: n, i, last

    n = size(r)
    do i = n / 2, 1, -1
      call sift(i, n)
    end do
    do last = n, 2, -1
      call swap(1, last)
      call sift(1, last - 1)
    end do
  contains
    subroutine sift(start, hi)
      integer, intent(in) :: start, hi
      integer :: root, child
      root = start
      do while (2 * root <= hi)
        child = 2 * root
        if (child < hi) then
          if (r(child) < r(child + 1)) child = child + 1
        end if
        if (r(root) >= r(child)) return
        call swap(root, child)
        root = child
      end do
    end subroutine sift
    subroutine swap(a, b)
      integer, intent(in) :: a, b
      integer(c_size_t) :: tr
      real(c_double) :: tv
      tr = r(a)
      r(a) = r(b)
      r(b) = tr
      tv = v(a)
      v(a) = v(b)
      v(b) = tv
    end subroutine swap
  end subroutine sparse_heapsort

  subroutine sparse_factor_construct(a, kind, check, f)
    type(sparse_csc), target, intent(in) :: a
    integer, intent(in) :: kind
    logical, intent(in) :: check
    type(sparse_factor), intent(out) :: f
    type(c_jabr_sparse_csc) :: desc
    type(c_ptr) :: handle
    integer(c_size_t) :: info
    integer(c_int) :: st

    f%rows = a%rows
    f%cols = a%cols
    nullify(f%handle)
    f%raw_status = JABR_INVALID_ARGUMENT
    f%info_count = 0
    if (.not. valid_sparse_csc(a)) return
    if (kind == 4 .and. a%rows < a%cols) then
      f%raw_status = JABR_DIMENSION_MISMATCH
      return
    end if
    if (.not. sparse_is_canonical(a)) then
      f%noncanonical = .true.
      return
    end if
    call sparse_csc_desc(a, desc)
    handle = c_null_ptr
    info = 0
    select case (kind)
    case (1)
      st = c_sparse_cholesky(desc, merge(1_c_int, 0_c_int, check), handle, info)
    case (2)
      st = c_sparse_ldlt(desc, handle, info)
    case (3)
      st = c_sparse_lu(desc, handle, info)
    case default
      st = c_sparse_qr(desc, handle, info)
    end select
    if (st /= JABR_OK) then
      if (c_associated(handle)) call c_sparse_free(handle)
      handle = c_null_ptr
    end if
    f%rejected = st == JABR_INVALID_ARGUMENT
    if (c_associated(handle)) then
      allocate(f%handle)
      f%handle%p = handle
    end if
    f%raw_status = st
    f%info_count = info
  end subroutine sparse_factor_construct

  subroutine require_sparse_success(self, op)
    class(sparse_factor), intent(in) :: self
    character(len=*), intent(in) :: op
    if (self%noncanonical) call fail(op // ": CSC row indices are unsorted or duplicated within a " // &
      "column; convert the input with jabr_sparse_canonicalize", JABR_INVALID_ARGUMENT)
    if (self%rejected) call fail(op // ": libjabr rejected the input: colptr or row index out of " // &
      "range, NaN or Inf values, or a Cholesky/LDLT input storing only its strict upper triangle", &
      JABR_INVALID_ARGUMENT)
    if (self%raw_status /= JABR_OK) call fail(op, self%raw_status, self%info_count)
    if (.not. sparse_live(self)) call fail(op // ": the factor has been freed", JABR_INVALID_ARGUMENT)
    ! An unchecked factor past a bad pivot (status OK, nonzero info) does not
    ! represent A: refuse to solve with it, as sparse_success reports. Only an
    ! unchecked sparse Cholesky (non-positive-definite pivot) returns this.
    if (self%info_count /= 0) call fail(op, JABR_NOT_POSITIVE_DEFINITE, self%info_count)
  end subroutine require_sparse_success

  ! Whether the factor (or any copy of it) still holds its native handle.
  logical function sparse_live(self) result(live)
    class(sparse_factor), intent(in) :: self
    live = .false.
    if (associated(self%handle)) live = c_associated(self%handle%p)
  end function sparse_live

  ! Solve into `x` (length cols) without copying: the sparse solve entry point
  ! takes plain pointers, so `b` must be contiguous (an array section with a
  ! stride stops with an explicit message rather than being copied in).
  subroutine sparse_solve_into(self, b, x)
    class(sparse_factor), intent(in) :: self
    real(c_double), intent(in), target :: b(:)
    real(c_double), intent(inout), target :: x(:)
    integer(c_int) :: st
    if (size(b) /= self%rows) call fail("sparse.solve", JABR_DIMENSION_MISMATCH)
    if (self%cols == 0) return
    if (.not. vector_contiguous(b)) then
      print '(a)', "jabr: sparse.solve: the right-hand side is a strided array section, " // &
        "but the sparse solve ABI takes contiguous vectors and Jabr never copies " // &
        "silently; pass a contiguous array (e.g. tmp = b(...))."
      call fail("sparse.solve", JABR_INVALID_ARGUMENT)
    end if
    st = c_sparse_solve(self%handle%p, b, x)
    call check_status("sparse.solve", st)
  end subroutine sparse_solve_into

  function sparse_solve_vec(self, b) result(x)
    class(sparse_factor), intent(in) :: self
    real(c_double), intent(in), target :: b(:)
    real(c_double), allocatable, target :: x(:)

    call require_sparse_success(self, "sparse.solve")
    allocate(x(self%cols))
    call sparse_solve_into(self, b, x)
  end function sparse_solve_vec

  function sparse_solve_mat(self, b) result(x)
    class(sparse_factor), intent(in) :: self
    real(c_double), intent(in), target :: b(:,:)
    real(c_double), allocatable, target :: x(:,:)
    integer :: j

    call require_sparse_success(self, "sparse.solve")
    if (size(b, 1) /= self%rows) call fail("sparse.solve", JABR_DIMENSION_MISMATCH)
    allocate(x(self%cols, size(b, 2)))
    do j = 1, size(b, 2)
      call sparse_solve_into(self, b(:, j), x(:, j))
    end do
  end function sparse_solve_mat

  subroutine sparse_factor_free_method(self)
    class(sparse_factor), intent(inout) :: self
    if (.not. associated(self%handle)) return
    if (c_associated(self%handle%p)) call c_sparse_free(self%handle%p)
    self%handle%p = c_null_ptr
  end subroutine sparse_factor_free_method

  subroutine jabr_sparse_free(f)
    type(sparse_factor), intent(inout) :: f
    call f%free()
  end subroutine jabr_sparse_free

  function jabr_sparse_solve_vec(f, b) result(x)
    type(sparse_factor), intent(in) :: f
    real(c_double), intent(in) :: b(:)
    real(c_double), allocatable :: x(:)
    x = f%solve_vec(b)
  end function jabr_sparse_solve_vec

  function jabr_sparse_solve_mat(f, b) result(x)
    type(sparse_factor), intent(in) :: f
    real(c_double), intent(in) :: b(:,:)
    real(c_double), allocatable :: x(:,:)
    x = f%solve_mat(b)
  end function jabr_sparse_solve_mat

  logical function sparse_success(self) result(ok)
    class(sparse_factor), intent(in) :: self
    ok = self%raw_status == JABR_OK .and. sparse_live(self) .and. &
         self%info_count == 0
  end function sparse_success

  integer function sparse_info(self) result(n)
    class(sparse_factor), intent(in) :: self
    n = int(self%info_count)
  end function sparse_info

  integer function sparse_status(self) result(st)
    class(sparse_factor), intent(in) :: self
    st = self%raw_status
  end function sparse_status

end module jabr

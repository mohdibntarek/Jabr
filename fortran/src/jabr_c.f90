! C ABI bindings to libjabr's f64 kernels (ABI version 4).
module jabr_c
  use, intrinsic :: iso_c_binding
  implicit none
  private

  public :: c_jabr_matrix, c_jabr_vector, c_jabr_sparse_csc
  public :: JABR_OK, JABR_OUT_OF_MEMORY, JABR_DIMENSION_MISMATCH
  public :: JABR_INVALID_THREAD_COUNT, JABR_INVALID_ARGUMENT, JABR_SINGULAR
  public :: JABR_NOT_POSITIVE_DEFINITE, JABR_NO_CONVERGENCE
  public :: JABR_ROW_MAJOR, JABR_COL_MAJOR
  public :: JABR_OP_N, JABR_OP_T, JABR_OP_J, JABR_OP_C

  public :: jabr_version, jabr_status_string, jabr_has_type
  public :: jabr_scalar_size, jabr_scalar_align
  public :: jabr_f64_workspace_create, jabr_f64_workspace_destroy
  public :: jabr_f64_workspace_max_threads
  public :: jabr_f64_gemm, jabr_f64_rankk, jabr_f64_rankk_null, jabr_f64_symm, jabr_f64_trmm
  public :: jabr_f64_trsm, jabr_f64_gemmt
  public :: jabr_f64_dotu, jabr_f64_dotc, jabr_f64_nrm2, jabr_f64_asum
  public :: jabr_f64_iamax, jabr_f64_axpy, jabr_f64_axpby, jabr_f64_scal
  public :: jabr_f64_copy, jabr_f64_swap, jabr_f64_rot, jabr_f64_rotg
  public :: jabr_f64_gemv, jabr_f64_symv, jabr_f64_trmv, jabr_f64_trsv
  public :: jabr_f64_ger, jabr_f64_syr, jabr_f64_syr2
  public :: jabr_f64_cholesky_factor, jabr_f64_lu_factor_0b
  public :: jabr_f64_qr_factor_0b, jabr_f64_ldlt_factor_0b
  public :: jabr_f64_ldlt_unpivoted_factor_0b
  public :: jabr_f64_eigen_sym, jabr_f64_eigen_general, jabr_f64_svd_factor
  public :: jabr_f64_sparse_cholesky_factor, jabr_f64_sparse_ldlt_factor
  public :: jabr_f64_sparse_lu_factor, jabr_f64_sparse_qr_factor
  public :: jabr_f64_sparse_factor_solve, jabr_f64_sparse_factor_free
  public :: jabr_f32_sparse_cholesky_factor, jabr_f32_sparse_ldlt_factor
  public :: jabr_f32_sparse_lu_factor, jabr_f32_sparse_qr_factor
  public :: jabr_f32_sparse_factor_solve, jabr_f32_sparse_factor_free
  public :: jabr_c64_sparse_cholesky_factor, jabr_c64_sparse_ldlt_factor
  public :: jabr_c64_sparse_lu_factor, jabr_c64_sparse_qr_factor
  public :: jabr_c64_sparse_factor_solve, jabr_c64_sparse_factor_free

  integer(c_int), parameter :: JABR_OK = 0
  integer(c_int), parameter :: JABR_OUT_OF_MEMORY = 1
  integer(c_int), parameter :: JABR_DIMENSION_MISMATCH = 2
  integer(c_int), parameter :: JABR_INVALID_THREAD_COUNT = 3
  integer(c_int), parameter :: JABR_INVALID_ARGUMENT = 4
  integer(c_int), parameter :: JABR_SINGULAR = 5
  integer(c_int), parameter :: JABR_NOT_POSITIVE_DEFINITE = 6
  integer(c_int), parameter :: JABR_NO_CONVERGENCE = 7

  integer(c_int), parameter :: JABR_ROW_MAJOR = 0
  integer(c_int), parameter :: JABR_COL_MAJOR = 1
  integer(c_int), parameter :: JABR_OP_N = 0
  integer(c_int), parameter :: JABR_OP_T = 1
  integer(c_int), parameter :: JABR_OP_J = 2
  integer(c_int), parameter :: JABR_OP_C = 3

  type, bind(c) :: c_jabr_matrix
    type(c_ptr) :: data = c_null_ptr
    integer(c_size_t) :: rows = 0
    integer(c_size_t) :: cols = 0
    integer(c_size_t) :: ld = 0
    integer(c_int) :: layout = JABR_COL_MAJOR
  end type c_jabr_matrix

  type, bind(c) :: c_jabr_vector
    type(c_ptr) :: data = c_null_ptr
    integer(c_size_t) :: len = 0
    integer(c_intptr_t) :: inc = 1
  end type c_jabr_vector

  ! Borrowed 0-based CSC sparse matrix descriptor (`jabr_sparse_csc`).
  type, bind(c) :: c_jabr_sparse_csc
    type(c_ptr) :: data = c_null_ptr
    type(c_ptr) :: colptr = c_null_ptr
    type(c_ptr) :: rowval = c_null_ptr
    integer(c_size_t) :: rows = 0
    integer(c_size_t) :: cols = 0
    integer(c_size_t) :: nnz = 0
  end type c_jabr_sparse_csc

  interface
    function jabr_version() bind(c, name="jabr_version") result(v)
      import :: c_int
      integer(c_int) :: v
    end function jabr_version

    function jabr_status_string(status) bind(c, name="jabr_status_string") result(p)
      import :: c_int, c_ptr
      integer(c_int), value :: status
      type(c_ptr) :: p
    end function jabr_status_string

    function jabr_has_type(name) bind(c, name="jabr_has_type") result(v)
      import :: c_int, c_char
      character(kind=c_char), intent(in) :: name(*)
      integer(c_int) :: v
    end function jabr_has_type

    function jabr_scalar_size(name) bind(c, name="jabr_scalar_size") result(n)
      import :: c_size_t, c_char
      character(kind=c_char), intent(in) :: name(*)
      integer(c_size_t) :: n
    end function jabr_scalar_size

    function jabr_scalar_align(name) bind(c, name="jabr_scalar_align") result(n)
      import :: c_size_t, c_char
      character(kind=c_char), intent(in) :: name(*)
      integer(c_size_t) :: n
    end function jabr_scalar_align

    function jabr_f64_workspace_create(max_threads, out_ws) &
        bind(c, name="jabr_f64_workspace_create") result(status)
      import :: c_size_t, c_ptr, c_int
      integer(c_size_t), value :: max_threads
      type(c_ptr), intent(out) :: out_ws
      integer(c_int) :: status
    end function jabr_f64_workspace_create

    subroutine jabr_f64_workspace_destroy(ws) &
        bind(c, name="jabr_f64_workspace_destroy")
      import :: c_ptr
      type(c_ptr), value :: ws
    end subroutine jabr_f64_workspace_destroy

    function jabr_f64_workspace_max_threads(ws) &
        bind(c, name="jabr_f64_workspace_max_threads") result(n)
      import :: c_ptr, c_size_t
      type(c_ptr), value :: ws
      integer(c_size_t) :: n
    end function jabr_f64_workspace_max_threads

    function jabr_f64_gemm(ws, c, a, op_a, b, op_b, alpha, beta, threads) &
        bind(c, name="jabr_f64_gemm") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_double, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(inout) :: c
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: op_a
      type(c_jabr_matrix), intent(in) :: b
      integer(c_int), value :: op_b
      real(c_double), intent(in) :: alpha, beta
      integer(c_size_t), value :: threads
      integer(c_int) :: status
    end function jabr_f64_gemm

    function jabr_f64_rankk(ws, c, upper, herm, a, op_a, b, op_b, alpha, beta, threads) &
        bind(c, name="jabr_f64_rankk") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_double, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(inout) :: c
      integer(c_int), value :: upper, herm
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: op_a
      type(c_jabr_matrix), intent(in) :: b
      integer(c_int), value :: op_b
      real(c_double), intent(in) :: alpha, beta
      integer(c_size_t), value :: threads
      integer(c_int) :: status
    end function jabr_f64_rankk

    function jabr_f64_rankk_null(ws, c, upper, herm, a, op_a, b_null, op_b, alpha, beta, threads) &
        bind(c, name="jabr_f64_rankk") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_double, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(inout) :: c
      integer(c_int), value :: upper, herm
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: op_a
      type(c_ptr), value :: b_null
      integer(c_int), value :: op_b
      real(c_double), intent(in) :: alpha, beta
      integer(c_size_t), value :: threads
      integer(c_int) :: status
    end function jabr_f64_rankk_null

    function jabr_f64_symm(ws, c, a, upper, herm, conj_a, b, op_b, alpha, beta, &
                           side_left, threads) &
        bind(c, name="jabr_f64_symm") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_double, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(inout) :: c
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: upper, herm, conj_a
      type(c_jabr_matrix), intent(in) :: b
      integer(c_int), value :: op_b
      real(c_double), intent(in) :: alpha, beta
      integer(c_int), value :: side_left
      integer(c_size_t), value :: threads
      integer(c_int) :: status
    end function jabr_f64_symm

    function jabr_f64_trmm(ws, a, upper, op_a, unit, x, alpha, side_left, threads) &
        bind(c, name="jabr_f64_trmm") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_double, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: upper, op_a, unit
      type(c_jabr_matrix), intent(inout) :: x
      real(c_double), intent(in) :: alpha
      integer(c_int), value :: side_left
      integer(c_size_t), value :: threads
      integer(c_int) :: status
    end function jabr_f64_trmm

    function jabr_f64_trsm(ws, a, upper, op_a, unit, x, alpha, side_left, threads) &
        bind(c, name="jabr_f64_trsm") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_double, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: upper, op_a, unit
      type(c_jabr_matrix), intent(inout) :: x
      real(c_double), intent(in) :: alpha
      integer(c_int), value :: side_left
      integer(c_size_t), value :: threads
      integer(c_int) :: status
    end function jabr_f64_trsm

    function jabr_f64_gemmt(ws, c, upper, a, op_a, b, op_b, alpha, beta, threads) &
        bind(c, name="jabr_f64_gemmt") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_double, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(inout) :: c
      integer(c_int), value :: upper
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: op_a
      type(c_jabr_matrix), intent(in) :: b
      integer(c_int), value :: op_b
      real(c_double), intent(in) :: alpha, beta
      integer(c_size_t), value :: threads
      integer(c_int) :: status
    end function jabr_f64_gemmt

    function jabr_f64_dotu(x, y, out) bind(c, name="jabr_f64_dotu") result(status)
      import :: c_jabr_vector, c_double, c_int
      type(c_jabr_vector), intent(in) :: x, y
      real(c_double), intent(out) :: out
      integer(c_int) :: status
    end function jabr_f64_dotu

    function jabr_f64_dotc(x, y, out) bind(c, name="jabr_f64_dotc") result(status)
      import :: c_jabr_vector, c_double, c_int
      type(c_jabr_vector), intent(in) :: x, y
      real(c_double), intent(out) :: out
      integer(c_int) :: status
    end function jabr_f64_dotc

    function jabr_f64_nrm2(x, out) bind(c, name="jabr_f64_nrm2") result(status)
      import :: c_jabr_vector, c_double, c_int
      type(c_jabr_vector), intent(in) :: x
      real(c_double), intent(out) :: out
      integer(c_int) :: status
    end function jabr_f64_nrm2

    function jabr_f64_asum(x, out) bind(c, name="jabr_f64_asum") result(status)
      import :: c_jabr_vector, c_double, c_int
      type(c_jabr_vector), intent(in) :: x
      real(c_double), intent(out) :: out
      integer(c_int) :: status
    end function jabr_f64_asum

    function jabr_f64_iamax(x, out) bind(c, name="jabr_f64_iamax") result(status)
      import :: c_jabr_vector, c_size_t, c_int
      type(c_jabr_vector), intent(in) :: x
      integer(c_size_t), intent(out) :: out
      integer(c_int) :: status
    end function jabr_f64_iamax

    function jabr_f64_axpy(alpha, x, y) bind(c, name="jabr_f64_axpy") result(status)
      import :: c_jabr_vector, c_double, c_int
      real(c_double), intent(in) :: alpha
      type(c_jabr_vector), intent(in) :: x
      type(c_jabr_vector), intent(inout) :: y
      integer(c_int) :: status
    end function jabr_f64_axpy

    function jabr_f64_axpby(alpha, x, beta, y) bind(c, name="jabr_f64_axpby") result(status)
      import :: c_jabr_vector, c_double, c_int
      real(c_double), intent(in) :: alpha, beta
      type(c_jabr_vector), intent(in) :: x
      type(c_jabr_vector), intent(inout) :: y
      integer(c_int) :: status
    end function jabr_f64_axpby

    function jabr_f64_scal(alpha, x) bind(c, name="jabr_f64_scal") result(status)
      import :: c_jabr_vector, c_double, c_int
      real(c_double), intent(in) :: alpha
      type(c_jabr_vector), intent(inout) :: x
      integer(c_int) :: status
    end function jabr_f64_scal

    function jabr_f64_copy(x, y) bind(c, name="jabr_f64_copy") result(status)
      import :: c_jabr_vector, c_int
      type(c_jabr_vector), intent(in) :: x
      type(c_jabr_vector), intent(inout) :: y
      integer(c_int) :: status
    end function jabr_f64_copy

    function jabr_f64_swap(x, y) bind(c, name="jabr_f64_swap") result(status)
      import :: c_jabr_vector, c_int
      type(c_jabr_vector), intent(inout) :: x, y
      integer(c_int) :: status
    end function jabr_f64_swap

    function jabr_f64_rot(x, y, c, s) bind(c, name="jabr_f64_rot") result(status)
      import :: c_jabr_vector, c_double, c_int
      type(c_jabr_vector), intent(inout) :: x, y
      real(c_double), intent(in) :: c, s
      integer(c_int) :: status
    end function jabr_f64_rot

    function jabr_f64_rotg(a, b, c, s) bind(c, name="jabr_f64_rotg") result(status)
      import :: c_double, c_int
      real(c_double), intent(inout) :: a
      real(c_double), intent(in) :: b
      real(c_double), intent(out) :: c, s
      integer(c_int) :: status
    end function jabr_f64_rotg

    function jabr_f64_gemv(a, op_a, x, y, alpha, beta) &
        bind(c, name="jabr_f64_gemv") result(status)
      import :: c_jabr_matrix, c_jabr_vector, c_int, c_double
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: op_a
      type(c_jabr_vector), intent(in) :: x
      type(c_jabr_vector), intent(inout) :: y
      real(c_double), intent(in) :: alpha, beta
      integer(c_int) :: status
    end function jabr_f64_gemv

    function jabr_f64_symv(a, upper, herm, conj_a, x, y, alpha, beta) &
        bind(c, name="jabr_f64_symv") result(status)
      import :: c_jabr_matrix, c_jabr_vector, c_int, c_double
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: upper, herm, conj_a
      type(c_jabr_vector), intent(in) :: x
      type(c_jabr_vector), intent(inout) :: y
      real(c_double), intent(in) :: alpha, beta
      integer(c_int) :: status
    end function jabr_f64_symv

    function jabr_f64_trmv(a, upper, op_a, unit, x) &
        bind(c, name="jabr_f64_trmv") result(status)
      import :: c_jabr_matrix, c_jabr_vector, c_int
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: upper, op_a, unit
      type(c_jabr_vector), intent(inout) :: x
      integer(c_int) :: status
    end function jabr_f64_trmv

    function jabr_f64_trsv(a, upper, op_a, unit, x) &
        bind(c, name="jabr_f64_trsv") result(status)
      import :: c_jabr_matrix, c_jabr_vector, c_int
      type(c_jabr_matrix), intent(in) :: a
      integer(c_int), value :: upper, op_a, unit
      type(c_jabr_vector), intent(inout) :: x
      integer(c_int) :: status
    end function jabr_f64_trsv

    function jabr_f64_ger(a, x, y, alpha, conj_y) &
        bind(c, name="jabr_f64_ger") result(status)
      import :: c_jabr_matrix, c_jabr_vector, c_int, c_double
      type(c_jabr_matrix), intent(inout) :: a
      type(c_jabr_vector), intent(in) :: x, y
      real(c_double), intent(in) :: alpha
      integer(c_int), value :: conj_y
      integer(c_int) :: status
    end function jabr_f64_ger

    function jabr_f64_syr(a, upper, herm, x, alpha) &
        bind(c, name="jabr_f64_syr") result(status)
      import :: c_jabr_matrix, c_jabr_vector, c_int, c_double
      type(c_jabr_matrix), intent(inout) :: a
      integer(c_int), value :: upper, herm
      type(c_jabr_vector), intent(in) :: x
      real(c_double), intent(in) :: alpha
      integer(c_int) :: status
    end function jabr_f64_syr

    function jabr_f64_syr2(a, upper, herm, x, y, alpha) &
        bind(c, name="jabr_f64_syr2") result(status)
      import :: c_jabr_matrix, c_jabr_vector, c_int, c_double
      type(c_jabr_matrix), intent(inout) :: a
      integer(c_int), value :: upper, herm
      type(c_jabr_vector), intent(in) :: x, y
      real(c_double), intent(in) :: alpha
      integer(c_int) :: status
    end function jabr_f64_syr2

    function jabr_f64_cholesky_factor(ws, a, l, upper, herm, check, threads, info) &
        bind(c, name="jabr_f64_cholesky_factor") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      type(c_jabr_matrix), intent(inout) :: l
      integer(c_int), value :: upper, herm, check
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_cholesky_factor

    function jabr_f64_lu_factor_0b(ws, a, out, piv, check, threads, info) &
        bind(c, name="jabr_f64_lu_factor_0b") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      type(c_jabr_matrix), intent(inout) :: out
      integer(c_size_t), intent(inout) :: piv(*)
      integer(c_int), value :: check
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_lu_factor_0b

    function jabr_f64_qr_factor_0b(ws, a, out, tau, piv, pivot, threads, info) &
        bind(c, name="jabr_f64_qr_factor_0b") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t, c_double
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      type(c_jabr_matrix), intent(inout) :: out
      real(c_double), intent(inout) :: tau(*)
      integer(c_size_t), intent(inout) :: piv(*)
      integer(c_int), value :: pivot
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_qr_factor_0b

    function jabr_f64_ldlt_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, &
                                     threads, info) &
        bind(c, name="jabr_f64_ldlt_factor_0b") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t, c_signed_char
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      type(c_jabr_matrix), intent(inout) :: l, d
      integer(c_size_t), intent(inout) :: perm(*)
      integer(c_signed_char), intent(inout) :: block2(*)
      integer(c_int), value :: upper, herm, check
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_ldlt_factor_0b

    function jabr_f64_ldlt_unpivoted_factor_0b(ws, a, l, d, perm, block2, upper, herm, &
                                               check, threads, info) &
        bind(c, name="jabr_f64_ldlt_unpivoted_factor_0b") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t, c_signed_char
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      type(c_jabr_matrix), intent(inout) :: l, d
      integer(c_size_t), intent(inout) :: perm(*)
      integer(c_signed_char), intent(inout) :: block2(*)
      integer(c_int), value :: upper, herm, check
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_ldlt_unpivoted_factor_0b

    ! Optional output descriptors (`vectors`, `u`, `vt`) are passed as
    ! `c_loc(desc)` or `c_null_ptr` for values-only calls.
    function jabr_f64_eigen_sym(ws, a, values, vectors, upper, herm, threads, info) &
        bind(c, name="jabr_f64_eigen_sym") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t, c_double
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      real(c_double), intent(inout) :: values(*)
      type(c_ptr), value :: vectors
      integer(c_int), value :: upper, herm
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_eigen_sym

    ! Writes complex (c64) eigenvalues and eigenvectors.
    function jabr_f64_eigen_general(ws, a, values, vectors, threads, info) &
        bind(c, name="jabr_f64_eigen_general") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t, c_double_complex
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      complex(c_double_complex), intent(inout) :: values(*)
      type(c_ptr), value :: vectors
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_eigen_general

    function jabr_f64_svd_factor(ws, a, u, s, vt, full, threads, info) &
        bind(c, name="jabr_f64_svd_factor") result(status)
      import :: c_ptr, c_jabr_matrix, c_int, c_size_t, c_double
      type(c_ptr), value :: ws
      type(c_jabr_matrix), intent(in) :: a
      type(c_ptr), value :: u
      real(c_double), intent(inout) :: s(*)
      type(c_ptr), value :: vt
      integer(c_int), value :: full
      integer(c_size_t), value :: threads
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_svd_factor

    ! Sparse direct factorizations (0-based CSC input, opaque handles).

    function jabr_f64_sparse_cholesky_factor(a, check, out, info) &
        bind(c, name="jabr_f64_sparse_cholesky_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      integer(c_int), value :: check
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_sparse_cholesky_factor

    function jabr_f64_sparse_ldlt_factor(a, out, info) &
        bind(c, name="jabr_f64_sparse_ldlt_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_sparse_ldlt_factor

    function jabr_f64_sparse_lu_factor(a, out, info) &
        bind(c, name="jabr_f64_sparse_lu_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_sparse_lu_factor

    function jabr_f64_sparse_qr_factor(a, out, info) &
        bind(c, name="jabr_f64_sparse_qr_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f64_sparse_qr_factor

    function jabr_f64_sparse_factor_solve(factor, b, x) &
        bind(c, name="jabr_f64_sparse_factor_solve") result(status)
      import :: c_ptr, c_double, c_int
      type(c_ptr), value :: factor
      real(c_double), intent(in) :: b(*)
      real(c_double), intent(out) :: x(*)
      integer(c_int) :: status
    end function jabr_f64_sparse_factor_solve

    subroutine jabr_f64_sparse_factor_free(factor) &
        bind(c, name="jabr_f64_sparse_factor_free")
      import :: c_ptr
      type(c_ptr), value :: factor
    end subroutine jabr_f64_sparse_factor_free

    function jabr_f32_sparse_cholesky_factor(a, check, out, info) &
        bind(c, name="jabr_f32_sparse_cholesky_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      integer(c_int), value :: check
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f32_sparse_cholesky_factor

    function jabr_f32_sparse_ldlt_factor(a, out, info) &
        bind(c, name="jabr_f32_sparse_ldlt_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f32_sparse_ldlt_factor

    function jabr_f32_sparse_lu_factor(a, out, info) &
        bind(c, name="jabr_f32_sparse_lu_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f32_sparse_lu_factor

    function jabr_f32_sparse_qr_factor(a, out, info) &
        bind(c, name="jabr_f32_sparse_qr_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_f32_sparse_qr_factor

    function jabr_f32_sparse_factor_solve(factor, b, x) &
        bind(c, name="jabr_f32_sparse_factor_solve") result(status)
      import :: c_ptr, c_float, c_int
      type(c_ptr), value :: factor
      real(c_float), intent(in) :: b(*)
      real(c_float), intent(out) :: x(*)
      integer(c_int) :: status
    end function jabr_f32_sparse_factor_solve

    subroutine jabr_f32_sparse_factor_free(factor) &
        bind(c, name="jabr_f32_sparse_factor_free")
      import :: c_ptr
      type(c_ptr), value :: factor
    end subroutine jabr_f32_sparse_factor_free

    function jabr_c64_sparse_cholesky_factor(a, check, out, info) &
        bind(c, name="jabr_c64_sparse_cholesky_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      integer(c_int), value :: check
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_c64_sparse_cholesky_factor

    function jabr_c64_sparse_ldlt_factor(a, out, info) &
        bind(c, name="jabr_c64_sparse_ldlt_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_c64_sparse_ldlt_factor

    function jabr_c64_sparse_lu_factor(a, out, info) &
        bind(c, name="jabr_c64_sparse_lu_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_c64_sparse_lu_factor

    function jabr_c64_sparse_qr_factor(a, out, info) &
        bind(c, name="jabr_c64_sparse_qr_factor") result(status)
      import :: c_jabr_sparse_csc, c_int, c_ptr, c_size_t
      type(c_jabr_sparse_csc), intent(in) :: a
      type(c_ptr), intent(out) :: out
      integer(c_size_t), intent(out) :: info
      integer(c_int) :: status
    end function jabr_c64_sparse_qr_factor

    function jabr_c64_sparse_factor_solve(factor, b, x) &
        bind(c, name="jabr_c64_sparse_factor_solve") result(status)
      import :: c_ptr, c_double_complex, c_int
      type(c_ptr), value :: factor
      complex(c_double_complex), intent(in) :: b(*)
      complex(c_double_complex), intent(out) :: x(*)
      integer(c_int) :: status
    end function jabr_c64_sparse_factor_solve

    subroutine jabr_c64_sparse_factor_free(factor) &
        bind(c, name="jabr_c64_sparse_factor_free")
      import :: c_ptr
      type(c_ptr), value :: factor
    end subroutine jabr_c64_sparse_factor_free
  end interface
end module jabr_c

/*
 * jabr.h - C ABI of the Jabr BLAS kernels (libjabr): levels 1, 2 and 3 for
 * dense, band and packed storage, in row- or column-major layout.
 *
 * Build: `zig build lib` in native/ installs zig-out/lib/libjabr.{so,a}
 * (.dylib/.dll on other targets) and zig-out/include/jabr.h.
 * By default only `f32` and `f64` kernels are exported; pass
 * `-Dtypes=f16,f32,f64,...` (or `-Dtypes=all`) to select others.
 *
 * Scalar types and function prefixes
 * -----------------------------------
 *   jabr_f16_*   IEEE half          (_Float16)
 *   jabr_f32_*   float
 *   jabr_f64_*   double
 *   jabr_f80_*   x87 80-bit extended, stored in 16 bytes (jabr_f80)
 *   jabr_f128_*  IEEE binary128     (jabr_f128)
 *   jabr_c16_*, jabr_c32_*, jabr_c64_*, jabr_c80_*, jabr_c128_*
 *                complex {re, im} pairs of the matching real type
 *                (layout-compatible with C99 _Complex and Julia Complex{T}).
 * Only the selected types' functions (and f80/f128 scalar helpers when the
 * real or matching complex type is selected) exist in a given build; check
 * `jabr_has_type(name)` before using a type.
 * All scalars (alpha, beta) are passed by pointer to the element type.
 *
 * Matrices
 * --------
 * A jabr_matrix describes a logical rows x cols matrix in a caller-owned
 * buffer. Element (i, j) (0-based) lives at
 *     data[i * ld + j]   for JABR_ROW_MAJOR (ld >= cols)
 *     data[j * ld + i]   for JABR_COL_MAJOR (ld >= rows)
 * Operands may use any mix of layouts; nothing is copied. Buffers must hold
 * the full strided span and outputs must not overlap inputs.
 *
 * Vectors
 * -------
 * A jabr_vector describes `len` elements data[k * inc] for k in 0..len-1
 * when inc > 0. For inc < 0 the vector runs backwards, BLAS-style: `data`
 * still points at the lowest-addressed element and element k lives at
 * data[(len - 1 - k) * |inc|]. inc must be nonzero unless len == 0.
 *
 * Band storage (gbmv, sbmv, tbmv, tbsv)
 * -------------------------------------
 * An m x n band matrix with kl sub- and ku super-diagonals is stored in a
 * (kl + ku + 1) x n jabr_matrix `ab` (either layout) with
 *     A(i, j) = ab(ku + i - j, j)   for max(0, j - ku) <= i <= min(m-1, j + kl).
 * Symmetric/Hermitian/triangular band routines take k diagonals of the
 * `upper` triangle (kl = 0, ku = k) or the lower one (kl = k, ku = 0).
 *
 * Packed storage (spmv, spr, spr2, tpmv, tpsv, spmm, tpmm, tpsm)
 * --------------------------------------------------------------
 * One triangle of an n x n matrix, n(n+1)/2 contiguous elements packed
 * column by column (the BLAS xSPMV order):
 *     upper: A(i, j) = ap[i + j(j+1)/2]          (i <= j)
 *     lower: A(i, j) = ap[i + (2n-j-1)j/2]       (i >= j)
 * A row-by-row packing of one triangle equals the column packing of the
 * opposite triangle of the transpose: pass !upper (and, for Hermitian
 * matrices, toggle conj_a; for triangular ones, toggle the transpose bit
 * of op_a).
 *
 * Operations (op_* arguments)
 * ---------------------------
 *   JABR_OP_N  op(X) = X              JABR_OP_T  op(X) = X^T
 *   JABR_OP_J  op(X) = conj(X)        JABR_OP_C  op(X) = X^H
 * Conjugation is the identity for real types.
 *
 * Threads and workspaces
 * ----------------------
 * Each call uses a workspace created for one scalar type. A workspace
 * serves one call at a time; use one per thread for concurrent calls.
 * `threads` must be in 1..max_threads of the workspace.
 */
#ifndef JABR_H
#define JABR_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum jabr_status {
    JABR_OK = 0,
    JABR_OUT_OF_MEMORY = 1,
    JABR_DIMENSION_MISMATCH = 2,
    JABR_INVALID_THREAD_COUNT = 3,
    JABR_INVALID_ARGUMENT = 4,
    JABR_SINGULAR = 5,
    JABR_NOT_POSITIVE_DEFINITE = 6,
    JABR_NO_CONVERGENCE = 7
} jabr_status;

typedef enum jabr_layout { JABR_ROW_MAJOR = 0, JABR_COL_MAJOR = 1 } jabr_layout;

enum { JABR_OP_N = 0, JABR_OP_T = 1, JABR_OP_J = 2, JABR_OP_C = 3 };

typedef struct jabr_matrix {
    void *data;
    size_t rows;
    size_t cols;
    size_t ld;
    int layout; /* jabr_layout */
} jabr_matrix;

typedef struct jabr_vector {
    void *data;   /* lowest-addressed element */
    size_t len;
    ptrdiff_t inc; /* signed stride in elements */
} jabr_vector;

/*
 * Sparse matrix descriptor (compressed sparse columns, 0-based).
 * `colptr` has `cols + 1` entries with `colptr[0] == 0`; `rowval` has `nnz`
 * row indices sorted ascending inside each column; `data` points at `nnz`
 * values of the scalar type. The descriptor borrows all arrays for the call.
 */
typedef struct jabr_sparse_csc {
    const void *data;
    const size_t *colptr;
    const size_t *rowval;
    size_t rows;
    size_t cols;
    size_t nnz;
} jabr_sparse_csc;

typedef struct jabr_workspace jabr_workspace;

/* Opaque storage for the scalar types C lacks (16 bytes, 16-byte aligned). */
typedef struct jabr_f80 { _Alignas(16) unsigned char bytes[16]; } jabr_f80;
typedef struct jabr_f128 { _Alignas(16) unsigned char bytes[16]; } jabr_f128;
typedef struct jabr_c16 { _Float16 re, im; } jabr_c16;
typedef struct jabr_c32 { float re, im; } jabr_c32;
typedef struct jabr_c64 { double re, im; } jabr_c64;
typedef struct jabr_c80 { jabr_f80 re, im; } jabr_c80;
typedef struct jabr_c128 { jabr_f128 re, im; } jabr_c128;

/* ABI version (currently 4). */
int jabr_version(void);
/* Static description of a status code. */
const char *jabr_status_string(int status);
/* Nonzero if the scalar type has its kernel API compiled into this library. */
int jabr_has_type(const char *name);
/* sizeof/alignof of a scalar type by name ("f80", "c128", ...); 0 if unknown. */
size_t jabr_scalar_size(const char *name);
size_t jabr_scalar_align(const char *name);

/*
 * Per-type kernel API. For each (T, t) in the list below:
 *
 * jabr_status jabr_<t>_workspace_create(size_t max_threads, jabr_workspace **out);
 * void        jabr_<t>_workspace_destroy(jabr_workspace *ws);
 * size_t      jabr_<t>_workspace_max_threads(const jabr_workspace *ws);
 *
 * GEMM:  C = alpha * op_a(A) * op_b(B) + beta * C
 * jabr_status jabr_<t>_gemm(jabr_workspace *ws, const jabr_matrix *c,
 *     const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b,
 *     const T *alpha, const T *beta, size_t threads);
 *
 * Rank-k update of one triangle (upper != 0 selects the upper one) of the
 * square C, with L = op_a(A) and R = op_b(B) (both n x k):
 *   herm == 0, b == NULL: C = alpha*L*L^T + beta*C                (SYRK)
 *   herm == 0, b != NULL: C = alpha*L*R^T + alpha*R*L^T + beta*C  (SYR2K)
 *   herm != 0, b == NULL: C = alpha*L*L^H + beta*C                (HERK)
 *   herm != 0, b != NULL: C = alpha*L*R^H + conj(alpha)*R*L^H + beta*C (HER2K)
 * Hermitian updates take a real beta (and a real alpha for HERK; a nonzero
 * imaginary part returns JABR_INVALID_ARGUMENT) and set the diagonal
 * imaginary parts to zero.
 * jabr_status jabr_<t>_rankk(jabr_workspace *ws, const jabr_matrix *c,
 *     int upper, int herm, const jabr_matrix *a, int op_a,
 *     const jabr_matrix *b, int op_b, const T *alpha, const T *beta,
 *     size_t threads);
 *
 * SYMM/HEMM: C = alpha*S*op_b(B) + beta*C (side_left != 0) or
 * alpha*op_b(B)*S + beta*C, where S is symmetric (herm == 0) or Hermitian
 * read from the `upper` triangle of A, conjugated when conj_a != 0.
 * jabr_status jabr_<t>_symm(jabr_workspace *ws, const jabr_matrix *c,
 *     const jabr_matrix *a, int upper, int herm, int conj_a,
 *     const jabr_matrix *b, int op_b, const T *alpha, const T *beta,
 *     int side_left, size_t threads);
 *
 * TRMM: X = alpha*op_a(A)*X (side_left != 0) or alpha*X*op_a(A).
 * TRSM: solve op_a(A)*Y = alpha*X or Y*op_a(A) = alpha*X in place.
 * A is triangular from its `upper` triangle; unit != 0 assumes a unit
 * diagonal.
 * jabr_status jabr_<t>_trmm(jabr_workspace *ws, const jabr_matrix *a,
 *     int upper, int op_a, int unit, const jabr_matrix *x, const T *alpha,
 *     int side_left, size_t threads);
 * jabr_status jabr_<t>_trsm(... same as trmm ...);
 *
 * GEMMT: one triangle of C = alpha*op_a(A)*op_b(B) + beta*C (C square).
 * jabr_status jabr_<t>_gemmt(jabr_workspace *ws, const jabr_matrix *c,
 *     int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b,
 *     int op_b, const T *alpha, const T *beta, size_t threads);
 *
 * Level 1 and 2 (no workspace, single-threaded). R is the real type of T.
 * Lengths must agree; outputs are written through pointers.
 *   dotu(x, y, *out)          out = sum x[k] * y[k]
 *   dotc(x, y, *out)          out = sum conj(x[k]) * y[k]
 *   nrm2(x, *out: R)          Euclidean norm, overflow-safe
 *   asum(x, *out: R)          sum |re| + |im|
 *   iamax(x, *out: size_t)    1-based index of max |re|+|im|; 0 when empty
 *   axpy(alpha, x, y)         y = alpha*x + y
 *   axpby(alpha, x, beta, y)  y = alpha*x + beta*y
 *   scal(alpha, x)            x = alpha*x
 *   copy(x, y), swap(x, y)
 *   rot(x, y, c: R, s)        plane rotation (x, y) <- (c x + s y, c y - conj(s) x)
 *   rotg(a, b, c: R, s)       construct a Givens rotation; *a becomes r
 *   rotm, rotmg               modified Givens (real types only; param[5])
 *   gemv(a, op_a, x, y, alpha, beta)              y = alpha op(A) x + beta y
 *   gbmv(ab, m, kl, ku, op_a, x, y, alpha, beta)  same, A band (m x ab.cols)
 *   symv(a, upper, herm, conj_a, x, y, alpha, beta)
 *   sbmv(ab, k, upper, herm, conj_a, x, y, alpha, beta)
 *   spmv(ap, n, upper, herm, conj_a, x, y, alpha, beta)
 *       y = alpha S x + beta y, S symmetric (herm == 0) or Hermitian from
 *       the `upper` triangle, conjugated when conj_a != 0
 *   trmv/trsv(a, upper, op_a, unit, x)        x = op(A) x / solve op(A) y = x
 *   tbmv/tbsv(ab, k, upper, op_a, unit, x)    band triangular
 *   tpmv/tpsv(ap, n, upper, op_a, unit, x)    packed triangular
 *   ger(a, x, y, alpha, conj_y)   A += alpha x y^T (y^H when conj_y != 0)
 *   syr(a, upper, herm, x, alpha), spr(ap, n, upper, herm, x, alpha)
 *       S += alpha x x^T (x x^H when herm != 0; alpha must be real then,
 *       a nonzero imaginary part returns JABR_INVALID_ARGUMENT)
 *   syr2(a, upper, herm, x, y, alpha), spr2(ap, n, upper, herm, x, y, alpha)
 *       S += alpha x y^T + alpha y x^T (Hermitian: alpha x y^H + conj(alpha) y x^H)
 *
 * Packed matrix-matrix (single-threaded):
 *   spmm(ap, n, upper, herm, conj_a, b, c, alpha, beta, side_left)
 *       C = alpha S B + beta C (side_left != 0) or alpha B S + beta C
 *   tpmm/tpsm(ap, n, upper, op_a, unit, x, alpha, side_left)
 *       X = alpha op(A) X, alpha X op(A), or the corresponding solves
 */
#define JABR_DECLARE_KERNELS(t, T, R)                                                      \
    jabr_status jabr_##t##_workspace_create(size_t max_threads, jabr_workspace **out);    \
    void jabr_##t##_workspace_destroy(jabr_workspace *ws);                                \
    size_t jabr_##t##_workspace_max_threads(const jabr_workspace *ws);                    \
    jabr_status jabr_##t##_gemm(jabr_workspace *ws, const jabr_matrix *c,                 \
                                const jabr_matrix *a, int op_a, const jabr_matrix *b,     \
                                int op_b, const T *alpha, const T *beta, size_t threads); \
    jabr_status jabr_##t##_rankk(jabr_workspace *ws, const jabr_matrix *c, int upper,     \
                                 int herm, const jabr_matrix *a, int op_a,                \
                                 const jabr_matrix *b, int op_b, const T *alpha,          \
                                 const T *beta, size_t threads);                          \
    jabr_status jabr_##t##_symm(jabr_workspace *ws, const jabr_matrix *c,                 \
                                const jabr_matrix *a, int upper, int herm, int conj_a,    \
                                const jabr_matrix *b, int op_b, const T *alpha,           \
                                const T *beta, int side_left, size_t threads);            \
    jabr_status jabr_##t##_trmm(jabr_workspace *ws, const jabr_matrix *a, int upper,      \
                                int op_a, int unit, const jabr_matrix *x, const T *alpha, \
                                int side_left, size_t threads);                           \
    jabr_status jabr_##t##_trsm(jabr_workspace *ws, const jabr_matrix *a, int upper,      \
                                int op_a, int unit, const jabr_matrix *x, const T *alpha, \
                                int side_left, size_t threads);                           \
    jabr_status jabr_##t##_gemmt(jabr_workspace *ws, const jabr_matrix *c, int upper,     \
                                 const jabr_matrix *a, int op_a, const jabr_matrix *b,    \
                                 int op_b, const T *alpha, const T *beta, size_t threads); \
    jabr_status jabr_##t##_dotu(const jabr_vector *x, const jabr_vector *y, T *out);                    \
    jabr_status jabr_##t##_dotc(const jabr_vector *x, const jabr_vector *y, T *out);                    \
    jabr_status jabr_##t##_nrm2(const jabr_vector *x, R *out);                                      \
    jabr_status jabr_##t##_asum(const jabr_vector *x, R *out);                                      \
    jabr_status jabr_##t##_iamax(const jabr_vector *x, size_t *out);                                \
    jabr_status jabr_##t##_axpy(const T *alpha, const jabr_vector *x, const jabr_vector *y);            \
    jabr_status jabr_##t##_axpby(const T *alpha, const jabr_vector *x, const T *beta,             \
                                 const jabr_vector *y);                                             \
    jabr_status jabr_##t##_scal(const T *alpha, const jabr_vector *x);                              \
    jabr_status jabr_##t##_copy(const jabr_vector *x, const jabr_vector *y);                            \
    jabr_status jabr_##t##_swap(const jabr_vector *x, const jabr_vector *y);                            \
    jabr_status jabr_##t##_rot(const jabr_vector *x, const jabr_vector *y, const R *c, const T *s);     \
    jabr_status jabr_##t##_rotg(T *a, const T *b, R *c, T *s);                            \
    jabr_status jabr_##t##_gemv(const jabr_matrix *a, int op_a, const jabr_vector *x,               \
                                const jabr_vector *y, const T *alpha, const T *beta);               \
    jabr_status jabr_##t##_gbmv(const jabr_matrix *ab, size_t m, size_t kl, size_t ku,    \
                                int op_a, const jabr_vector *x, const jabr_vector *y, const T *alpha,   \
                                const T *beta);                                           \
    jabr_status jabr_##t##_symv(const jabr_matrix *a, int upper, int herm, int conj_a,    \
                                const jabr_vector *x, const jabr_vector *y, const T *alpha,             \
                                const T *beta);                                           \
    jabr_status jabr_##t##_sbmv(const jabr_matrix *ab, size_t k, int upper, int herm,     \
                                int conj_a, const jabr_vector *x, const jabr_vector *y,                 \
                                const T *alpha, const T *beta);                           \
    jabr_status jabr_##t##_spmv(T *ap, size_t n, int upper, int herm, int conj_a,         \
                                const jabr_vector *x, const jabr_vector *y, const T *alpha,             \
                                const T *beta);                                           \
    jabr_status jabr_##t##_trmv(const jabr_matrix *a, int upper, int op_a, int unit,      \
                                const jabr_vector *x);                                              \
    jabr_status jabr_##t##_trsv(const jabr_matrix *a, int upper, int op_a, int unit,      \
                                const jabr_vector *x);                                              \
    jabr_status jabr_##t##_tbmv(const jabr_matrix *ab, size_t k, int upper, int op_a,     \
                                int unit, const jabr_vector *x);                                    \
    jabr_status jabr_##t##_tbsv(const jabr_matrix *ab, size_t k, int upper, int op_a,     \
                                int unit, const jabr_vector *x);                                    \
    jabr_status jabr_##t##_tpmv(T *ap, size_t n, int upper, int op_a, int unit,           \
                                const jabr_vector *x);                                              \
    jabr_status jabr_##t##_tpsv(T *ap, size_t n, int upper, int op_a, int unit,           \
                                const jabr_vector *x);                                              \
    jabr_status jabr_##t##_ger(const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y,        \
                               const T *alpha, int conj_y);                               \
    jabr_status jabr_##t##_syr(const jabr_matrix *a, int upper, int herm,                 \
                               const jabr_vector *x, const T *alpha);                               \
    jabr_status jabr_##t##_spr(T *ap, size_t n, int upper, int herm, const jabr_vector *x,          \
                               const T *alpha);                                           \
    jabr_status jabr_##t##_syr2(const jabr_matrix *a, int upper, int herm,                \
                                const jabr_vector *x, const jabr_vector *y, const T *alpha);            \
    jabr_status jabr_##t##_spr2(T *ap, size_t n, int upper, int herm, const jabr_vector *x,         \
                                const jabr_vector *y, const T *alpha);                              \
    jabr_status jabr_##t##_spmm(T *ap, size_t n, int upper, int herm, int conj_a,         \
                                const jabr_matrix *b, const jabr_matrix *c,               \
                                const T *alpha, const T *beta, int side_left);            \
    jabr_status jabr_##t##_tpmm(T *ap, size_t n, int upper, int op_a, int unit,           \
                                const jabr_matrix *x, const T *alpha, int side_left);     \
    jabr_status jabr_##t##_tpsm(T *ap, size_t n, int upper, int op_a, int unit,           \
                                const jabr_matrix *x, const T *alpha, int side_left);

/* Modified Givens rotations, real types only. */
#define JABR_DECLARE_ROTM(t, T)                                                           \
    jabr_status jabr_##t##_rotm(const jabr_vector *x, const jabr_vector *y, const T param[5]);          \
    jabr_status jabr_##t##_rotmg(T *d1, T *d2, T *x1, const T *y1, T param[5]);

JABR_DECLARE_KERNELS(f16, _Float16, _Float16)
JABR_DECLARE_KERNELS(f32, float, float)
JABR_DECLARE_KERNELS(f64, double, double)
JABR_DECLARE_KERNELS(f80, jabr_f80, jabr_f80)
JABR_DECLARE_KERNELS(f128, jabr_f128, jabr_f128)
JABR_DECLARE_KERNELS(c16, jabr_c16, _Float16)
JABR_DECLARE_KERNELS(c32, jabr_c32, float)
JABR_DECLARE_KERNELS(c64, jabr_c64, double)
JABR_DECLARE_KERNELS(c80, jabr_c80, jabr_f80)
JABR_DECLARE_KERNELS(c128, jabr_c128, jabr_f128)
JABR_DECLARE_ROTM(f16, _Float16)
JABR_DECLARE_ROTM(f32, float)
JABR_DECLARE_ROTM(f64, double)
JABR_DECLARE_ROTM(f80, jabr_f80)
JABR_DECLARE_ROTM(f128, jabr_f128)

/*
 * Dense factorizations (workspace per scalar type; inputs may use any
 * layout, output factors must be column-major; outputs must not overlap
 * inputs).  The scalar `T` is the element type of the factorization.
 * `info` receives the 1-based pivot position on JABR_SINGULAR or
 * JABR_NOT_POSITIVE_DEFINITE (0 otherwise).
 *
 * Cholesky: lower factor L of A = L*L^H (upper triangle selected by `upper`).
 * Complex inputs must be Hermitian (`herm != 0`); complex `herm == 0` returns
 * JABR_INVALID_ARGUMENT.  `herm` is ignored for real types.
 * jabr_status jabr_<t>_cholesky_factor(jabr_workspace *ws,
 *     const jabr_matrix *a, const jabr_matrix *l, int upper, int herm,
 *     int check, size_t threads, size_t *info);
 * For `jabr_<t>_cholesky_factor_prepared` the factor buffer `l` already holds
 * the prepared Hermitian input in its lower triangle (real diagonal for
 * complex, strict upper ignored), and is factored in place without an input
 * mirror/copy or upper-triangle clearing. `jabr_<t>_cholesky_copy_lower` copies
 * the lower triangle of column-major square `src` into `dst` (disjoint):
 * jabr_status jabr_<t>_cholesky_factor_prepared(jabr_workspace *ws,
 *     const jabr_matrix *l, int herm, int check, size_t threads, size_t *info);
 * jabr_status jabr_<t>_cholesky_copy_lower(jabr_workspace *ws,
 *     const jabr_matrix *src, const jabr_matrix *dst, size_t threads);
 *
 * LU with partial pivoting: out is the compact L\U factor; `piv` has
 * min(rows, cols) entries and is 0-based (`_0b`) or 1-based (`_1b`).
 * jabr_status jabr_<t>_lu_factor_0b(..., size_t *piv, int check,
 *     size_t threads, size_t *info);
 * jabr_status jabr_<t>_lu_factor_1b(...);
 *
 * Householder QR: out is the compact reflector/R factor, `tau` has
 * min(rows, cols) entries, `piv` has cols entries (column permutation when
 * `pivot != 0`), 0- or 1-based.
 * jabr_status jabr_<t>_qr_factor_0b(jabr_workspace *ws,
 *     const jabr_matrix *a, const jabr_matrix *out, T *tau, size_t *piv,
 *     int pivot, size_t threads, size_t *info);
 * jabr_status jabr_<t>_qr_factor_1b(...);
 *
 * LDLT (Hermitian/symmetric): L is unit lower triangular, D block diagonal
 * (1x1/2x2 for Bunch-Kaufman), `perm` has rows entries and `block2` (unsigned
 * char) marks the first position of each 2x2 block.  `_unpivoted_` omits
 * pivoting and returns the natural permutation.
 * jabr_status jabr_<t>_ldlt_factor_0b(jabr_workspace *ws,
 *     const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d,
 *     size_t *perm, unsigned char *block2, int upper, int herm, int check,
 *     size_t threads, size_t *info);
 * jabr_status jabr_<t>_ldlt_factor_1b(...);
 * jabr_status jabr_<t>_ldlt_unpivoted_factor_0b(...);
 * jabr_status jabr_<t>_ldlt_unpivoted_factor_1b(...);
 *
 * Compact pivoted LDLT returns the 1x1/2x2 D blocks as `ddiag` and `dsub`
 * arrays of `rows` entries instead of a dense n x n D matrix: `ddiag[i]` is
 * D(i,i), and for a 2x2 block starting at i (`block2[i] != 0`) `dsub[i]` is
 * its lower off-diagonal D(i+1,i); the upper entry D(i,i+1) equals
 * `dsub[i]`, or `conj(dsub[i])` when `herm != 0`. `dsub` is zero elsewhere.
 * With `check != 0` on a singular matrix, `ddiag` and `dsub` are zero.
 * jabr_status jabr_<t>_ldlt_factor_compact_0b(jabr_workspace *ws,
 *     const jabr_matrix *a, const jabr_matrix *l, T *ddiag, T *dsub,
 *     size_t *perm, unsigned char *block2, int upper, int herm, int check,
 *     size_t threads, size_t *info);
 * jabr_status jabr_<t>_ldlt_factor_compact_1b(...);
 *
 * Symmetry check of a square matrix by value: `*herm` is set to 1 when every
 * strictly lower entry equals the conjugate of its mirror and (complex) every
 * diagonal entry is real, `*sym` to 1 when every strictly lower entry equals
 * its mirror; a NaN matches a NaN. Real matrices get equal answers. A non-NULL
 * `out` (column-major, same size, not overlapping `a`) also receives the
 * diagonal and strict lower triangle of `a` (complete whenever an answer is
 * 1; its strict upper triangle is left as is), ready for an in-place
 * factorization.
 * jabr_status jabr_<t>_symmetry_check(jabr_workspace *ws,
 *     const jabr_matrix *a, const jabr_matrix *out, size_t threads, int *herm,
 *     int *sym);
 *
 * In-place column compaction: moves the columns of the column-major `a`
 * (rows x cols, leading dimension ld >= rows) to leading dimension `rows`
 * within the same buffer, e.g. to make a factor computed in padded storage
 * tight.
 * jabr_status jabr_<t>_compact_columns(jabr_workspace *ws,
 *     const jabr_matrix *a, size_t threads);
 */
#define JABR_DECLARE_FACTORIZATIONS(t, T)                                                  \
    jabr_status jabr_##t##_cholesky_factor(jabr_workspace *ws, const jabr_matrix *a,       \
        const jabr_matrix *l, int upper, int herm, int check, size_t threads,             \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_cholesky_factor_prepared(jabr_workspace *ws,                    \
        const jabr_matrix *l, int herm, int check, size_t threads, size_t *info);          \
    jabr_status jabr_##t##_cholesky_copy_lower(jabr_workspace *ws,                         \
        const jabr_matrix *src, const jabr_matrix *dst, size_t threads);                   \
    jabr_status jabr_##t##_lu_factor_0b(jabr_workspace *ws, const jabr_matrix *a,         \
        const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info);    \
    jabr_status jabr_##t##_lu_factor_1b(jabr_workspace *ws, const jabr_matrix *a,         \
        const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info);    \
    jabr_status jabr_##t##_qr_factor_0b(jabr_workspace *ws, const jabr_matrix *a,         \
        const jabr_matrix *out, T *tau, size_t *piv, int pivot, size_t threads,            \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_qr_factor_1b(jabr_workspace *ws, const jabr_matrix *a,         \
        const jabr_matrix *out, T *tau, size_t *piv, int pivot, size_t threads,            \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_ldlt_factor_0b(jabr_workspace *ws, const jabr_matrix *a,       \
        const jabr_matrix *l, const jabr_matrix *d, size_t *perm,                         \
        unsigned char *block2, int upper, int herm, int check, size_t threads,             \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_ldlt_factor_1b(jabr_workspace *ws, const jabr_matrix *a,       \
        const jabr_matrix *l, const jabr_matrix *d, size_t *perm,                         \
        unsigned char *block2, int upper, int herm, int check, size_t threads,             \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_ldlt_unpivoted_factor_0b(jabr_workspace *ws,                   \
        const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d,                 \
        size_t *perm, unsigned char *block2, int upper, int herm, int check,               \
        size_t threads, size_t *info);                                                     \
    jabr_status jabr_##t##_ldlt_unpivoted_factor_1b(jabr_workspace *ws,                   \
        const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d,                 \
        size_t *perm, unsigned char *block2, int upper, int herm, int check,               \
        size_t threads, size_t *info);                                                     \
    jabr_status jabr_##t##_ldlt_factor_compact_0b(jabr_workspace *ws,                     \
        const jabr_matrix *a, const jabr_matrix *l, T *ddiag, T *dsub, size_t *perm,       \
        unsigned char *block2, int upper, int herm, int check, size_t threads,             \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_ldlt_factor_compact_1b(jabr_workspace *ws,                     \
        const jabr_matrix *a, const jabr_matrix *l, T *ddiag, T *dsub, size_t *perm,       \
        unsigned char *block2, int upper, int herm, int check, size_t threads,             \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_symmetry_check(jabr_workspace *ws, const jabr_matrix *a,       \
        const jabr_matrix *out, size_t threads, int *herm, int *sym);                      \
    jabr_status jabr_##t##_compact_columns(jabr_workspace *ws, const jabr_matrix *a,      \
        size_t threads);

JABR_DECLARE_FACTORIZATIONS(f16, _Float16)
JABR_DECLARE_FACTORIZATIONS(f32, float)
JABR_DECLARE_FACTORIZATIONS(f64, double)
JABR_DECLARE_FACTORIZATIONS(f80, jabr_f80)
JABR_DECLARE_FACTORIZATIONS(f128, jabr_f128)
JABR_DECLARE_FACTORIZATIONS(c16, jabr_c16)
JABR_DECLARE_FACTORIZATIONS(c32, jabr_c32)
JABR_DECLARE_FACTORIZATIONS(c64, jabr_c64)
JABR_DECLARE_FACTORIZATIONS(c80, jabr_c80)
JABR_DECLARE_FACTORIZATIONS(c128, jabr_c128)

/*
 * Sparse direct factorizations (0-based CSC input, opaque factor handles).
 * Each factor constructor allocates an opaque handle in `*out`; the factor
 * can be used for repeated solves with `jabr_<t>_sparse_factor_solve` and must
 * be released with `jabr_<t>_sparse_factor_free`.
 *
 *   jabr_<t>_sparse_cholesky_factor(a, check, &out, &info);
 *   jabr_<t>_sparse_ldlt_factor(a, &out, &info);
 *   jabr_<t>_sparse_lu_factor(a, &out, &info);
 *   jabr_<t>_sparse_qr_factor(a, &out, &info);
 *   jabr_<t>_sparse_factor_solve(handle, b, x);
 *   jabr_<t>_sparse_factor_free(handle);
 *
 * `b` and `x` are column vectors of T: length rows for QR input and length
 * cols for the solution (square factors have rows == cols). For QR, b has
 * `rows` entries and x has `cols` entries (least-squares solve when tall).
 * The minimum-norm solution of a wide system (rows < cols) is only available
 * for f64 in native (non-WebAssembly) builds; other builds and types return
 * JABR_DIMENSION_MISMATCH. QR is not rank revealing: exactly zero R pivots
 * return JABR_SINGULAR, numerically rank-deficient inputs are not detected.
 * Square solves may pass b == x; otherwise b and x must not overlap. `b`
 * (or `x`) may be NULL when its length is zero. Solves on one handle may run
 * concurrently.
 *
 * Cholesky and LDLT read only the lower triangle (diagonal included) of `a`
 * as a Hermitian matrix; strictly-upper entries are ignored, and an input
 * with strictly-upper but no strictly-lower entries (upper-triangle storage)
 * returns JABR_INVALID_ARGUMENT. LDLT is unpivoted (no 2x2 or symmetric
 * pivoting), so a zero diagonal pivot returns JABR_SINGULAR even for
 * nonsingular indefinite matrices. As for dense Cholesky, `check == 0`
 * replaces a non-positive pivot d by sqrt(|d|) instead of failing and
 * returns JABR_OK with `info` set to the 1-based column of `a` (original
 * numbering) holding the first such pivot; the factor is then not a
 * Cholesky factor of `a` and its solves are meaningless.
 *
 * `info` receives 0 on success (except Cholesky with `check == 0` above).
 * CSC data violating the descriptor invariants (colptr[0] != 0, decreasing
 * colptr, colptr[cols] != nnz, row index >= rows, unsorted or duplicate rows
 * in a column) or a non-finite (NaN/Inf) value anywhere in `data` (also in
 * the strictly-upper entries Cholesky and LDLT otherwise ignore) returns
 * JABR_INVALID_ARGUMENT;
 * non-positive Cholesky pivots return JABR_NOT_POSITIVE_DEFINITE when `check`
 * is nonzero, zero pivots return JABR_SINGULAR.
 */
#define JABR_DECLARE_SPARSE_FACTORIZATIONS(t, T)                                           \
    jabr_status jabr_##t##_sparse_cholesky_factor(const jabr_sparse_csc *a, int check,     \
        void **out, size_t *info);                                                         \
    jabr_status jabr_##t##_sparse_ldlt_factor(const jabr_sparse_csc *a, void **out,        \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_sparse_lu_factor(const jabr_sparse_csc *a, void **out,          \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_sparse_qr_factor(const jabr_sparse_csc *a, void **out,          \
        size_t *info);                                                                     \
    jabr_status jabr_##t##_sparse_factor_solve(const void *factor, const T *b, T *x);      \
    void jabr_##t##_sparse_factor_free(void *factor);

JABR_DECLARE_SPARSE_FACTORIZATIONS(f16, _Float16)
JABR_DECLARE_SPARSE_FACTORIZATIONS(f32, float)
JABR_DECLARE_SPARSE_FACTORIZATIONS(f64, double)
JABR_DECLARE_SPARSE_FACTORIZATIONS(f80, jabr_f80)
JABR_DECLARE_SPARSE_FACTORIZATIONS(f128, jabr_f128)
JABR_DECLARE_SPARSE_FACTORIZATIONS(c16, jabr_c16)
JABR_DECLARE_SPARSE_FACTORIZATIONS(c32, jabr_c32)
JABR_DECLARE_SPARSE_FACTORIZATIONS(c64, jabr_c64)
JABR_DECLARE_SPARSE_FACTORIZATIONS(c80, jabr_c80)
JABR_DECLARE_SPARSE_FACTORIZATIONS(c128, jabr_c128)

/*
 * Dense spectral decompositions (same workspace/layout conventions as the
 * factorizations above; outputs must be column-major and must not overlap a).
 * For real scalar types R == T; for complex types R is the corresponding real
 * type.  `values`/`s` are real for `eigen_sym` and `svd_factor`; passing NULL
 * for `vectors` (eigen) or both `u` and `vt` (SVD) computes values only.
 * `eigen_sym` reads the triangle selected by `upper`; complex inputs must be
 * Hermitian (`herm != 0`).  `eigen_general` is exported for complex scalar
 * types (complex output T) and for real f32/f64 (input workspace and matrix
 * are real, while `values`/`vectors` are complex jabr_c32/jabr_c64).
 *
 * jabr_status jabr_<t>_eigen_sym(jabr_workspace *ws,
 *     const jabr_matrix *a, R *values, const jabr_matrix *vectors,
 *     int upper, int herm, size_t threads, size_t *info);
 * jabr_status jabr_<t>_eigen_general(jabr_workspace *ws,
 *     const jabr_matrix *a, T *values, const jabr_matrix *vectors,
 *     size_t threads, size_t *info);
 * jabr_status jabr_<t>_svd_factor(jabr_workspace *ws,
 *     const jabr_matrix *a, const jabr_matrix *u, R *s,
 *     const jabr_matrix *vt, int full, size_t threads, size_t *info);
 */
#define JABR_DECLARE_SPECTRAL_REAL(t, T, R)                                                 \
    jabr_status jabr_##t##_eigen_sym(jabr_workspace *ws, const jabr_matrix *a,              \
        R *values, const jabr_matrix *vectors, int upper, int herm, size_t threads,         \
        size_t *info);                                                                      \
    jabr_status jabr_##t##_svd_factor(jabr_workspace *ws, const jabr_matrix *a,             \
        const jabr_matrix *u, R *s, const jabr_matrix *vt, int full, size_t threads,        \
        size_t *info);

#define JABR_DECLARE_SPECTRAL_COMPLEX(t, T, R)                                              \
    JABR_DECLARE_SPECTRAL_REAL(t, T, R)                                                     \
    jabr_status jabr_##t##_eigen_general(jabr_workspace *ws, const jabr_matrix *a,          \
        T *values, const jabr_matrix *vectors, size_t threads, size_t *info);

JABR_DECLARE_SPECTRAL_REAL(f16, _Float16, _Float16)
JABR_DECLARE_SPECTRAL_REAL(f32, float, float)
JABR_DECLARE_SPECTRAL_REAL(f64, double, double)
jabr_status jabr_f32_eigen_general(jabr_workspace *ws, const jabr_matrix *a,
    jabr_c32 *values, const jabr_matrix *vectors, size_t threads, size_t *info);
jabr_status jabr_f64_eigen_general(jabr_workspace *ws, const jabr_matrix *a,
    jabr_c64 *values, const jabr_matrix *vectors, size_t threads, size_t *info);
JABR_DECLARE_SPECTRAL_REAL(f80, jabr_f80, jabr_f80)
JABR_DECLARE_SPECTRAL_REAL(f128, jabr_f128, jabr_f128)
JABR_DECLARE_SPECTRAL_COMPLEX(c16, jabr_c16, _Float16)
JABR_DECLARE_SPECTRAL_COMPLEX(c32, jabr_c32, float)
JABR_DECLARE_SPECTRAL_COMPLEX(c64, jabr_c64, double)
JABR_DECLARE_SPECTRAL_COMPLEX(c80, jabr_c80, jabr_f80)
JABR_DECLARE_SPECTRAL_COMPLEX(c128, jabr_c128, jabr_f128)

/*
 * Scalar helpers for f80 and f128 (t = f80 or f128, F = jabr_f80/jabr_f128),
 * so languages without these types can reproduce Zig's arithmetic exactly:
 *   void   jabr_<t>_from_f64(double x, F *out);   double jabr_<t>_to_f64(const F *x);
 *   void   jabr_<t>_from_i64(long long x, F *out);
 *   long long jabr_<t>_to_i64(const F *x);         (truncates; caller range-checks)
 *   void   jabr_<t>_{add,sub,mul,div,rem}(const F *a, const F *b, F *out);
 *   void   jabr_<t>_fma(const F *a, const F *b, const F *c, F *out);
 *   void   jabr_<t>_{sqrt,trunc,floor,ceil,round}(const F *a, F *out);
 *   int    jabr_<t>_cmp(const F *a, const F *b);  -1, 0, 1, or 2 if unordered
 *   int    jabr_<t>_parse(const char *s, size_t len, F *out);  0 on success
 *   size_t jabr_<t>_format(const F *x, char *buf, size_t cap);
 *          shortest round-trip decimal; returns the length (nothing is
 *          written when the length exceeds cap).
 */
#define JABR_DECLARE_FLOAT(t, F)                                               \
    void jabr_##t##_from_f64(double x, F *out);                                \
    double jabr_##t##_to_f64(const F *x);                                      \
    void jabr_##t##_from_i64(long long x, F *out);                             \
    long long jabr_##t##_to_i64(const F *x);                                   \
    void jabr_##t##_add(const F *a, const F *b, F *out);                       \
    void jabr_##t##_sub(const F *a, const F *b, F *out);                       \
    void jabr_##t##_mul(const F *a, const F *b, F *out);                       \
    void jabr_##t##_div(const F *a, const F *b, F *out);                       \
    void jabr_##t##_rem(const F *a, const F *b, F *out);                       \
    void jabr_##t##_fma(const F *a, const F *b, const F *c, F *out);           \
    void jabr_##t##_sqrt(const F *a, F *out);                                  \
    void jabr_##t##_trunc(const F *a, F *out);                                 \
    void jabr_##t##_floor(const F *a, F *out);                                 \
    void jabr_##t##_ceil(const F *a, F *out);                                  \
    void jabr_##t##_round(const F *a, F *out);                                 \
    int jabr_##t##_cmp(const F *a, const F *b);                                \
    int jabr_##t##_parse(const char *s, size_t len, F *out);                   \
    size_t jabr_##t##_format(const F *x, char *buf, size_t cap);

JABR_DECLARE_FLOAT(f80, jabr_f80)
JABR_DECLARE_FLOAT(f128, jabr_f128)

#ifdef __cplusplus
}
#endif

#endif /* JABR_H */

/* Generated wrapper shim for the Jabr C ABI (version 4).
 * Only the f32, f64, c32 and c64 scalar types are exposed here; the C
 * wrapper loads libjabr at runtime with dlopen/LoadLibrary. */
#ifndef JABR_SHIM_H
#define JABR_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum jabr_swift_tag {
    JABR_SWIFT_F32 = 0,
    JABR_SWIFT_F64 = 1,
    JABR_SWIFT_C32 = 2,
    JABR_SWIFT_C64 = 3
};

enum {
    JABR_OK = 0,
    JABR_OUT_OF_MEMORY = 1,
    JABR_DIMENSION_MISMATCH = 2,
    JABR_INVALID_THREAD_COUNT = 3,
    JABR_INVALID_ARGUMENT = 4,
    JABR_SINGULAR = 5,
    JABR_NOT_POSITIVE_DEFINITE = 6,
    JABR_NO_CONVERGENCE = 7
};

enum { JABR_ROW_MAJOR = 0, JABR_COL_MAJOR = 1 };
enum { JABR_OP_N = 0, JABR_OP_T = 1, JABR_OP_J = 2, JABR_OP_C = 3 };

typedef struct jabr_matrix {
    void *data;
    size_t rows;
    size_t cols;
    size_t ld;
    int layout;
} jabr_matrix;

typedef struct jabr_vector {
    void *data;
    size_t len;
    ptrdiff_t inc;
} jabr_vector;

/* 0-based compressed sparse column descriptor (borrowed arrays). */
typedef struct jabr_sparse_csc {
    const void *data;
    const size_t *colptr;
    const size_t *rowval;
    size_t rows;
    size_t cols;
    size_t nnz;
} jabr_sparse_csc;

typedef struct jabr_workspace jabr_workspace;

typedef struct jabr_c32 { float re, im; } jabr_c32;
typedef struct jabr_c64 { double re, im; } jabr_c64;

int jabr_swift_load(const char *path);
void jabr_swift_unload(void);
const char *jabr_swift_last_error(void);
int jabr_swift_library_loaded(void);
/* Cross-process build lock (see jabr_shim.c): 0 and a handle in *out, or -1. */
int jabr_swift_build_lock(const char *prefix, intptr_t *out);
void jabr_swift_build_unlock(intptr_t handle);
/* Whether a native/ tree found from the package's compile-time path may be
   used (jabr_trust.c): 0 when it, its parent and every directory above are
   this user's or root's (on Windows: this user's, SYSTEM's, Administrators'
   or TrustedInstaller's, by SID) and not writable by others, with its
   resolved path (UTF-8) in why, which is what the caller should use;
   otherwise 1, with the reason in why. */
int jabr_swift_untrusted(const char *path, char *why, size_t len);

int jabr_swift_version(void);
const char *jabr_swift_status_string(int status);
int jabr_swift_has_type(const char *name);
size_t jabr_swift_scalar_size(const char *name);
size_t jabr_swift_scalar_align(const char *name);

int jabr_swift_workspace_create(int tag, size_t max_threads, jabr_workspace **out);
void jabr_swift_workspace_destroy(int tag, jabr_workspace *ws);
size_t jabr_swift_workspace_max_threads(int tag, const jabr_workspace *ws);
int jabr_swift_gemm(int tag, jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads);
int jabr_swift_rankk(int tag, jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads);
int jabr_swift_symm(int tag, jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, int side_left, size_t threads);
int jabr_swift_trmm(int tag, jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left, size_t threads);
int jabr_swift_trsm(int tag, jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left, size_t threads);
int jabr_swift_gemmt(int tag, jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads);
int jabr_swift_dotu(int tag, const jabr_vector *x, const jabr_vector *y, void *out);
int jabr_swift_dotc(int tag, const jabr_vector *x, const jabr_vector *y, void *out);
int jabr_swift_nrm2(int tag, const jabr_vector *x, void *out);
int jabr_swift_asum(int tag, const jabr_vector *x, void *out);
int jabr_swift_iamax(int tag, const jabr_vector *x, size_t *out);
int jabr_swift_axpy(int tag, const void *alpha, const jabr_vector *x, const jabr_vector *y);
int jabr_swift_axpby(int tag, const void *alpha, const jabr_vector *x, const void *beta, const jabr_vector *y);
int jabr_swift_scal(int tag, const void *alpha, const jabr_vector *x);
int jabr_swift_copy(int tag, const jabr_vector *x, const jabr_vector *y);
int jabr_swift_swap(int tag, const jabr_vector *x, const jabr_vector *y);
int jabr_swift_rot(int tag, const jabr_vector *x, const jabr_vector *y, const void *c, const void *s);
int jabr_swift_rotg(int tag, void *a, const void *b, void *c, void *s);
int jabr_swift_rotm(int tag, const jabr_vector *x, const jabr_vector *y, const void *param);
int jabr_swift_rotmg(int tag, void *d1, void *d2, void *x1, const void *y1, void *param);
int jabr_swift_gemv(int tag, const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_swift_gbmv(int tag, const jabr_matrix *ab, size_t m, size_t kl, size_t ku, int op_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_swift_symv(int tag, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_swift_sbmv(int tag, const jabr_matrix *ab, size_t k, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_swift_spmv(int tag, void *ap, size_t n, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_swift_trmv(int tag, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_trsv(int tag, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_tbmv(int tag, const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_tbsv(int tag, const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_tpmv(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_tpsv(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_ger(int tag, const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, const void *alpha, int conj_y);
int jabr_swift_syr(int tag, const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const void *alpha);
int jabr_swift_spr(int tag, void *ap, size_t n, int upper, int herm, const jabr_vector *x, const void *alpha);
int jabr_swift_syr2(int tag, const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const void *alpha);
int jabr_swift_spr2(int tag, void *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const void *alpha);
int jabr_swift_spmm(int tag, void *ap, size_t n, int upper, int herm, int conj_a, const jabr_matrix *b, const jabr_matrix *c, const void *alpha, const void *beta, int side_left);
int jabr_swift_tpmm(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left);
int jabr_swift_tpsm(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left);
int jabr_swift_cholesky_factor(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info);
int jabr_swift_lu_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info);
int jabr_swift_qr_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, void *tau, size_t *piv, int pivot, size_t threads, size_t *info);
int jabr_swift_ldlt_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info);
int jabr_swift_ldlt_unpivoted_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info);
/* values: real (eigen_sym) or complex (eigen_general) arrays; vectors/u/vt may be NULL. */
int jabr_swift_eigen_sym(int tag, jabr_workspace *ws, const jabr_matrix *a, void *values, const jabr_matrix *vectors, int upper, int herm, size_t threads, size_t *info);
int jabr_swift_eigen_general(int tag, jabr_workspace *ws, const jabr_matrix *a, void *values, const jabr_matrix *vectors, size_t threads, size_t *info);
int jabr_swift_svd_factor(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, void *s, const jabr_matrix *vt, int full, size_t threads, size_t *info);

/* Sparse direct factorizations (0-based CSC, opaque factor handles). */
int jabr_swift_sparse_cholesky_factor(int tag, const jabr_sparse_csc *a, int check, void **out, size_t *info);
int jabr_swift_sparse_ldlt_factor(int tag, const jabr_sparse_csc *a, void **out, size_t *info);
int jabr_swift_sparse_lu_factor(int tag, const jabr_sparse_csc *a, void **out, size_t *info);
int jabr_swift_sparse_qr_factor(int tag, const jabr_sparse_csc *a, void **out, size_t *info);
int jabr_swift_sparse_factor_solve(int tag, const void *factor, const void *b, void *x);
void jabr_swift_sparse_factor_free(int tag, void *factor);

/* Swift-friendly double-precision convenience wrappers. */
int jabr_swift_f64_workspace_create(size_t max_threads, jabr_workspace **out);
void jabr_swift_f64_workspace_destroy(jabr_workspace *ws);
size_t jabr_swift_f64_workspace_max_threads(const jabr_workspace *ws);
int jabr_swift_f64_gemm(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, double alpha, double beta, size_t threads);
int jabr_swift_f64_gemmt(jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, double alpha, double beta, size_t threads);
int jabr_swift_f64_rankk(jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, double alpha, double beta, size_t threads);
int jabr_swift_f64_symm(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, double alpha, double beta, int side_left, size_t threads);
int jabr_swift_f64_trmm(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, double alpha, int side_left, size_t threads);
int jabr_swift_f64_trsm(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, double alpha, int side_left, size_t threads);
int jabr_swift_f64_dot(const jabr_vector *x, const jabr_vector *y, double *out);
int jabr_swift_f64_dotc(const jabr_vector *x, const jabr_vector *y, double *out);
int jabr_swift_f64_nrm2(const jabr_vector *x, double *out);
int jabr_swift_f64_asum(const jabr_vector *x, double *out);
int jabr_swift_f64_iamax(const jabr_vector *x, size_t *out);
int jabr_swift_f64_axpy(double alpha, const jabr_vector *x, const jabr_vector *y);
int jabr_swift_f64_axpby(double alpha, const jabr_vector *x, double beta, const jabr_vector *y);
int jabr_swift_f64_scal(double alpha, const jabr_vector *x);
int jabr_swift_f64_copy(const jabr_vector *x, const jabr_vector *y);
int jabr_swift_f64_swap(const jabr_vector *x, const jabr_vector *y);
int jabr_swift_f64_rot(const jabr_vector *x, const jabr_vector *y, double c, double s);
int jabr_swift_f64_rotg(double *a, double b, double *c, double *s);
int jabr_swift_f64_gemv(const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, double alpha, double beta);
int jabr_swift_f64_symv(const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, double alpha, double beta);
int jabr_swift_f64_trmv(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_f64_trsv(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_swift_f64_ger(const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, double alpha, int conj_y);
int jabr_swift_f64_syr(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, double alpha);
int jabr_swift_f64_syr2(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, double alpha);
int jabr_swift_f64_cholesky_factor(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info);
int jabr_swift_f64_lu_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info);
int jabr_swift_f64_qr_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, double *tau, size_t *piv, int pivot, size_t threads, size_t *info);
int jabr_swift_f64_ldlt_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info);
int jabr_swift_f64_ldlt_unpivoted_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info);
int jabr_swift_f64_eigen_sym(jabr_workspace *ws, const jabr_matrix *a, double *values, const jabr_matrix *vectors, int upper, size_t threads, size_t *info);
/* values: 2n doubles (re, im pairs); vectors: complex (re, im) column-major buffer. */
int jabr_swift_f64_eigen_general(jabr_workspace *ws, const jabr_matrix *a, double *values, const jabr_matrix *vectors, size_t threads, size_t *info);
int jabr_swift_f64_svd_factor(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, double *s, const jabr_matrix *vt, int full, size_t threads, size_t *info);
int jabr_swift_f64_sparse_cholesky_factor(const jabr_sparse_csc *a, int check, void **out, size_t *info);
int jabr_swift_f64_sparse_ldlt_factor(const jabr_sparse_csc *a, void **out, size_t *info);
int jabr_swift_f64_sparse_lu_factor(const jabr_sparse_csc *a, void **out, size_t *info);
int jabr_swift_f64_sparse_qr_factor(const jabr_sparse_csc *a, void **out, size_t *info);
int jabr_swift_f64_sparse_factor_solve(const void *factor, const void *b, void *x);
void jabr_swift_f64_sparse_factor_free(void *factor);

#ifdef __cplusplus
}
#endif

#endif /* JABR_SHIM_H */

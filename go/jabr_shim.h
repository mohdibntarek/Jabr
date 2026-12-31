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

enum jabr_go_tag {
    JABR_GO_F32 = 0,
    JABR_GO_F64 = 1,
    JABR_GO_C32 = 2,
    JABR_GO_C64 = 3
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

typedef struct jabr_sparse_csc {
    const void *data;
    const size_t *colptr;
    const size_t *rowval;
    size_t rows;
    size_t cols;
    size_t nnz;
} jabr_sparse_csc;

typedef struct jabr_workspace jabr_workspace;
typedef struct jabr_sparse_factor jabr_sparse_factor;

typedef struct jabr_c32 { float re, im; } jabr_c32;
typedef struct jabr_c64 { double re, im; } jabr_c64;

int jabr_go_load(const char *path);
void jabr_go_unload(void);
const char *jabr_go_last_error(void);
int jabr_go_library_loaded(void);

int jabr_go_version(void);
const char *jabr_go_status_string(int status);
int jabr_go_has_type(const char *name);
size_t jabr_go_scalar_size(const char *name);
size_t jabr_go_scalar_align(const char *name);

int jabr_go_workspace_create(int tag, size_t max_threads, jabr_workspace **out);
void jabr_go_workspace_destroy(int tag, jabr_workspace *ws);
size_t jabr_go_workspace_max_threads(int tag, const jabr_workspace *ws);
int jabr_go_gemm(int tag, jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads);
int jabr_go_rankk(int tag, jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads);
int jabr_go_symm(int tag, jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, int side_left, size_t threads);
int jabr_go_trmm(int tag, jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left, size_t threads);
int jabr_go_trsm(int tag, jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left, size_t threads);
int jabr_go_gemmt(int tag, jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads);
int jabr_go_dotu(int tag, const jabr_vector *x, const jabr_vector *y, void *out);
int jabr_go_dotc(int tag, const jabr_vector *x, const jabr_vector *y, void *out);
int jabr_go_nrm2(int tag, const jabr_vector *x, void *out);
int jabr_go_asum(int tag, const jabr_vector *x, void *out);
int jabr_go_iamax(int tag, const jabr_vector *x, size_t *out);
int jabr_go_axpy(int tag, const void *alpha, const jabr_vector *x, const jabr_vector *y);
int jabr_go_axpby(int tag, const void *alpha, const jabr_vector *x, const void *beta, const jabr_vector *y);
int jabr_go_scal(int tag, const void *alpha, const jabr_vector *x);
int jabr_go_copy(int tag, const jabr_vector *x, const jabr_vector *y);
int jabr_go_swap(int tag, const jabr_vector *x, const jabr_vector *y);
int jabr_go_rot(int tag, const jabr_vector *x, const jabr_vector *y, const void *c, const void *s);
int jabr_go_rotg(int tag, void *a, const void *b, void *c, void *s);
int jabr_go_rotm(int tag, const jabr_vector *x, const jabr_vector *y, const void *param);
int jabr_go_rotmg(int tag, void *d1, void *d2, void *x1, const void *y1, void *param);
int jabr_go_gemv(int tag, const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_go_gbmv(int tag, const jabr_matrix *ab, size_t m, size_t kl, size_t ku, int op_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_go_symv(int tag, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_go_sbmv(int tag, const jabr_matrix *ab, size_t k, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_go_spmv(int tag, void *ap, size_t n, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta);
int jabr_go_trmv(int tag, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_go_trsv(int tag, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_go_tbmv(int tag, const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_go_tbsv(int tag, const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_go_tpmv(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_go_tpsv(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x);
int jabr_go_ger(int tag, const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, const void *alpha, int conj_y);
int jabr_go_syr(int tag, const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const void *alpha);
int jabr_go_spr(int tag, void *ap, size_t n, int upper, int herm, const jabr_vector *x, const void *alpha);
int jabr_go_syr2(int tag, const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const void *alpha);
int jabr_go_spr2(int tag, void *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const void *alpha);
int jabr_go_spmm(int tag, void *ap, size_t n, int upper, int herm, int conj_a, const jabr_matrix *b, const jabr_matrix *c, const void *alpha, const void *beta, int side_left);
int jabr_go_tpmm(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left);
int jabr_go_tpsm(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left);
int jabr_go_cholesky_factor(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info);
int jabr_go_lu_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info);
int jabr_go_qr_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, void *tau, size_t *piv, int pivot, size_t threads, size_t *info);
int jabr_go_ldlt_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info);
int jabr_go_ldlt_unpivoted_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info);
/* values: real (eigen_sym) or complex (eigen_general) arrays; vectors/u/vt may be NULL. */
int jabr_go_eigen_sym(int tag, jabr_workspace *ws, const jabr_matrix *a, void *values, const jabr_matrix *vectors, int upper, int herm, size_t threads, size_t *info);
int jabr_go_eigen_general(int tag, jabr_workspace *ws, const jabr_matrix *a, void *values, const jabr_matrix *vectors, size_t threads, size_t *info);
int jabr_go_svd_factor(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, void *s, const jabr_matrix *vt, int full, size_t threads, size_t *info);
int jabr_go_sparse_cholesky_factor(int tag, const jabr_sparse_csc *a, int check, jabr_sparse_factor **out, size_t *info);
int jabr_go_sparse_ldlt_factor(int tag, const jabr_sparse_csc *a, jabr_sparse_factor **out, size_t *info);
int jabr_go_sparse_lu_factor(int tag, const jabr_sparse_csc *a, jabr_sparse_factor **out, size_t *info);
int jabr_go_sparse_qr_factor(int tag, const jabr_sparse_csc *a, jabr_sparse_factor **out, size_t *info);
int jabr_go_sparse_factor_solve(int tag, const void *factor, const void *b, void *x);
void jabr_go_sparse_factor_free(int tag, void *factor);

#ifdef __cplusplus
}
#endif

#endif /* JABR_SHIM_H */

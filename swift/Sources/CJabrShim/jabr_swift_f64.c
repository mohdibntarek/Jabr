/* Swift-friendly double-precision wrappers around the tag-generic shim. */
#include "jabr_shim.h"

#define F64 JABR_SWIFT_F64

int jabr_swift_f64_workspace_create(size_t max_threads, jabr_workspace **out) {
    return jabr_swift_workspace_create(F64, max_threads, out);
}
void jabr_swift_f64_workspace_destroy(jabr_workspace *ws) {
    jabr_swift_workspace_destroy(F64, ws);
}
size_t jabr_swift_f64_workspace_max_threads(const jabr_workspace *ws) {
    return jabr_swift_workspace_max_threads(F64, ws);
}
int jabr_swift_f64_gemm(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, double alpha, double beta, size_t threads) {
    return jabr_swift_gemm(F64, ws, c, a, op_a, b, op_b, &alpha, &beta, threads);
}
int jabr_swift_f64_gemmt(jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, double alpha, double beta, size_t threads) {
    return jabr_swift_gemmt(F64, ws, c, upper, a, op_a, b, op_b, &alpha, &beta, threads);
}
int jabr_swift_f64_rankk(jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, double alpha, double beta, size_t threads) {
    return jabr_swift_rankk(F64, ws, c, upper, herm, a, op_a, b, op_b, &alpha, &beta, threads);
}
int jabr_swift_f64_symm(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, double alpha, double beta, int side_left, size_t threads) {
    return jabr_swift_symm(F64, ws, c, a, upper, herm, conj_a, b, op_b, &alpha, &beta, side_left, threads);
}
int jabr_swift_f64_trmm(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, double alpha, int side_left, size_t threads) {
    return jabr_swift_trmm(F64, ws, a, upper, op_a, unit, x, &alpha, side_left, threads);
}
int jabr_swift_f64_trsm(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, double alpha, int side_left, size_t threads) {
    return jabr_swift_trsm(F64, ws, a, upper, op_a, unit, x, &alpha, side_left, threads);
}
int jabr_swift_f64_dot(const jabr_vector *x, const jabr_vector *y, double *out) {
    return jabr_swift_dotu(F64, x, y, out);
}
int jabr_swift_f64_dotc(const jabr_vector *x, const jabr_vector *y, double *out) {
    return jabr_swift_dotc(F64, x, y, out);
}
int jabr_swift_f64_nrm2(const jabr_vector *x, double *out) {
    return jabr_swift_nrm2(F64, x, out);
}
int jabr_swift_f64_asum(const jabr_vector *x, double *out) {
    return jabr_swift_asum(F64, x, out);
}
int jabr_swift_f64_iamax(const jabr_vector *x, size_t *out) {
    return jabr_swift_iamax(F64, x, out);
}
int jabr_swift_f64_axpy(double alpha, const jabr_vector *x, const jabr_vector *y) {
    return jabr_swift_axpy(F64, &alpha, x, y);
}
int jabr_swift_f64_axpby(double alpha, const jabr_vector *x, double beta, const jabr_vector *y) {
    return jabr_swift_axpby(F64, &alpha, x, &beta, y);
}
int jabr_swift_f64_scal(double alpha, const jabr_vector *x) {
    return jabr_swift_scal(F64, &alpha, x);
}
int jabr_swift_f64_copy(const jabr_vector *x, const jabr_vector *y) {
    return jabr_swift_copy(F64, x, y);
}
int jabr_swift_f64_swap(const jabr_vector *x, const jabr_vector *y) {
    return jabr_swift_swap(F64, x, y);
}
int jabr_swift_f64_rot(const jabr_vector *x, const jabr_vector *y, double c, double s) {
    return jabr_swift_rot(F64, x, y, &c, &s);
}
int jabr_swift_f64_rotg(double *a, double b, double *c, double *s) {
    return jabr_swift_rotg(F64, a, &b, c, s);
}
int jabr_swift_f64_gemv(const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, double alpha, double beta) {
    return jabr_swift_gemv(F64, a, op_a, x, y, &alpha, &beta);
}
int jabr_swift_f64_symv(const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, double alpha, double beta) {
    return jabr_swift_symv(F64, a, upper, herm, conj_a, x, y, &alpha, &beta);
}
int jabr_swift_f64_trmv(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) {
    return jabr_swift_trmv(F64, a, upper, op_a, unit, x);
}
int jabr_swift_f64_trsv(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) {
    return jabr_swift_trsv(F64, a, upper, op_a, unit, x);
}
int jabr_swift_f64_ger(const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, double alpha, int conj_y) {
    return jabr_swift_ger(F64, a, x, y, &alpha, conj_y);
}
int jabr_swift_f64_syr(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, double alpha) {
    return jabr_swift_syr(F64, a, upper, herm, x, &alpha);
}
int jabr_swift_f64_syr2(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, double alpha) {
    return jabr_swift_syr2(F64, a, upper, herm, x, y, &alpha);
}
int jabr_swift_f64_cholesky_factor(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info) {
    return jabr_swift_cholesky_factor(F64, ws, a, l, upper, herm, check, threads, info);
}
int jabr_swift_f64_lu_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info) {
    return jabr_swift_lu_factor_0b(F64, ws, a, out, piv, check, threads, info);
}
int jabr_swift_f64_qr_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, double *tau, size_t *piv, int pivot, size_t threads, size_t *info) {
    return jabr_swift_qr_factor_0b(F64, ws, a, out, tau, piv, pivot, threads, info);
}
int jabr_swift_f64_ldlt_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) {
    return jabr_swift_ldlt_factor_0b(F64, ws, a, l, d, perm, block2, upper, herm, check, threads, info);
}
int jabr_swift_f64_ldlt_unpivoted_factor_0b(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) {
    return jabr_swift_ldlt_unpivoted_factor_0b(F64, ws, a, l, d, perm, block2, upper, herm, check, threads, info);
}
int jabr_swift_f64_eigen_sym(jabr_workspace *ws, const jabr_matrix *a, double *values, const jabr_matrix *vectors, int upper, size_t threads, size_t *info) {
    return jabr_swift_eigen_sym(F64, ws, a, values, vectors, upper, 1, threads, info);
}
int jabr_swift_f64_eigen_general(jabr_workspace *ws, const jabr_matrix *a, double *values, const jabr_matrix *vectors, size_t threads, size_t *info) {
    return jabr_swift_eigen_general(F64, ws, a, values, vectors, threads, info);
}
int jabr_swift_f64_svd_factor(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, double *s, const jabr_matrix *vt, int full, size_t threads, size_t *info) {
    return jabr_swift_svd_factor(F64, ws, a, u, s, vt, full, threads, info);
}
int jabr_swift_f64_sparse_cholesky_factor(const jabr_sparse_csc *a, int check, void **out, size_t *info) {
    return jabr_swift_sparse_cholesky_factor(F64, a, check, out, info);
}
int jabr_swift_f64_sparse_ldlt_factor(const jabr_sparse_csc *a, void **out, size_t *info) {
    return jabr_swift_sparse_ldlt_factor(F64, a, out, info);
}
int jabr_swift_f64_sparse_lu_factor(const jabr_sparse_csc *a, void **out, size_t *info) {
    return jabr_swift_sparse_lu_factor(F64, a, out, info);
}
int jabr_swift_f64_sparse_qr_factor(const jabr_sparse_csc *a, void **out, size_t *info) {
    return jabr_swift_sparse_qr_factor(F64, a, out, info);
}
int jabr_swift_f64_sparse_factor_solve(const void *factor, const void *b, void *x) {
    return jabr_swift_sparse_factor_solve(F64, factor, b, x);
}
void jabr_swift_f64_sparse_factor_free(void *factor) {
    jabr_swift_sparse_factor_free(F64, factor);
}

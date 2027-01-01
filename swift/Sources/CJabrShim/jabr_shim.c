/* Generated wrapper shim for the Jabr C ABI (version 4). See jabr_shim.h. */
#include "jabr_shim.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#ifndef O_CLOEXEC /* hidden by a strict -std=c11; only keeps Zig from inheriting the fd */
#define O_CLOEXEC 0
#endif
#endif

static void *g_lib = NULL;
static char g_error[1024];

static void set_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_error, sizeof(g_error), fmt, ap);
    va_end(ap);
}

#ifdef _WIN32
/* Swift strings are UTF-8, which the Windows A functions would read in the
   ANSI code page, failing for a non-ASCII path: convert it for the W ones.
   NULL when it is not UTF-8 or memory runs out; free() the result. */
static wchar_t *utf8_to_wide(const char *s) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t *wide = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (wide == NULL) return NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, wide, n) != n) {
        free(wide);
        return NULL;
    }
    return wide;
}
#endif

static void *open_library(const char *path) {
#ifdef _WIN32
    wchar_t *wide = utf8_to_wide(path);
    if (wide == NULL) return NULL;
    void *lib = (void *)LoadLibraryW(wide);
    DWORD err = GetLastError();
    free(wide);
    SetLastError(err); /* reported by load_error */
    return lib;
#else
    return dlopen(path, RTLD_NOW);
#endif
}

static void close_library(void *lib) {
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}

static void *find_symbol(void *lib, const char *name) {
#ifdef _WIN32
    return (void *)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

static const char *load_error(void) {
#ifdef _WIN32
    static char buf[128];
    snprintf(buf, sizeof(buf), "Windows error %lu", (unsigned long)GetLastError());
    return buf;
#else
    const char *e = dlerror();
    return e ? e : "unknown dynamic loader error";
#endif
}

#define LOAD_PTR(dst, sym) do { *(void **)(&(dst)) = find_symbol(g_lib, sym); } while (0)

static int (*p_jabr_version)(void) = NULL;
static const char *(*p_jabr_status_string)(int) = NULL;
static int (*p_jabr_has_type)(const char *) = NULL;
static size_t (*p_jabr_scalar_size)(const char *) = NULL;
static size_t (*p_jabr_scalar_align)(const char *) = NULL;

static int (*p_f32_workspace_create)(size_t max_threads, jabr_workspace **out) = NULL;
static void (*p_f32_workspace_destroy)(jabr_workspace *ws) = NULL;
static size_t (*p_f32_workspace_max_threads)(const jabr_workspace *ws) = NULL;
static int (*p_f32_gemm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const float *alpha, const float *beta, size_t threads) = NULL;
static int (*p_f32_rankk)(jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const float *alpha, const float *beta, size_t threads) = NULL;
static int (*p_f32_symm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, const float *alpha, const float *beta, int side_left, size_t threads) = NULL;
static int (*p_f32_trmm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const float *alpha, int side_left, size_t threads) = NULL;
static int (*p_f32_trsm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const float *alpha, int side_left, size_t threads) = NULL;
static int (*p_f32_gemmt)(jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const float *alpha, const float *beta, size_t threads) = NULL;
static int (*p_f32_dotu)(const jabr_vector *x, const jabr_vector *y, float *out) = NULL;
static int (*p_f32_dotc)(const jabr_vector *x, const jabr_vector *y, float *out) = NULL;
static int (*p_f32_nrm2)(const jabr_vector *x, float *out) = NULL;
static int (*p_f32_asum)(const jabr_vector *x, float *out) = NULL;
static int (*p_f32_iamax)(const jabr_vector *x, size_t *out) = NULL;
static int (*p_f32_axpy)(const float *alpha, const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_f32_axpby)(const float *alpha, const jabr_vector *x, const float *beta, const jabr_vector *y) = NULL;
static int (*p_f32_scal)(const float *alpha, const jabr_vector *x) = NULL;
static int (*p_f32_copy)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_f32_swap)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_f32_rot)(const jabr_vector *x, const jabr_vector *y, const float *c, const float *s) = NULL;
static int (*p_f32_rotg)(float *a, const float *b, float *c, float *s) = NULL;
static int (*p_f32_rotm)(const jabr_vector *x, const jabr_vector *y, const float *param) = NULL;
static int (*p_f32_rotmg)(float *d1, float *d2, float *x1, const float *y1, float *param) = NULL;
static int (*p_f32_gemv)(const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, const float *alpha, const float *beta) = NULL;
static int (*p_f32_gbmv)(const jabr_matrix *ab, size_t m, size_t kl, size_t ku, int op_a, const jabr_vector *x, const jabr_vector *y, const float *alpha, const float *beta) = NULL;
static int (*p_f32_symv)(const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const float *alpha, const float *beta) = NULL;
static int (*p_f32_sbmv)(const jabr_matrix *ab, size_t k, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const float *alpha, const float *beta) = NULL;
static int (*p_f32_spmv)(float *ap, size_t n, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const float *alpha, const float *beta) = NULL;
static int (*p_f32_trmv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f32_trsv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f32_tbmv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f32_tbsv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f32_tpmv)(float *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f32_tpsv)(float *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f32_ger)(const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, const float *alpha, int conj_y) = NULL;
static int (*p_f32_syr)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const float *alpha) = NULL;
static int (*p_f32_spr)(float *ap, size_t n, int upper, int herm, const jabr_vector *x, const float *alpha) = NULL;
static int (*p_f32_syr2)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const float *alpha) = NULL;
static int (*p_f32_spr2)(float *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const float *alpha) = NULL;
static int (*p_f32_spmm)(float *ap, size_t n, int upper, int herm, int conj_a, const jabr_matrix *b, const jabr_matrix *c, const float *alpha, const float *beta, int side_left) = NULL;
static int (*p_f32_tpmm)(float *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const float *alpha, int side_left) = NULL;
static int (*p_f32_tpsm)(float *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const float *alpha, int side_left) = NULL;
static int (*p_f32_cholesky_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_f32_lu_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info) = NULL;
static int (*p_f32_qr_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, float *tau, size_t *piv, int pivot, size_t threads, size_t *info) = NULL;
static int (*p_f32_ldlt_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_f32_ldlt_unpivoted_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;

static int (*p_f64_workspace_create)(size_t max_threads, jabr_workspace **out) = NULL;
static void (*p_f64_workspace_destroy)(jabr_workspace *ws) = NULL;
static size_t (*p_f64_workspace_max_threads)(const jabr_workspace *ws) = NULL;
static int (*p_f64_gemm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const double *alpha, const double *beta, size_t threads) = NULL;
static int (*p_f64_rankk)(jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const double *alpha, const double *beta, size_t threads) = NULL;
static int (*p_f64_symm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, const double *alpha, const double *beta, int side_left, size_t threads) = NULL;
static int (*p_f64_trmm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const double *alpha, int side_left, size_t threads) = NULL;
static int (*p_f64_trsm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const double *alpha, int side_left, size_t threads) = NULL;
static int (*p_f64_gemmt)(jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const double *alpha, const double *beta, size_t threads) = NULL;
static int (*p_f64_dotu)(const jabr_vector *x, const jabr_vector *y, double *out) = NULL;
static int (*p_f64_dotc)(const jabr_vector *x, const jabr_vector *y, double *out) = NULL;
static int (*p_f64_nrm2)(const jabr_vector *x, double *out) = NULL;
static int (*p_f64_asum)(const jabr_vector *x, double *out) = NULL;
static int (*p_f64_iamax)(const jabr_vector *x, size_t *out) = NULL;
static int (*p_f64_axpy)(const double *alpha, const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_f64_axpby)(const double *alpha, const jabr_vector *x, const double *beta, const jabr_vector *y) = NULL;
static int (*p_f64_scal)(const double *alpha, const jabr_vector *x) = NULL;
static int (*p_f64_copy)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_f64_swap)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_f64_rot)(const jabr_vector *x, const jabr_vector *y, const double *c, const double *s) = NULL;
static int (*p_f64_rotg)(double *a, const double *b, double *c, double *s) = NULL;
static int (*p_f64_rotm)(const jabr_vector *x, const jabr_vector *y, const double *param) = NULL;
static int (*p_f64_rotmg)(double *d1, double *d2, double *x1, const double *y1, double *param) = NULL;
static int (*p_f64_gemv)(const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, const double *alpha, const double *beta) = NULL;
static int (*p_f64_gbmv)(const jabr_matrix *ab, size_t m, size_t kl, size_t ku, int op_a, const jabr_vector *x, const jabr_vector *y, const double *alpha, const double *beta) = NULL;
static int (*p_f64_symv)(const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const double *alpha, const double *beta) = NULL;
static int (*p_f64_sbmv)(const jabr_matrix *ab, size_t k, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const double *alpha, const double *beta) = NULL;
static int (*p_f64_spmv)(double *ap, size_t n, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const double *alpha, const double *beta) = NULL;
static int (*p_f64_trmv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f64_trsv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f64_tbmv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f64_tbsv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f64_tpmv)(double *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f64_tpsv)(double *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_f64_ger)(const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, const double *alpha, int conj_y) = NULL;
static int (*p_f64_syr)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const double *alpha) = NULL;
static int (*p_f64_spr)(double *ap, size_t n, int upper, int herm, const jabr_vector *x, const double *alpha) = NULL;
static int (*p_f64_syr2)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const double *alpha) = NULL;
static int (*p_f64_spr2)(double *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const double *alpha) = NULL;
static int (*p_f64_spmm)(double *ap, size_t n, int upper, int herm, int conj_a, const jabr_matrix *b, const jabr_matrix *c, const double *alpha, const double *beta, int side_left) = NULL;
static int (*p_f64_tpmm)(double *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const double *alpha, int side_left) = NULL;
static int (*p_f64_tpsm)(double *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const double *alpha, int side_left) = NULL;
static int (*p_f64_cholesky_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_f64_lu_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info) = NULL;
static int (*p_f64_qr_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, double *tau, size_t *piv, int pivot, size_t threads, size_t *info) = NULL;
static int (*p_f64_ldlt_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_f64_ldlt_unpivoted_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;

static int (*p_c32_workspace_create)(size_t max_threads, jabr_workspace **out) = NULL;
static void (*p_c32_workspace_destroy)(jabr_workspace *ws) = NULL;
static size_t (*p_c32_workspace_max_threads)(const jabr_workspace *ws) = NULL;
static int (*p_c32_gemm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const jabr_c32 *alpha, const jabr_c32 *beta, size_t threads) = NULL;
static int (*p_c32_rankk)(jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const jabr_c32 *alpha, const jabr_c32 *beta, size_t threads) = NULL;
static int (*p_c32_symm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, const jabr_c32 *alpha, const jabr_c32 *beta, int side_left, size_t threads) = NULL;
static int (*p_c32_trmm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c32 *alpha, int side_left, size_t threads) = NULL;
static int (*p_c32_trsm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c32 *alpha, int side_left, size_t threads) = NULL;
static int (*p_c32_gemmt)(jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const jabr_c32 *alpha, const jabr_c32 *beta, size_t threads) = NULL;
static int (*p_c32_dotu)(const jabr_vector *x, const jabr_vector *y, jabr_c32 *out) = NULL;
static int (*p_c32_dotc)(const jabr_vector *x, const jabr_vector *y, jabr_c32 *out) = NULL;
static int (*p_c32_nrm2)(const jabr_vector *x, float *out) = NULL;
static int (*p_c32_asum)(const jabr_vector *x, float *out) = NULL;
static int (*p_c32_iamax)(const jabr_vector *x, size_t *out) = NULL;
static int (*p_c32_axpy)(const jabr_c32 *alpha, const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_c32_axpby)(const jabr_c32 *alpha, const jabr_vector *x, const jabr_c32 *beta, const jabr_vector *y) = NULL;
static int (*p_c32_scal)(const jabr_c32 *alpha, const jabr_vector *x) = NULL;
static int (*p_c32_copy)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_c32_swap)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_c32_rot)(const jabr_vector *x, const jabr_vector *y, const float *c, const jabr_c32 *s) = NULL;
static int (*p_c32_rotg)(jabr_c32 *a, const jabr_c32 *b, float *c, jabr_c32 *s) = NULL;
static int (*p_c32_gemv)(const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha, const jabr_c32 *beta) = NULL;
static int (*p_c32_gbmv)(const jabr_matrix *ab, size_t m, size_t kl, size_t ku, int op_a, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha, const jabr_c32 *beta) = NULL;
static int (*p_c32_symv)(const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha, const jabr_c32 *beta) = NULL;
static int (*p_c32_sbmv)(const jabr_matrix *ab, size_t k, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha, const jabr_c32 *beta) = NULL;
static int (*p_c32_spmv)(jabr_c32 *ap, size_t n, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha, const jabr_c32 *beta) = NULL;
static int (*p_c32_trmv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c32_trsv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c32_tbmv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c32_tbsv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c32_tpmv)(jabr_c32 *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c32_tpsv)(jabr_c32 *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c32_ger)(const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha, int conj_y) = NULL;
static int (*p_c32_syr)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_c32 *alpha) = NULL;
static int (*p_c32_spr)(jabr_c32 *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_c32 *alpha) = NULL;
static int (*p_c32_syr2)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha) = NULL;
static int (*p_c32_spr2)(jabr_c32 *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const jabr_c32 *alpha) = NULL;
static int (*p_c32_spmm)(jabr_c32 *ap, size_t n, int upper, int herm, int conj_a, const jabr_matrix *b, const jabr_matrix *c, const jabr_c32 *alpha, const jabr_c32 *beta, int side_left) = NULL;
static int (*p_c32_tpmm)(jabr_c32 *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c32 *alpha, int side_left) = NULL;
static int (*p_c32_tpsm)(jabr_c32 *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c32 *alpha, int side_left) = NULL;
static int (*p_c32_cholesky_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_c32_lu_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info) = NULL;
static int (*p_c32_qr_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, jabr_c32 *tau, size_t *piv, int pivot, size_t threads, size_t *info) = NULL;
static int (*p_c32_ldlt_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_c32_ldlt_unpivoted_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;

static int (*p_c64_workspace_create)(size_t max_threads, jabr_workspace **out) = NULL;
static void (*p_c64_workspace_destroy)(jabr_workspace *ws) = NULL;
static size_t (*p_c64_workspace_max_threads)(const jabr_workspace *ws) = NULL;
static int (*p_c64_gemm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const jabr_c64 *alpha, const jabr_c64 *beta, size_t threads) = NULL;
static int (*p_c64_rankk)(jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const jabr_c64 *alpha, const jabr_c64 *beta, size_t threads) = NULL;
static int (*p_c64_symm)(jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, const jabr_c64 *alpha, const jabr_c64 *beta, int side_left, size_t threads) = NULL;
static int (*p_c64_trmm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c64 *alpha, int side_left, size_t threads) = NULL;
static int (*p_c64_trsm)(jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c64 *alpha, int side_left, size_t threads) = NULL;
static int (*p_c64_gemmt)(jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const jabr_c64 *alpha, const jabr_c64 *beta, size_t threads) = NULL;
static int (*p_c64_dotu)(const jabr_vector *x, const jabr_vector *y, jabr_c64 *out) = NULL;
static int (*p_c64_dotc)(const jabr_vector *x, const jabr_vector *y, jabr_c64 *out) = NULL;
static int (*p_c64_nrm2)(const jabr_vector *x, double *out) = NULL;
static int (*p_c64_asum)(const jabr_vector *x, double *out) = NULL;
static int (*p_c64_iamax)(const jabr_vector *x, size_t *out) = NULL;
static int (*p_c64_axpy)(const jabr_c64 *alpha, const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_c64_axpby)(const jabr_c64 *alpha, const jabr_vector *x, const jabr_c64 *beta, const jabr_vector *y) = NULL;
static int (*p_c64_scal)(const jabr_c64 *alpha, const jabr_vector *x) = NULL;
static int (*p_c64_copy)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_c64_swap)(const jabr_vector *x, const jabr_vector *y) = NULL;
static int (*p_c64_rot)(const jabr_vector *x, const jabr_vector *y, const double *c, const jabr_c64 *s) = NULL;
static int (*p_c64_rotg)(jabr_c64 *a, const jabr_c64 *b, double *c, jabr_c64 *s) = NULL;
static int (*p_c64_gemv)(const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha, const jabr_c64 *beta) = NULL;
static int (*p_c64_gbmv)(const jabr_matrix *ab, size_t m, size_t kl, size_t ku, int op_a, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha, const jabr_c64 *beta) = NULL;
static int (*p_c64_symv)(const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha, const jabr_c64 *beta) = NULL;
static int (*p_c64_sbmv)(const jabr_matrix *ab, size_t k, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha, const jabr_c64 *beta) = NULL;
static int (*p_c64_spmv)(jabr_c64 *ap, size_t n, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha, const jabr_c64 *beta) = NULL;
static int (*p_c64_trmv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c64_trsv)(const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c64_tbmv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c64_tbsv)(const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c64_tpmv)(jabr_c64 *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c64_tpsv)(jabr_c64 *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) = NULL;
static int (*p_c64_ger)(const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha, int conj_y) = NULL;
static int (*p_c64_syr)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_c64 *alpha) = NULL;
static int (*p_c64_spr)(jabr_c64 *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_c64 *alpha) = NULL;
static int (*p_c64_syr2)(const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha) = NULL;
static int (*p_c64_spr2)(jabr_c64 *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const jabr_c64 *alpha) = NULL;
static int (*p_c64_spmm)(jabr_c64 *ap, size_t n, int upper, int herm, int conj_a, const jabr_matrix *b, const jabr_matrix *c, const jabr_c64 *alpha, const jabr_c64 *beta, int side_left) = NULL;
static int (*p_c64_tpmm)(jabr_c64 *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c64 *alpha, int side_left) = NULL;
static int (*p_c64_tpsm)(jabr_c64 *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const jabr_c64 *alpha, int side_left) = NULL;
static int (*p_c64_cholesky_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_c64_lu_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info) = NULL;
static int (*p_c64_qr_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, jabr_c64 *tau, size_t *piv, int pivot, size_t threads, size_t *info) = NULL;
static int (*p_c64_ldlt_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_c64_ldlt_unpivoted_factor_0b)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) = NULL;
static int (*p_f32_eigen_sym)(jabr_workspace *ws, const jabr_matrix *a, float *values, const jabr_matrix *vectors, int upper, int herm, size_t threads, size_t *info) = NULL;
static int (*p_f32_eigen_general)(jabr_workspace *ws, const jabr_matrix *a, jabr_c32 *values, const jabr_matrix *vectors, size_t threads, size_t *info) = NULL;
static int (*p_f32_svd_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, float *s, const jabr_matrix *vt, int full, size_t threads, size_t *info) = NULL;
static int (*p_f64_eigen_sym)(jabr_workspace *ws, const jabr_matrix *a, double *values, const jabr_matrix *vectors, int upper, int herm, size_t threads, size_t *info) = NULL;
static int (*p_f64_eigen_general)(jabr_workspace *ws, const jabr_matrix *a, jabr_c64 *values, const jabr_matrix *vectors, size_t threads, size_t *info) = NULL;
static int (*p_f64_svd_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, double *s, const jabr_matrix *vt, int full, size_t threads, size_t *info) = NULL;
static int (*p_c32_eigen_sym)(jabr_workspace *ws, const jabr_matrix *a, float *values, const jabr_matrix *vectors, int upper, int herm, size_t threads, size_t *info) = NULL;
static int (*p_c32_eigen_general)(jabr_workspace *ws, const jabr_matrix *a, jabr_c32 *values, const jabr_matrix *vectors, size_t threads, size_t *info) = NULL;
static int (*p_c32_svd_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, float *s, const jabr_matrix *vt, int full, size_t threads, size_t *info) = NULL;
static int (*p_c64_eigen_sym)(jabr_workspace *ws, const jabr_matrix *a, double *values, const jabr_matrix *vectors, int upper, int herm, size_t threads, size_t *info) = NULL;
static int (*p_c64_eigen_general)(jabr_workspace *ws, const jabr_matrix *a, jabr_c64 *values, const jabr_matrix *vectors, size_t threads, size_t *info) = NULL;
static int (*p_c64_svd_factor)(jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, double *s, const jabr_matrix *vt, int full, size_t threads, size_t *info) = NULL;
static int (*p_f32_sparse_cholesky_factor)(const jabr_sparse_csc *a, int check, void **out, size_t *info) = NULL;
static int (*p_f32_sparse_ldlt_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_f32_sparse_lu_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_f32_sparse_qr_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_f32_sparse_factor_solve)(const void *factor, const float *b, float *x) = NULL;
static void (*p_f32_sparse_factor_free)(void *factor) = NULL;
static int (*p_f64_sparse_cholesky_factor)(const jabr_sparse_csc *a, int check, void **out, size_t *info) = NULL;
static int (*p_f64_sparse_ldlt_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_f64_sparse_lu_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_f64_sparse_qr_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_f64_sparse_factor_solve)(const void *factor, const double *b, double *x) = NULL;
static void (*p_f64_sparse_factor_free)(void *factor) = NULL;
static int (*p_c32_sparse_cholesky_factor)(const jabr_sparse_csc *a, int check, void **out, size_t *info) = NULL;
static int (*p_c32_sparse_ldlt_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_c32_sparse_lu_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_c32_sparse_qr_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_c32_sparse_factor_solve)(const void *factor, const jabr_c32 *b, jabr_c32 *x) = NULL;
static void (*p_c32_sparse_factor_free)(void *factor) = NULL;
static int (*p_c64_sparse_cholesky_factor)(const jabr_sparse_csc *a, int check, void **out, size_t *info) = NULL;
static int (*p_c64_sparse_ldlt_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_c64_sparse_lu_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_c64_sparse_qr_factor)(const jabr_sparse_csc *a, void **out, size_t *info) = NULL;
static int (*p_c64_sparse_factor_solve)(const void *factor, const jabr_c64 *b, jabr_c64 *x) = NULL;
static void (*p_c64_sparse_factor_free)(void *factor) = NULL;

static void load_symbols(void) {
    LOAD_PTR(p_jabr_version, "jabr_version");
    LOAD_PTR(p_jabr_status_string, "jabr_status_string");
    LOAD_PTR(p_jabr_has_type, "jabr_has_type");
    LOAD_PTR(p_jabr_scalar_size, "jabr_scalar_size");
    LOAD_PTR(p_jabr_scalar_align, "jabr_scalar_align");
    LOAD_PTR(p_f32_workspace_create, "jabr_f32_workspace_create");
    LOAD_PTR(p_f32_workspace_destroy, "jabr_f32_workspace_destroy");
    LOAD_PTR(p_f32_workspace_max_threads, "jabr_f32_workspace_max_threads");
    LOAD_PTR(p_f32_gemm, "jabr_f32_gemm");
    LOAD_PTR(p_f32_rankk, "jabr_f32_rankk");
    LOAD_PTR(p_f32_symm, "jabr_f32_symm");
    LOAD_PTR(p_f32_trmm, "jabr_f32_trmm");
    LOAD_PTR(p_f32_trsm, "jabr_f32_trsm");
    LOAD_PTR(p_f32_gemmt, "jabr_f32_gemmt");
    LOAD_PTR(p_f32_dotu, "jabr_f32_dotu");
    LOAD_PTR(p_f32_dotc, "jabr_f32_dotc");
    LOAD_PTR(p_f32_nrm2, "jabr_f32_nrm2");
    LOAD_PTR(p_f32_asum, "jabr_f32_asum");
    LOAD_PTR(p_f32_iamax, "jabr_f32_iamax");
    LOAD_PTR(p_f32_axpy, "jabr_f32_axpy");
    LOAD_PTR(p_f32_axpby, "jabr_f32_axpby");
    LOAD_PTR(p_f32_scal, "jabr_f32_scal");
    LOAD_PTR(p_f32_copy, "jabr_f32_copy");
    LOAD_PTR(p_f32_swap, "jabr_f32_swap");
    LOAD_PTR(p_f32_rot, "jabr_f32_rot");
    LOAD_PTR(p_f32_rotg, "jabr_f32_rotg");
    LOAD_PTR(p_f32_rotm, "jabr_f32_rotm");
    LOAD_PTR(p_f32_rotmg, "jabr_f32_rotmg");
    LOAD_PTR(p_f32_gemv, "jabr_f32_gemv");
    LOAD_PTR(p_f32_gbmv, "jabr_f32_gbmv");
    LOAD_PTR(p_f32_symv, "jabr_f32_symv");
    LOAD_PTR(p_f32_sbmv, "jabr_f32_sbmv");
    LOAD_PTR(p_f32_spmv, "jabr_f32_spmv");
    LOAD_PTR(p_f32_trmv, "jabr_f32_trmv");
    LOAD_PTR(p_f32_trsv, "jabr_f32_trsv");
    LOAD_PTR(p_f32_tbmv, "jabr_f32_tbmv");
    LOAD_PTR(p_f32_tbsv, "jabr_f32_tbsv");
    LOAD_PTR(p_f32_tpmv, "jabr_f32_tpmv");
    LOAD_PTR(p_f32_tpsv, "jabr_f32_tpsv");
    LOAD_PTR(p_f32_ger, "jabr_f32_ger");
    LOAD_PTR(p_f32_syr, "jabr_f32_syr");
    LOAD_PTR(p_f32_spr, "jabr_f32_spr");
    LOAD_PTR(p_f32_syr2, "jabr_f32_syr2");
    LOAD_PTR(p_f32_spr2, "jabr_f32_spr2");
    LOAD_PTR(p_f32_spmm, "jabr_f32_spmm");
    LOAD_PTR(p_f32_tpmm, "jabr_f32_tpmm");
    LOAD_PTR(p_f32_tpsm, "jabr_f32_tpsm");
    LOAD_PTR(p_f32_cholesky_factor, "jabr_f32_cholesky_factor");
    LOAD_PTR(p_f32_lu_factor_0b, "jabr_f32_lu_factor_0b");
    LOAD_PTR(p_f32_qr_factor_0b, "jabr_f32_qr_factor_0b");
    LOAD_PTR(p_f32_ldlt_factor_0b, "jabr_f32_ldlt_factor_0b");
    LOAD_PTR(p_f32_ldlt_unpivoted_factor_0b, "jabr_f32_ldlt_unpivoted_factor_0b");
    LOAD_PTR(p_f64_workspace_create, "jabr_f64_workspace_create");
    LOAD_PTR(p_f64_workspace_destroy, "jabr_f64_workspace_destroy");
    LOAD_PTR(p_f64_workspace_max_threads, "jabr_f64_workspace_max_threads");
    LOAD_PTR(p_f64_gemm, "jabr_f64_gemm");
    LOAD_PTR(p_f64_rankk, "jabr_f64_rankk");
    LOAD_PTR(p_f64_symm, "jabr_f64_symm");
    LOAD_PTR(p_f64_trmm, "jabr_f64_trmm");
    LOAD_PTR(p_f64_trsm, "jabr_f64_trsm");
    LOAD_PTR(p_f64_gemmt, "jabr_f64_gemmt");
    LOAD_PTR(p_f64_dotu, "jabr_f64_dotu");
    LOAD_PTR(p_f64_dotc, "jabr_f64_dotc");
    LOAD_PTR(p_f64_nrm2, "jabr_f64_nrm2");
    LOAD_PTR(p_f64_asum, "jabr_f64_asum");
    LOAD_PTR(p_f64_iamax, "jabr_f64_iamax");
    LOAD_PTR(p_f64_axpy, "jabr_f64_axpy");
    LOAD_PTR(p_f64_axpby, "jabr_f64_axpby");
    LOAD_PTR(p_f64_scal, "jabr_f64_scal");
    LOAD_PTR(p_f64_copy, "jabr_f64_copy");
    LOAD_PTR(p_f64_swap, "jabr_f64_swap");
    LOAD_PTR(p_f64_rot, "jabr_f64_rot");
    LOAD_PTR(p_f64_rotg, "jabr_f64_rotg");
    LOAD_PTR(p_f64_rotm, "jabr_f64_rotm");
    LOAD_PTR(p_f64_rotmg, "jabr_f64_rotmg");
    LOAD_PTR(p_f64_gemv, "jabr_f64_gemv");
    LOAD_PTR(p_f64_gbmv, "jabr_f64_gbmv");
    LOAD_PTR(p_f64_symv, "jabr_f64_symv");
    LOAD_PTR(p_f64_sbmv, "jabr_f64_sbmv");
    LOAD_PTR(p_f64_spmv, "jabr_f64_spmv");
    LOAD_PTR(p_f64_trmv, "jabr_f64_trmv");
    LOAD_PTR(p_f64_trsv, "jabr_f64_trsv");
    LOAD_PTR(p_f64_tbmv, "jabr_f64_tbmv");
    LOAD_PTR(p_f64_tbsv, "jabr_f64_tbsv");
    LOAD_PTR(p_f64_tpmv, "jabr_f64_tpmv");
    LOAD_PTR(p_f64_tpsv, "jabr_f64_tpsv");
    LOAD_PTR(p_f64_ger, "jabr_f64_ger");
    LOAD_PTR(p_f64_syr, "jabr_f64_syr");
    LOAD_PTR(p_f64_spr, "jabr_f64_spr");
    LOAD_PTR(p_f64_syr2, "jabr_f64_syr2");
    LOAD_PTR(p_f64_spr2, "jabr_f64_spr2");
    LOAD_PTR(p_f64_spmm, "jabr_f64_spmm");
    LOAD_PTR(p_f64_tpmm, "jabr_f64_tpmm");
    LOAD_PTR(p_f64_tpsm, "jabr_f64_tpsm");
    LOAD_PTR(p_f64_cholesky_factor, "jabr_f64_cholesky_factor");
    LOAD_PTR(p_f64_lu_factor_0b, "jabr_f64_lu_factor_0b");
    LOAD_PTR(p_f64_qr_factor_0b, "jabr_f64_qr_factor_0b");
    LOAD_PTR(p_f64_ldlt_factor_0b, "jabr_f64_ldlt_factor_0b");
    LOAD_PTR(p_f64_ldlt_unpivoted_factor_0b, "jabr_f64_ldlt_unpivoted_factor_0b");
    LOAD_PTR(p_c32_workspace_create, "jabr_c32_workspace_create");
    LOAD_PTR(p_c32_workspace_destroy, "jabr_c32_workspace_destroy");
    LOAD_PTR(p_c32_workspace_max_threads, "jabr_c32_workspace_max_threads");
    LOAD_PTR(p_c32_gemm, "jabr_c32_gemm");
    LOAD_PTR(p_c32_rankk, "jabr_c32_rankk");
    LOAD_PTR(p_c32_symm, "jabr_c32_symm");
    LOAD_PTR(p_c32_trmm, "jabr_c32_trmm");
    LOAD_PTR(p_c32_trsm, "jabr_c32_trsm");
    LOAD_PTR(p_c32_gemmt, "jabr_c32_gemmt");
    LOAD_PTR(p_c32_dotu, "jabr_c32_dotu");
    LOAD_PTR(p_c32_dotc, "jabr_c32_dotc");
    LOAD_PTR(p_c32_nrm2, "jabr_c32_nrm2");
    LOAD_PTR(p_c32_asum, "jabr_c32_asum");
    LOAD_PTR(p_c32_iamax, "jabr_c32_iamax");
    LOAD_PTR(p_c32_axpy, "jabr_c32_axpy");
    LOAD_PTR(p_c32_axpby, "jabr_c32_axpby");
    LOAD_PTR(p_c32_scal, "jabr_c32_scal");
    LOAD_PTR(p_c32_copy, "jabr_c32_copy");
    LOAD_PTR(p_c32_swap, "jabr_c32_swap");
    LOAD_PTR(p_c32_rot, "jabr_c32_rot");
    LOAD_PTR(p_c32_rotg, "jabr_c32_rotg");
    LOAD_PTR(p_c32_gemv, "jabr_c32_gemv");
    LOAD_PTR(p_c32_gbmv, "jabr_c32_gbmv");
    LOAD_PTR(p_c32_symv, "jabr_c32_symv");
    LOAD_PTR(p_c32_sbmv, "jabr_c32_sbmv");
    LOAD_PTR(p_c32_spmv, "jabr_c32_spmv");
    LOAD_PTR(p_c32_trmv, "jabr_c32_trmv");
    LOAD_PTR(p_c32_trsv, "jabr_c32_trsv");
    LOAD_PTR(p_c32_tbmv, "jabr_c32_tbmv");
    LOAD_PTR(p_c32_tbsv, "jabr_c32_tbsv");
    LOAD_PTR(p_c32_tpmv, "jabr_c32_tpmv");
    LOAD_PTR(p_c32_tpsv, "jabr_c32_tpsv");
    LOAD_PTR(p_c32_ger, "jabr_c32_ger");
    LOAD_PTR(p_c32_syr, "jabr_c32_syr");
    LOAD_PTR(p_c32_spr, "jabr_c32_spr");
    LOAD_PTR(p_c32_syr2, "jabr_c32_syr2");
    LOAD_PTR(p_c32_spr2, "jabr_c32_spr2");
    LOAD_PTR(p_c32_spmm, "jabr_c32_spmm");
    LOAD_PTR(p_c32_tpmm, "jabr_c32_tpmm");
    LOAD_PTR(p_c32_tpsm, "jabr_c32_tpsm");
    LOAD_PTR(p_c32_cholesky_factor, "jabr_c32_cholesky_factor");
    LOAD_PTR(p_c32_lu_factor_0b, "jabr_c32_lu_factor_0b");
    LOAD_PTR(p_c32_qr_factor_0b, "jabr_c32_qr_factor_0b");
    LOAD_PTR(p_c32_ldlt_factor_0b, "jabr_c32_ldlt_factor_0b");
    LOAD_PTR(p_c32_ldlt_unpivoted_factor_0b, "jabr_c32_ldlt_unpivoted_factor_0b");
    LOAD_PTR(p_c64_workspace_create, "jabr_c64_workspace_create");
    LOAD_PTR(p_c64_workspace_destroy, "jabr_c64_workspace_destroy");
    LOAD_PTR(p_c64_workspace_max_threads, "jabr_c64_workspace_max_threads");
    LOAD_PTR(p_c64_gemm, "jabr_c64_gemm");
    LOAD_PTR(p_c64_rankk, "jabr_c64_rankk");
    LOAD_PTR(p_c64_symm, "jabr_c64_symm");
    LOAD_PTR(p_c64_trmm, "jabr_c64_trmm");
    LOAD_PTR(p_c64_trsm, "jabr_c64_trsm");
    LOAD_PTR(p_c64_gemmt, "jabr_c64_gemmt");
    LOAD_PTR(p_c64_dotu, "jabr_c64_dotu");
    LOAD_PTR(p_c64_dotc, "jabr_c64_dotc");
    LOAD_PTR(p_c64_nrm2, "jabr_c64_nrm2");
    LOAD_PTR(p_c64_asum, "jabr_c64_asum");
    LOAD_PTR(p_c64_iamax, "jabr_c64_iamax");
    LOAD_PTR(p_c64_axpy, "jabr_c64_axpy");
    LOAD_PTR(p_c64_axpby, "jabr_c64_axpby");
    LOAD_PTR(p_c64_scal, "jabr_c64_scal");
    LOAD_PTR(p_c64_copy, "jabr_c64_copy");
    LOAD_PTR(p_c64_swap, "jabr_c64_swap");
    LOAD_PTR(p_c64_rot, "jabr_c64_rot");
    LOAD_PTR(p_c64_rotg, "jabr_c64_rotg");
    LOAD_PTR(p_c64_gemv, "jabr_c64_gemv");
    LOAD_PTR(p_c64_gbmv, "jabr_c64_gbmv");
    LOAD_PTR(p_c64_symv, "jabr_c64_symv");
    LOAD_PTR(p_c64_sbmv, "jabr_c64_sbmv");
    LOAD_PTR(p_c64_spmv, "jabr_c64_spmv");
    LOAD_PTR(p_c64_trmv, "jabr_c64_trmv");
    LOAD_PTR(p_c64_trsv, "jabr_c64_trsv");
    LOAD_PTR(p_c64_tbmv, "jabr_c64_tbmv");
    LOAD_PTR(p_c64_tbsv, "jabr_c64_tbsv");
    LOAD_PTR(p_c64_tpmv, "jabr_c64_tpmv");
    LOAD_PTR(p_c64_tpsv, "jabr_c64_tpsv");
    LOAD_PTR(p_c64_ger, "jabr_c64_ger");
    LOAD_PTR(p_c64_syr, "jabr_c64_syr");
    LOAD_PTR(p_c64_spr, "jabr_c64_spr");
    LOAD_PTR(p_c64_syr2, "jabr_c64_syr2");
    LOAD_PTR(p_c64_spr2, "jabr_c64_spr2");
    LOAD_PTR(p_c64_spmm, "jabr_c64_spmm");
    LOAD_PTR(p_c64_tpmm, "jabr_c64_tpmm");
    LOAD_PTR(p_c64_tpsm, "jabr_c64_tpsm");
    LOAD_PTR(p_c64_cholesky_factor, "jabr_c64_cholesky_factor");
    LOAD_PTR(p_c64_lu_factor_0b, "jabr_c64_lu_factor_0b");
    LOAD_PTR(p_c64_qr_factor_0b, "jabr_c64_qr_factor_0b");
    LOAD_PTR(p_c64_ldlt_factor_0b, "jabr_c64_ldlt_factor_0b");
    LOAD_PTR(p_c64_ldlt_unpivoted_factor_0b, "jabr_c64_ldlt_unpivoted_factor_0b");
    LOAD_PTR(p_f32_eigen_sym, "jabr_f32_eigen_sym");
    LOAD_PTR(p_f32_eigen_general, "jabr_f32_eigen_general");
    LOAD_PTR(p_f32_svd_factor, "jabr_f32_svd_factor");
    LOAD_PTR(p_f64_eigen_sym, "jabr_f64_eigen_sym");
    LOAD_PTR(p_f64_eigen_general, "jabr_f64_eigen_general");
    LOAD_PTR(p_f64_svd_factor, "jabr_f64_svd_factor");
    LOAD_PTR(p_c32_eigen_sym, "jabr_c32_eigen_sym");
    LOAD_PTR(p_c32_eigen_general, "jabr_c32_eigen_general");
    LOAD_PTR(p_c32_svd_factor, "jabr_c32_svd_factor");
    LOAD_PTR(p_c64_eigen_sym, "jabr_c64_eigen_sym");
    LOAD_PTR(p_c64_eigen_general, "jabr_c64_eigen_general");
    LOAD_PTR(p_c64_svd_factor, "jabr_c64_svd_factor");
    LOAD_PTR(p_f32_sparse_cholesky_factor, "jabr_f32_sparse_cholesky_factor");
    LOAD_PTR(p_f32_sparse_ldlt_factor, "jabr_f32_sparse_ldlt_factor");
    LOAD_PTR(p_f32_sparse_lu_factor, "jabr_f32_sparse_lu_factor");
    LOAD_PTR(p_f32_sparse_qr_factor, "jabr_f32_sparse_qr_factor");
    LOAD_PTR(p_f32_sparse_factor_solve, "jabr_f32_sparse_factor_solve");
    LOAD_PTR(p_f32_sparse_factor_free, "jabr_f32_sparse_factor_free");
    LOAD_PTR(p_f64_sparse_cholesky_factor, "jabr_f64_sparse_cholesky_factor");
    LOAD_PTR(p_f64_sparse_ldlt_factor, "jabr_f64_sparse_ldlt_factor");
    LOAD_PTR(p_f64_sparse_lu_factor, "jabr_f64_sparse_lu_factor");
    LOAD_PTR(p_f64_sparse_qr_factor, "jabr_f64_sparse_qr_factor");
    LOAD_PTR(p_f64_sparse_factor_solve, "jabr_f64_sparse_factor_solve");
    LOAD_PTR(p_f64_sparse_factor_free, "jabr_f64_sparse_factor_free");
    LOAD_PTR(p_c32_sparse_cholesky_factor, "jabr_c32_sparse_cholesky_factor");
    LOAD_PTR(p_c32_sparse_ldlt_factor, "jabr_c32_sparse_ldlt_factor");
    LOAD_PTR(p_c32_sparse_lu_factor, "jabr_c32_sparse_lu_factor");
    LOAD_PTR(p_c32_sparse_qr_factor, "jabr_c32_sparse_qr_factor");
    LOAD_PTR(p_c32_sparse_factor_solve, "jabr_c32_sparse_factor_solve");
    LOAD_PTR(p_c32_sparse_factor_free, "jabr_c32_sparse_factor_free");
    LOAD_PTR(p_c64_sparse_cholesky_factor, "jabr_c64_sparse_cholesky_factor");
    LOAD_PTR(p_c64_sparse_ldlt_factor, "jabr_c64_sparse_ldlt_factor");
    LOAD_PTR(p_c64_sparse_lu_factor, "jabr_c64_sparse_lu_factor");
    LOAD_PTR(p_c64_sparse_qr_factor, "jabr_c64_sparse_qr_factor");
    LOAD_PTR(p_c64_sparse_factor_solve, "jabr_c64_sparse_factor_solve");
    LOAD_PTR(p_c64_sparse_factor_free, "jabr_c64_sparse_factor_free");
}

int jabr_swift_library_loaded(void) { return g_lib != NULL; }
const char *jabr_swift_last_error(void) { return g_error; }

void jabr_swift_unload(void);

int jabr_swift_load(const char *path) {
    if (g_lib != NULL) return 0;
    if (path == NULL || path[0] == '\0') {
        set_error("empty library path");
        return -1;
    }
    g_lib = open_library(path);
    if (g_lib == NULL) {
        set_error("could not load %s: %s", path, load_error());
        return -1;
    }
    load_symbols();
    if (p_jabr_version == NULL || p_jabr_has_type == NULL ||
        p_jabr_status_string == NULL || p_jabr_scalar_size == NULL ||
        p_jabr_scalar_align == NULL) {
        set_error("loaded %s, but required Jabr C ABI symbols are missing (rebuild with Zig 0.17+)", path);
        jabr_swift_unload();
        return -1;
    }
    return 0;
}

/* Closes the library (e.g. after an ABI version mismatch), so a later load can
   open a rebuilt or different one. The other symbol pointers are only used
   while a library is loaded and are reassigned by the next load. */
void jabr_swift_unload(void) {
    if (g_lib != NULL) close_library(g_lib);
    g_lib = NULL;
    p_jabr_version = NULL;
    p_jabr_has_type = NULL;
    p_jabr_status_string = NULL;
    p_jabr_scalar_size = NULL;
    p_jabr_scalar_align = NULL;
}

/* Cross-process lock around checking and building libjabr, shared by every
   Jabr binding: an exclusive lock on byte 0 of <prefix>/.jabr-build.lock, a
   POSIX record lock (fcntl, not flock, which Java cannot take and Linux keeps
   separate from fcntl locks) or LockFileEx on Windows. Waits without a timeout
   (the OS drops the lock when its holder exits), saying so first when another
   process holds it. The file is never truncated or deleted; the prefix
   directory must exist. Stores a handle for jabr_swift_build_unlock in *out
   and returns 0, or returns -1 with jabr_swift_last_error set. fcntl locks
   belong to the process, so the caller serializes its own threads; another
   copy of this shim in the process (Jabr linked into two dynamic libraries)
   would "hold" the record lock too, so a flock on
   <prefix>/.jabr-build-threads.lock, held per open file, is taken first (a
   separate file: on macOS and the BSDs flock and record locks on one file
   conflict even within a process). */
int jabr_swift_build_lock(const char *prefix, intptr_t *out) {
    size_t len = strlen(prefix) + sizeof("/.jabr-build.lock");
    char *path = (char *)malloc(len);
    if (path == NULL) {
        set_error("out of memory");
        return -1;
    }
    snprintf(path, len, "%s/.jabr-build.lock", prefix);
#ifdef _WIN32
    wchar_t *wide = utf8_to_wide(path);
    HANDLE h = wide == NULL ? INVALID_HANDLE_VALUE
        : CreateFileW(wide, GENERIC_READ | GENERIC_WRITE,
                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                      OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    DWORD err = GetLastError();
    free(wide);
    if (h == INVALID_HANDLE_VALUE) {
        set_error("could not open the build lock %s (Windows error %lu)", path, (unsigned long)err);
        free(path);
        return -1;
    }
    OVERLAPPED at; /* offset 0 */
    memset(&at, 0, sizeof(at));
    err = 0;
    if (!LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &at)) {
        err = GetLastError();
        if (err == ERROR_LOCK_VIOLATION) {
            fprintf(stderr, "jabr: waiting for another build in %s\n", prefix);
            fflush(stderr);
            memset(&at, 0, sizeof(at));
            err = LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &at) ? 0 : GetLastError();
        }
    }
    if (err != 0) {
        set_error("could not lock the build lock %s (Windows error %lu)", path, (unsigned long)err);
        CloseHandle(h);
        free(path);
        return -1;
    }
    *out = (intptr_t)h;
#else
    size_t tlen = strlen(prefix) + sizeof("/.jabr-build-threads.lock");
    char *tpath = (char *)malloc(tlen);
    if (tpath == NULL) {
        set_error("out of memory");
        free(path);
        return -1;
    }
    snprintf(tpath, tlen, "%s/.jabr-build-threads.lock", prefix);
    /* Never readable by other users: a read-only descriptor is enough to hold
       a flock or an fcntl read lock, and so to stall every build here. */
    int tfd = open(tpath, O_RDWR | O_CREAT | O_CLOEXEC, 0660);
    int announced = 0;
    int trc = tfd < 0 ? -1 : flock(tfd, LOCK_EX | LOCK_NB);
    if (trc != 0 && tfd >= 0 && (errno == EWOULDBLOCK || errno == EINTR)) {
        fprintf(stderr, "jabr: waiting for another build in %s\n", prefix);
        fflush(stderr);
        announced = 1;
        while ((trc = flock(tfd, LOCK_EX)) != 0 && errno == EINTR) {}
    }
    if (trc != 0) {
        set_error("could not %s the build lock %s: %s", tfd < 0 ? "open" : "lock", tpath,
                  strerror(errno));
        if (tfd >= 0) close(tfd);
        free(tpath);
        free(path);
        return -1;
    }
    free(tpath);
    int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0660);
    if (fd < 0) {
        set_error("could not open the build lock %s: %s", path, strerror(errno));
        close(tfd);
        free(path);
        return -1;
    }
    struct flock fl;
    memset(&fl, 0, sizeof(fl));
    fl.l_type = F_WRLCK;
    fl.l_whence = SEEK_SET;
    fl.l_start = 0;
    fl.l_len = 1;
    int rc = fcntl(fd, F_SETLK, &fl);
    if (rc != 0 && (errno == EACCES || errno == EAGAIN || errno == EINTR)) {
        if (!announced) {
            fprintf(stderr, "jabr: waiting for another build in %s\n", prefix);
            fflush(stderr);
        }
        while ((rc = fcntl(fd, F_SETLKW, &fl)) != 0 && errno == EINTR) {}
    }
    if (rc != 0) {
        set_error("could not lock the build lock %s: %s", path, strerror(errno));
        close(fd);
        close(tfd);
        free(path);
        return -1;
    }
    /* Both descriptors in one handle. */
    int *fds = (int *)malloc(2 * sizeof(int));
    if (fds == NULL) {
        set_error("out of memory");
        close(fd);
        close(tfd);
        free(path);
        return -1;
    }
    fds[0] = fd;
    fds[1] = tfd;
    *out = (intptr_t)fds;
#endif
    free(path);
    return 0;
}

/* Releases the lock by closing its file. */
void jabr_swift_build_unlock(intptr_t handle) {
#ifdef _WIN32
    CloseHandle((HANDLE)handle);
#else
    /* The record lock first, so no other copy takes the flock while this
       process still holds the record lock. */
    int *fds = (int *)handle;
    close(fds[0]);
    close(fds[1]);
    free(fds);
#endif
}

int jabr_swift_version(void) { return p_jabr_version ? p_jabr_version() : 0; }

const char *jabr_swift_status_string(int status) {
    if (p_jabr_status_string) return p_jabr_status_string(status);
    switch (status) {
        case JABR_OK: return "ok";
        case JABR_OUT_OF_MEMORY: return "out of memory";
        case JABR_DIMENSION_MISMATCH: return "dimension mismatch";
        case JABR_INVALID_THREAD_COUNT: return "invalid thread count";
        case JABR_INVALID_ARGUMENT: return "invalid argument";
        case JABR_SINGULAR: return "singular matrix";
        case JABR_NOT_POSITIVE_DEFINITE: return "matrix is not positive definite";
        case JABR_NO_CONVERGENCE: return "iteration did not converge";
        default: return "unknown status";
    }
}

int jabr_swift_has_type(const char *name) { return p_jabr_has_type ? p_jabr_has_type(name) : 0; }
size_t jabr_swift_scalar_size(const char *name) { return p_jabr_scalar_size ? p_jabr_scalar_size(name) : 0; }
size_t jabr_swift_scalar_align(const char *name) { return p_jabr_scalar_align ? p_jabr_scalar_align(name) : 0; }

int jabr_swift_workspace_create(int tag, size_t max_threads, jabr_workspace **out) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_workspace_create) return JABR_INVALID_ARGUMENT;
            return p_f32_workspace_create(max_threads, out);
        case JABR_SWIFT_F64:
            if (!p_f64_workspace_create) return JABR_INVALID_ARGUMENT;
            return p_f64_workspace_create(max_threads, out);
        case JABR_SWIFT_C32:
            if (!p_c32_workspace_create) return JABR_INVALID_ARGUMENT;
            return p_c32_workspace_create(max_threads, out);
        case JABR_SWIFT_C64:
            if (!p_c64_workspace_create) return JABR_INVALID_ARGUMENT;
            return p_c64_workspace_create(max_threads, out);
        default: return JABR_INVALID_ARGUMENT;
    }
}

void jabr_swift_workspace_destroy(int tag, jabr_workspace *ws) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (p_f32_workspace_destroy) p_f32_workspace_destroy(ws);
            return;
        case JABR_SWIFT_F64:
            if (p_f64_workspace_destroy) p_f64_workspace_destroy(ws);
            return;
        case JABR_SWIFT_C32:
            if (p_c32_workspace_destroy) p_c32_workspace_destroy(ws);
            return;
        case JABR_SWIFT_C64:
            if (p_c64_workspace_destroy) p_c64_workspace_destroy(ws);
            return;
        default: return;
    }
}

size_t jabr_swift_workspace_max_threads(int tag, const jabr_workspace *ws) {
    switch (tag) {
        case JABR_SWIFT_F32:
            return p_f32_workspace_max_threads ? p_f32_workspace_max_threads(ws) : 0;
        case JABR_SWIFT_F64:
            return p_f64_workspace_max_threads ? p_f64_workspace_max_threads(ws) : 0;
        case JABR_SWIFT_C32:
            return p_c32_workspace_max_threads ? p_c32_workspace_max_threads(ws) : 0;
        case JABR_SWIFT_C64:
            return p_c64_workspace_max_threads ? p_c64_workspace_max_threads(ws) : 0;
        default: return 0;
    }
}

int jabr_swift_gemm(int tag, jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_gemm) return JABR_INVALID_ARGUMENT;
            return p_f32_gemm(ws, c, a, op_a, b, op_b, (const float *)alpha, (const float *)beta, threads);
        case JABR_SWIFT_F64:
            if (!p_f64_gemm) return JABR_INVALID_ARGUMENT;
            return p_f64_gemm(ws, c, a, op_a, b, op_b, (const double *)alpha, (const double *)beta, threads);
        case JABR_SWIFT_C32:
            if (!p_c32_gemm) return JABR_INVALID_ARGUMENT;
            return p_c32_gemm(ws, c, a, op_a, b, op_b, (const jabr_c32 *)alpha, (const jabr_c32 *)beta, threads);
        case JABR_SWIFT_C64:
            if (!p_c64_gemm) return JABR_INVALID_ARGUMENT;
            return p_c64_gemm(ws, c, a, op_a, b, op_b, (const jabr_c64 *)alpha, (const jabr_c64 *)beta, threads);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_rankk(int tag, jabr_workspace *ws, const jabr_matrix *c, int upper, int herm, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_rankk) return JABR_INVALID_ARGUMENT;
            return p_f32_rankk(ws, c, upper, herm, a, op_a, b, op_b, (const float *)alpha, (const float *)beta, threads);
        case JABR_SWIFT_F64:
            if (!p_f64_rankk) return JABR_INVALID_ARGUMENT;
            return p_f64_rankk(ws, c, upper, herm, a, op_a, b, op_b, (const double *)alpha, (const double *)beta, threads);
        case JABR_SWIFT_C32:
            if (!p_c32_rankk) return JABR_INVALID_ARGUMENT;
            return p_c32_rankk(ws, c, upper, herm, a, op_a, b, op_b, (const jabr_c32 *)alpha, (const jabr_c32 *)beta, threads);
        case JABR_SWIFT_C64:
            if (!p_c64_rankk) return JABR_INVALID_ARGUMENT;
            return p_c64_rankk(ws, c, upper, herm, a, op_a, b, op_b, (const jabr_c64 *)alpha, (const jabr_c64 *)beta, threads);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_symm(int tag, jabr_workspace *ws, const jabr_matrix *c, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, int side_left, size_t threads) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_symm) return JABR_INVALID_ARGUMENT;
            return p_f32_symm(ws, c, a, upper, herm, conj_a, b, op_b, (const float *)alpha, (const float *)beta, side_left, threads);
        case JABR_SWIFT_F64:
            if (!p_f64_symm) return JABR_INVALID_ARGUMENT;
            return p_f64_symm(ws, c, a, upper, herm, conj_a, b, op_b, (const double *)alpha, (const double *)beta, side_left, threads);
        case JABR_SWIFT_C32:
            if (!p_c32_symm) return JABR_INVALID_ARGUMENT;
            return p_c32_symm(ws, c, a, upper, herm, conj_a, b, op_b, (const jabr_c32 *)alpha, (const jabr_c32 *)beta, side_left, threads);
        case JABR_SWIFT_C64:
            if (!p_c64_symm) return JABR_INVALID_ARGUMENT;
            return p_c64_symm(ws, c, a, upper, herm, conj_a, b, op_b, (const jabr_c64 *)alpha, (const jabr_c64 *)beta, side_left, threads);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_trmm(int tag, jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left, size_t threads) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_trmm) return JABR_INVALID_ARGUMENT;
            return p_f32_trmm(ws, a, upper, op_a, unit, x, (const float *)alpha, side_left, threads);
        case JABR_SWIFT_F64:
            if (!p_f64_trmm) return JABR_INVALID_ARGUMENT;
            return p_f64_trmm(ws, a, upper, op_a, unit, x, (const double *)alpha, side_left, threads);
        case JABR_SWIFT_C32:
            if (!p_c32_trmm) return JABR_INVALID_ARGUMENT;
            return p_c32_trmm(ws, a, upper, op_a, unit, x, (const jabr_c32 *)alpha, side_left, threads);
        case JABR_SWIFT_C64:
            if (!p_c64_trmm) return JABR_INVALID_ARGUMENT;
            return p_c64_trmm(ws, a, upper, op_a, unit, x, (const jabr_c64 *)alpha, side_left, threads);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_trsm(int tag, jabr_workspace *ws, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left, size_t threads) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_trsm) return JABR_INVALID_ARGUMENT;
            return p_f32_trsm(ws, a, upper, op_a, unit, x, (const float *)alpha, side_left, threads);
        case JABR_SWIFT_F64:
            if (!p_f64_trsm) return JABR_INVALID_ARGUMENT;
            return p_f64_trsm(ws, a, upper, op_a, unit, x, (const double *)alpha, side_left, threads);
        case JABR_SWIFT_C32:
            if (!p_c32_trsm) return JABR_INVALID_ARGUMENT;
            return p_c32_trsm(ws, a, upper, op_a, unit, x, (const jabr_c32 *)alpha, side_left, threads);
        case JABR_SWIFT_C64:
            if (!p_c64_trsm) return JABR_INVALID_ARGUMENT;
            return p_c64_trsm(ws, a, upper, op_a, unit, x, (const jabr_c64 *)alpha, side_left, threads);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_gemmt(int tag, jabr_workspace *ws, const jabr_matrix *c, int upper, const jabr_matrix *a, int op_a, const jabr_matrix *b, int op_b, const void *alpha, const void *beta, size_t threads) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_gemmt) return JABR_INVALID_ARGUMENT;
            return p_f32_gemmt(ws, c, upper, a, op_a, b, op_b, (const float *)alpha, (const float *)beta, threads);
        case JABR_SWIFT_F64:
            if (!p_f64_gemmt) return JABR_INVALID_ARGUMENT;
            return p_f64_gemmt(ws, c, upper, a, op_a, b, op_b, (const double *)alpha, (const double *)beta, threads);
        case JABR_SWIFT_C32:
            if (!p_c32_gemmt) return JABR_INVALID_ARGUMENT;
            return p_c32_gemmt(ws, c, upper, a, op_a, b, op_b, (const jabr_c32 *)alpha, (const jabr_c32 *)beta, threads);
        case JABR_SWIFT_C64:
            if (!p_c64_gemmt) return JABR_INVALID_ARGUMENT;
            return p_c64_gemmt(ws, c, upper, a, op_a, b, op_b, (const jabr_c64 *)alpha, (const jabr_c64 *)beta, threads);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_dotu(int tag, const jabr_vector *x, const jabr_vector *y, void *out) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_dotu) return JABR_INVALID_ARGUMENT;
            return p_f32_dotu(x, y, (float *)out);
        case JABR_SWIFT_F64:
            if (!p_f64_dotu) return JABR_INVALID_ARGUMENT;
            return p_f64_dotu(x, y, (double *)out);
        case JABR_SWIFT_C32:
            if (!p_c32_dotu) return JABR_INVALID_ARGUMENT;
            return p_c32_dotu(x, y, (jabr_c32 *)out);
        case JABR_SWIFT_C64:
            if (!p_c64_dotu) return JABR_INVALID_ARGUMENT;
            return p_c64_dotu(x, y, (jabr_c64 *)out);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_dotc(int tag, const jabr_vector *x, const jabr_vector *y, void *out) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_dotc) return JABR_INVALID_ARGUMENT;
            return p_f32_dotc(x, y, (float *)out);
        case JABR_SWIFT_F64:
            if (!p_f64_dotc) return JABR_INVALID_ARGUMENT;
            return p_f64_dotc(x, y, (double *)out);
        case JABR_SWIFT_C32:
            if (!p_c32_dotc) return JABR_INVALID_ARGUMENT;
            return p_c32_dotc(x, y, (jabr_c32 *)out);
        case JABR_SWIFT_C64:
            if (!p_c64_dotc) return JABR_INVALID_ARGUMENT;
            return p_c64_dotc(x, y, (jabr_c64 *)out);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_nrm2(int tag, const jabr_vector *x, void *out) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_nrm2) return JABR_INVALID_ARGUMENT;
            return p_f32_nrm2(x, (float *)out);
        case JABR_SWIFT_F64:
            if (!p_f64_nrm2) return JABR_INVALID_ARGUMENT;
            return p_f64_nrm2(x, (double *)out);
        case JABR_SWIFT_C32:
            if (!p_c32_nrm2) return JABR_INVALID_ARGUMENT;
            return p_c32_nrm2(x, (float *)out);
        case JABR_SWIFT_C64:
            if (!p_c64_nrm2) return JABR_INVALID_ARGUMENT;
            return p_c64_nrm2(x, (double *)out);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_asum(int tag, const jabr_vector *x, void *out) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_asum) return JABR_INVALID_ARGUMENT;
            return p_f32_asum(x, (float *)out);
        case JABR_SWIFT_F64:
            if (!p_f64_asum) return JABR_INVALID_ARGUMENT;
            return p_f64_asum(x, (double *)out);
        case JABR_SWIFT_C32:
            if (!p_c32_asum) return JABR_INVALID_ARGUMENT;
            return p_c32_asum(x, (float *)out);
        case JABR_SWIFT_C64:
            if (!p_c64_asum) return JABR_INVALID_ARGUMENT;
            return p_c64_asum(x, (double *)out);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_iamax(int tag, const jabr_vector *x, size_t *out) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_iamax) return JABR_INVALID_ARGUMENT;
            return p_f32_iamax(x, out);
        case JABR_SWIFT_F64:
            if (!p_f64_iamax) return JABR_INVALID_ARGUMENT;
            return p_f64_iamax(x, out);
        case JABR_SWIFT_C32:
            if (!p_c32_iamax) return JABR_INVALID_ARGUMENT;
            return p_c32_iamax(x, out);
        case JABR_SWIFT_C64:
            if (!p_c64_iamax) return JABR_INVALID_ARGUMENT;
            return p_c64_iamax(x, out);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_axpy(int tag, const void *alpha, const jabr_vector *x, const jabr_vector *y) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_axpy) return JABR_INVALID_ARGUMENT;
            return p_f32_axpy((const float *)alpha, x, y);
        case JABR_SWIFT_F64:
            if (!p_f64_axpy) return JABR_INVALID_ARGUMENT;
            return p_f64_axpy((const double *)alpha, x, y);
        case JABR_SWIFT_C32:
            if (!p_c32_axpy) return JABR_INVALID_ARGUMENT;
            return p_c32_axpy((const jabr_c32 *)alpha, x, y);
        case JABR_SWIFT_C64:
            if (!p_c64_axpy) return JABR_INVALID_ARGUMENT;
            return p_c64_axpy((const jabr_c64 *)alpha, x, y);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_axpby(int tag, const void *alpha, const jabr_vector *x, const void *beta, const jabr_vector *y) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_axpby) return JABR_INVALID_ARGUMENT;
            return p_f32_axpby((const float *)alpha, x, (const float *)beta, y);
        case JABR_SWIFT_F64:
            if (!p_f64_axpby) return JABR_INVALID_ARGUMENT;
            return p_f64_axpby((const double *)alpha, x, (const double *)beta, y);
        case JABR_SWIFT_C32:
            if (!p_c32_axpby) return JABR_INVALID_ARGUMENT;
            return p_c32_axpby((const jabr_c32 *)alpha, x, (const jabr_c32 *)beta, y);
        case JABR_SWIFT_C64:
            if (!p_c64_axpby) return JABR_INVALID_ARGUMENT;
            return p_c64_axpby((const jabr_c64 *)alpha, x, (const jabr_c64 *)beta, y);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_scal(int tag, const void *alpha, const jabr_vector *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_scal) return JABR_INVALID_ARGUMENT;
            return p_f32_scal((const float *)alpha, x);
        case JABR_SWIFT_F64:
            if (!p_f64_scal) return JABR_INVALID_ARGUMENT;
            return p_f64_scal((const double *)alpha, x);
        case JABR_SWIFT_C32:
            if (!p_c32_scal) return JABR_INVALID_ARGUMENT;
            return p_c32_scal((const jabr_c32 *)alpha, x);
        case JABR_SWIFT_C64:
            if (!p_c64_scal) return JABR_INVALID_ARGUMENT;
            return p_c64_scal((const jabr_c64 *)alpha, x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_copy(int tag, const jabr_vector *x, const jabr_vector *y) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_copy) return JABR_INVALID_ARGUMENT;
            return p_f32_copy(x, y);
        case JABR_SWIFT_F64:
            if (!p_f64_copy) return JABR_INVALID_ARGUMENT;
            return p_f64_copy(x, y);
        case JABR_SWIFT_C32:
            if (!p_c32_copy) return JABR_INVALID_ARGUMENT;
            return p_c32_copy(x, y);
        case JABR_SWIFT_C64:
            if (!p_c64_copy) return JABR_INVALID_ARGUMENT;
            return p_c64_copy(x, y);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_swap(int tag, const jabr_vector *x, const jabr_vector *y) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_swap) return JABR_INVALID_ARGUMENT;
            return p_f32_swap(x, y);
        case JABR_SWIFT_F64:
            if (!p_f64_swap) return JABR_INVALID_ARGUMENT;
            return p_f64_swap(x, y);
        case JABR_SWIFT_C32:
            if (!p_c32_swap) return JABR_INVALID_ARGUMENT;
            return p_c32_swap(x, y);
        case JABR_SWIFT_C64:
            if (!p_c64_swap) return JABR_INVALID_ARGUMENT;
            return p_c64_swap(x, y);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_rot(int tag, const jabr_vector *x, const jabr_vector *y, const void *c, const void *s) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_rot) return JABR_INVALID_ARGUMENT;
            return p_f32_rot(x, y, (const float *)c, (const float *)s);
        case JABR_SWIFT_F64:
            if (!p_f64_rot) return JABR_INVALID_ARGUMENT;
            return p_f64_rot(x, y, (const double *)c, (const double *)s);
        case JABR_SWIFT_C32:
            if (!p_c32_rot) return JABR_INVALID_ARGUMENT;
            return p_c32_rot(x, y, (const float *)c, (const jabr_c32 *)s);
        case JABR_SWIFT_C64:
            if (!p_c64_rot) return JABR_INVALID_ARGUMENT;
            return p_c64_rot(x, y, (const double *)c, (const jabr_c64 *)s);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_rotg(int tag, void *a, const void *b, void *c, void *s) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_rotg) return JABR_INVALID_ARGUMENT;
            return p_f32_rotg((float *)a, (const float *)b, (float *)c, (float *)s);
        case JABR_SWIFT_F64:
            if (!p_f64_rotg) return JABR_INVALID_ARGUMENT;
            return p_f64_rotg((double *)a, (const double *)b, (double *)c, (double *)s);
        case JABR_SWIFT_C32:
            if (!p_c32_rotg) return JABR_INVALID_ARGUMENT;
            return p_c32_rotg((jabr_c32 *)a, (const jabr_c32 *)b, (float *)c, (jabr_c32 *)s);
        case JABR_SWIFT_C64:
            if (!p_c64_rotg) return JABR_INVALID_ARGUMENT;
            return p_c64_rotg((jabr_c64 *)a, (const jabr_c64 *)b, (double *)c, (jabr_c64 *)s);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_rotm(int tag, const jabr_vector *x, const jabr_vector *y, const void *param) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_rotm) return JABR_INVALID_ARGUMENT;
            return p_f32_rotm(x, y, (const float *)param);
        case JABR_SWIFT_F64:
            if (!p_f64_rotm) return JABR_INVALID_ARGUMENT;
            return p_f64_rotm(x, y, (const double *)param);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_rotmg(int tag, void *d1, void *d2, void *x1, const void *y1, void *param) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_rotmg) return JABR_INVALID_ARGUMENT;
            return p_f32_rotmg((float *)d1, (float *)d2, (float *)x1, (const float *)y1, (float *)param);
        case JABR_SWIFT_F64:
            if (!p_f64_rotmg) return JABR_INVALID_ARGUMENT;
            return p_f64_rotmg((double *)d1, (double *)d2, (double *)x1, (const double *)y1, (double *)param);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_gemv(int tag, const jabr_matrix *a, int op_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_gemv) return JABR_INVALID_ARGUMENT;
            return p_f32_gemv(a, op_a, x, y, (const float *)alpha, (const float *)beta);
        case JABR_SWIFT_F64:
            if (!p_f64_gemv) return JABR_INVALID_ARGUMENT;
            return p_f64_gemv(a, op_a, x, y, (const double *)alpha, (const double *)beta);
        case JABR_SWIFT_C32:
            if (!p_c32_gemv) return JABR_INVALID_ARGUMENT;
            return p_c32_gemv(a, op_a, x, y, (const jabr_c32 *)alpha, (const jabr_c32 *)beta);
        case JABR_SWIFT_C64:
            if (!p_c64_gemv) return JABR_INVALID_ARGUMENT;
            return p_c64_gemv(a, op_a, x, y, (const jabr_c64 *)alpha, (const jabr_c64 *)beta);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_gbmv(int tag, const jabr_matrix *ab, size_t m, size_t kl, size_t ku, int op_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_gbmv) return JABR_INVALID_ARGUMENT;
            return p_f32_gbmv(ab, m, kl, ku, op_a, x, y, (const float *)alpha, (const float *)beta);
        case JABR_SWIFT_F64:
            if (!p_f64_gbmv) return JABR_INVALID_ARGUMENT;
            return p_f64_gbmv(ab, m, kl, ku, op_a, x, y, (const double *)alpha, (const double *)beta);
        case JABR_SWIFT_C32:
            if (!p_c32_gbmv) return JABR_INVALID_ARGUMENT;
            return p_c32_gbmv(ab, m, kl, ku, op_a, x, y, (const jabr_c32 *)alpha, (const jabr_c32 *)beta);
        case JABR_SWIFT_C64:
            if (!p_c64_gbmv) return JABR_INVALID_ARGUMENT;
            return p_c64_gbmv(ab, m, kl, ku, op_a, x, y, (const jabr_c64 *)alpha, (const jabr_c64 *)beta);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_symv(int tag, const jabr_matrix *a, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_symv) return JABR_INVALID_ARGUMENT;
            return p_f32_symv(a, upper, herm, conj_a, x, y, (const float *)alpha, (const float *)beta);
        case JABR_SWIFT_F64:
            if (!p_f64_symv) return JABR_INVALID_ARGUMENT;
            return p_f64_symv(a, upper, herm, conj_a, x, y, (const double *)alpha, (const double *)beta);
        case JABR_SWIFT_C32:
            if (!p_c32_symv) return JABR_INVALID_ARGUMENT;
            return p_c32_symv(a, upper, herm, conj_a, x, y, (const jabr_c32 *)alpha, (const jabr_c32 *)beta);
        case JABR_SWIFT_C64:
            if (!p_c64_symv) return JABR_INVALID_ARGUMENT;
            return p_c64_symv(a, upper, herm, conj_a, x, y, (const jabr_c64 *)alpha, (const jabr_c64 *)beta);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_sbmv(int tag, const jabr_matrix *ab, size_t k, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_sbmv) return JABR_INVALID_ARGUMENT;
            return p_f32_sbmv(ab, k, upper, herm, conj_a, x, y, (const float *)alpha, (const float *)beta);
        case JABR_SWIFT_F64:
            if (!p_f64_sbmv) return JABR_INVALID_ARGUMENT;
            return p_f64_sbmv(ab, k, upper, herm, conj_a, x, y, (const double *)alpha, (const double *)beta);
        case JABR_SWIFT_C32:
            if (!p_c32_sbmv) return JABR_INVALID_ARGUMENT;
            return p_c32_sbmv(ab, k, upper, herm, conj_a, x, y, (const jabr_c32 *)alpha, (const jabr_c32 *)beta);
        case JABR_SWIFT_C64:
            if (!p_c64_sbmv) return JABR_INVALID_ARGUMENT;
            return p_c64_sbmv(ab, k, upper, herm, conj_a, x, y, (const jabr_c64 *)alpha, (const jabr_c64 *)beta);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_spmv(int tag, void *ap, size_t n, int upper, int herm, int conj_a, const jabr_vector *x, const jabr_vector *y, const void *alpha, const void *beta) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_spmv) return JABR_INVALID_ARGUMENT;
            return p_f32_spmv((float *)ap, n, upper, herm, conj_a, x, y, (const float *)alpha, (const float *)beta);
        case JABR_SWIFT_F64:
            if (!p_f64_spmv) return JABR_INVALID_ARGUMENT;
            return p_f64_spmv((double *)ap, n, upper, herm, conj_a, x, y, (const double *)alpha, (const double *)beta);
        case JABR_SWIFT_C32:
            if (!p_c32_spmv) return JABR_INVALID_ARGUMENT;
            return p_c32_spmv((jabr_c32 *)ap, n, upper, herm, conj_a, x, y, (const jabr_c32 *)alpha, (const jabr_c32 *)beta);
        case JABR_SWIFT_C64:
            if (!p_c64_spmv) return JABR_INVALID_ARGUMENT;
            return p_c64_spmv((jabr_c64 *)ap, n, upper, herm, conj_a, x, y, (const jabr_c64 *)alpha, (const jabr_c64 *)beta);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_trmv(int tag, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_trmv) return JABR_INVALID_ARGUMENT;
            return p_f32_trmv(a, upper, op_a, unit, x);
        case JABR_SWIFT_F64:
            if (!p_f64_trmv) return JABR_INVALID_ARGUMENT;
            return p_f64_trmv(a, upper, op_a, unit, x);
        case JABR_SWIFT_C32:
            if (!p_c32_trmv) return JABR_INVALID_ARGUMENT;
            return p_c32_trmv(a, upper, op_a, unit, x);
        case JABR_SWIFT_C64:
            if (!p_c64_trmv) return JABR_INVALID_ARGUMENT;
            return p_c64_trmv(a, upper, op_a, unit, x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_trsv(int tag, const jabr_matrix *a, int upper, int op_a, int unit, const jabr_vector *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_trsv) return JABR_INVALID_ARGUMENT;
            return p_f32_trsv(a, upper, op_a, unit, x);
        case JABR_SWIFT_F64:
            if (!p_f64_trsv) return JABR_INVALID_ARGUMENT;
            return p_f64_trsv(a, upper, op_a, unit, x);
        case JABR_SWIFT_C32:
            if (!p_c32_trsv) return JABR_INVALID_ARGUMENT;
            return p_c32_trsv(a, upper, op_a, unit, x);
        case JABR_SWIFT_C64:
            if (!p_c64_trsv) return JABR_INVALID_ARGUMENT;
            return p_c64_trsv(a, upper, op_a, unit, x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_tbmv(int tag, const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_tbmv) return JABR_INVALID_ARGUMENT;
            return p_f32_tbmv(ab, k, upper, op_a, unit, x);
        case JABR_SWIFT_F64:
            if (!p_f64_tbmv) return JABR_INVALID_ARGUMENT;
            return p_f64_tbmv(ab, k, upper, op_a, unit, x);
        case JABR_SWIFT_C32:
            if (!p_c32_tbmv) return JABR_INVALID_ARGUMENT;
            return p_c32_tbmv(ab, k, upper, op_a, unit, x);
        case JABR_SWIFT_C64:
            if (!p_c64_tbmv) return JABR_INVALID_ARGUMENT;
            return p_c64_tbmv(ab, k, upper, op_a, unit, x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_tbsv(int tag, const jabr_matrix *ab, size_t k, int upper, int op_a, int unit, const jabr_vector *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_tbsv) return JABR_INVALID_ARGUMENT;
            return p_f32_tbsv(ab, k, upper, op_a, unit, x);
        case JABR_SWIFT_F64:
            if (!p_f64_tbsv) return JABR_INVALID_ARGUMENT;
            return p_f64_tbsv(ab, k, upper, op_a, unit, x);
        case JABR_SWIFT_C32:
            if (!p_c32_tbsv) return JABR_INVALID_ARGUMENT;
            return p_c32_tbsv(ab, k, upper, op_a, unit, x);
        case JABR_SWIFT_C64:
            if (!p_c64_tbsv) return JABR_INVALID_ARGUMENT;
            return p_c64_tbsv(ab, k, upper, op_a, unit, x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_tpmv(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_tpmv) return JABR_INVALID_ARGUMENT;
            return p_f32_tpmv((float *)ap, n, upper, op_a, unit, x);
        case JABR_SWIFT_F64:
            if (!p_f64_tpmv) return JABR_INVALID_ARGUMENT;
            return p_f64_tpmv((double *)ap, n, upper, op_a, unit, x);
        case JABR_SWIFT_C32:
            if (!p_c32_tpmv) return JABR_INVALID_ARGUMENT;
            return p_c32_tpmv((jabr_c32 *)ap, n, upper, op_a, unit, x);
        case JABR_SWIFT_C64:
            if (!p_c64_tpmv) return JABR_INVALID_ARGUMENT;
            return p_c64_tpmv((jabr_c64 *)ap, n, upper, op_a, unit, x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_tpsv(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_vector *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_tpsv) return JABR_INVALID_ARGUMENT;
            return p_f32_tpsv((float *)ap, n, upper, op_a, unit, x);
        case JABR_SWIFT_F64:
            if (!p_f64_tpsv) return JABR_INVALID_ARGUMENT;
            return p_f64_tpsv((double *)ap, n, upper, op_a, unit, x);
        case JABR_SWIFT_C32:
            if (!p_c32_tpsv) return JABR_INVALID_ARGUMENT;
            return p_c32_tpsv((jabr_c32 *)ap, n, upper, op_a, unit, x);
        case JABR_SWIFT_C64:
            if (!p_c64_tpsv) return JABR_INVALID_ARGUMENT;
            return p_c64_tpsv((jabr_c64 *)ap, n, upper, op_a, unit, x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_ger(int tag, const jabr_matrix *a, const jabr_vector *x, const jabr_vector *y, const void *alpha, int conj_y) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_ger) return JABR_INVALID_ARGUMENT;
            return p_f32_ger(a, x, y, (const float *)alpha, conj_y);
        case JABR_SWIFT_F64:
            if (!p_f64_ger) return JABR_INVALID_ARGUMENT;
            return p_f64_ger(a, x, y, (const double *)alpha, conj_y);
        case JABR_SWIFT_C32:
            if (!p_c32_ger) return JABR_INVALID_ARGUMENT;
            return p_c32_ger(a, x, y, (const jabr_c32 *)alpha, conj_y);
        case JABR_SWIFT_C64:
            if (!p_c64_ger) return JABR_INVALID_ARGUMENT;
            return p_c64_ger(a, x, y, (const jabr_c64 *)alpha, conj_y);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_syr(int tag, const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const void *alpha) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_syr) return JABR_INVALID_ARGUMENT;
            return p_f32_syr(a, upper, herm, x, (const float *)alpha);
        case JABR_SWIFT_F64:
            if (!p_f64_syr) return JABR_INVALID_ARGUMENT;
            return p_f64_syr(a, upper, herm, x, (const double *)alpha);
        case JABR_SWIFT_C32:
            if (!p_c32_syr) return JABR_INVALID_ARGUMENT;
            return p_c32_syr(a, upper, herm, x, (const jabr_c32 *)alpha);
        case JABR_SWIFT_C64:
            if (!p_c64_syr) return JABR_INVALID_ARGUMENT;
            return p_c64_syr(a, upper, herm, x, (const jabr_c64 *)alpha);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_spr(int tag, void *ap, size_t n, int upper, int herm, const jabr_vector *x, const void *alpha) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_spr) return JABR_INVALID_ARGUMENT;
            return p_f32_spr((float *)ap, n, upper, herm, x, (const float *)alpha);
        case JABR_SWIFT_F64:
            if (!p_f64_spr) return JABR_INVALID_ARGUMENT;
            return p_f64_spr((double *)ap, n, upper, herm, x, (const double *)alpha);
        case JABR_SWIFT_C32:
            if (!p_c32_spr) return JABR_INVALID_ARGUMENT;
            return p_c32_spr((jabr_c32 *)ap, n, upper, herm, x, (const jabr_c32 *)alpha);
        case JABR_SWIFT_C64:
            if (!p_c64_spr) return JABR_INVALID_ARGUMENT;
            return p_c64_spr((jabr_c64 *)ap, n, upper, herm, x, (const jabr_c64 *)alpha);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_syr2(int tag, const jabr_matrix *a, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const void *alpha) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_syr2) return JABR_INVALID_ARGUMENT;
            return p_f32_syr2(a, upper, herm, x, y, (const float *)alpha);
        case JABR_SWIFT_F64:
            if (!p_f64_syr2) return JABR_INVALID_ARGUMENT;
            return p_f64_syr2(a, upper, herm, x, y, (const double *)alpha);
        case JABR_SWIFT_C32:
            if (!p_c32_syr2) return JABR_INVALID_ARGUMENT;
            return p_c32_syr2(a, upper, herm, x, y, (const jabr_c32 *)alpha);
        case JABR_SWIFT_C64:
            if (!p_c64_syr2) return JABR_INVALID_ARGUMENT;
            return p_c64_syr2(a, upper, herm, x, y, (const jabr_c64 *)alpha);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_spr2(int tag, void *ap, size_t n, int upper, int herm, const jabr_vector *x, const jabr_vector *y, const void *alpha) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_spr2) return JABR_INVALID_ARGUMENT;
            return p_f32_spr2((float *)ap, n, upper, herm, x, y, (const float *)alpha);
        case JABR_SWIFT_F64:
            if (!p_f64_spr2) return JABR_INVALID_ARGUMENT;
            return p_f64_spr2((double *)ap, n, upper, herm, x, y, (const double *)alpha);
        case JABR_SWIFT_C32:
            if (!p_c32_spr2) return JABR_INVALID_ARGUMENT;
            return p_c32_spr2((jabr_c32 *)ap, n, upper, herm, x, y, (const jabr_c32 *)alpha);
        case JABR_SWIFT_C64:
            if (!p_c64_spr2) return JABR_INVALID_ARGUMENT;
            return p_c64_spr2((jabr_c64 *)ap, n, upper, herm, x, y, (const jabr_c64 *)alpha);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_spmm(int tag, void *ap, size_t n, int upper, int herm, int conj_a, const jabr_matrix *b, const jabr_matrix *c, const void *alpha, const void *beta, int side_left) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_spmm) return JABR_INVALID_ARGUMENT;
            return p_f32_spmm((float *)ap, n, upper, herm, conj_a, b, c, (const float *)alpha, (const float *)beta, side_left);
        case JABR_SWIFT_F64:
            if (!p_f64_spmm) return JABR_INVALID_ARGUMENT;
            return p_f64_spmm((double *)ap, n, upper, herm, conj_a, b, c, (const double *)alpha, (const double *)beta, side_left);
        case JABR_SWIFT_C32:
            if (!p_c32_spmm) return JABR_INVALID_ARGUMENT;
            return p_c32_spmm((jabr_c32 *)ap, n, upper, herm, conj_a, b, c, (const jabr_c32 *)alpha, (const jabr_c32 *)beta, side_left);
        case JABR_SWIFT_C64:
            if (!p_c64_spmm) return JABR_INVALID_ARGUMENT;
            return p_c64_spmm((jabr_c64 *)ap, n, upper, herm, conj_a, b, c, (const jabr_c64 *)alpha, (const jabr_c64 *)beta, side_left);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_tpmm(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_tpmm) return JABR_INVALID_ARGUMENT;
            return p_f32_tpmm((float *)ap, n, upper, op_a, unit, x, (const float *)alpha, side_left);
        case JABR_SWIFT_F64:
            if (!p_f64_tpmm) return JABR_INVALID_ARGUMENT;
            return p_f64_tpmm((double *)ap, n, upper, op_a, unit, x, (const double *)alpha, side_left);
        case JABR_SWIFT_C32:
            if (!p_c32_tpmm) return JABR_INVALID_ARGUMENT;
            return p_c32_tpmm((jabr_c32 *)ap, n, upper, op_a, unit, x, (const jabr_c32 *)alpha, side_left);
        case JABR_SWIFT_C64:
            if (!p_c64_tpmm) return JABR_INVALID_ARGUMENT;
            return p_c64_tpmm((jabr_c64 *)ap, n, upper, op_a, unit, x, (const jabr_c64 *)alpha, side_left);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_tpsm(int tag, void *ap, size_t n, int upper, int op_a, int unit, const jabr_matrix *x, const void *alpha, int side_left) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_tpsm) return JABR_INVALID_ARGUMENT;
            return p_f32_tpsm((float *)ap, n, upper, op_a, unit, x, (const float *)alpha, side_left);
        case JABR_SWIFT_F64:
            if (!p_f64_tpsm) return JABR_INVALID_ARGUMENT;
            return p_f64_tpsm((double *)ap, n, upper, op_a, unit, x, (const double *)alpha, side_left);
        case JABR_SWIFT_C32:
            if (!p_c32_tpsm) return JABR_INVALID_ARGUMENT;
            return p_c32_tpsm((jabr_c32 *)ap, n, upper, op_a, unit, x, (const jabr_c32 *)alpha, side_left);
        case JABR_SWIFT_C64:
            if (!p_c64_tpsm) return JABR_INVALID_ARGUMENT;
            return p_c64_tpsm((jabr_c64 *)ap, n, upper, op_a, unit, x, (const jabr_c64 *)alpha, side_left);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_cholesky_factor(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, int upper, int herm, int check, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_f32_cholesky_factor(ws, a, l, upper, herm, check, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_f64_cholesky_factor(ws, a, l, upper, herm, check, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_c32_cholesky_factor(ws, a, l, upper, herm, check, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_c64_cholesky_factor(ws, a, l, upper, herm, check, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_lu_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, size_t *piv, int check, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_lu_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f32_lu_factor_0b(ws, a, out, piv, check, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_lu_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f64_lu_factor_0b(ws, a, out, piv, check, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_lu_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c32_lu_factor_0b(ws, a, out, piv, check, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_lu_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c64_lu_factor_0b(ws, a, out, piv, check, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_qr_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *out, void *tau, size_t *piv, int pivot, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_qr_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f32_qr_factor_0b(ws, a, out, (float *)tau, piv, pivot, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_qr_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f64_qr_factor_0b(ws, a, out, (double *)tau, piv, pivot, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_qr_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c32_qr_factor_0b(ws, a, out, (jabr_c32 *)tau, piv, pivot, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_qr_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c64_qr_factor_0b(ws, a, out, (jabr_c64 *)tau, piv, pivot, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_ldlt_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_ldlt_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f32_ldlt_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_ldlt_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f64_ldlt_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_ldlt_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c32_ldlt_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_ldlt_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c64_ldlt_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_ldlt_unpivoted_factor_0b(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *l, const jabr_matrix *d, size_t *perm, unsigned char *block2, int upper, int herm, int check, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_ldlt_unpivoted_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f32_ldlt_unpivoted_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_ldlt_unpivoted_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_f64_ldlt_unpivoted_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_ldlt_unpivoted_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c32_ldlt_unpivoted_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_ldlt_unpivoted_factor_0b) return JABR_INVALID_ARGUMENT;
            return p_c64_ldlt_unpivoted_factor_0b(ws, a, l, d, perm, block2, upper, herm, check, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_eigen_sym(int tag, jabr_workspace *ws, const jabr_matrix *a, void *values, const jabr_matrix *vectors, int upper, int herm, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_eigen_sym) return JABR_INVALID_ARGUMENT;
            return p_f32_eigen_sym(ws, a, (float *)values, vectors, upper, herm, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_eigen_sym) return JABR_INVALID_ARGUMENT;
            return p_f64_eigen_sym(ws, a, (double *)values, vectors, upper, herm, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_eigen_sym) return JABR_INVALID_ARGUMENT;
            return p_c32_eigen_sym(ws, a, (float *)values, vectors, upper, herm, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_eigen_sym) return JABR_INVALID_ARGUMENT;
            return p_c64_eigen_sym(ws, a, (double *)values, vectors, upper, herm, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_eigen_general(int tag, jabr_workspace *ws, const jabr_matrix *a, void *values, const jabr_matrix *vectors, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_eigen_general) return JABR_INVALID_ARGUMENT;
            return p_f32_eigen_general(ws, a, (jabr_c32 *)values, vectors, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_eigen_general) return JABR_INVALID_ARGUMENT;
            return p_f64_eigen_general(ws, a, (jabr_c64 *)values, vectors, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_eigen_general) return JABR_INVALID_ARGUMENT;
            return p_c32_eigen_general(ws, a, (jabr_c32 *)values, vectors, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_eigen_general) return JABR_INVALID_ARGUMENT;
            return p_c64_eigen_general(ws, a, (jabr_c64 *)values, vectors, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_svd_factor(int tag, jabr_workspace *ws, const jabr_matrix *a, const jabr_matrix *u, void *s, const jabr_matrix *vt, int full, size_t threads, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_svd_factor) return JABR_INVALID_ARGUMENT;
            return p_f32_svd_factor(ws, a, u, (float *)s, vt, full, threads, info);
        case JABR_SWIFT_F64:
            if (!p_f64_svd_factor) return JABR_INVALID_ARGUMENT;
            return p_f64_svd_factor(ws, a, u, (double *)s, vt, full, threads, info);
        case JABR_SWIFT_C32:
            if (!p_c32_svd_factor) return JABR_INVALID_ARGUMENT;
            return p_c32_svd_factor(ws, a, u, (float *)s, vt, full, threads, info);
        case JABR_SWIFT_C64:
            if (!p_c64_svd_factor) return JABR_INVALID_ARGUMENT;
            return p_c64_svd_factor(ws, a, u, (double *)s, vt, full, threads, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_sparse_cholesky_factor(int tag, const jabr_sparse_csc *a, int check, void **out, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_sparse_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_f32_sparse_cholesky_factor(a, check, out, info);
        case JABR_SWIFT_F64:
            if (!p_f64_sparse_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_f64_sparse_cholesky_factor(a, check, out, info);
        case JABR_SWIFT_C32:
            if (!p_c32_sparse_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_c32_sparse_cholesky_factor(a, check, out, info);
        case JABR_SWIFT_C64:
            if (!p_c64_sparse_cholesky_factor) return JABR_INVALID_ARGUMENT;
            return p_c64_sparse_cholesky_factor(a, check, out, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_sparse_ldlt_factor(int tag, const jabr_sparse_csc *a, void **out, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_sparse_ldlt_factor) return JABR_INVALID_ARGUMENT;
            return p_f32_sparse_ldlt_factor(a, out, info);
        case JABR_SWIFT_F64:
            if (!p_f64_sparse_ldlt_factor) return JABR_INVALID_ARGUMENT;
            return p_f64_sparse_ldlt_factor(a, out, info);
        case JABR_SWIFT_C32:
            if (!p_c32_sparse_ldlt_factor) return JABR_INVALID_ARGUMENT;
            return p_c32_sparse_ldlt_factor(a, out, info);
        case JABR_SWIFT_C64:
            if (!p_c64_sparse_ldlt_factor) return JABR_INVALID_ARGUMENT;
            return p_c64_sparse_ldlt_factor(a, out, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_sparse_lu_factor(int tag, const jabr_sparse_csc *a, void **out, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_sparse_lu_factor) return JABR_INVALID_ARGUMENT;
            return p_f32_sparse_lu_factor(a, out, info);
        case JABR_SWIFT_F64:
            if (!p_f64_sparse_lu_factor) return JABR_INVALID_ARGUMENT;
            return p_f64_sparse_lu_factor(a, out, info);
        case JABR_SWIFT_C32:
            if (!p_c32_sparse_lu_factor) return JABR_INVALID_ARGUMENT;
            return p_c32_sparse_lu_factor(a, out, info);
        case JABR_SWIFT_C64:
            if (!p_c64_sparse_lu_factor) return JABR_INVALID_ARGUMENT;
            return p_c64_sparse_lu_factor(a, out, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_sparse_qr_factor(int tag, const jabr_sparse_csc *a, void **out, size_t *info) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_sparse_qr_factor) return JABR_INVALID_ARGUMENT;
            return p_f32_sparse_qr_factor(a, out, info);
        case JABR_SWIFT_F64:
            if (!p_f64_sparse_qr_factor) return JABR_INVALID_ARGUMENT;
            return p_f64_sparse_qr_factor(a, out, info);
        case JABR_SWIFT_C32:
            if (!p_c32_sparse_qr_factor) return JABR_INVALID_ARGUMENT;
            return p_c32_sparse_qr_factor(a, out, info);
        case JABR_SWIFT_C64:
            if (!p_c64_sparse_qr_factor) return JABR_INVALID_ARGUMENT;
            return p_c64_sparse_qr_factor(a, out, info);
        default: return JABR_INVALID_ARGUMENT;
    }
}

int jabr_swift_sparse_factor_solve(int tag, const void *factor, const void *b, void *x) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (!p_f32_sparse_factor_solve) return JABR_INVALID_ARGUMENT;
            return p_f32_sparse_factor_solve(factor, (const float *)b, (float *)x);
        case JABR_SWIFT_F64:
            if (!p_f64_sparse_factor_solve) return JABR_INVALID_ARGUMENT;
            return p_f64_sparse_factor_solve(factor, (const double *)b, (double *)x);
        case JABR_SWIFT_C32:
            if (!p_c32_sparse_factor_solve) return JABR_INVALID_ARGUMENT;
            return p_c32_sparse_factor_solve(factor, (const jabr_c32 *)b, (jabr_c32 *)x);
        case JABR_SWIFT_C64:
            if (!p_c64_sparse_factor_solve) return JABR_INVALID_ARGUMENT;
            return p_c64_sparse_factor_solve(factor, (const jabr_c64 *)b, (jabr_c64 *)x);
        default: return JABR_INVALID_ARGUMENT;
    }
}

void jabr_swift_sparse_factor_free(int tag, void *factor) {
    switch (tag) {
        case JABR_SWIFT_F32:
            if (p_f32_sparse_factor_free) p_f32_sparse_factor_free(factor);
            return;
        case JABR_SWIFT_F64:
            if (p_f64_sparse_factor_free) p_f64_sparse_factor_free(factor);
            return;
        case JABR_SWIFT_C32:
            if (p_c32_sparse_factor_free) p_c32_sparse_factor_free(factor);
            return;
        case JABR_SWIFT_C64:
            if (p_c64_sparse_factor_free) p_c64_sparse_factor_free(factor);
            return;
        default: return;
    }
}

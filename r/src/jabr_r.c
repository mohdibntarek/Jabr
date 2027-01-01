/* Copyright (c) 2026 Mohamed Tarek. MIT License (see LICENSE). */
/*
 * C bridge between R and the Zig Jabr C ABI (`libjabr`).
 *
 * R matrices are dense, column-major, and stored in contiguous double or
 * complex arrays, which are exactly the jabr_f64 / jabr_c64 layouts.  Every
 * wrapper below therefore passes callers' buffers to libjabr without copying;
 * R-level wrappers allocate result objects (R value semantics) and only the
 * small amount of marshaling needed for descriptors and 1-based pivots lives
 * here.
 */

#include <limits.h>
#include <math.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "jabr.h"

#define JABR_TYPE_F64 0
#define JABR_TYPE_C64 1

typedef struct {
    int type;
    jabr_workspace *ws;
} r_workspace;

/* Jabr workspaces carry this tag, so foreign external pointers are rejected
 * before being cast to r_workspace. */
static SEXP workspace_tag(void) {
    static SEXP tag = NULL;
    if (tag == NULL) tag = Rf_install("jabr_workspace");
    return tag;
}

static int is_workspace_ptr(SEXP ptr) {
    return TYPEOF(ptr) == EXTPTRSXP && R_ExternalPtrTag(ptr) == workspace_tag();
}

typedef struct {
    int type;
    void *handle;
    size_t rows;
    size_t cols;
} r_sparse_factor;

static r_workspace *get_workspace(SEXP ptr, int type) {
    r_workspace *w;
    if (!is_workspace_ptr(ptr)) Rf_error("expected a Jabr workspace");
    if (!R_ExternalPtrAddr(ptr)) {
        Rf_error("jabr workspace has been destroyed");
    }
    w = (r_workspace *)R_ExternalPtrAddr(ptr);
    if (w->type != type) {
        Rf_error("jabr workspace scalar type does not match the operation");
    }
    return w;
}

static void workspace_finalizer(SEXP ptr) {
    r_workspace *w = (r_workspace *)R_ExternalPtrAddr(ptr);
    if (!w) return;
    if (w->type == JABR_TYPE_F64) {
        jabr_f64_workspace_destroy(w->ws);
    } else {
        jabr_c64_workspace_destroy(w->ws);
    }
    free(w);
    R_ClearExternalPtr(ptr);
}

static SEXP sparse_factor_tag(void) {
    static SEXP tag = NULL;
    if (tag == NULL) tag = Rf_install("jabr_sparse_factor");
    return tag;
}

static int is_sparse_factor_ptr(SEXP ptr) {
    return TYPEOF(ptr) == EXTPTRSXP && R_ExternalPtrTag(ptr) == sparse_factor_tag();
}

static void sparse_factor_finalizer(SEXP ptr) {
    r_sparse_factor *f = (r_sparse_factor *)R_ExternalPtrAddr(ptr);
    if (!f) return;
    if (f->type == JABR_TYPE_F64) {
        jabr_f64_sparse_factor_free(f->handle);
    } else {
        jabr_c64_sparse_factor_free(f->handle);
    }
    free(f);
    R_ClearExternalPtr(ptr);
}

static int check_type(SEXP type) {
    int t = Rf_asInteger(type);
    if (t != JABR_TYPE_F64 && t != JABR_TYPE_C64) {
        Rf_error("unknown Jabr scalar type code %d", t);
    }
    return t;
}

static void check_real_or_complex(SEXP x, int type, const char *what) {
    if (type == JABR_TYPE_F64) {
        if (TYPEOF(x) != REALSXP) Rf_error("%s must be a double vector or matrix", what);
    } else {
        if (TYPEOF(x) != CPLXSXP) Rf_error("%s must be a complex vector or matrix", what);
    }
}

static void check_matrix(SEXP x, int type, const char *what) {
    if (!Rf_isMatrix(x)) Rf_error("%s must be a matrix", what);
    check_real_or_complex(x, type, what);
}

static void make_mat(jabr_matrix *m, SEXP x, int type, const char *what) {
    int nr, nc;
    check_matrix(x, type, what);
    nr = Rf_nrows(x);
    nc = Rf_ncols(x);
    m->data = (type == JABR_TYPE_F64) ? (void *)REAL(x) : (void *)COMPLEX(x);
    m->rows = (size_t)nr;
    m->cols = (size_t)nc;
    m->ld = (size_t)(nr > 0 ? nr : 1);
    m->layout = JABR_COL_MAJOR;
}

static void make_vec(jabr_vector *v, SEXP x, int type, const char *what) {
    R_xlen_t n;
    if (!Rf_isVectorAtomic(x) && !Rf_isMatrix(x)) {
        Rf_error("%s must be a numeric or complex vector", what);
    }
    check_real_or_complex(x, type, what);
    n = XLENGTH(x);
    v->data = (n > 0) ? ((type == JABR_TYPE_F64) ? (void *)REAL(x) : (void *)COMPLEX(x)) : NULL;
    v->len = (size_t)n;
    v->inc = 1;
}

static void *packed_ptr(SEXP ap, int type, size_t n, int writable, const char *what) {
    R_xlen_t need;
    /* n * (n + 1) / 2 without overflow: halve the even factor first. */
    size_t half = (n % 2 == 0) ? n / 2 : n;
    size_t other = (n % 2 == 0) ? n + 1 : n / 2 + 1;
    if (half != 0 && other > (size_t)R_XLEN_T_MAX / half) {
        Rf_error("%s: packed storage size overflows for order %llu", what,
                 (unsigned long long)n);
    }
    need = (R_xlen_t)(half * other);
    check_real_or_complex(ap, type, what);
    if (Rf_isMatrix(ap)) Rf_error("%s must be a flat vector", what);
    if (XLENGTH(ap) < need) {
        Rf_error("%s needs at least %lld elements, got %lld", what,
                 (long long)need, (long long)XLENGTH(ap));
    }
    (void)writable;
    return (type == JABR_TYPE_F64) ? (void *)REAL(ap) : (void *)COMPLEX(ap);
}

static double get_double_scalar(SEXP x, const char *what) {
    if (XLENGTH(x) != 1) Rf_error("%s must be a scalar", what);
    return Rf_asReal(x);
}

static Rcomplex get_complex_scalar(SEXP x, const char *what) {
    if (XLENGTH(x) != 1) Rf_error("%s must be a scalar", what);
    return Rf_asComplex(x);
}

static jabr_c64 to_c64(Rcomplex z) {
    jabr_c64 out;
    out.re = z.r;
    out.im = z.i;
    return out;
}

static Rcomplex from_c64(jabr_c64 z) {
    Rcomplex out;
    out.r = z.re;
    out.i = z.im;
    return out;
}

static int get_int_scalar(SEXP x, const char *what) {
    if (XLENGTH(x) != 1) Rf_error("%s must be a scalar", what);
    return Rf_asInteger(x);
}

static int get_threads(SEXP x) {
    int t = get_int_scalar(x, "threads");
    if (t == NA_INTEGER || t < 1) Rf_error("threads must be >= 1");
    return t;
}

static size_t get_size_scalar(SEXP x, const char *what) {
    double d;
    if (XLENGTH(x) != 1) Rf_error("%s must be a scalar", what);
    d = Rf_asReal(x);
    if (!R_FINITE(d) || d < 0) Rf_error("%s must be a non-negative number", what);
    if (d != floor(d)) Rf_error("%s must be a whole number", what);
    /* Larger values cannot index any R vector; also avoids an undefined cast. */
    if (d > (double)R_XLEN_T_MAX) Rf_error("%s is too large", what);
    return (size_t)d;
}

static const char *status_string(int status) {
    const char *s = jabr_status_string(status);
    return s ? s : "unknown status";
}

static void check_status(int status, const char *what, size_t info) {
    if (status == JABR_OK) return;
    if (info > 0) {
        /* For JABR_NO_CONVERGENCE info is an iteration diagnostic, not a pivot. */
        Rf_error(status == JABR_NO_CONVERGENCE ? "%s: %s (info %llu)" : "%s: %s (pivot %llu)",
                 what, status_string(status),
                 (unsigned long long)info);
    }
    Rf_error("%s: %s", what, status_string(status));
}

/* ------------------------------------------------------------------------- */
/* Library / workspace                                                       */
/* ------------------------------------------------------------------------- */

SEXP c_jabr_version(void) {
    return Rf_ScalarInteger(jabr_version());
}

SEXP c_jabr_has_type(SEXP tag) {
    const char *s;
    if (TYPEOF(tag) != STRSXP || XLENGTH(tag) < 1) {
        Rf_error("tag must be a character scalar");
    }
    s = CHAR(STRING_ELT(tag, 0));
    return Rf_ScalarLogical(jabr_has_type(s) != 0);
}

SEXP c_jabr_status_string(SEXP status) {
    return Rf_mkString(status_string(get_int_scalar(status, "status")));
}

SEXP c_jabr_workspace_create(SEXP type_sexp, SEXP max_threads_sexp) {
    int type = check_type(type_sexp);
    int max_threads = get_int_scalar(max_threads_sexp, "max_threads");
    r_workspace *w;
    SEXP out;
    int status;
    if (max_threads < 1) Rf_error("max_threads must be >= 1");
    w = (r_workspace *)calloc(1, sizeof(r_workspace));
    if (!w) Rf_error("out of memory creating Jabr workspace");
    w->type = type;
    if (type == JABR_TYPE_F64) {
        status = jabr_f64_workspace_create((size_t)max_threads, &w->ws);
    } else {
        status = jabr_c64_workspace_create((size_t)max_threads, &w->ws);
    }
    if (status != JABR_OK) {
        free(w);
        check_status(status, "workspace_create", 0);
    }
    out = PROTECT(R_MakeExternalPtr(w, workspace_tag(), R_NilValue));
    R_RegisterCFinalizerEx(out, workspace_finalizer, TRUE);
    UNPROTECT(1);
    return out;
}

SEXP c_jabr_workspace_destroy(SEXP ptr) {
    if (!is_workspace_ptr(ptr)) Rf_error("expected a Jabr workspace");
    workspace_finalizer(ptr);
    return R_NilValue;
}

SEXP c_jabr_workspace_type(SEXP ptr) {
    r_workspace *w;
    if (!is_workspace_ptr(ptr) || !R_ExternalPtrAddr(ptr)) {
        Rf_error("expected an active Jabr workspace");
    }
    w = (r_workspace *)R_ExternalPtrAddr(ptr);
    return Rf_ScalarInteger(w->type);
}

SEXP c_jabr_workspace_max_threads(SEXP ptr) {
    r_workspace *w;
    size_t n;
    if (!is_workspace_ptr(ptr) || !R_ExternalPtrAddr(ptr)) {
        Rf_error("expected an active Jabr workspace");
    }
    w = (r_workspace *)R_ExternalPtrAddr(ptr);
    if (w->type == JABR_TYPE_F64) {
        n = jabr_f64_workspace_max_threads(w->ws);
    } else {
        n = jabr_c64_workspace_max_threads(w->ws);
    }
    return Rf_ScalarInteger((int)n);
}

/* ------------------------------------------------------------------------- */
/* Level 3                                                                   */
/* ------------------------------------------------------------------------- */

SEXP c_jabr_gemm(SEXP type_s, SEXP ws_s, SEXP C, SEXP A, SEXP B,
                 SEXP opA_s, SEXP opB_s, SEXP alpha_s, SEXP beta_s,
                 SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int opA = get_int_scalar(opA_s, "opA");
    int opB = get_int_scalar(opB_s, "opB");
    int threads = get_threads(threads_s);
    jabr_matrix cm, am, bm;
    make_mat(&cm, C, type, "C");
    make_mat(&am, A, type, "A");
    make_mat(&bm, B, type, "B");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_gemm(ws->ws, &cm, &am, opA, &bm, opB,
                                   &al, &be, (size_t)threads), "gemm", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_gemm(ws->ws, &cm, &am, opA, &bm, opB,
                                   &al, &be, (size_t)threads), "gemm", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_gemmt(SEXP type_s, SEXP ws_s, SEXP C, SEXP A, SEXP B,
                  SEXP opA_s, SEXP opB_s, SEXP alpha_s, SEXP beta_s,
                  SEXP upper_s, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int opA = get_int_scalar(opA_s, "opA");
    int opB = get_int_scalar(opB_s, "opB");
    int upper = get_int_scalar(upper_s, "upper");
    int threads = get_threads(threads_s);
    jabr_matrix cm, am, bm;
    make_mat(&cm, C, type, "C");
    make_mat(&am, A, type, "A");
    make_mat(&bm, B, type, "B");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_gemmt(ws->ws, &cm, upper, &am, opA, &bm, opB,
                                   &al, &be, (size_t)threads), "gemmt", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_gemmt(ws->ws, &cm, upper, &am, opA, &bm, opB,
                                   &al, &be, (size_t)threads), "gemmt", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_rankk(SEXP type_s, SEXP ws_s, SEXP C, SEXP A, SEXP B,
                  SEXP opA_s, SEXP opB_s, SEXP alpha_s, SEXP beta_s,
                  SEXP upper_s, SEXP herm_s, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int opA = get_int_scalar(opA_s, "opA");
    int opB = get_int_scalar(opB_s, "opB");
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int threads = get_threads(threads_s);
    jabr_matrix cm, am, bm;
    int has_b = !Rf_isNull(B);
    const jabr_matrix *bp = NULL;
    make_mat(&cm, C, type, "C");
    make_mat(&am, A, type, "A");
    if (has_b) {
        make_mat(&bm, B, type, "B");
        bp = &bm;
    }
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_rankk(ws->ws, &cm, upper, herm, &am, opA,
                                    bp, opB, &al, &be, (size_t)threads),
                     "rankk", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_rankk(ws->ws, &cm, upper, herm, &am, opA,
                                    bp, opB, &al, &be, (size_t)threads),
                     "rankk", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_symm(SEXP type_s, SEXP ws_s, SEXP C, SEXP A, SEXP B,
                 SEXP opB_s, SEXP alpha_s, SEXP beta_s, SEXP upper_s,
                 SEXP herm_s, SEXP conjA_s, SEXP side_left_s,
                 SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int opB = get_int_scalar(opB_s, "opB");
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int conj_a = get_int_scalar(conjA_s, "conj_a");
    int side_left = get_int_scalar(side_left_s, "side_left");
    int threads = get_threads(threads_s);
    jabr_matrix cm, am, bm;
    make_mat(&cm, C, type, "C");
    make_mat(&am, A, type, "A");
    make_mat(&bm, B, type, "B");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_symm(ws->ws, &cm, &am, upper, herm, conj_a,
                                   &bm, opB, &al, &be, side_left,
                                   (size_t)threads), "symm", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_symm(ws->ws, &cm, &am, upper, herm, conj_a,
                                   &bm, opB, &al, &be, side_left,
                                   (size_t)threads), "symm", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_trmm(SEXP type_s, SEXP ws_s, SEXP A, SEXP X, SEXP alpha_s,
                 SEXP upper_s, SEXP opA_s, SEXP unit_s, SEXP side_left_s,
                 SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    int side_left = get_int_scalar(side_left_s, "side_left");
    int threads = get_threads(threads_s);
    jabr_matrix am, xm;
    make_mat(&am, A, type, "A");
    make_mat(&xm, X, type, "X");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_trmm(ws->ws, &am, upper, opA, unit, &xm,
                                   &al, side_left, (size_t)threads),
                     "trmm", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_trmm(ws->ws, &am, upper, opA, unit, &xm,
                                   &al, side_left, (size_t)threads),
                     "trmm", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_trsm(SEXP type_s, SEXP ws_s, SEXP A, SEXP X, SEXP alpha_s,
                 SEXP upper_s, SEXP opA_s, SEXP unit_s, SEXP side_left_s,
                 SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    int side_left = get_int_scalar(side_left_s, "side_left");
    int threads = get_threads(threads_s);
    jabr_matrix am, xm;
    make_mat(&am, A, type, "A");
    make_mat(&xm, X, type, "X");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_trsm(ws->ws, &am, upper, opA, unit, &xm,
                                   &al, side_left, (size_t)threads),
                     "trsm", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_trsm(ws->ws, &am, upper, opA, unit, &xm,
                                   &al, side_left, (size_t)threads),
                     "trsm", 0);
    }
    return R_NilValue;
}

/* ------------------------------------------------------------------------- */
/* Level 1                                                                   */
/* ------------------------------------------------------------------------- */

SEXP c_jabr_dot(SEXP type_s, SEXP x, SEXP y, SEXP conj_s) {
    int type = check_type(type_s);
    int conj = get_int_scalar(conj_s, "conjugate");
    jabr_vector xv, yv;
    int status;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double out = 0;
        status = conj ? jabr_f64_dotc(&xv, &yv, &out)
                      : jabr_f64_dotu(&xv, &yv, &out);
        check_status(status, conj ? "dotc" : "dotu", 0);
        return Rf_ScalarReal(out);
    } else {
        jabr_c64 out;
        memset(&out, 0, sizeof(out));
        status = conj ? jabr_c64_dotc(&xv, &yv, &out)
                      : jabr_c64_dotu(&xv, &yv, &out);
        check_status(status, conj ? "dotc" : "dotu", 0);
        return Rf_ScalarComplex(from_c64(out));
    }
}

SEXP c_jabr_nrm2(SEXP type_s, SEXP x) {
    int type = check_type(type_s);
    jabr_vector xv;
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        double out = 0;
        check_status(jabr_f64_nrm2(&xv, &out), "nrm2", 0);
        return Rf_ScalarReal(out);
    } else {
        double out = 0;
        check_status(jabr_c64_nrm2(&xv, &out), "nrm2", 0);
        return Rf_ScalarReal(out);
    }
}

SEXP c_jabr_asum(SEXP type_s, SEXP x) {
    int type = check_type(type_s);
    jabr_vector xv;
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        double out = 0;
        check_status(jabr_f64_asum(&xv, &out), "asum", 0);
        return Rf_ScalarReal(out);
    } else {
        double out = 0;
        check_status(jabr_c64_asum(&xv, &out), "asum", 0);
        return Rf_ScalarReal(out);
    }
}

SEXP c_jabr_iamax(SEXP type_s, SEXP x) {
    int type = check_type(type_s);
    jabr_vector xv;
    size_t out = 0;
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_iamax(&xv, &out), "iamax", 0);
    } else {
        check_status(jabr_c64_iamax(&xv, &out), "iamax", 0);
    }
    /* A long vector's index may not fit an int (R indexes those by double). */
    if (out > (size_t)INT_MAX) return Rf_ScalarReal((double)out);
    return Rf_ScalarInteger((int)out);
}

SEXP c_jabr_axpy(SEXP type_s, SEXP alpha_s, SEXP x, SEXP y) {
    int type = check_type(type_s);
    jabr_vector xv, yv;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_axpy(&al, &xv, &yv), "axpy", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_axpy(&al, &xv, &yv), "axpy", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_axpby(SEXP type_s, SEXP alpha_s, SEXP x, SEXP beta_s, SEXP y) {
    int type = check_type(type_s);
    jabr_vector xv, yv;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_axpby(&al, &xv, &be, &yv), "axpby", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_axpby(&al, &xv, &be, &yv), "axpby", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_scal(SEXP type_s, SEXP alpha_s, SEXP x) {
    int type = check_type(type_s);
    jabr_vector xv;
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_scal(&al, &xv), "scal", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_scal(&al, &xv), "scal", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_copy(SEXP type_s, SEXP x, SEXP y) {
    int type = check_type(type_s);
    jabr_vector xv, yv;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_copy(&xv, &yv), "copy", 0);
    } else {
        check_status(jabr_c64_copy(&xv, &yv), "copy", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_swap(SEXP type_s, SEXP x, SEXP y) {
    int type = check_type(type_s);
    jabr_vector xv, yv;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_swap(&xv, &yv), "swap", 0);
    } else {
        check_status(jabr_c64_swap(&xv, &yv), "swap", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_rot(SEXP type_s, SEXP x, SEXP y, SEXP c_s, SEXP s_s) {
    int type = check_type(type_s);
    jabr_vector xv, yv;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double c = get_double_scalar(c_s, "c");
        double s = get_double_scalar(s_s, "s");
        check_status(jabr_f64_rot(&xv, &yv, &c, &s), "rot", 0);
    } else {
        double c = get_double_scalar(c_s, "c");
        jabr_c64 s = to_c64(get_complex_scalar(s_s, "s"));
        check_status(jabr_c64_rot(&xv, &yv, &c, &s), "rot", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_rotg(SEXP type_s, SEXP a_s, SEXP b_s) {
    int type = check_type(type_s);
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 3));
    if (type == JABR_TYPE_F64) {
        double a = get_double_scalar(a_s, "a");
        double b = get_double_scalar(b_s, "b");
        double c = 0, s = 0;
        check_status(jabr_f64_rotg(&a, &b, &c, &s), "rotg", 0);
        SET_VECTOR_ELT(out, 0, Rf_ScalarReal(a));
        SET_VECTOR_ELT(out, 1, Rf_ScalarReal(c));
        SET_VECTOR_ELT(out, 2, Rf_ScalarReal(s));
    } else {
        jabr_c64 a = to_c64(get_complex_scalar(a_s, "a"));
        jabr_c64 b = to_c64(get_complex_scalar(b_s, "b"));
        jabr_c64 s;
        double c = 0;
        memset(&s, 0, sizeof(s));
        check_status(jabr_c64_rotg(&a, &b, &c, &s), "rotg", 0);
        SET_VECTOR_ELT(out, 0, Rf_ScalarComplex(from_c64(a)));
        SET_VECTOR_ELT(out, 1, Rf_ScalarReal(c));
        SET_VECTOR_ELT(out, 2, Rf_ScalarComplex(from_c64(s)));
    }
    UNPROTECT(1);
    return out;
}

SEXP c_jabr_rotm(SEXP type_s, SEXP x, SEXP y, SEXP param_s) {
    int type = check_type(type_s);
    jabr_vector xv, yv;
    double param[5];
    int i;
    if (type != JABR_TYPE_F64) Rf_error("rotm is defined for real types only");
    if (TYPEOF(param_s) != REALSXP || XLENGTH(param_s) != 5) {
        Rf_error("rotm param must be a numeric vector of length 5");
    }
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    for (i = 0; i < 5; i++) param[i] = REAL(param_s)[i];
    check_status(jabr_f64_rotm(&xv, &yv, param), "rotm", 0);
    return R_NilValue;
}

SEXP c_jabr_rotmg(SEXP type_s, SEXP d1_s, SEXP d2_s, SEXP x1_s, SEXP y1_s) {
    int type = check_type(type_s);
    SEXP out, p;
    int i;
    double d1, d2, x1, y1;
    double param[5];
    if (type != JABR_TYPE_F64) Rf_error("rotmg is defined for real types only");
    d1 = get_double_scalar(d1_s, "d1");
    d2 = get_double_scalar(d2_s, "d2");
    x1 = get_double_scalar(x1_s, "x1");
    y1 = get_double_scalar(y1_s, "y1");
    check_status(jabr_f64_rotmg(&d1, &d2, &x1, &y1, param), "rotmg", 0);
    out = PROTECT(Rf_allocVector(VECSXP, 4));
    SET_VECTOR_ELT(out, 0, Rf_ScalarReal(d1));
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(d2));
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal(x1));
    p = PROTECT(Rf_allocVector(REALSXP, 5));
    for (i = 0; i < 5; i++) REAL(p)[i] = param[i];
    SET_VECTOR_ELT(out, 3, p);
    UNPROTECT(2);
    return out;
}

/* ------------------------------------------------------------------------- */
/* Level 2                                                                   */
/* ------------------------------------------------------------------------- */

SEXP c_jabr_gemv(SEXP type_s, SEXP A, SEXP opA_s, SEXP x, SEXP y,
                 SEXP alpha_s, SEXP beta_s) {
    int type = check_type(type_s);
    int opA = get_int_scalar(opA_s, "opA");
    jabr_matrix am;
    jabr_vector xv, yv;
    make_mat(&am, A, type, "A");
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_gemv(&am, opA, &xv, &yv, &al, &be), "gemv", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_gemv(&am, opA, &xv, &yv, &al, &be), "gemv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_gbmv(SEXP type_s, SEXP ab, SEXP m_s, SEXP kl_s, SEXP ku_s,
                 SEXP opA_s, SEXP x, SEXP y, SEXP alpha_s, SEXP beta_s) {
    int type = check_type(type_s);
    size_t m = get_size_scalar(m_s, "m");
    size_t kl = get_size_scalar(kl_s, "kl");
    size_t ku = get_size_scalar(ku_s, "ku");
    int opA = get_int_scalar(opA_s, "opA");
    jabr_matrix abm;
    jabr_vector xv, yv;
    make_mat(&abm, ab, type, "ab");
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_gbmv(&abm, m, kl, ku, opA, &xv, &yv, &al, &be),
                     "gbmv", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_gbmv(&abm, m, kl, ku, opA, &xv, &yv, &al, &be),
                     "gbmv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_symv(SEXP type_s, SEXP A, SEXP upper_s, SEXP herm_s,
                 SEXP conjA_s, SEXP x, SEXP y, SEXP alpha_s, SEXP beta_s) {
    int type = check_type(type_s);
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int conj_a = get_int_scalar(conjA_s, "conj_a");
    jabr_matrix am;
    jabr_vector xv, yv;
    make_mat(&am, A, type, "A");
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_symv(&am, upper, herm, conj_a, &xv, &yv, &al, &be),
                     "symv", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_symv(&am, upper, herm, conj_a, &xv, &yv, &al, &be),
                     "symv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_sbmv(SEXP type_s, SEXP ab, SEXP k_s, SEXP upper_s, SEXP herm_s,
                 SEXP conjA_s, SEXP x, SEXP y, SEXP alpha_s, SEXP beta_s) {
    int type = check_type(type_s);
    size_t k = get_size_scalar(k_s, "k");
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int conj_a = get_int_scalar(conjA_s, "conj_a");
    jabr_matrix abm;
    jabr_vector xv, yv;
    make_mat(&abm, ab, type, "ab");
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_sbmv(&abm, k, upper, herm, conj_a, &xv, &yv,
                                   &al, &be), "sbmv", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_sbmv(&abm, k, upper, herm, conj_a, &xv, &yv,
                                   &al, &be), "sbmv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_spmv(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP herm_s,
                 SEXP conjA_s, SEXP x, SEXP y, SEXP alpha_s, SEXP beta_s) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int conj_a = get_int_scalar(conjA_s, "conj_a");
    void *p = packed_ptr(ap, type, n, 0, "ap");
    jabr_vector xv, yv;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_spmv((double *)p, n, upper, herm, conj_a, &xv,
                                   &yv, &al, &be), "spmv", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_spmv((jabr_c64 *)p, n, upper, herm, conj_a,
                                   &xv, &yv, &al, &be), "spmv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_trmv(SEXP type_s, SEXP A, SEXP upper_s, SEXP opA_s, SEXP unit_s,
                 SEXP x) {
    int type = check_type(type_s);
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    jabr_matrix am;
    jabr_vector xv;
    make_mat(&am, A, type, "A");
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_trmv(&am, upper, opA, unit, &xv), "trmv", 0);
    } else {
        check_status(jabr_c64_trmv(&am, upper, opA, unit, &xv), "trmv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_trsv(SEXP type_s, SEXP A, SEXP upper_s, SEXP opA_s, SEXP unit_s,
                 SEXP x) {
    int type = check_type(type_s);
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    jabr_matrix am;
    jabr_vector xv;
    make_mat(&am, A, type, "A");
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_trsv(&am, upper, opA, unit, &xv), "trsv", 0);
    } else {
        check_status(jabr_c64_trsv(&am, upper, opA, unit, &xv), "trsv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_tbmv(SEXP type_s, SEXP ab, SEXP k_s, SEXP upper_s, SEXP opA_s,
                 SEXP unit_s, SEXP x) {
    int type = check_type(type_s);
    size_t k = get_size_scalar(k_s, "k");
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    jabr_matrix abm;
    jabr_vector xv;
    make_mat(&abm, ab, type, "ab");
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_tbmv(&abm, k, upper, opA, unit, &xv), "tbmv", 0);
    } else {
        check_status(jabr_c64_tbmv(&abm, k, upper, opA, unit, &xv), "tbmv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_tbsv(SEXP type_s, SEXP ab, SEXP k_s, SEXP upper_s, SEXP opA_s,
                 SEXP unit_s, SEXP x) {
    int type = check_type(type_s);
    size_t k = get_size_scalar(k_s, "k");
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    jabr_matrix abm;
    jabr_vector xv;
    make_mat(&abm, ab, type, "ab");
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_tbsv(&abm, k, upper, opA, unit, &xv), "tbsv", 0);
    } else {
        check_status(jabr_c64_tbsv(&abm, k, upper, opA, unit, &xv), "tbsv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_tpmv(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP opA_s,
                 SEXP unit_s, SEXP x) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    void *p = packed_ptr(ap, type, n, 0, "ap");
    jabr_vector xv;
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_tpmv((double *)p, n, upper, opA, unit, &xv),
                     "tpmv", 0);
    } else {
        check_status(jabr_c64_tpmv((jabr_c64 *)p, n, upper, opA, unit, &xv),
                     "tpmv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_tpsv(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP opA_s,
                 SEXP unit_s, SEXP x) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    void *p = packed_ptr(ap, type, n, 0, "ap");
    jabr_vector xv;
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        check_status(jabr_f64_tpsv((double *)p, n, upper, opA, unit, &xv),
                     "tpsv", 0);
    } else {
        check_status(jabr_c64_tpsv((jabr_c64 *)p, n, upper, opA, unit, &xv),
                     "tpsv", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_ger(SEXP type_s, SEXP A, SEXP x, SEXP y, SEXP alpha_s,
                SEXP conjY_s) {
    int type = check_type(type_s);
    int conj_y = get_int_scalar(conjY_s, "conj_y");
    jabr_matrix am;
    jabr_vector xv, yv;
    make_mat(&am, A, type, "A");
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_ger(&am, &xv, &yv, &al, conj_y), "ger", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_ger(&am, &xv, &yv, &al, conj_y), "ger", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_syr(SEXP type_s, SEXP A, SEXP upper_s, SEXP herm_s, SEXP x,
                SEXP alpha_s) {
    int type = check_type(type_s);
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    jabr_matrix am;
    jabr_vector xv;
    make_mat(&am, A, type, "A");
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_syr(&am, upper, herm, &xv, &al), "syr", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_syr(&am, upper, herm, &xv, &al), "syr", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_spr(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP herm_s,
                SEXP x, SEXP alpha_s) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    void *p = packed_ptr(ap, type, n, 1, "ap");
    jabr_vector xv;
    make_vec(&xv, x, type, "x");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_spr((double *)p, n, upper, herm, &xv, &al),
                     "spr", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_spr((jabr_c64 *)p, n, upper, herm, &xv, &al),
                     "spr", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_syr2(SEXP type_s, SEXP A, SEXP upper_s, SEXP herm_s, SEXP x,
                 SEXP y, SEXP alpha_s) {
    int type = check_type(type_s);
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    jabr_matrix am;
    jabr_vector xv, yv;
    make_mat(&am, A, type, "A");
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_syr2(&am, upper, herm, &xv, &yv, &al),
                     "syr2", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_syr2(&am, upper, herm, &xv, &yv, &al),
                     "syr2", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_spr2(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP herm_s,
                 SEXP x, SEXP y, SEXP alpha_s) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    void *p = packed_ptr(ap, type, n, 1, "ap");
    jabr_vector xv, yv;
    make_vec(&xv, x, type, "x");
    make_vec(&yv, y, type, "y");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_spr2((double *)p, n, upper, herm, &xv, &yv, &al),
                     "spr2", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_spr2((jabr_c64 *)p, n, upper, herm, &xv, &yv, &al),
                     "spr2", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_spmm(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP herm_s,
                 SEXP conjA_s, SEXP B, SEXP C, SEXP alpha_s, SEXP beta_s,
                 SEXP side_left_s) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int conj_a = get_int_scalar(conjA_s, "conj_a");
    int side_left = get_int_scalar(side_left_s, "side_left");
    void *p = packed_ptr(ap, type, n, 0, "ap");
    jabr_matrix bm, cm;
    make_mat(&bm, B, type, "B");
    make_mat(&cm, C, type, "C");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        double be = get_double_scalar(beta_s, "beta");
        check_status(jabr_f64_spmm((double *)p, n, upper, herm, conj_a, &bm,
                                   &cm, &al, &be, side_left), "spmm", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        jabr_c64 be = to_c64(get_complex_scalar(beta_s, "beta"));
        check_status(jabr_c64_spmm((jabr_c64 *)p, n, upper, herm, conj_a, &bm,
                                   &cm, &al, &be, side_left), "spmm", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_tpmm(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP opA_s,
                 SEXP unit_s, SEXP X, SEXP alpha_s, SEXP side_left_s) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    int side_left = get_int_scalar(side_left_s, "side_left");
    void *p = packed_ptr(ap, type, n, 0, "ap");
    jabr_matrix xm;
    make_mat(&xm, X, type, "X");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_tpmm((double *)p, n, upper, opA, unit, &xm,
                                   &al, side_left), "tpmm", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_tpmm((jabr_c64 *)p, n, upper, opA, unit, &xm,
                                   &al, side_left), "tpmm", 0);
    }
    return R_NilValue;
}

SEXP c_jabr_tpsm(SEXP type_s, SEXP ap, SEXP n_s, SEXP upper_s, SEXP opA_s,
                 SEXP unit_s, SEXP X, SEXP alpha_s, SEXP side_left_s) {
    int type = check_type(type_s);
    size_t n = get_size_scalar(n_s, "n");
    int upper = get_int_scalar(upper_s, "upper");
    int opA = get_int_scalar(opA_s, "opA");
    int unit = get_int_scalar(unit_s, "unit");
    int side_left = get_int_scalar(side_left_s, "side_left");
    void *p = packed_ptr(ap, type, n, 0, "ap");
    jabr_matrix xm;
    make_mat(&xm, X, type, "X");
    if (type == JABR_TYPE_F64) {
        double al = get_double_scalar(alpha_s, "alpha");
        check_status(jabr_f64_tpsm((double *)p, n, upper, opA, unit, &xm,
                                   &al, side_left), "tpsm", 0);
    } else {
        jabr_c64 al = to_c64(get_complex_scalar(alpha_s, "alpha"));
        check_status(jabr_c64_tpsm((jabr_c64 *)p, n, upper, opA, unit, &xm,
                                   &al, side_left), "tpsm", 0);
    }
    return R_NilValue;
}

/* ------------------------------------------------------------------------- */
/* Dense factorizations                                                      */
/* ------------------------------------------------------------------------- */

SEXP c_jabr_cholesky(SEXP type_s, SEXP ws_s, SEXP A, SEXP L,
                     SEXP upper_s, SEXP herm_s, SEXP check_s,
                     SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int check = get_int_scalar(check_s, "check");
    int threads = get_threads(threads_s);
    jabr_matrix am, lm;
    size_t info = 0;
    int status;
    make_mat(&am, A, type, "A");
    make_mat(&lm, L, type, "L");
    if (type == JABR_TYPE_F64) {
        status = jabr_f64_cholesky_factor(ws->ws, &am, &lm, upper, herm,
                                          check, (size_t)threads, &info);
    } else {
        status = jabr_c64_cholesky_factor(ws->ws, &am, &lm, upper, herm,
                                          check, (size_t)threads, &info);
    }
    check_status(status, "cholesky_factor", info);
    return Rf_ScalarInteger((int)info);
}

SEXP c_jabr_lu(SEXP type_s, SEXP ws_s, SEXP A, SEXP out, SEXP piv,
               SEXP check_s, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int check = get_int_scalar(check_s, "check");
    int threads = get_threads(threads_s);
    jabr_matrix am, om;
    size_t info = 0;
    int status, k, i;
    size_t *pp;
    make_mat(&am, A, type, "A");
    make_mat(&om, out, type, "out");
    k = Rf_nrows(A) < Rf_ncols(A) ? Rf_nrows(A) : Rf_ncols(A);
    pp = (size_t *)R_alloc((size_t)(k > 0 ? k : 1), sizeof(size_t));
    for (i = 0; i < k; i++) pp[i] = 0;
    if (type == JABR_TYPE_F64) {
        status = jabr_f64_lu_factor_1b(ws->ws, &am, &om, pp, check,
                                       (size_t)threads, &info);
    } else {
        status = jabr_c64_lu_factor_1b(ws->ws, &am, &om, pp, check,
                                       (size_t)threads, &info);
    }
    check_status(status, "lu_factor", info);
    if (TYPEOF(piv) != INTSXP || XLENGTH(piv) < k) {
        Rf_error("internal error: piv vector is too short");
    }
    for (i = 0; i < k; i++) INTEGER(piv)[i] = (int)pp[i];
    return Rf_ScalarInteger((int)info);
}

SEXP c_jabr_qr(SEXP type_s, SEXP ws_s, SEXP A, SEXP out, SEXP tau,
               SEXP piv, SEXP pivot_s, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int pivot = get_int_scalar(pivot_s, "pivot");
    int threads = get_threads(threads_s);
    jabr_matrix am, om;
    size_t info = 0;
    int status, k, n, i;
    size_t *pp;
    make_mat(&am, A, type, "A");
    make_mat(&om, out, type, "out");
    k = Rf_nrows(A) < Rf_ncols(A) ? Rf_nrows(A) : Rf_ncols(A);
    n = Rf_ncols(A);
    pp = (size_t *)R_alloc((size_t)(n > 0 ? n : 1), sizeof(size_t));
    for (i = 0; i < n; i++) pp[i] = 0;
    if (TYPEOF(piv) != INTSXP || XLENGTH(piv) < n) {
        Rf_error("internal error: qr pivot vector is too short");
    }
    if (type == JABR_TYPE_F64) {
        if (TYPEOF(tau) != REALSXP || XLENGTH(tau) < k) {
            Rf_error("internal error: qr tau vector is too short");
        }
        status = jabr_f64_qr_factor_1b(ws->ws, &am, &om, REAL(tau), pp,
                                       pivot, (size_t)threads, &info);
    } else {
        if (TYPEOF(tau) != CPLXSXP || XLENGTH(tau) < k) {
            Rf_error("internal error: qr tau vector is too short");
        }
        status = jabr_c64_qr_factor_1b(ws->ws, &am, &om,
                                       (jabr_c64 *)(void *)COMPLEX(tau), pp,
                                       pivot, (size_t)threads, &info);
    }
    check_status(status, "qr_factor", info);
    for (i = 0; i < n; i++) INTEGER(piv)[i] = (int)pp[i];
    return Rf_ScalarInteger((int)info);
}

/* Spectral decompositions.  `values`/`s` are real numeric vectors except for
 * eigen_general (complex values and vectors for both input types); a NULL
 * vectors/U/Vt argument computes values only. */
SEXP c_jabr_eigen_sym(SEXP type_s, SEXP ws_s, SEXP A, SEXP values,
                      SEXP vectors, SEXP upper_s, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int upper = get_int_scalar(upper_s, "upper");
    int threads = get_threads(threads_s);
    jabr_matrix am, vm;
    const jabr_matrix *vp = NULL;
    size_t info = 0;
    int status;
    make_mat(&am, A, type, "A");
    if (TYPEOF(values) != REALSXP || XLENGTH(values) < Rf_nrows(A)) {
        Rf_error("internal error: eigen values vector is too short");
    }
    if (vectors != R_NilValue) {
        make_mat(&vm, vectors, type, "vectors");
        vp = &vm;
    }
    if (type == JABR_TYPE_F64) {
        status = jabr_f64_eigen_sym(ws->ws, &am, REAL(values), vp, upper, 1,
                                    (size_t)threads, &info);
    } else {
        status = jabr_c64_eigen_sym(ws->ws, &am, REAL(values), vp, upper, 1,
                                    (size_t)threads, &info);
    }
    check_status(status, "eigen", info);
    return Rf_ScalarInteger((int)info);
}

SEXP c_jabr_eigen_general(SEXP type_s, SEXP ws_s, SEXP A, SEXP values,
                          SEXP vectors, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int threads = get_threads(threads_s);
    jabr_matrix am, vm;
    const jabr_matrix *vp = NULL;
    size_t info = 0;
    int status;
    make_mat(&am, A, type, "A");
    if (TYPEOF(values) != CPLXSXP || XLENGTH(values) < Rf_nrows(A)) {
        Rf_error("internal error: eigen values vector is too short");
    }
    if (vectors != R_NilValue) {
        make_mat(&vm, vectors, JABR_TYPE_C64, "vectors");
        vp = &vm;
    }
    if (type == JABR_TYPE_F64) {
        status = jabr_f64_eigen_general(ws->ws, &am,
                                        (jabr_c64 *)(void *)COMPLEX(values), vp,
                                        (size_t)threads, &info);
    } else {
        status = jabr_c64_eigen_general(ws->ws, &am,
                                        (jabr_c64 *)(void *)COMPLEX(values), vp,
                                        (size_t)threads, &info);
    }
    check_status(status, "eigen", info);
    return Rf_ScalarInteger((int)info);
}

SEXP c_jabr_svd(SEXP type_s, SEXP ws_s, SEXP A, SEXP U, SEXP s, SEXP Vt,
                SEXP full_s, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int full = get_int_scalar(full_s, "full");
    int threads = get_threads(threads_s);
    jabr_matrix am, um, vm;
    const jabr_matrix *up = NULL, *vp = NULL;
    size_t info = 0;
    int status, k;
    make_mat(&am, A, type, "A");
    k = Rf_nrows(A) < Rf_ncols(A) ? Rf_nrows(A) : Rf_ncols(A);
    if (TYPEOF(s) != REALSXP || XLENGTH(s) < k) {
        Rf_error("internal error: singular value vector is too short");
    }
    if (U != R_NilValue) {
        make_mat(&um, U, type, "U");
        up = &um;
    }
    if (Vt != R_NilValue) {
        make_mat(&vm, Vt, type, "Vt");
        vp = &vm;
    }
    if (type == JABR_TYPE_F64) {
        status = jabr_f64_svd_factor(ws->ws, &am, up, REAL(s), vp, full,
                                     (size_t)threads, &info);
    } else {
        status = jabr_c64_svd_factor(ws->ws, &am, up, REAL(s), vp, full,
                                     (size_t)threads, &info);
    }
    check_status(status, "svd", info);
    return Rf_ScalarInteger((int)info);
}

SEXP c_jabr_ldlt(SEXP type_s, SEXP ws_s, SEXP A, SEXP L, SEXP D,
                 SEXP perm, SEXP block2, SEXP upper_s, SEXP herm_s,
                 SEXP pivot_s, SEXP check_s, SEXP threads_s) {
    int type = check_type(type_s);
    r_workspace *ws = get_workspace(ws_s, type);
    int upper = get_int_scalar(upper_s, "upper");
    int herm = get_int_scalar(herm_s, "herm");
    int pivot = get_int_scalar(pivot_s, "pivot");
    int check = get_int_scalar(check_s, "check");
    int threads = get_threads(threads_s);
    jabr_matrix am, lm, dm;
    size_t info = 0;
    int status, n, i;
    size_t *pp;
    unsigned char *bb;
    make_mat(&am, A, type, "A");
    make_mat(&lm, L, type, "L");
    make_mat(&dm, D, type, "D");
    n = Rf_nrows(A);
    pp = (size_t *)R_alloc((size_t)(n > 0 ? n : 1), sizeof(size_t));
    bb = (unsigned char *)R_alloc((size_t)(n > 0 ? n : 1), sizeof(unsigned char));
    for (i = 0; i < n; i++) {
        pp[i] = 0;
        bb[i] = 0;
    }
    if (TYPEOF(perm) != INTSXP || XLENGTH(perm) < n) {
        Rf_error("internal error: ldlt perm vector is too short");
    }
    if (TYPEOF(block2) != RAWSXP || XLENGTH(block2) < n) {
        Rf_error("internal error: ldlt block2 vector is too short");
    }
    if (type == JABR_TYPE_F64) {
        if (pivot) {
            status = jabr_f64_ldlt_factor_1b(ws->ws, &am, &lm, &dm, pp, bb,
                                             upper, herm, check,
                                             (size_t)threads, &info);
        } else {
            status = jabr_f64_ldlt_unpivoted_factor_1b(
                ws->ws, &am, &lm, &dm, pp, bb, upper, herm, check,
                (size_t)threads, &info);
        }
    } else {
        if (pivot) {
            status = jabr_c64_ldlt_factor_1b(ws->ws, &am, &lm, &dm, pp, bb,
                                             upper, herm, check,
                                             (size_t)threads, &info);
        } else {
            status = jabr_c64_ldlt_unpivoted_factor_1b(
                ws->ws, &am, &lm, &dm, pp, bb, upper, herm, check,
                (size_t)threads, &info);
        }
    }
    check_status(status, "ldlt_factor", info);
    for (i = 0; i < n; i++) {
        INTEGER(perm)[i] = (int)pp[i];
        RAW(block2)[i] = bb[i];
    }
    return Rf_ScalarInteger((int)info);
}

/* ------------------------------------------------------------------------- */
/* Sparse direct factorizations                                              */
/* ------------------------------------------------------------------------- */

static size_t *sparse_index_array(SEXP x, R_xlen_t n, const char *what) {
    size_t *out;
    R_xlen_t i;
    if (XLENGTH(x) != n) {
        Rf_error("%s must have length %lld, got %lld", what,
                 (long long)n, (long long)XLENGTH(x));
    }
    out = (size_t *)R_alloc((size_t)(n > 0 ? n : 1), sizeof(size_t));
    if (TYPEOF(x) == INTSXP) {
        const int *p = INTEGER(x);
        for (i = 0; i < n; i++) {
            if (p[i] < 0) Rf_error("%s must contain non-negative indices", what);
            out[i] = (size_t)p[i];
        }
    } else if (TYPEOF(x) == REALSXP) {
        const double *p = REAL(x);
        for (i = 0; i < n; i++) {
            double v = p[i];
            /* The upper bound keeps the cast defined; any valid index is
             * far below it. */
            if (!R_FINITE(v) || v < 0 || v != floor(v) || v > (double)R_XLEN_T_MAX) {
                Rf_error("%s must contain non-negative integer indices", what);
            }
            out[i] = (size_t)v;
        }
    } else {
        Rf_error("%s must be an integer or numeric vector", what);
    }
    return out;
}

SEXP c_jabr_sparse_factor(SEXP type_s, SEXP kind_s, SEXP colptr, SEXP rowval,
                          SEXP values, SEXP nrow_s, SEXP ncol_s,
                          SEXP check_s) {
    int type = check_type(type_s);
    int kind = get_int_scalar(kind_s, "kind");
    size_t rows = get_size_scalar(nrow_s, "nrow");
    size_t cols = get_size_scalar(ncol_s, "ncol");
    int check = get_int_scalar(check_s, "check");
    R_xlen_t nnz, j;
    size_t *cp, *rv;
    jabr_sparse_csc desc;
    void *handle = NULL;
    size_t info = 0;
    int status;
    const char *what = "sparse_factor";
    r_sparse_factor *f;
    SEXP out, ptr;

    if (kind < 0 || kind > 3) Rf_error("unknown sparse factor kind %d", kind);
    check_real_or_complex(values, type, "values");
    if (Rf_isMatrix(values)) Rf_error("values must be a vector");
    nnz = XLENGTH(values);
    if (XLENGTH(rowval) != nnz) {
        Rf_error("rowval must have the same length as values");
    }
    if ((size_t)XLENGTH(colptr) != cols + 1) {
        Rf_error("colptr must have ncol + 1 entries");
    }
    cp = sparse_index_array(colptr, (R_xlen_t)(cols + 1), "colptr");
    rv = sparse_index_array(rowval, nnz, "rowval");
    if (cp[0] != 0) {
        Rf_error("colptr must be 0-based and start at 0");
    }
    if (cp[cols] != (size_t)nnz) {
        Rf_error("colptr must end at nnz");
    }
    for (j = 0; j < (R_xlen_t)cols; j++) {
        size_t p, last = 0;
        int first = 1;
        if (cp[j + 1] < cp[j] || cp[j + 1] > (size_t)nnz) {
            Rf_error("colptr must be non-decreasing and bounded by nnz");
        }
        for (p = cp[j]; p < cp[j + 1]; p++) {
            if (rv[p] >= rows) {
                Rf_error("rowval contains an out-of-range row index");
            }
            if (!first && rv[p] <= last) {
                Rf_error("rowval must be strictly sorted within each column");
            }
            last = rv[p];
            first = 0;
        }
    }

    desc.data = (nnz > 0)
                    ? ((type == JABR_TYPE_F64) ? (const void *)REAL(values)
                                               : (const void *)COMPLEX(values))
                    : NULL;
    desc.colptr = cp;
    desc.rowval = rv;
    desc.rows = rows;
    desc.cols = cols;
    desc.nnz = (size_t)nnz;

    if (type == JABR_TYPE_F64) {
        switch (kind) {
        case 0:
            what = "sparse_cholesky_factor";
            status = jabr_f64_sparse_cholesky_factor(&desc, check, &handle, &info);
            break;
        case 1:
            what = "sparse_ldlt_factor";
            status = jabr_f64_sparse_ldlt_factor(&desc, &handle, &info);
            break;
        case 2:
            what = "sparse_lu_factor";
            status = jabr_f64_sparse_lu_factor(&desc, &handle, &info);
            break;
        default:
            what = "sparse_qr_factor";
            status = jabr_f64_sparse_qr_factor(&desc, &handle, &info);
            break;
        }
    } else {
        switch (kind) {
        case 0:
            what = "sparse_cholesky_factor";
            status = jabr_c64_sparse_cholesky_factor(&desc, check, &handle, &info);
            break;
        case 1:
            what = "sparse_ldlt_factor";
            status = jabr_c64_sparse_ldlt_factor(&desc, &handle, &info);
            break;
        case 2:
            what = "sparse_lu_factor";
            status = jabr_c64_sparse_lu_factor(&desc, &handle, &info);
            break;
        default:
            what = "sparse_qr_factor";
            status = jabr_c64_sparse_qr_factor(&desc, &handle, &info);
            break;
        }
    }
    if (status == JABR_INVALID_ARGUMENT) {
        /* The CSC structure was validated above, so libjabr rejected the
         * values or (Cholesky/LDLT) upper-triangle-only storage. */
        Rf_error("%s: invalid argument (the values contain NaN, NA or Inf, or a "
                 "Cholesky/LDLT input stores only its strict upper triangle)",
                 what);
    }
    check_status(status, what, info);
    if (!handle) Rf_error("%s returned a null factor handle", what);

    f = (r_sparse_factor *)calloc(1, sizeof(r_sparse_factor));
    if (!f) {
        if (type == JABR_TYPE_F64) {
            jabr_f64_sparse_factor_free(handle);
        } else {
            jabr_c64_sparse_factor_free(handle);
        }
        Rf_error("out of memory creating Jabr sparse factor");
    }
    f->type = type;
    f->handle = handle;
    f->rows = rows;
    f->cols = cols;

    out = PROTECT(Rf_allocVector(VECSXP, 2));
    ptr = PROTECT(R_MakeExternalPtr(f, sparse_factor_tag(), R_NilValue));
    R_RegisterCFinalizerEx(ptr, sparse_factor_finalizer, TRUE);
    SET_VECTOR_ELT(out, 0, ptr);
    SET_VECTOR_ELT(out, 1, Rf_ScalarInteger((int)info));
    UNPROTECT(2);
    return out;
}

SEXP c_jabr_sparse_solve(SEXP ptr_s, SEXP b, SEXP x) {
    r_sparse_factor *f;
    if (!is_sparse_factor_ptr(ptr_s) || !R_ExternalPtrAddr(ptr_s)) {
        Rf_error("jabr sparse factor has been freed");
    }
    f = (r_sparse_factor *)R_ExternalPtrAddr(ptr_s);
    if (TYPEOF(b) != (f->type == JABR_TYPE_F64 ? REALSXP : CPLXSXP)) {
        Rf_error("right-hand side has the wrong scalar type for this factor");
    }
    if (TYPEOF(x) != (f->type == JABR_TYPE_F64 ? REALSXP : CPLXSXP)) {
        Rf_error("solution buffer has the wrong scalar type for this factor");
    }
    if ((size_t)XLENGTH(b) != f->rows) {
        Rf_error("right-hand side has length %lld, expected %llu",
                 (long long)XLENGTH(b), (unsigned long long)f->rows);
    }
    if ((size_t)XLENGTH(x) != f->cols) {
        Rf_error("solution buffer has length %lld, expected %llu",
                 (long long)XLENGTH(x), (unsigned long long)f->cols);
    }
    if (f->type == JABR_TYPE_F64) {
        double bdummy = 0, xdummy = 0;
        const double *bp = f->rows > 0 ? (const double *)REAL(b) : &bdummy;
        double *xp = f->cols > 0 ? REAL(x) : &xdummy;
        check_status(jabr_f64_sparse_factor_solve(f->handle, bp, xp),
                     "sparse_factor_solve", 0);
    } else {
        jabr_c64 bdummy, xdummy;
        const jabr_c64 *bp;
        jabr_c64 *xp;
        memset(&bdummy, 0, sizeof(bdummy));
        memset(&xdummy, 0, sizeof(xdummy));
        bp = f->rows > 0 ? (const jabr_c64 *)(const void *)COMPLEX(b) : &bdummy;
        xp = f->cols > 0 ? (jabr_c64 *)(void *)COMPLEX(x) : &xdummy;
        check_status(jabr_c64_sparse_factor_solve(f->handle, bp, xp),
                     "sparse_factor_solve", 0);
    }
    return x;
}

SEXP c_jabr_sparse_factor_free(SEXP ptr_s) {
    if (!is_sparse_factor_ptr(ptr_s)) {
        Rf_error("expected a Jabr sparse factor");
    }
    sparse_factor_finalizer(ptr_s);
    return R_NilValue;
}

/* ------------------------------------------------------------------------- */
/* Registration                                                              */
/* ------------------------------------------------------------------------- */

static const R_CallMethodDef CallEntries[] = {
    {"c_jabr_version", (DL_FUNC)&c_jabr_version, 0},
    {"c_jabr_has_type", (DL_FUNC)&c_jabr_has_type, 1},
    {"c_jabr_status_string", (DL_FUNC)&c_jabr_status_string, 1},
    {"c_jabr_workspace_create", (DL_FUNC)&c_jabr_workspace_create, 2},
    {"c_jabr_workspace_destroy", (DL_FUNC)&c_jabr_workspace_destroy, 1},
    {"c_jabr_workspace_type", (DL_FUNC)&c_jabr_workspace_type, 1},
    {"c_jabr_workspace_max_threads", (DL_FUNC)&c_jabr_workspace_max_threads, 1},
    {"c_jabr_gemm", (DL_FUNC)&c_jabr_gemm, 10},
    {"c_jabr_gemmt", (DL_FUNC)&c_jabr_gemmt, 11},
    {"c_jabr_rankk", (DL_FUNC)&c_jabr_rankk, 12},
    {"c_jabr_symm", (DL_FUNC)&c_jabr_symm, 13},
    {"c_jabr_trmm", (DL_FUNC)&c_jabr_trmm, 10},
    {"c_jabr_trsm", (DL_FUNC)&c_jabr_trsm, 10},
    {"c_jabr_dot", (DL_FUNC)&c_jabr_dot, 4},
    {"c_jabr_nrm2", (DL_FUNC)&c_jabr_nrm2, 2},
    {"c_jabr_asum", (DL_FUNC)&c_jabr_asum, 2},
    {"c_jabr_iamax", (DL_FUNC)&c_jabr_iamax, 2},
    {"c_jabr_axpy", (DL_FUNC)&c_jabr_axpy, 4},
    {"c_jabr_axpby", (DL_FUNC)&c_jabr_axpby, 5},
    {"c_jabr_scal", (DL_FUNC)&c_jabr_scal, 3},
    {"c_jabr_copy", (DL_FUNC)&c_jabr_copy, 3},
    {"c_jabr_swap", (DL_FUNC)&c_jabr_swap, 3},
    {"c_jabr_rot", (DL_FUNC)&c_jabr_rot, 5},
    {"c_jabr_rotg", (DL_FUNC)&c_jabr_rotg, 3},
    {"c_jabr_rotm", (DL_FUNC)&c_jabr_rotm, 4},
    {"c_jabr_rotmg", (DL_FUNC)&c_jabr_rotmg, 5},
    {"c_jabr_gemv", (DL_FUNC)&c_jabr_gemv, 7},
    {"c_jabr_gbmv", (DL_FUNC)&c_jabr_gbmv, 10},
    {"c_jabr_symv", (DL_FUNC)&c_jabr_symv, 9},
    {"c_jabr_sbmv", (DL_FUNC)&c_jabr_sbmv, 10},
    {"c_jabr_spmv", (DL_FUNC)&c_jabr_spmv, 10},
    {"c_jabr_trmv", (DL_FUNC)&c_jabr_trmv, 6},
    {"c_jabr_trsv", (DL_FUNC)&c_jabr_trsv, 6},
    {"c_jabr_tbmv", (DL_FUNC)&c_jabr_tbmv, 7},
    {"c_jabr_tbsv", (DL_FUNC)&c_jabr_tbsv, 7},
    {"c_jabr_tpmv", (DL_FUNC)&c_jabr_tpmv, 7},
    {"c_jabr_tpsv", (DL_FUNC)&c_jabr_tpsv, 7},
    {"c_jabr_ger", (DL_FUNC)&c_jabr_ger, 6},
    {"c_jabr_syr", (DL_FUNC)&c_jabr_syr, 6},
    {"c_jabr_spr", (DL_FUNC)&c_jabr_spr, 7},
    {"c_jabr_syr2", (DL_FUNC)&c_jabr_syr2, 7},
    {"c_jabr_spr2", (DL_FUNC)&c_jabr_spr2, 8},
    {"c_jabr_spmm", (DL_FUNC)&c_jabr_spmm, 11},
    {"c_jabr_tpmm", (DL_FUNC)&c_jabr_tpmm, 9},
    {"c_jabr_tpsm", (DL_FUNC)&c_jabr_tpsm, 9},
    {"c_jabr_cholesky", (DL_FUNC)&c_jabr_cholesky, 8},
    {"c_jabr_lu", (DL_FUNC)&c_jabr_lu, 7},
    {"c_jabr_qr", (DL_FUNC)&c_jabr_qr, 8},
    {"c_jabr_ldlt", (DL_FUNC)&c_jabr_ldlt, 12},
    {"c_jabr_eigen_sym", (DL_FUNC)&c_jabr_eigen_sym, 7},
    {"c_jabr_eigen_general", (DL_FUNC)&c_jabr_eigen_general, 6},
    {"c_jabr_svd", (DL_FUNC)&c_jabr_svd, 8},
    {"c_jabr_sparse_factor", (DL_FUNC)&c_jabr_sparse_factor, 8},
    {"c_jabr_sparse_solve", (DL_FUNC)&c_jabr_sparse_solve, 3},
    {"c_jabr_sparse_factor_free", (DL_FUNC)&c_jabr_sparse_factor_free, 1},
    {NULL, NULL, 0}
};

void R_init_jabr(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}

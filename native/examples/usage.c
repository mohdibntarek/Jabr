/* Calling libjabr from C: mixed-layout GEMM, a Hermitian rank-k update, a
 * triangular solve, level-1/2 vector routines and packed storage. Build and run with `zig build c-example` in native/. */
#include <math.h>
#include <stdio.h>

#include "jabr.h"

#define CHECK(call)                                                            \
    do {                                                                       \
        int s_ = (call);                                                       \
        if (s_ != JABR_OK) {                                                   \
            fprintf(stderr, "%s failed: %s\n", #call, jabr_status_string(s_)); \
            return 1;                                                          \
        }                                                                      \
    } while (0)

int main(void) {
    jabr_workspace *ws = NULL;
    CHECK(jabr_f64_workspace_create(2, &ws));

    /* A is 2x3 row-major, B is 3x2 column-major, C is 2x2 column-major. */
    double a[] = {1, 2, 3, 4, 5, 6};
    double b[] = {7, 9, 11, 8, 10, 12};
    double c[4] = {0};
    jabr_matrix A = {a, 2, 3, 3, JABR_ROW_MAJOR};
    jabr_matrix B = {b, 3, 2, 3, JABR_COL_MAJOR};
    jabr_matrix C = {c, 2, 2, 2, JABR_COL_MAJOR};
    double one = 1, zero = 0;
    CHECK(jabr_f64_gemm(ws, &C, &A, JABR_OP_N, &B, JABR_OP_N, &one, &zero, 1));
    printf("C = [%g %g; %g %g]\n", c[0], c[2], c[1], c[3]); /* [58 64; 139 154] */
    if (c[0] != 58 || c[2] != 64 || c[1] != 139 || c[3] != 154) return 1;

    /* The same call on two worker threads: a 256x256 product of all-ones
       matrices, so every entry of C equals the inner dimension. */
    enum { N = 256 };
    static double ga[N * N], gb[N * N], gc[N * N];
    for (int i = 0; i < N * N; i++) ga[i] = gb[i] = 1;
    jabr_matrix GA = {ga, N, N, N, JABR_ROW_MAJOR};
    jabr_matrix GB = {gb, N, N, N, JABR_COL_MAJOR};
    jabr_matrix GC = {gc, N, N, N, JABR_COL_MAJOR};
    CHECK(jabr_f64_gemm(ws, &GC, &GA, JABR_OP_N, &GB, JABR_OP_N, &one, &zero, 2));
    for (int i = 0; i < N * N; i++)
        if (gc[i] != N) return 1;
    printf("threaded gemm ok\n");

    /* Solve L * X = B in place for lower-triangular L (column-major). */
    double l[] = {2, 1, 0, 4};
    double x[] = {2, 5, 4, 6};
    jabr_matrix L = {l, 2, 2, 2, JABR_COL_MAJOR};
    jabr_matrix X = {x, 2, 2, 2, JABR_COL_MAJOR};
    CHECK(jabr_f64_trsm(ws, &L, 0, JABR_OP_N, 0, &X, &one, 1, 1));
    printf("X = [%g %g; %g %g]\n", x[0], x[2], x[1], x[3]); /* [1 2; 1 1] */
    if (x[0] != 1 || x[1] != 1 || x[2] != 2 || x[3] != 1) return 1;
    jabr_f64_workspace_destroy(ws);

    /* Complex HERK: C = A * A^H (lower triangle), A row-major 2x2. */
    jabr_workspace *zw = NULL;
    CHECK(jabr_c64_workspace_create(1, &zw));
    jabr_c64 za[] = {{1, 1}, {0, 2}, {3, 0}, {1, -1}};
    jabr_c64 zc[4] = {{0, 0}};
    jabr_matrix ZA = {za, 2, 2, 2, JABR_ROW_MAJOR};
    jabr_matrix ZC = {zc, 2, 2, 2, JABR_ROW_MAJOR};
    jabr_c64 zone = {1, 0}, zzero = {0, 0};
    CHECK(jabr_c64_rankk(zw, &ZC, 0, 1, &ZA, JABR_OP_N, NULL, JABR_OP_N, &zone, &zzero, 1));
    /* C[0,0] = |1+i|^2 + |2i|^2 = 6; C[1,0] = 3*(1-i) + (1-i)*(-2i) = 1 - 5i */
    printf("C[0,0] = %g%+gi, C[1,0] = %g%+gi\n", zc[0].re, zc[0].im, zc[2].re, zc[2].im);
    if (zc[0].re != 6 || zc[0].im != 0 || fabs(zc[2].re - 1) > 1e-12 || fabs(zc[2].im + 5) > 1e-12) return 1;
    jabr_c64_workspace_destroy(zw);

    /* Level 1 on strided vectors: dot of x = a[0], a[2], a[4] with y = b[0..2]
     * reversed (negative stride). */
    jabr_vector vx = {a, 3, 2}, vy = {b, 3, -1};
    double d;
    CHECK(jabr_f64_dotu(&vx, &vy, &d));
    printf("dot = %g\n", d); /* 1*11 + 3*9 + 5*7 = 73 */
    if (d != 73) return 1;
    double nrm;
    jabr_vector v34 = {(double[]){3, 4}, 2, 1};
    CHECK(jabr_f64_nrm2(&v34, &nrm));
    if (nrm != 5) return 1;

    /* Level 2: y = S * x with S symmetric, stored packed (upper, column
     * order): S = [1 2; 2 3] -> ap = {1, 2, 3}. */
    double ap[] = {1, 2, 3};
    double px[] = {1, 1}, py[] = {0, 0};
    jabr_vector PX = {px, 2, 1}, PY = {py, 2, 1};
    CHECK(jabr_f64_spmv(ap, 2, 1, 0, 0, &PX, &PY, &one, &zero));
    printf("S*x = [%g, %g]\n", py[0], py[1]); /* [3, 5] */
    if (py[0] != 3 || py[1] != 5) return 1;

    /* Packed triangular matrix times a row-major matrix: U = [1 2; 0 3]
     * (upper, column order: {1, 2, 3}), M = U * M. */
    double m[] = {1, 0, 0, 1};
    jabr_matrix Mm = {m, 2, 2, 2, JABR_ROW_MAJOR};
    CHECK(jabr_f64_tpmm(ap, 2, 1, JABR_OP_N, 0, &Mm, &one, 1));
    printf("U = [%g %g; %g %g]\n", m[0], m[1], m[2], m[3]);
    if (m[0] != 1 || m[1] != 2 || m[2] != 0 || m[3] != 3) return 1;

    /* f80 scalars via the helpers. */
    jabr_f80 p, q, r;
    jabr_f80_from_f64(1.0, &p);
    jabr_f80_from_i64(3, &q);
    jabr_f80_div(&p, &q, &r);
    char buf[64];
    size_t n = jabr_f80_format(&r, buf, sizeof buf - 1);
    buf[n] = 0;
    printf("1/3 in f80 = %s (sizeof %zu)\n", buf, jabr_scalar_size("f80"));
    return 0;
}

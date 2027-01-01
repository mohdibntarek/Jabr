#include "smf/smf_c.h"
#include <string.h>

static void smfw_ctrl(smf_ipm_control_t *c, int threads, int ordering,
                      int scaling, int pivoting, int deterministic) {
    smf_ipm_default_control(c);
    c->num_threads = threads;
    c->ordering = ordering;
    c->scaling = scaling;
    c->pivoting = pivoting;
    c->deterministic = deterministic;
    c->print_level = 0;
}

static void smfw_copy_info(const smf_ipm_info_t *in, int *out) {
    if (!out) return;
    out[0] = in->status;
    out[1] = in->num_pos;
    out[2] = in->num_neg;
    out[3] = in->num_zero;
    out[4] = in->num_delay;
    out[5] = in->threads_used;
    out[6] = in->maxfront;
    out[7] = in->num_sup;
    out[8] = in->ordering_used;
    out[9] = in->inertia_exact;
    out[10] = in->static_pivots;
    out[11] = in->maxdepth;
}

int smfw_create(void **out) {
    return smf_ipm_create((smf_ipm_session_t *)out);
}

int smfw_analyse(void *s, int n, const int *cp, const int *ri,
                 const double *vals, int threads, int ordering, int scaling,
                 int pivoting, int deterministic, int *info_out) {
    smf_ipm_control_t c;
    smfw_ctrl(&c, threads, ordering, scaling, pivoting, deterministic);
    smf_ipm_info_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (int)sizeof(info);
    int rc = smf_ipm_analyse((smf_ipm_session_t)s, n, cp, ri, vals, &c, &info);
    smfw_copy_info(&info, info_out);
    return rc;
}

int smfw_factor(void *s, int mtype, const double *vals, int threads,
                int ordering, int scaling, int pivoting, int deterministic,
                int *info_out) {
    smf_ipm_control_t c;
    smfw_ctrl(&c, threads, ordering, scaling, pivoting, deterministic);
    smf_ipm_info_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (int)sizeof(info);
    int rc = smf_ipm_factor((smf_ipm_session_t)s, mtype, vals, &c, &info, NULL);
    smfw_copy_info(&info, info_out);
    return rc;
}

int smfw_solve(void *s, double *rhs, int n, int threads, int ordering,
               int scaling, int pivoting, int deterministic) {
    smf_ipm_control_t c;
    smfw_ctrl(&c, threads, ordering, scaling, pivoting, deterministic);
    smf_ipm_info_t info;
    memset(&info, 0, sizeof(info));
    info.struct_size = (int)sizeof(info);
    return smf_ipm_solve((smf_ipm_session_t)s, SMF_SOLVE_FULL, 1, rhs, n, &c,
                         &info);
}

void smfw_free(void *s) {
    smf_ipm_session_t session = (smf_ipm_session_t)s;
    smf_ipm_free(&session);
}

const char *smfw_version(void) { return smf_version(); }
const char *smfw_blas_backend(void) { return smf_blas_backend(); }

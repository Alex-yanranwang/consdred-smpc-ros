/* ACADOS dense HPIPM interface for the condensed SADF quadratic program.
 * H and C use column-major order. Each batch member has its own gradient.
 */
#include <stdlib.h>
#include "acados_c/dense_qp_interface.h"
#include "acados/dense_qp/dense_qp_hpipm.h"
#include "hpipm/include/hpipm_d_dense_qp_sol.h"

int solve_sadf(int n, int m, int count, double *H, double *g,
               double *C, double *lower, double *upper, double *solution) {
    dense_qp_solver_plan plan = { .qp_solver = DENSE_QP_HPIPM };
    qp_solver_config *config = dense_qp_config_create(&plan);
    dense_qp_dims dims = {0};
    d_dense_qp_dim_set_all(n, 0, 0, m, 0, &dims);
    dense_qp_in *in = dense_qp_in_create(config, &dims);
    dense_qp_out *out = dense_qp_out_create(config, &dims);
    void *opts = dense_qp_opts_create(config, &dims);
    if (m) {
        /* Nearly parallel supporting planes need a more accurate factorization. */
        dense_qp_hpipm_opts *settings = opts;
        d_dense_qp_ipm_arg_set_default(ROBUST, settings->hpipm_opts);
        settings->hpipm_opts->split_step = 1;
        settings->hpipm_opts->mu0 = 1.0;
        settings->hpipm_opts->cond_pred_corr = 0;
        int max_iterations = 200;
        d_dense_qp_ipm_arg_set_iter_max(&max_iterations, settings->hpipm_opts);
    }
    dense_qp_solver *solver = dense_qp_create(config, &dims, opts);
    d_dense_qp_set_H(H, in);
    if (m) {
        d_dense_qp_set_C(C, in);
        d_dense_qp_set_lg(lower, in);
        d_dense_qp_set_ug(upper, in);
    }
    int status = 0;
    for (int i = 0; i < count; ++i) {
        d_dense_qp_set_g(g + i*n, in);
        status = dense_qp_solve(solver, in, out);
        if (status) break;
        d_dense_qp_sol_get_v(out, solution + i*n);
    }
    free(solver);
    free(opts);
    free(out);
    free(in);
    free(config);
    return status;
}

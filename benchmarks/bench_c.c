/*
 * Symmetric C99 (-O3) silicon benchmark for melitzcge-rs:
 *   1. Kojima-Josephy 4D Nonlinear MCP (analytical Jacobian, semismooth Fischer-Burmeister Newton)
 *   2. 64D Nonlinear MCP (finite-difference Jacobian, semismooth Fischer-Burmeister Newton)
 *
 * Compiled with: clang -O3 -march=native benchmarks/bench_c.c -lm -o benchmarks/bench_c
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline double fb_val(double a, double b) {
    return hypot(a, b) - a - b;
}

static inline void fb_grad(double a, double b, double *da, double *db) {
    double r = hypot(a, b);
    if (r > 1e-14) {
        *da = a / r - 1.0;
        *db = b / r - 1.0;
    } else {
        double s = 0.70710678118654752440 - 1.0;
        *da = s;
        *db = s;
    }
}

static int solve_lu(int n, const double *a_in, const double *b_in, double *x_out) {
    double *lu = (double *)malloc((size_t)(n * n) * sizeof(double));
    int *piv = (int *)malloc((size_t)n * sizeof(int));
    double *y = (double *)malloc((size_t)n * sizeof(double));
    if (!lu || !piv || !y) {
        free(lu);
        free(piv);
        free(y);
        return -1;
    }
    memcpy(lu, a_in, (size_t)(n * n) * sizeof(double));
    for (int i = 0; i < n; i++) piv[i] = i;

    for (int k = 0; k < n; k++) {
        int best = k;
        double best_v = fabs(lu[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(lu[i * n + k]);
            if (v > best_v) {
                best_v = v;
                best = i;
            }
        }
        if (best_v < 1e-15) {
            free(lu);
            free(piv);
            free(y);
            return -1;
        }
        if (best != k) {
            for (int j = 0; j < n; j++) {
                double tmp = lu[k * n + j];
                lu[k * n + j] = lu[best * n + j];
                lu[best * n + j] = tmp;
            }
            int tp = piv[k];
            piv[k] = piv[best];
            piv[best] = tp;
        }
        double diag = lu[k * n + k];
        for (int i = k + 1; i < n; i++) {
            double fac = lu[i * n + k] / diag;
            lu[i * n + k] = fac;
            for (int j = k + 1; j < n; j++) {
                lu[i * n + j] -= fac * lu[k * n + j];
            }
        }
    }

    for (int i = 0; i < n; i++) {
        double sum = b_in[piv[i]];
        for (int j = 0; j < i; j++) sum -= lu[i * n + j] * y[j];
        y[i] = sum;
    }
    for (int i = n - 1; i >= 0; i--) {
        double sum = y[i];
        for (int j = i + 1; j < n; j++) sum -= lu[i * n + j] * x_out[j];
        x_out[i] = sum / lu[i * n + i];
    }

    free(lu);
    free(piv);
    free(y);
    return 0;
}

static void eval_kj(const double *x, double *f) {
    f[0] = 3.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 2.0 * x[1] * x[1] + x[2] + 3.0 * x[3] - 6.0;
    f[1] = 2.0 * x[0] * x[0] + x[0] + x[1] * x[1] + 10.0 * x[2] + 2.0 * x[3] - 2.0;
    f[2] = 3.0 * x[0] * x[0] + x[0] * x[1] + 2.0 * x[1] * x[1] + 2.0 * x[2] + 9.0 * x[3] - 9.0;
    f[3] = x[0] * x[0] + 3.0 * x[1] * x[1] + 2.0 * x[2] + 3.0 * x[3] - 3.0;
}

static void jac_kj(const double *x, double *j) {
    j[0] = 6.0 * x[0] + 2.0 * x[1]; j[1] = 2.0 * x[0] + 4.0 * x[1]; j[2] = 1.0;  j[3] = 3.0;
    j[4] = 4.0 * x[0] + 1.0;        j[5] = 2.0 * x[1];               j[6] = 10.0; j[7] = 2.0;
    j[8] = 6.0 * x[0] + x[1];       j[9] = x[0] + 4.0 * x[1];        j[10] = 2.0; j[11] = 9.0;
    j[12] = 2.0 * x[0];             j[13] = 6.0 * x[1];              j[14] = 2.0; j[15] = 3.0;
}

static double solve_kj_once(void) {
    double x[4] = {1.0, 1.0, 1.0, 1.0};
    double f[4], phi[4], neg_phi[4], d[4], x_try[4], f_try[4], phi_try[4];
    double jf[16], h[16];
    double res = 1.0;

    for (int iter = 0; iter < 100; iter++) {
        eval_kj(x, f);
        res = 0.0;
        double merit = 0.0;
        for (int i = 0; i < 4; i++) {
            phi[i] = fb_val(x[i], f[i]);
            neg_phi[i] = -phi[i];
            if (fabs(phi[i]) > res) res = fabs(phi[i]);
            merit += 0.5 * phi[i] * phi[i];
        }
        if (res <= 1e-10) break;

        jac_kj(x, jf);
        for (int i = 0; i < 4; i++) {
            double da, db;
            fb_grad(x[i], f[i], &da, &db);
            for (int j = 0; j < 4; j++) h[i * 4 + j] = db * jf[i * 4 + j];
            h[i * 4 + i] += da;
        }
        if (solve_lu(4, h, neg_phi, d) != 0) break;

        double alpha = 1.0;
        for (int bt = 0; bt < 25; bt++) {
            for (int i = 0; i < 4; i++) x_try[i] = x[i] + alpha * d[i];
            eval_kj(x_try, f_try);
            double m_try = 0.0;
            for (int i = 0; i < 4; i++) {
                phi_try[i] = fb_val(x_try[i], f_try[i]);
                m_try += 0.5 * phi_try[i] * phi_try[i];
            }
            if (m_try <= merit * (1.0 - 1e-4 * alpha) || m_try < 1e-22) {
                memcpy(x, x_try, sizeof(x));
                break;
            }
            alpha *= 0.5;
        }
    }
    return res;
}

static void eval_lcp64(int n, const double *x, double *out) {
    for (int i = 0; i < n; i++) {
        double v = 4.0 * x[i] + 0.1 * x[i] * x[i] * x[i];
        if (i > 0) v -= x[i - 1];
        if (i + 1 < n) v -= x[i + 1];
        double q = (i % 2 == 0) ? -1.5 : 0.8;
        out[i] = v + q;
    }
}

static double solve_lcp64_once(void) {
    const int n = 64;
    double x[64], f[64], phi[64], neg_phi[64], d[64], x_try[64], f_try[64], phi_try[64], fp[64];
    double jf[64 * 64], h[64 * 64];
    for (int i = 0; i < n; i++) x[i] = 0.5;

    double res = 1.0;
    for (int iter = 0; iter < 100; iter++) {
        eval_lcp64(n, x, f);
        res = 0.0;
        double merit = 0.0;
        for (int i = 0; i < n; i++) {
            phi[i] = fb_val(x[i], f[i]);
            neg_phi[i] = -phi[i];
            if (fabs(phi[i]) > res) res = fabs(phi[i]);
            merit += 0.5 * phi[i] * phi[i];
        }
        if (res <= 1e-10) break;

        for (int j = 0; j < n; j++) {
            double base = x[j];
            double step = 1e-7 * (fabs(base) > 1.0 ? fabs(base) : 1.0);
            x[j] = base + step;
            eval_lcp64(n, x, fp);
            x[j] = base;
            double inv_h = 1.0 / step;
            for (int i = 0; i < n; i++) jf[i * n + j] = (fp[i] - f[i]) * inv_h;
        }
        for (int i = 0; i < n; i++) {
            double da, db;
            fb_grad(x[i], f[i], &da, &db);
            for (int j = 0; j < n; j++) h[i * n + j] = db * jf[i * n + j];
            h[i * n + i] += da;
        }
        if (solve_lu(n, h, neg_phi, d) != 0) break;

        double alpha = 1.0;
        for (int bt = 0; bt < 25; bt++) {
            for (int i = 0; i < n; i++) x_try[i] = x[i] + alpha * d[i];
            eval_lcp64(n, x_try, f_try);
            double m_try = 0.0;
            for (int i = 0; i < n; i++) {
                phi_try[i] = fb_val(x_try[i], f_try[i]);
                m_try += 0.5 * phi_try[i] * phi_try[i];
            }
            if (m_try <= merit * (1.0 - 1e-4 * alpha) || m_try < 1e-22) {
                memcpy(x, x_try, sizeof(x));
                break;
            }
            alpha *= 0.5;
        }
    }
    return res;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

int main(int argc, char **argv) {
    int iters = (argc > 1) ? atoi(argv[1]) : 25;
    if (iters < 5) iters = 5;

    int kj_iters = iters * 40;
    if (kj_iters < 200) kj_iters = 200;
    double *kj_us = (double *)malloc((size_t)kj_iters * sizeof(double));
    double kj_res = 0.0;
    for (int k = 0; k < kj_iters; k++) {
        double t0 = now_sec();
        kj_res = solve_kj_once();
        kj_us[k] = (now_sec() - t0) * 1e6;
    }
    qsort(kj_us, (size_t)kj_iters, sizeof(double), cmp_double);

    int lcp_iters = iters;
    if (lcp_iters < 10) lcp_iters = 10;
    double *lcp_ms = (double *)malloc((size_t)lcp_iters * sizeof(double));
    double lcp_res = 0.0;
    for (int k = 0; k < lcp_iters; k++) {
        double t0 = now_sec();
        lcp_res = solve_lcp64_once();
        lcp_ms[k] = (now_sec() - t0) * 1e3;
    }
    qsort(lcp_ms, (size_t)lcp_iters, sizeof(double), cmp_double);

    printf("{\n");
    printf("  \"kojima_josephy_4d_mcp_us\": {\"median\": %.4f, \"min\": %.4f, \"iters\": %d, \"residual_inf\": %.3e},\n",
           kj_us[kj_iters / 2], kj_us[0], kj_iters, kj_res);
    printf("  \"nonlinear_mcp_64d_ms\": {\"median\": %.4f, \"min\": %.4f, \"iters\": %d, \"residual_inf\": %.3e}\n",
           lcp_ms[lcp_iters / 2], lcp_ms[0], lcp_iters, lcp_res);
    printf("}\n");

    free(kj_us);
    free(lcp_ms);
    return 0;
}

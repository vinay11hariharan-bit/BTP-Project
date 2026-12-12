/*
 * calib.c - method C calibration of the v3 EMG chips on the microcontroller (Phase 5d). See calib.h.
 *
 * Every step follows golden_model.py / tb/make_case_v3.py (Fold.calibrated) operation by operation, so
 * the model written to the chips is the evaluated one:
 *   centre()          mu' = rint(mean over the labels present (in label order) of sum(F) / count)
 *   requant()         q = clip((F - mu' + 2^(k-1)) >> k) for k > 0, clip((F - mu') << -k) for k <= 0
 *   class_stats()     the person's counts, sums of q and sum(q q^T): exact integers
 *   blend()           a = (1 - share) / sum(Gn), b = share / sum(n); stats = a G + b person
 *   lda()             mean_c = s_c / n_c; sigma = (sum_c q_c - s_c s_c^T / n_c) / sum n; ridge 1e-6 trace / D;
 *                     W = sigma^-1 mean_c (LU, partial pivoting); b_c = -0.5 mean_c . W_c
 *   quantize_rows()   e_c = ceil(log2(max|W_c| / 127 + 1e-30)); Wq = clip(rint(W / 2^e)); bq = rint(b / 2^e)
 *   calibrate_t_rest  T = ceil(C B N exp(mean(log(R / (C B N) + 1e-12)))) over the Rest windows
 * Sums that numpy forms pairwise (sum of a vector, mean, trace) use numpy's pairwise order. The LU solve
 * and the dot products differ from LAPACK / numpy in the last bits; the result is checked against the
 * Python pipeline (mcu_fw/test_calib.py: the written settings must be identical).
 */
#include "calib.h"

#include <math.h>
#include <string.h>

/* --------------------------------------------------------------- numpy's pairwise sum (float64) */
static double pairwise(const double *a, long n, long stride)
{
    if (n < 8) {
        double r = 0.0;                       /* numpy: res = 0.; res += a[i] (-0. stays as in numpy) */
        for (long i = 0; i < n; i++) r += a[i * stride];
        return r;
    } else if (n <= 128) {
        double r[8];
        long i;
        for (int j = 0; j < 8; j++) r[j] = a[j * stride];
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise(a, n2, stride) + pairwise(a + n2 * stride, n - n2, stride);
    }
}

/* --------------------------------------------------------------- the window store */
size_t cal_window_bytes(int D) { return (size_t)(1 + 3 + 3 * D); }

static void put24(uint8_t *p, uint32_t v) { p[0] = (uint8_t)(v >> 16); p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)v; }
static uint32_t get24(const uint8_t *p) { return ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | p[2]; }

void cal_begin(cal_state *st, const cal_pack *pack, uint8_t *store, size_t cap)
{
    memset(st, 0, sizeof *st);
    st->pack = pack;
    st->store = store;
    st->cap = cap;
}

int cal_add_window(cal_state *st, int label, uint32_t strength, const uint32_t *F)
{
    const cal_pack *p = st->pack;
    if (label < 0) return CAL_OK;                                  /* straddles two prompts: not used */
    if (label >= p->n_labels || strength >= (1u << 24)) return CAL_E_ARGS;
    size_t wb = cal_window_bytes(p->D);
    if ((size_t)(st->n + 1) * wb > st->cap) return CAL_E_STORE_FULL;
    uint8_t *w = st->store + (size_t)st->n * wb;
    w[0] = (uint8_t)label;
    put24(w + 1, strength);
    for (int f = 0; f < p->D; f++) {
        if (F[f] >= (1u << 24)) return CAL_E_ARGS;
        put24(w + 4 + 3 * f, F[f]);
        st->sumF[label][f] += F[f];                                /* pass 1: class sums for mu' */
    }
    st->cnt[label]++;
    st->n++;
    return CAL_OK;
}

/* the chip's requantiser (emg_shift_norm.v, golden requant) */
static int requant(int64_t F, int64_t mu, int k)
{
    int64_t d = F - mu, v;
    if (k > 0) {
        int64_t x = d + ((int64_t)1 << (k - 1));
        v = (x >= 0) ? (x >> k) : -((-x + ((int64_t)1 << k) - 1) >> k);     /* floor division by 2^k */
    } else {
        v = d * ((int64_t)1 << (-k));                              /* |d| < 2^24, -k <= 32: fits */
    }
    return v > 127 ? 127 : (v < -128 ? -128 : (int)v);
}

/* LU with partial pivoting in place (n x n, row-major), then solve for nr right-hand sides stored as
   rows of rhs (each of length n): rhs[r] := A^-1 rhs[r] */
static int lu_solve(double *A, int n, int *piv, double *rhs, int nr, uint64_t *flops)
{
    for (int j = 0; j < n; j++) {
        int p = j;
        double m = fabs(A[j * n + j]);
        for (int i = j + 1; i < n; i++)
            if (fabs(A[i * n + j]) > m) { m = fabs(A[i * n + j]); p = i; }
        piv[j] = p;
        if (m == 0.0) return CAL_E_SINGULAR;
        if (p != j)
            for (int c = 0; c < n; c++) { double t = A[j * n + c]; A[j * n + c] = A[p * n + c]; A[p * n + c] = t; }
        double inv = 1.0 / A[j * n + j];
        for (int i = j + 1; i < n; i++) {
            double l = A[i * n + j] * inv;
            A[i * n + j] = l;
            for (int c = j + 1; c < n; c++) A[i * n + c] -= l * A[j * n + c];
        }
        *flops += 1 + (uint64_t)(n - j - 1) * (1 + 2 * (uint64_t)(n - j - 1));
    }
    for (int r = 0; r < nr; r++) {
        double *b = rhs + r * n;
        for (int j = 0; j < n; j++)
            if (piv[j] != j) { double t = b[j]; b[j] = b[piv[j]]; b[piv[j]] = t; }
        for (int i = 1; i < n; i++) {                              /* L y = b (unit diagonal) */
            double s = b[i];
            for (int c = 0; c < i; c++) s -= A[i * n + c] * b[c];
            b[i] = s;
        }
        for (int i = n - 1; i >= 0; i--) {                         /* U x = y */
            double s = b[i];
            for (int c = i + 1; c < n; c++) s -= A[i * n + c] * b[c];
            b[i] = s / A[i * n + i];
        }
        *flops += 2 * (uint64_t)n * n;
    }
    return CAL_OK;
}

int cal_finish(cal_state *st, cal_model *m)
{
    const cal_pack *p = st->pack;
    const int D = p->D, L = p->n_labels;
    memset(m, 0, sizeof *m);
    m->D = D;
    m->n_windows = st->n;
    if (D <= 0 || D > CAL_DMAX || L > CAL_LMAX) return m->err = CAL_E_ARGS;

    /* 1. mu': the mean over the labels present of the class means of F */
    int present = 0;
    for (int c = 0; c < L; c++) present += st->cnt[c] > 0;
    if (present == 0) return m->err = CAL_E_NO_CLASS;
    for (int f = 0; f < D; f++) {
        double acc = 0.0;
        int first = 1;
        for (int c = 0; c < L; c++) {
            if (!st->cnt[c]) continue;
            double mean = (double)st->sumF[c][f] / (double)st->cnt[c];
            acc = first ? mean : acc + mean;
            first = 0;
        }
        double mu = rint(acc / present);
        if (mu < 0 || mu >= 16777216.0) return m->err = CAL_E_RANGE;
        m->mu[f] = (int32_t)mu;
        m->k[f] = p->k[f];
    }

    /* 2. pass 2 over the stored windows: the person's statistics of q (exact integers) */
    memset(st->s, 0, sizeof st->s);
    memset(st->Qi, 0, sizeof(int32_t) * (size_t)D * (D + 1) / 2);
    size_t wb = cal_window_bytes(D);
    int q[CAL_DMAX];
    int64_t rsum_n = 0;
    for (int w = 0; w < st->n; w++) {
        const uint8_t *r = st->store + (size_t)w * wb;
        int lab = r[0];
        for (int f = 0; f < D; f++) {
            q[f] = requant(get24(r + 4 + 3 * f), m->mu[f], m->k[f]);
            st->s[lab][f] += q[f];
        }
        int32_t *row = st->Qi;
        for (int i = 0; i < D; i++) {                              /* row i holds j = i .. D-1 */
            if (q[i])
                for (int j = i; j < D; j++) row[j - i] += q[i] * q[j];
            row += D - i;
        }
        st->imacs += (uint64_t)D * (D + 1) / 2;
        if (lab == p->rest_label) rsum_n++;
    }
    m->n_rest = (int)rsum_n;
    double *Q = st->work;

    /* 3. blend with the general statistics */
    double cn[CAL_LMAX];
    for (int c = 0; c < L; c++) cn[c] = (double)st->cnt[c];
    double a = (1.0 - p->share) / pairwise(p->Gn, L, 1);
    double b = p->share / pairwise(cn, L, 1);
    double n[CAL_LMAX];
    int cls[CAL_LMAX], K = 0;
    for (int c = 0; c < L; c++) {
        n[c] = a * p->Gn[c] + b * cn[c];
        if (n[c] > 0) cls[K++] = c;
    }
    if (K == 0 || K > CAL_KMAX) return m->err = CAL_E_NO_CLASS;
    m->K = K;
    double *mean = st->mean;                                       /* K rows of D: s_c / n_c */
    for (int r = 0; r < K; r++) {
        int c = cls[r];
        for (int f = 0; f < D; f++) mean[r * D + f] = (a * p->Gs[c][f] + b * (double)st->s[c][f]) / n[c];
    }

    /* 4. sigma = (sum_c q_c - s_c s_c^T / n_c) / sum(n), into the work matrix; ridge */
    double ncls[CAL_LMAX];
    for (int r = 0; r < K; r++) ncls[r] = n[cls[r]];
    double nsum = pairwise(ncls, K, 1);
    double *sp = st->rhs;                                          /* the blended sums s_c, K rows */
    for (int r = 0; r < K; r++)
        for (int f = 0; f < D; f++) sp[r * D + f] = a * p->Gs[cls[r]][f] + b * (double)st->s[cls[r]][f];
    const int32_t *qrow = st->Qi;
    for (int i = 0; i < D; i++) {
        for (int j = i; j < D; j++) {
            double qs = (double)qrow[j - i];                       /* exact */
            for (int t = 0; t < 2; t++) {                          /* (i, j) and (j, i): the same value */
                int ii = t ? j : i, jj = t ? i : j;
                double acc = a * p->GQ[ii * D + jj] + b * qs;
                for (int r = 0; r < K; r++) acc -= sp[r * D + ii] * sp[r * D + jj] / n[cls[r]];
                Q[ii * D + jj] = acc / nsum;
                if (i == j) break;
            }
        }
        qrow += D - i;
    }
    st->flops += (uint64_t)D * D * (4 + 3 * (uint64_t)K) + 3 * (uint64_t)K * D;
    memcpy(st->rhs, mean, sizeof(double) * K * D);                 /* solved in place into the LDA rows */
    double tr = pairwise(Q, D, D + 1);
    double ridge = 1e-6 * tr / D;
    for (int i = 0; i < D; i++) Q[i * D + i] += ridge;

    /* 5. W = sigma^-1 mean (each row), b_c = -0.5 mean_c . W_c */
    const double *mu_c = mean;
    int e = lu_solve(Q, D, st->piv, st->rhs, K, &st->flops);
    if (e) return m->err = e;
    double *W = st->rhs;
    for (int r = 0; r < K; r++) {
        double dot = 0.0;
        for (int f = 0; f < D; f++) dot += mu_c[r * D + f] * W[r * D + f];
        double bias = -0.5 * dot;

        /* 6. quantize_rows: INT8 row, power-of-2 scale */
        double mx = 0.0;
        for (int f = 0; f < D; f++) if (fabs(W[r * D + f]) > mx) mx = fabs(W[r * D + f]);
        int ex = (int)ceil(log2(mx / 127.0 + 1e-30));
        for (int f = 0; f < D; f++) {
            double v = rint(ldexp(W[r * D + f], -ex));
            m->Wq[r][f] = (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
        }
        double bq = rint(bias / ldexp(1.0, ex));
        if (bq < -2147483648.0 || bq > 2147483647.0) return m->err = CAL_E_RANGE;
        m->bq[r] = (int64_t)bq;
        m->e[r] = ex;
        m->cls[r] = cls[r];
        m->group_of_row[r] = p->group_of[cls[r]];
    }
    st->flops += (uint64_t)K * D * 5;

    /* 7. the chip's row table */
    int emin = m->e[0];
    for (int r = 1; r < K; r++) if (m->e[r] < emin) emin = m->e[r];
    m->rest_row = 15;
    for (int r = 0; r < K; r++) {
        m->sh[r] = m->e[r] - emin;
        if (m->sh[r] > 15) return m->err = CAL_E_RANGE;
        if (m->cls[r] == p->rest_label) m->rest_row = r;
    }
    m->rest_group = p->rest_group;

    /* 8. T_REST, the team's rule over the Rest windows */
    m->gate = p->t_rest_rule == 1;
    m->t_rest = 0;
    if (m->gate) {
        if (m->n_rest == 0) return m->err = CAL_E_NO_CLASS;
        double cw = (double)(p->n_electrodes * p->window_samples);
        /* numpy: mean(log(R / cw + 1e-12)) = pairwise sum / n; the whole vector is needed for the
           pairwise order: it goes into the work matrix, free again after the solve */
        if (m->n_rest > D * D) return m->err = CAL_E_RANGE;
        double *v = Q, total;
        int i = 0;
        for (int w = 0; w < st->n; w++) {
            const uint8_t *r = st->store + (size_t)w * wb;
            if (r[0] != p->rest_label) continue;
            v[i++] = log((double)get24(r + 1) / cw + 1e-12);
        }
        total = pairwise(v, m->n_rest, 1);
        double thr = total / m->n_rest;
        double t = ceil(cw * exp(thr));
        m->t_rest = (uint32_t)t;
    }
    return m->err = CAL_OK;
}

/* the settings of chip j: normalisation words (address f: k[7:0] << 24 | mu'), then
   golden_model.board_writes: K, the row table, Rest, gate, M, T_REST, the weights, the biases */
int cal_board_writes(const cal_model *m, const int *split, int nb, int j, int confirm_m,
                     uint16_t *addr, uint32_t *value, int max)
{
    int f0 = 0, n = 0;
    if (j < 0 || j >= nb) return -1;
    for (int b = 0; b < j; b++) f0 += 5 * split[b];
    int Dj = 5 * split[j];
#define PUT(a, v) do { if (n >= max) return -1; addr[n] = (uint16_t)(a); value[n] = (uint32_t)(v); n++; } while (0)
    for (int f = 0; f < Dj; f++)
        PUT(f, ((uint32_t)(m->k[f0 + f] & 0x3F) << 24) | (uint32_t)m->mu[f0 + f]);
    PUT(0x7E0, m->K);
    for (int r = 0; r < m->K; r++) PUT(0x410 + r, (m->group_of_row[r] << 4) | m->sh[r]);
    PUT(0x7E1, (m->rest_group << 4) | m->rest_row);
    PUT(0x7E2, m->gate);
    PUT(0x7E3, confirm_m);
    PUT(0x7F8, m->t_rest);
    for (int r = 0; r < m->K; r++)
        for (int f = 0; f < Dj; f++) PUT(0x100 + r * Dj + f, (uint8_t)m->Wq[r][f0 + f]);
    for (int r = 0; r < m->K; r++) PUT(0x400 + r, j == 0 ? (uint32_t)(int32_t)m->bq[r] : 0u);
#undef PUT
    return n;
}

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
 *   product_calibration (D22, pack.n_groups > 0): make_case_v3.product_calibration, see product()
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

/* the q of stored window w; its label and strength */
static void window_q(const cal_state *st, const cal_model *m, int w, int *q, int *lab, uint32_t *R)
{
    const uint8_t *r = st->store + (size_t)w * cal_window_bytes(m->D);
    *lab = r[0];
    *R = get24(r + 1);
    for (int f = 0; f < m->D; f++) q[f] = requant(get24(r + 4 + 3 * f), m->mu[f], m->k[f]);
}

/* the person's statistics of q over the windows whose label is in keep (bit per label): sums and
   sum(q q^T) (exact integers, golden class_stats then restrict) */
static void person_stats(cal_state *st, const cal_model *m, uint32_t keep)
{
    const int D = m->D;
    memset(st->s, 0, sizeof st->s);
    memset(st->Qi, 0, sizeof(int32_t) * (size_t)D * (D + 1) / 2);
    int q[CAL_DMAX], lab;
    uint32_t R;
    for (int w = 0; w < st->n; w++) {
        window_q(st, m, w, q, &lab, &R);
        if (!((keep >> lab) & 1u)) continue;
        for (int f = 0; f < D; f++) st->s[lab][f] += q[f];
        int32_t *row = st->Qi;
        for (int i = 0; i < D; i++) {                              /* row i holds j = i .. D-1 */
            if (q[i])
                for (int j = i; j < D; j++) row[j - i] += q[i] * q[j];
            row += D - i;
        }
        st->imacs += (uint64_t)D * (D + 1) / 2;
    }
}

/* method C on the classes in keep (bit per label) and the general second moments of the groups in gkeep:
   blend, LDA. The float rows go to st->rhs (K x D), the biases to st->bf, row -> label to st->cls. */
static int lda_solve(cal_state *st, int D, uint32_t keep, uint32_t gkeep, int *K_out)
{
    const cal_pack *p = st->pack;
    const int L = p->n_labels;
    double *Q = st->work;
    double cn[CAL_LMAX], gn[CAL_LMAX];
    for (int c = 0; c < L; c++) {
        int in = (keep >> c) & 1u;
        cn[c] = in ? (double)st->cnt[c] : 0.0;                     /* golden restrict(): the others emptied */
        gn[c] = in ? p->Gn[c] : 0.0;
    }
    double a = (1.0 - p->share) / pairwise(gn, L, 1);
    double b = p->share / pairwise(cn, L, 1);
    double n[CAL_LMAX];
    int *cls = st->cls, K = 0;
    for (int c = 0; c < L; c++) {
        n[c] = a * gn[c] + b * cn[c];
        if (n[c] > 0) {
            if (K == CAL_KMAX) return CAL_E_NO_CLASS;
            cls[K++] = c;
        }
    }
    if (K == 0) return CAL_E_NO_CLASS;
    *K_out = K;
    double *mean = st->mean;                                       /* K rows of D: s_c / n_c */
    for (int r = 0; r < K; r++) {
        int c = cls[r];
        for (int f = 0; f < D; f++) mean[r * D + f] = (a * p->Gs[c][f] + b * (double)st->s[c][f]) / n[c];
    }

    /* sigma = (sum_c q_c - s_c s_c^T / n_c) / sum(n), into the work matrix; ridge */
    double ncls[CAL_LMAX] = {0};
    for (int r = 0; r < K; r++) ncls[r] = n[cls[r]];
    double nsum = pairwise(ncls, K, 1);
    double *sp = st->rhs;                                          /* the blended sums s_c, K rows */
    for (int r = 0; r < K; r++)
        for (int f = 0; f < D; f++) sp[r * D + f] = a * p->Gs[cls[r]][f] + b * (double)st->s[cls[r]][f];
    const int32_t *qrow = st->Qi;
    int t0 = 0;                                                    /* index of (i, i) in the triangles */
    for (int i = 0; i < D; i++) {
        for (int j = i; j < D; j++) {
            double gq = 0.0;                                       /* exact: sums of integers */
            for (int g = 0; g < CAL_GMAX; g++)
                if ((gkeep >> g) & 1u) gq += p->GQ[g][t0 + j - i];
            double qs = (double)qrow[j - i];                       /* exact */
            for (int t = 0; t < 2; t++) {                          /* (i, j) and (j, i): the same value */
                int ii = t ? j : i, jj = t ? i : j;
                double acc = a * gq + b * qs;
                for (int r = 0; r < K; r++) acc -= sp[r * D + ii] * sp[r * D + jj] / n[cls[r]];
                Q[ii * D + jj] = acc / nsum;
                if (i == j) break;
            }
        }
        qrow += D - i;
        t0 += D - i;
    }
    st->flops += (uint64_t)D * D * (4 + 3 * (uint64_t)K) + 3 * (uint64_t)K * D;
    memcpy(st->rhs, mean, sizeof(double) * K * D);                 /* solved in place into the LDA rows */
    double tr = pairwise(Q, D, D + 1);
    double ridge = 1e-6 * tr / D;
    for (int i = 0; i < D; i++) Q[i * D + i] += ridge;

    /* W = sigma^-1 mean (each row), b_c = -0.5 mean_c . W_c */
    int e = lu_solve(Q, D, st->piv, st->rhs, K, &st->flops);
    if (e) return e;
    for (int r = 0; r < K; r++) {
        double dot = 0.0;
        for (int f = 0; f < D; f++) dot += mean[r * D + f] * st->rhs[r * D + f];
        st->bf[r] = -0.5 * dot;
    }
    st->flops += (uint64_t)K * D * 2;
    return CAL_OK;
}

/* the chip's row table from the exponents: shifts, group of each row, the Rest row */
static int row_table(const cal_pack *p, cal_model *m)
{
    int emin = m->e[0];
    for (int r = 1; r < m->K; r++) if (m->e[r] < emin) emin = m->e[r];
    m->rest_row = 15;
    for (int r = 0; r < m->K; r++) {
        m->sh[r] = m->e[r] - emin;
        if (m->sh[r] > 15) return CAL_E_RANGE;
        m->group_of_row[r] = p->group_of[m->cls[r]];
        if (m->cls[r] == p->rest_label) m->rest_row = r;
    }
    m->rest_group = p->rest_group;
    return CAL_OK;
}

/* golden quantize_rows (Phase 5d): e_c = ceil(log2(max|W_c| / 127 + 1e-30)) */
static int quantize_rows(cal_state *st, cal_model *m, int K)
{
    const int D = m->D;
    const double *W = st->rhs;
    m->K = K;
    for (int r = 0; r < K; r++) {
        double mx = 0.0;
        for (int f = 0; f < D; f++) if (fabs(W[r * D + f]) > mx) mx = fabs(W[r * D + f]);
        int ex = (int)ceil(log2(mx / 127.0 + 1e-30));
        for (int f = 0; f < D; f++) {
            double v = rint(ldexp(W[r * D + f], -ex));
            m->Wq[r][f] = (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
        }
        double bq = rint(st->bf[r] / ldexp(1.0, ex));
        if (bq < -2147483648.0 || bq > 2147483647.0) return CAL_E_RANGE;
        m->bq[r] = (int64_t)bq;
        m->e[r] = ex;
        m->cls[r] = st->cls[r];
    }
    st->flops += (uint64_t)K * D * 3;
    return row_table(st->pack, m);
}

/* D22, make_case_v3.quant_rows_bits(model, 8, shift): the same shift w0 (per feature), b0 taken from every
   row, then INT8 rows with a power-of-2 scale each (a row that becomes all zero: the smallest exponent of
   the others). Returns 1 when it fits the chip (per-row shifts 0..15, 32-bit biases). */
static int quant_option(cal_state *st, int D, int K, int opt)
{
    const double *W = st->rhs, *b = st->bf;
    double *w0 = st->w0, b0 = 0.0;
    int8_t (*Wq)[CAL_DMAX] = st->Wo[opt];
    int64_t *bq = st->bo[opt];
    int *e = st->eo[opt];
    for (int f = 0; f < D; f++) w0[f] = 0.0;
    if (opt == 1) {                                                /* midrange */
        double bmax = b[0], bmin = b[0];
        for (int r = 1; r < K; r++) { if (b[r] > bmax) bmax = b[r]; if (b[r] < bmin) bmin = b[r]; }
        b0 = (bmax + bmin) / 2;
        for (int f = 0; f < D; f++) {
            double hi = W[f], lo = W[f];
            for (int r = 1; r < K; r++) {
                if (W[r * D + f] > hi) hi = W[r * D + f];
                if (W[r * D + f] < lo) lo = W[r * D + f];
            }
            w0[f] = (hi + lo) / 2;
        }
    } else if (opt == 2) {                                         /* mean */
        b0 = pairwise(b, K, 1) / K;
        for (int f = 0; f < D; f++) {
            double acc = W[f];
            for (int r = 1; r < K; r++) acc += W[r * D + f];
            w0[f] = acc / K;
        }
    } else if (opt == 3) {                                         /* the Rest row */
        int rr = -1;
        for (int r = 0; r < K; r++) if (st->cls[r] == st->pack->rest_label) rr = r;
        if (rr < 0) return 0;
        b0 = b[rr];
        for (int f = 0; f < D; f++) w0[f] = W[rr * D + f];
    }
    int emin = 0, have = 0;
    for (int r = 0; r < K; r++) {
        double mx = 0.0;
        for (int f = 0; f < D; f++) { double v = fabs(W[r * D + f] - w0[f]); if (v > mx) mx = v; }
        if (mx > 0) {
            e[r] = (int)ceil(log2(mx / 127.0));
            if (!have || e[r] < emin) emin = e[r];
            have = 1;
        } else {
            e[r] = INT32_MIN;                                      /* all zero: set below */
        }
    }
    if (!have) return 0;
    int emax = emin;
    for (int r = 0; r < K; r++) {
        if (e[r] == INT32_MIN) e[r] = emin;
        if (e[r] > emax) emax = e[r];
        for (int f = 0; f < D; f++) {
            double v = rint(ldexp(W[r * D + f] - w0[f], -e[r]));
            Wq[r][f] = (int8_t)(v > 127 ? 127 : (v < -128 ? -128 : v));
        }
        double v = rint(ldexp(b[r] - b0, -e[r]));
        if (v < -2147483648.0 || v > 2147483647.0) return 0;
        bq[r] = (int64_t)v;
    }
    st->flops += (uint64_t)K * D * 4;
    return emax - emin <= 15;
}

/* the chip's row for q (golden processor_predict): argmax of (Wq . q + bq) << (e - min e), first on ties */
static int chip_row(const int8_t (*Wq)[CAL_DMAX], const int64_t *bq, const int *e, int K, int D, const int *q)
{
    int emin = e[0], best = 0;
    for (int r = 1; r < K; r++) if (e[r] < emin) emin = e[r];
    int64_t bs = 0;
    for (int r = 0; r < K; r++) {
        int64_t acc = bq[r];
        for (int f = 0; f < D; f++) acc += (int64_t)Wq[r][f] * q[f];
        acc *= (int64_t)1 << (e[r] - emin);
        if (r == 0 || acc > bs) { bs = acc; best = r; }
    }
    return best;
}

/* the k-th smallest strength (0-based) of the gesture windows (label != Rest): bisection over 24 bits */
static uint32_t kth_strength(const cal_state *st, int D, long k)
{
    uint32_t lo = 0, hi = (1u << 24) - 1;
    size_t wb = cal_window_bytes(D);
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        long c = 0;
        for (int w = 0; w < st->n; w++) {
            const uint8_t *r = st->store + (size_t)w * wb;
            if (r[0] != st->pack->rest_label && get24(r + 1) <= mid) c++;
        }
        if (c >= k + 1) hi = mid; else lo = mid + 1;
    }
    return lo;
}

/* D22: steps 2-5 of make_case_v3.product_calibration, after the full model is in m */
static int product(cal_state *st, cal_model *m)
{
    const cal_pack *p = st->pack;
    const int D = m->D, L = p->n_labels;
    int q[CAL_DMAX], lab;
    uint32_t R;

    /* 2. the full model on the calibration windows (gate at T_REST): each group's recall */
    long hit[CAL_GMAX] = {0}, tot[CAL_GMAX] = {0};
    for (int w = 0; w < st->n; w++) {
        window_q(st, m, w, q, &lab, &R);
        int g = p->group_of[lab];
        int pg = (m->gate && R < m->t_rest) ? p->rest_group
                 : m->group_of_row[chip_row((const int8_t (*)[CAL_DMAX])m->Wq, m->bq, m->e, m->K, D, q)];
        tot[g]++;
        hit[g] += pg == g;
    }
    st->imacs += (uint64_t)st->n * m->K * D;

    /* 3. the groups: the fixed ones, then the others by recall (highest first, ties: group order) */
    int cand[CAL_GMAX], nc = 0;
    uint32_t used = 0;
    for (int c = 0; c < L; c++) used |= 1u << p->group_of[c];
    for (int g = 0; g < CAL_GMAX; g++)
        if (((used >> g) & 1u) && g != p->rest_group && !((p->fixed_groups >> g) & 1u)) {
            int i = nc++;                                          /* insertion, stable */
            while (i > 0) {
                int o = cand[i - 1];
                long hn = tot[g] ? hit[g] : 0, tn = tot[g] ? tot[g] : 1;
                long ho = tot[o] ? hit[o] : 0, to = tot[o] ? tot[o] : 1;
                if (hn * to <= ho * tn) break;                     /* recall(g) > recall(o): g goes first */
                cand[i] = o;
                i--;
            }
            cand[i] = g;
        }
    uint32_t keep_g = p->fixed_groups | (1u << p->rest_group);
    int nfix = 0;
    for (int g = 0; g < CAL_GMAX; g++) nfix += (p->fixed_groups >> g) & 1u;
    for (int i = 0; i < nc && i < p->n_groups - nfix; i++) keep_g |= 1u << cand[i];
    uint32_t keep = 0;
    for (int c = 0; c < L; c++) if ((keep_g >> p->group_of[c]) & 1u) keep |= 1u << c;

    /* 4. method C on those classes; the weight shift whose chip rows agree most with the float model */
    person_stats(st, m, keep);
    int K, e = lda_solve(st, D, keep, keep_g, &K);
    if (e) return e;
    for (int o = 0; o < CAL_NOPT; o++) st->ok[o] = quant_option(st, D, K, o);
    long agree[CAL_NOPT] = {0};
    for (int w = 0; w < st->n; w++) {
        window_q(st, m, w, q, &lab, &R);
        int fr = 0;
        double fb = 0.0;
        for (int r = 0; r < K; r++) {                              /* the float model (golden predict_float) */
            double z = 0.0;
            for (int f = 0; f < D; f++) z += (double)q[f] * st->rhs[r * D + f];
            z += st->bf[r];
            if (r == 0 || z > fb) { fb = z; fr = r; }
        }
        for (int o = 0; o < CAL_NOPT; o++)
            if (st->ok[o])
                agree[o] += chip_row((const int8_t (*)[CAL_DMAX])st->Wo[o], st->bo[o], st->eo[o], K, D, q) == fr;
    }
    st->flops += (uint64_t)st->n * K * D * 2;
    st->imacs += (uint64_t)st->n * K * D * CAL_NOPT;
    int best = -1;
    for (int o = 0; o < CAL_NOPT; o++)
        if (st->ok[o] && (best < 0 || agree[o] > agree[best])) best = o;
    if (best < 0) return CAL_E_RANGE;
    m->K = K;
    for (int r = 0; r < K; r++) {
        memcpy(m->Wq[r], st->Wo[best][r], (size_t)D);
        m->bq[r] = st->bo[best][r];
        m->e[r] = st->eo[best][r];
        m->cls[r] = st->cls[r];
    }
    e = row_table(p, m);
    if (e) return e;
    if (m->rest_row == 15) return CAL_E_NO_CLASS;
    m->groups = keep_g;
    m->wshift = best;
    m->agree = (int)agree[best];

    /* 5. T_REST x 1.5 (rounded up); the hand command word */
    m->t_full = m->t_rest;
    m->t_rest = m->t_full + (m->t_full + 1) / 2;
    long ng = st->n - m->n_rest;
    if (ng > 0)
        m->r2 = (ng & 1) ? 2 * kth_strength(st, D, ng / 2)
                         : kth_strength(st, D, ng / 2 - 1) + kth_strength(st, D, ng / 2);
    else
        m->r2 = 2;                                                 /* golden: Rref 1.0 */
    /* golden speed_shift: round(log2(Rref / 2 / 255)) in 0..31, Rref = r2 / 2: the n with
       2^(2n-1) < (r2 / 1020)^2 < 2^(2n+1) (never equal: r2 / 1020 is not 2^(n+1/2)) */
    int sh = 0;
    uint64_t r2sq = (uint64_t)m->r2 * m->r2;
    while (sh < 31 && r2sq >= (uint64_t)1020 * 1020 << (2 * sh + 1)) sh++;
    m->spd_sh = sh;
    if (p->cmd_start < 0 || p->cmd_start > 15 || p->cmd_switch < 0 || p->cmd_switch > 15 ||
        p->spd_step < 0 || p->spd_step > 255) return CAL_E_ARGS;
    m->cmd = ((uint32_t)p->spd_step << 13) | ((uint32_t)sh << 8) | ((uint32_t)p->cmd_switch << 4) | (uint32_t)p->cmd_start;
    m->cmd_on = 1;
    return CAL_OK;
}

int cal_finish(cal_state *st, cal_model *m)
{
    const cal_pack *p = st->pack;
    const int D = p->D, L = p->n_labels;
    memset(m, 0, sizeof *m);
    m->D = D;
    m->n_windows = st->n;
    if (D <= 0 || D > CAL_DMAX || L > CAL_LMAX || L > 32 || p->rest_group < 0 || p->rest_group >= CAL_GMAX)
        return m->err = CAL_E_ARGS;
    for (int c = 0; c < L; c++)
        if (p->group_of[c] < 0 || p->group_of[c] >= CAL_GMAX) return m->err = CAL_E_ARGS;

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
    m->n_rest = (int)(p->rest_label >= 0 && p->rest_label < L ? st->cnt[p->rest_label] : 0);

    /* 2. the person's statistics of q, method C with every class, INT8 rows */
    uint32_t all = (L == 32) ? 0xFFFFFFFFu : ((1u << L) - 1);
    person_stats(st, m, all);
    int K, e = lda_solve(st, D, all, (1u << CAL_GMAX) - 1, &K);
    if (e) return m->err = e;
    e = quantize_rows(st, m, K);
    if (e) return m->err = e;

    /* 3. T_REST, the team's rule over the Rest windows */
    m->gate = p->t_rest_rule == 1;
    m->t_rest = 0;
    if (m->gate) {
        if (m->n_rest == 0) return m->err = CAL_E_NO_CLASS;
        double cw = (double)(p->n_electrodes * p->window_samples);
        /* numpy: mean(log(R / cw + 1e-12)) = pairwise sum / n; the whole vector is needed for the
           pairwise order: it goes into the work matrix, free again after the solve */
        if (m->n_rest > D * D) return m->err = CAL_E_RANGE;
        double *v = st->work, total;
        size_t wb = cal_window_bytes(D);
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

    /* 4. D22: the user's groups, their model, gate x 1.5, the hand command */
    if (p->n_groups > 0) {
        e = product(st, m);
        if (e) return m->err = e;
    }
    return m->err = CAL_OK;
}

/* the settings of chip j: normalisation words (address f: k[7:0] << 24 | mu'), then
   golden_model.board_writes: K, the row table, Rest, gate, M, T_REST, the hand command word (D22),
   the weights, the biases */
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
    if (m->cmd_on) PUT(0x7E4, m->cmd);
    for (int r = 0; r < m->K; r++)
        for (int f = 0; f < Dj; f++) PUT(0x100 + r * Dj + f, (uint8_t)m->Wq[r][f0 + f]);
    for (int r = 0; r < m->K; r++) PUT(0x400 + r, j == 0 ? (uint32_t)(int32_t)m->bq[r] : 0u);
#undef PUT
    return n;
}

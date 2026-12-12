/*
 * calib.h - calibration of the v3 EMG chips on the microcontroller (Phase 5d, DESIGN.md D18, D19).
 *
 * The chips classify on their own; the microcontroller (reference: Ambiq Apollo3 Blue, Cortex-M4F) only
 * calibrates. A calibration session:
 *
 *   1. the chips run with any model; the user follows prompts (Rest and each gesture);
 *   2. every 50 ms the MCU reads each chip's RAW FRAME (SPI command 0x04: the window sums F before the
 *      8-bit scaling, and the strength sum), joins the chips (board 0's features first) and calls
 *      cal_add_window() with the prompt's label (-1 for a window that straddles two prompts: skipped);
 *   3. cal_finish() computes method C exactly as the team's evaluated pipeline (golden_model.py):
 *        mu'  = round(mean over the classes of the class means of F)          (the person's centre)
 *        q    = clip(round((F - mu') / 2^k))                                  (the chip's rule, golden requant)
 *        the person's class statistics of q, blended with the general ones (share), LDA, INT8 rows with a
 *        power-of-2 scale each (quantize_rows), T_REST by the team's rule (calibrate_t_rest);
 *   4. cal_board_writes() lists every setting of chip j as (address, value): the normalisation words,
 *      then the classifier (golden_model.board_writes order); the MCU stops the chips, sends them over
 *      SPI command 0x02 and arms the chips again (the head last).
 *
 * Portable C99, no dynamic memory, double precision (Cortex-M4F: single-precision FPU, doubles in
 * software; calibration is a one-off of about a second). The caller owns every buffer:
 *   cal_pack     the general model, made offline from many people (flash): cal_pack_size() bytes
 *   cal_state    the session: counters + the window store (RAM, or flash on a small MCU)
 */
#ifndef CALIB_H
#define CALIB_H

#include <stddef.h>
#include <stdint.h>

#ifndef CAL_DMAX
#define CAL_DMAX     120          /* 5 features x 24 electrodes (3 chips of 8); -DCAL_DMAX=40 for 8 electrodes */
#endif
#define CAL_LMAX     13           /* label space: 12 gestures + Rest (golden_model.LABELS) */
#define CAL_KMAX     13           /* class rows a chip holds */
#define CAL_NONE     (-1)

typedef struct {
    int     D;                        /* features = 5 x electrodes */
    int     n_labels;                 /* label space size (13) */
    int8_t  k[CAL_DMAX];              /* the shift of each feature (general, made offline) */
    double  Gn[CAL_LMAX];             /* general class statistics, by label: counts */
    double  Gs[CAL_LMAX][CAL_DMAX];   /*   sums of q */
    double  GQ[CAL_DMAX * CAL_DMAX];  /*   sum over the classes of sum(q q^T), row-major D x D */
    double  share;                    /* weight of the person's statistics (0.8 NinaPro, 0.9 FORS-EMG) */
    int8_t  group_of[CAL_LMAX];       /* label -> group (0..5, Rest group 6) */
    int     rest_label;               /* label of Rest (golden REST), or CAL_NONE */
    int     rest_group;
    int     t_rest_rule;              /* 0: gate off (T_REST 0), 1: the team's rule (calibrate_t_rest) */
    int     n_electrodes;             /* C of calibrate_t_rest (all chips) */
    int     window_samples;           /* B x N = 150 */
} cal_pack;

typedef struct {                      /* the result of cal_finish() */
    int      D, K;                    /* features, class rows */
    int32_t  mu[CAL_DMAX];            /* mu' per feature (24 bits) */
    int8_t   k[CAL_DMAX];
    int      cls[CAL_KMAX];           /* row -> label */
    int8_t   Wq[CAL_KMAX][CAL_DMAX];  /* INT8 rows */
    int64_t  bq[CAL_KMAX];            /* biases (checked to fit 32 bits) */
    int      e[CAL_KMAX];             /* power-of-2 exponent of each row */
    int      sh[CAL_KMAX];            /* e - min(e), 0..15 */
    int      group_of_row[CAL_KMAX];
    int      rest_row;                /* 15 = no Rest row */
    int      rest_group;
    int      gate;                    /* strength gate on */
    uint32_t t_rest;
    int      n_windows, n_rest;       /* windows used, of which Rest */
    int      err;                     /* 0 = good; see CAL_E_* */
} cal_model;

enum { CAL_OK = 0, CAL_E_STORE_FULL = 1, CAL_E_NO_CLASS = 2, CAL_E_SINGULAR = 3, CAL_E_RANGE = 4, CAL_E_ARGS = 5 };

typedef struct {
    const cal_pack *pack;
    uint8_t  *store;                  /* window store: (1 label + 3 strength + 3 x D sums) bytes each */
    size_t    cap;                    /* store size in bytes */
    int       n;                      /* windows stored */
    int64_t   cnt[CAL_LMAX];          /* pass 1: windows per label */
    int64_t   sumF[CAL_LMAX][CAL_DMAX];  /*        sums of F per label (for mu') */
    double    work[CAL_DMAX * CAL_DMAX]; /* sigma, then its LU factors, then the log terms of T_REST */
    double    rhs[CAL_KMAX * CAL_DMAX];  /*         the class means, then the LDA rows */
    double    mean[CAL_KMAX * CAL_DMAX]; /*         the class means (kept for the biases) */
    int64_t   s[CAL_LMAX][CAL_DMAX];     /*         the person's sums of q */
    int32_t   Qi[CAL_DMAX * (CAL_DMAX + 1) / 2];  /* the person's sum(q q^T), upper triangle, integers */
    int       piv[CAL_DMAX];
    uint64_t  flops;                     /* double-precision operations done (for the time budget) */
    uint64_t  imacs;                     /* integer multiply-adds done */
} cal_state;

size_t cal_window_bytes(int D);                                    /* bytes per stored window */
void   cal_begin(cal_state *st, const cal_pack *pack, uint8_t *store, size_t cap);
int    cal_add_window(cal_state *st, int label, uint32_t strength, const uint32_t *F);   /* 0 or CAL_E_* */
int    cal_finish(cal_state *st, cal_model *out);                  /* 0 or CAL_E_* */
/* Settings of chip j (electrodes split[0..nb-1], board 0 = head) as address/value pairs; returns the count. */
int    cal_board_writes(const cal_model *m, const int *split, int nb, int j, int confirm_m,
                        uint16_t *addr, uint32_t *value, int max);

#endif

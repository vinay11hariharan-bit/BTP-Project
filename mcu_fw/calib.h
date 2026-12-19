/*
 * calib.h - calibration of the v3 EMG chips on the microcontroller (Phase 5d, DESIGN.md D18, D19, D22).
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
 *   4. with pack.n_groups > 0 (D22, the product calibration: make_case_v3.product_calibration) cal_finish()
 *      goes on: the full model's recall of each other group on the calibration windows (gate at T_REST),
 *      the groups kept (pack.fixed_groups + the best others, n_groups in all), method C again with only
 *      their classes and Rest, the rows quantized with the weight shift (none, midrange, mean, Rest row)
 *      whose chip decisions agree most often with the float model on the calibration windows,
 *      T_REST x 1.5, and the hand command word 0x7E4 (start, switch, speed shift from the median calibration
 *      gesture strength, speed step);
 *   5. cal_board_writes() lists every setting of chip j as (address, value): the normalisation words,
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
#define CAL_GMAX     7            /* groups: G1-G6 and Rest (golden_model.GROUPS) */
#define CAL_TRI      (CAL_DMAX * (CAL_DMAX + 1) / 2)   /* an upper triangle of a D x D matrix */
#define CAL_NOPT     4            /* weight shifts tried (D22): none, midrange, mean, the Rest row */
#define CAL_NONE     (-1)

typedef struct {
    int     D;                        /* features = 5 x electrodes */
    int     n_labels;                 /* label space size (13) */
    int8_t  k[CAL_DMAX];              /* the shift of each feature (general, made offline) */
    double  Gn[CAL_LMAX];             /* general class statistics, by label: counts */
    double  Gs[CAL_LMAX][CAL_DMAX];   /*   sums of q */
    double  GQ[CAL_GMAX][CAL_TRI];    /*   per group: sum over its classes of sum(q q^T), upper triangle
                                             (row i holds columns i..D-1); exact integers */
    double  share;                    /* weight of the person's statistics (0.8 NinaPro, 0.9 FORS-EMG) */
    int8_t  group_of[CAL_LMAX];       /* label -> group (0..5, Rest group 6) */
    int     rest_label;               /* label of Rest (golden REST), or CAL_NONE */
    int     rest_group;
    int     t_rest_rule;              /* 0: gate off (T_REST 0), 1: the team's rule (calibrate_t_rest) */
    int     n_electrodes;             /* C of calibrate_t_rest (all chips) */
    int     window_samples;           /* B x N = 150 */
    /* D22, the product calibration; n_groups = 0: method C with every class only (Phase 5d) */
    int     n_groups;                 /* movement groups the user gets (3) */
    uint32_t fixed_groups;            /* bit g: group g always kept (G1 grip and G2 opening: 0x3) */
    int     cmd_start, cmd_switch;    /* 0x7E4: decisions a new command must last (4 = 0.2 s, 8 = 0.4 s) */
    int     spd_step;                 /* 0x7E4: speed ramp step (43: full speed after 0.3 s) */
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
    /* D22 (pack.n_groups > 0) */
    int      cmd_on;                  /* write 0x7E4 */
    uint32_t cmd;                     /* the 0x7E4 word: step << 13 | speed shift << 8 | switch << 4 | start */
    uint32_t groups;                  /* bit g: group g kept */
    int      wshift;                  /* the weight shift picked: 0 none, 1 midrange, 2 mean, 3 Rest row */
    int      agree;                   /*   its calibration windows where the chip's row = the float model's */
    uint32_t t_full;                  /* T_REST by the rule, before x 1.5 */
    uint32_t r2;                      /* 2 x the median strength of the calibration gesture windows */
    int      spd_sh;                  /* speed shift: full speed from strength >= 255 << spd_sh */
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
    int32_t   Qi[CAL_TRI];               /* the person's sum(q q^T), upper triangle, integers */
    int       piv[CAL_DMAX];
    int       cls[CAL_KMAX];             /* row -> label of the model being made */
    double    bf[CAL_KMAX];              /* its float biases */
    double    w0[CAL_DMAX];              /* D22: the weight shift of one option */
    int8_t    Wo[CAL_NOPT][CAL_KMAX][CAL_DMAX];  /* D22: the rows quantized with each weight shift */
    int64_t   bo[CAL_NOPT][CAL_KMAX];
    int       eo[CAL_NOPT][CAL_KMAX];
    int       ok[CAL_NOPT];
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

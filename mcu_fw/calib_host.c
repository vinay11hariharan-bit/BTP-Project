/*
 * calib_host.c - a flat-array entry point to calib.c for the host tests (mcu_fw/test_calib.py, through
 * ctypes) and for the FPGA's ARM core (fpga_v3/host/run_v3.py --calibrate). Not part of the MCU firmware:
 * on the MCU the session code calls cal_begin / cal_add_window / cal_finish / cal_board_writes itself.
 */
#include "calib.h"

#include <stdlib.h>
#include <string.h>

static cal_pack  pack;
static cal_state state;
static cal_model model;

size_t cal_sizeof_state(void) { return sizeof(cal_state); }
size_t cal_sizeof_pack(void)  { return sizeof(cal_pack); }

static int run(int D, int L, const int8_t *k, const double *Gn, const double *Gs, double share,
               const int8_t *group_of, int rest_label, int rest_group, int rule, int n_electrodes, int window_samples,
               int nw, const int *labels, const uint32_t *strength, const uint32_t *F,
               const int *split, int nb, int confirm_m, int max,
               uint16_t *addr, uint32_t *value, int *count, int32_t *mu_out, long long *info, int n_info,
               unsigned long long *flops)
{
    memcpy(pack.k, k, D);
    memcpy(pack.Gn, Gn, sizeof(double) * L);
    for (int c = 0; c < L; c++) memcpy(pack.Gs[c], Gs + (size_t)c * D, sizeof(double) * D);
    memcpy(pack.group_of, group_of, L);
    pack.D = D; pack.n_labels = L; pack.share = share;
    pack.rest_label = rest_label; pack.rest_group = rest_group; pack.t_rest_rule = rule;
    pack.n_electrodes = n_electrodes; pack.window_samples = window_samples;

    size_t cap = (size_t)nw * cal_window_bytes(D);
    uint8_t *store = malloc(cap ? cap : 1);
    if (!store) return CAL_E_ARGS;
    cal_begin(&state, &pack, store, cap);
    int err = 0;
    for (int w = 0; w < nw && !err; w++) err = cal_add_window(&state, labels[w], strength[w], F + (size_t)w * D);
    if (!err) err = cal_finish(&state, &model);
    info[0] = err;
    if (!err) {
        info[1] = model.K; info[2] = model.t_rest; info[3] = model.n_windows; info[4] = model.n_rest;
        if (n_info >= 12) {
            info[5] = model.cmd_on; info[6] = model.cmd; info[7] = model.groups; info[8] = model.wshift;
            info[9] = model.agree; info[10] = model.t_full; info[11] = model.r2;
        }
        memcpy(mu_out, model.mu, sizeof(int32_t) * D);
        for (int j = 0; j < nb; j++)
            count[j] = cal_board_writes(&model, split, nb, j, confirm_m, addr + (size_t)j * max,
                                        value + (size_t)j * max, max);
    }
    flops[0] = state.flops;
    flops[1] = (unsigned long long)state.n * cal_window_bytes(D);
    if (n_info >= 12) flops[2] = state.imacs;
    free(store);
    return err;
}

/* Phase 5d (method C with every class, no hand command; the FPGA bench's fpga_v3/host/calib_fw.py).
   GQ: the general sum(q q^T) over all classes, D x D row-major.
   windows: nw rows; labels[w] (-1 = not used), strength[w], F[w * D + f].
   out: for each board j < nb, up to max writes at addr[j * max ..], value[j * max ..], count[j];
   mu_out[D]; info[0] = error, [1] = K, [2] = T_REST, [3] = windows used, [4] = Rest windows;
   flops[0] = double operations, flops[1] = store bytes. Returns the error code. */
int cal_run_flat(int D, int L, const int8_t *k, const double *Gn, const double *Gs, const double *GQ,
                 double share, const int8_t *group_of, int rest_label, int rest_group, int rule,
                 int n_electrodes, int window_samples,
                 int nw, const int *labels, const uint32_t *strength, const uint32_t *F,
                 const int *split, int nb, int confirm_m, int max,
                 uint16_t *addr, uint32_t *value, int *count, int32_t *mu_out, long long *info,
                 unsigned long long *flops)
{
    if (D > CAL_DMAX || L > CAL_LMAX) return CAL_E_ARGS;
    memset(&pack, 0, sizeof pack);
    double *t = pack.GQ[0];                                        /* every class in one triangle (exact) */
    for (int i = 0; i < D; i++)
        for (int j = i; j < D; j++) *t++ = GQ[(size_t)i * D + j];
    return run(D, L, k, Gn, Gs, share, group_of, rest_label, rest_group, rule, n_electrodes, window_samples,
               nw, labels, strength, F, split, nb, confirm_m, max, addr, value, count, mu_out, info, 5, flops);
}

/* D22, the product calibration: as cal_run_flat, but GQt holds CAL_GMAX upper triangles of D (D + 1) / 2
   (the general sum(q q^T) of each group's classes, row i holding columns i..D-1), and
   prod = {n_groups, fixed_groups, cmd_start, cmd_switch, spd_step} (n_groups 0: Phase 5d).
   info[0..4] as cal_run_flat, [5] = 0x7E4 written, [6] = its value, [7] = groups kept (bit per group),
   [8] = weight shift picked, [9] = its agreeing windows, [10] = T_REST before x 1.5, [11] = 2 x median
   gesture strength (info must hold 12); flops[2] = integer multiply-adds (flops must hold 3). */
int cal_run_flat2(int D, int L, const int8_t *k, const double *Gn, const double *Gs, const double *GQt,
                  double share, const int8_t *group_of, int rest_label, int rest_group, int rule,
                  int n_electrodes, int window_samples, const int *prod,
                  int nw, const int *labels, const uint32_t *strength, const uint32_t *F,
                  const int *split, int nb, int confirm_m, int max,
                  uint16_t *addr, uint32_t *value, int *count, int32_t *mu_out, long long *info,
                  unsigned long long *flops)
{
    if (D > CAL_DMAX || L > CAL_LMAX) return CAL_E_ARGS;
    memset(&pack, 0, sizeof pack);
    size_t tri = (size_t)D * (D + 1) / 2;
    for (int g = 0; g < CAL_GMAX; g++) memcpy(pack.GQ[g], GQt + g * tri, sizeof(double) * tri);
    pack.n_groups = prod[0]; pack.fixed_groups = (uint32_t)prod[1];
    pack.cmd_start = prod[2]; pack.cmd_switch = prod[3]; pack.spd_step = prod[4];
    return run(D, L, k, Gn, Gs, share, group_of, rest_label, rest_group, rule, n_electrodes, window_samples,
               nw, labels, strength, F, split, nb, confirm_m, max, addr, value, count, mu_out, info, 12, flops);
}

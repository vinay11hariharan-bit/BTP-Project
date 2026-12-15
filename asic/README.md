# ASIC flow for the v3 chip (Phase 6)

Logic synthesis of one chip (`RTL_v3/emg_top.v`, 8 electrodes, 1 MHz) with Cadence Genus in TSMC 65 nm GP,
then (later) place and route with Innovus. The scripts are ours; the TSMC and ARM library files stay on the lab
server and never go into git (they are under NDA), and neither do the netlists and reports made from them.
The numbers we need go into `RTL_v3/RESULTS.md`.

## Files

| File | What it is | Edit it? |
|---|---|---|
| `syn/find_libs.sh` | lists the TSMC 65 nm library files on the server | no |
| `syn/config.tcl` | library paths, RTL file list, options (clock gating on/off) | **yes: the library paths** |
| `syn/emg_top.sdc` | timing constraints: the 1 MHz clock, asynchronous inputs, input and output delays | no |
| `syn/genus_syn.tcl` | the synthesis run: read libraries and RTL, constrain, synthesise, write reports and the netlist | no |

## What the constraints say (`emg_top.sdc`)

| Pins | Constraint | Why |
|---|---|---|
| `clk_sys` | clock, period 1,000 ns (1 MHz) | the chip's only clock |
| `arst_n`, `adc_drdy_n`, `mcu_cs_n`, `mcu_sclk`, `mcu_mosi` | false path | asynchronous on purpose; each goes through a 2-flip-flop synchroniser in the RTL |
| `prs_up_i`, `prs_dn_i`, `id_i` | false path | fixed by the wiring, never change while running |
| `run_i`, `all_rdy_i`, `up_dat_i`, `up_vld_i`, `adc_miso` | input delay 30 % of the period | the neighbour chip is on the same clock; `adc_miso` is sampled at a known point of the chip's own SCLK |
| all outputs | output delay 30 % of the period, load 0.01 pF | the next chip, the MCU or the ADS1299 |

## Memories

Every memory in the RTL is an `emg_tp_ram` (one write port, one read port, 1-cycle read). In this first run
Genus builds them from flip-flops: about 11,500 bits, about 80 % of the chip's flip-flops.

| Memory | Size |
|---|---|
| weights `u_w_mem` | 520 x 8 = 4,160 bits |
| feature banks (4) | 4 x 8 x 64 = 2,048 bits |
| filter state | 8 x 254 = 2,032 bits |
| normalisation `u_norm_mem` | 40 x 30 = 1,200 bits |
| raw sums `u_xr` | 40 x 24 = 960 bits |
| bias, features `u_xq` and `u_xq_mac`, history | 416 + 320 + 320 + 80 bits |

A second run can replace the largest (the weights) with an SRAM macro from the ARM memory compiler.

## Trial synthesis (Yosys, 15 Dec 2026)

The RTL synthesises with no errors and no latches: about 14,500 flip-flops and 51,000 generic gates
(Yosys `synth`, no technology library). This only checks the RTL; area and power come from Genus.

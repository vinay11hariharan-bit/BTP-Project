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
| `syn/emg_clk_gate_sky130.v` | the clock gate in front of each memory as the sky130 clock-gating cell; `config.tcl` reads it in place of `RTL_v3/emg_clk_gate.v` (DESIGN.md D20) | no |
| `syn/genus_power.tcl` | power reports from an existing netlist; with `SAIF=...` the switching activity of a simulation on real EMG (`power/`) | no |
| `pnr/innovus_pnr.tcl`, `pnr/mmmc.tcl` | place and route with Innovus: floorplan, power grid, well taps, placement, clock tree, routing, fillers, DRC/connectivity/antenna checks, timing, area, power | no |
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

Every memory in the RTL is an `emg_tp_ram` (one write port, one read port, 1-cycle read), with one clock gate
in front of its storage that opens only when it is written (`emg_clk_gate`, from the runs `*_memcg` on). Genus
builds them from flip-flops: about 11,500 bits, about 80 % of the chip's flip-flops.

| Memory | Size |
|---|---|
| weights `u_w_mem` | 520 x 8 = 4,160 bits |
| feature banks (4) | 4 x 8 x 64 = 2,048 bits |
| filter state | 8 x 254 = 2,032 bits |
| normalisation `u_norm_mem` | 40 x 30 = 1,200 bits |
| raw sums `u_xr` | 40 x 24 = 960 bits |
| bias, features `u_xq` and `u_xq_mac`, history | 416 + 320 + 320 + 80 bits |

A second run can replace the largest (the weights) with an SRAM macro from the ARM memory compiler.

## Libraries

| `LIBRARY` in `config.tcl` | Process | Where the files are |
|---|---|---|
| `sky130` | SkyWater 130 nm, real, open source (Apache 2.0) | not on the lab server: unpack `sky130_fd_sc_hd_btp.tar.gz` (typical and slow corners, LEF, cell models; from open_pdks release bdc9412) into `~/btp_semg/libs` |
| `gpdk045` | Cadence generic 45 nm, a teaching kit, not a real process | inside the Innovus install |
| `tsmc65` | TSMC 65 nm GP | `/vlsi/pdk/tsmc_gp_65*`, readable only by the `tsmc65` group |

## Trial synthesis (Yosys, 15 Dec 2026)

The RTL synthesises with no errors and no latches: about 14,500 flip-flops and 51,000 generic gates
(Yosys `synth`, no technology library). This only checks the RTL; area and power come from Genus.

With the SkyWater 130 nm typical library (Yosys `synth`, `dfflibmap`, `abc`): **604,345 um2 of cells, 43,974
cells**; the 11,805 enable flip-flops that hold the memories are 354,000 um2 (59 %). A reference for the Genus run.

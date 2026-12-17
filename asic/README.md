# ASIC flow for the v3 chip (Phase 6)

Logic synthesis (Cadence Genus), place and route (Innovus) and equivalence check (Conformal) of one chip
(`RTL_v3/emg_top.v`, 8 electrodes, 1 MHz) in SkyWater 130 nm (the paper's numbers) and TSMC 65 nm GP. The scripts are ours; the TSMC and ARM library files stay on the lab
server and never go into git (they are under NDA), and neither do the netlists and reports made from them.
The numbers we need go into `RTL_v3/RESULTS.md`.

## Files

| File | What it is | Edit it? |
|---|---|---|
| `syn/find_libs.sh` | lists the TSMC 65 nm library files on the server | no |
| `syn/check_tsmc65.sh`, `tsmc65_paths.tcl` | checks the TSMC files and cell names the scripts use; where the TSMC kit is | no |
| `syn/emg_clk_gate_tsmc65.v`, `lec/lec_rtl_vs_pnr_tsmc65.do` | the TSMC clock-gating cell in front of each memory; the equivalence check for the TSMC layout | no |
| `syn/config.tcl` | library paths, RTL file list, options (clock gating on/off, `CLOCK_MHZ` 1 or 10) | **yes: the library paths** |
| `syn/emg_top.sdc` | timing constraints: the 1 MHz clock, asynchronous inputs, input and output delays (`config.tcl` writes a copy with the period of `CLOCK_MHZ` to `reports/$RUN/`, and the runs read that copy) | no |
| `power/scale_saif.py` | makes the activity file of the 10 MHz run: the same switching, 10 times faster | no |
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

## The 10 MHz worst case (Sir's request: 10x the clock for worst-case area and power)

The same chip, clocked at 10 MHz instead of 1 MHz, with the same real EMG played 10 times faster (20 kSPS
instead of 2 kSPS, one decision every 5 ms instead of 50 ms). This is exactly what the FPGA bench does at its
default 10 MHz. It bounds the chip from above:

- area: the synthesis meets a 100 ns clock instead of 1,000 ns; our longest path is about 57 ns, so the area
  should change little (a few faster cells);
- power: every net switches 10 times as often, so the dynamic power is about 10 times higher;
- energy per decision: the same (10x the power, 1/10 of the time per decision).

The real system needs only 1 MHz (the ADS1299 gives 2 kSPS); 10 MHz is a margin and a worst case, not a mode
of use. Commands (from `asic/syn`, then `asic/pnr`):

    CLOCK_MHZ=10 genus -files genus_syn.tcl -log logs/genus_10MHz
    CLOCK_MHZ=10 SAIF=../power/emg_top_fors_s1_2s_memcg_10MHz.saif genus -files genus_power.tcl -log logs/genus_power_10MHz
    CLOCK_MHZ=10 innovus -nowin -files innovus_pnr.tcl -log logs/innovus_10MHz

Outputs go to `reports/sky130_typ_10MHz_cg1_memcg` and `out/sky130_typ_10MHz_cg1_memcg`; the 1 MHz run
(no `CLOCK_MHZ`) is unchanged. `power/emg_top_fors_s1_2s_memcg_10MHz.saif` was made with
`python3 power/scale_saif.py power/emg_top_fors_s1_2s_memcg.saif power/emg_top_fors_s1_2s_memcg_10MHz.saif 10`.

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
| `tsmc65` | TSMC 65 nm GP, `tcbn65gplus` (standard Vt), 6 metal layers | `/vlsi/pdk/tsmc_gp_65_stdio/tcbn65gplus_200a/TSMCHOME/digital` (found by `tsmc65_paths.tcl`), readable by the `tsmc65` and `tsmc_gp_65_stdio` groups |

## TSMC 65 nm GP run (from 17 Dec 2026)

Same scripts, `LIBRARY=tsmc65` in front of each command (or `set LIBRARY tsmc65` in `syn/config.tcl`).
What the scripts use: typical corner `tcbn65gplustc.lib` (1.0 V, 25 C) for synthesis, hold and power; slow corner
`tcbn65gpluswc.lib` (0.9 V, 125 C) for setup; `tcbn65gplus_6lmT2.lef` (site `core`, power `VDD`/`VSS`); capacitance
tables `cln65g+_1p06m+alrdl_typical_top2` and `_rcworst_top2`; power ring on M5/M6, stripes on M6; clock gate
`CKLNQD1` (`syn/emg_clk_gate_tsmc65.v`); clock tree `CKBD*`/`CKND*`; antenna diode `ANTENNA`; fillers and the
well-tap cell (if the kit has one) found in the LEF by name. Nothing made with this library leaves the server
(netlists, reports, layouts, LEC logs); only summary numbers go into `RTL_v3/RESULTS.md`.

    bash check_tsmc65.sh                                       (from asic/syn: checks the files and cell names)
    LIBRARY=tsmc65 genus -files genus_syn.tcl -log logs/genus_tsmc65
    LIBRARY=tsmc65 SAIF=../power/emg_top_fors_s1_2s_memcg.saif genus -files genus_power.tcl -log logs/genus_power_tsmc65
    LIBRARY=tsmc65 innovus -nowin -files innovus_pnr.tcl -log logs/innovus_tsmc65      (from asic/pnr)
    lec -xl -nogui -dofile lec_rtl_vs_pnr_tsmc65.do                                     (from asic/lec)

## Trial synthesis (Yosys, 15 Dec 2026)

The RTL synthesises with no errors and no latches: about 14,500 flip-flops and 51,000 generic gates
(Yosys `synth`, no technology library). This only checks the RTL; area and power come from Genus.

With the SkyWater 130 nm typical library (Yosys `synth`, `dfflibmap`, `abc`): **604,345 um2 of cells, 43,974
cells**; the 11,805 enable flip-flops that hold the memories are 354,000 um2 (59 %). A reference for the Genus run.

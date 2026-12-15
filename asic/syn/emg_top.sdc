# emg_top.sdc - timing constraints of one v3 chip (emg_top, 8 electrodes).
# Units: ns and pF (the units of the TSMC libraries).

# ---- The one clock: 1 MHz -----------------------------------------------------------------------
set PERIOD 1000.0
create_clock -name clk_sys -period $PERIOD [get_ports clk_sys]
# Before clock-tree synthesis the clock is ideal; leave some margin for the real tree.
set_clock_uncertainty 1.0 [get_clocks clk_sys]
set_clock_transition  0.2 [get_clocks clk_sys]

# ---- Inputs that are asynchronous on purpose ---------------------------------------------------
# arst_n: asynchronous assert, released through rst_sync (2 flip-flops).
# adc_drdy_n, mcu_cs_n, mcu_sclk, mcu_mosi: each goes through a 2-flip-flop synchroniser in the RTL.
set_false_path -from [get_ports {arst_n adc_drdy_n mcu_cs_n mcu_sclk mcu_mosi}]

# ---- Inputs that are fixed by the wiring (straps) ----------------------------------------------
set_false_path -from [get_ports {prs_up_i prs_dn_i id_i[*]}]

# ---- Synchronous inputs: the neighbour chip runs on the same clock; adc_miso is sampled at a
# known point of the chip's own SCLK. Allow 30 % of the period outside the chip.
set_input_delay -clock clk_sys [expr {0.3 * $PERIOD}] [get_ports {run_i all_rdy_i up_dat_i up_vld_i adc_miso}]

# ---- Outputs: 30 % of the period outside the chip -------------------------------------------------
set_output_delay -clock clk_sys [expr {0.3 * $PERIOD}] [all_outputs]

# ---- Electrical environment (no pads in this core-only run) -----------------------------------
set_input_transition 0.2 [all_inputs]
set_load 0.01 [all_outputs]

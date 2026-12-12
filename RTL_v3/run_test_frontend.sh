#!/bin/bash
# Regression for the v3 chip: the front end (Phase 3a: one 1 MHz clock, one ADS1299 per board,
# C = 1..8), the classifier's settings (Phase 3b: emg_cfg_regs) and the classifier inside the chip
# (Phase 3c: one chip, and 2 / 3 chips wired as a board chain). The back end's own tests are in
# run_test_backend.sh.
# Replaces the team's run_test.sh and run_test_step1-5.sh (24 channels, ADC daisy chain, 8 MHz ADC
# clock); those stay on the processor_flexibility branch.
# Run from RTL_v3/:   bash run_test_frontend.sh   (~35-60 min)
# Logs go to logs_frontend/; the summary is printed at the end and kept in logs_frontend/SUMMARY.
#   u_*   one block alone            t_*   whole chip, Python ADS1299 model (tb/test_emg_top.py)
#   c_*   whole chip, Verilog ADS1299 model that checks every datasheet timing rule (tb/test_emg_chain.py)
#   x_*   2 or 3 whole chips as a board chain, each with its own Verilog ADS1299 (tb/test_chip_chain.py)
#   m_*   mutation check: planted bugs (ADS1299 link, settings block, chip wiring) must be caught
# Runs named *_expectFAIL break a rule on purpose: the test must FAIL, and then the line says
# "FAILED, AS EXPECTED".
cd "$(dirname "$0")"
L=logs_frontend
mkdir -p $L
rm -f $L/SUMMARY
result() {   # log -> PASS / FAIL text
  local log=$1
  if grep -q "ALL CAUGHT" $log; then echo "ALL CAUGHT"; return; fi
  local runs=$(grep -c "TESTS=" $log)
  local bad=$(grep -o "FAIL=[0-9]*" $log | grep -vc "FAIL=0")
  if [ "$runs" -gt 0 ] && [ "$bad" -eq 0 ]; then echo "PASS ($runs runs)"; else echo "FAIL"; fi
}
run() {   # name, environment settings, command...
  local name=$1; shift; local envs=$1; shift
  printf "%-30s running...  " "$name"
  env $envs "$@" > $L/$name.log 2>&1
  local r=$(result $L/$name.log)
  case "$name" in
    *expectFAIL) if [ "$r" = "FAIL" ]; then r="FAILED, AS EXPECTED"; else r="PASSED, BUT MUST FAIL: see $L/$name.log"; fi ;;
    *) if [ "$r" = "FAIL" ]; then r="FAIL, see $L/$name.log"; fi ;;
  esac
  echo "$r"
  echo "$name | $r" >> $L/SUMMARY
}
# --- blocks alone
run u1_shift_norm            "X=1" python3 tb/test_shift_norm.py
run u2_filter_C8             "X=1" python3 tb/test_filter.py
run u3_cfg_regs              "X=1" python3 tb/test_cfg_regs.py
# --- whole chip, Python ADS1299 model: 3 tests each (chip, settings, link)
run t1_default_8_decisions   "EMG_VALID=8" python3 tb/test_emg_top.py
run t2_old_98x2_W1           "EMG_BANK_LEN=98 EMG_N_BANKS=2 EMG_WARMUP=1" python3 tb/test_emg_top.py
run t3_7x4_W3                "EMG_BANK_LEN=7 EMG_N_BANKS=4 EMG_WARMUP=3" python3 tb/test_emg_top.py
run t4_100x4_W3              "EMG_BANK_LEN=100 EMG_N_BANKS=4 EMG_WARMUP=3" python3 tb/test_emg_top.py
run t5_5x1_W0                "EMG_BANK_LEN=5 EMG_N_BANKS=1 EMG_WARMUP=0" python3 tb/test_emg_top.py
run t6_C5                    "EMG_CHANNELS=5" python3 tb/test_emg_top.py
run t7_filter                "EMG_FILTER=1" python3 tb/test_emg_top.py
run t8_filter_100x4          "EMG_FILTER=1 EMG_BANK_LEN=100 EMG_N_BANKS=4 EMG_WARMUP=3" python3 tb/test_emg_top.py
run t9_slow_ads_517us        "EMG_T_CONV_NS=517000" python3 tb/test_emg_top.py
# --- whole chip, Verilog ADS1299 model (datasheet rules checked)
run c01_ads8                 "X=1" python3 tb/test_emg_chain.py
run c02_ads8_old_98x2        "EMG_BANK_LEN=98 EMG_N_BANKS=2 EMG_WARMUP=1" python3 tb/test_emg_chain.py
run c03_ads6                 "X=1" python3 tb/test_emg_chain.py --pod-ch 6
run c04_ads4                 "X=1" python3 tb/test_emg_chain.py --pod-ch 4
run c05_ads6_C5              "X=1" python3 tb/test_emg_chain.py --pod-ch 6 --channels 5
run c06_ads4_C8_missing      "X=1" python3 tb/test_emg_chain.py --pod-ch 4 --channels 8
run c07_C1                   "X=1" python3 tb/test_emg_chain.py --channels 1
run c08_faults               "X=1" python3 tb/test_emg_chain.py --stuck 2 --quiet 5 --leadoff 7
run c09_lo_unused            "X=1" python3 tb/test_emg_chain.py --channels 6 --leadoff 7
run c10_lo_frames            "X=1" python3 tb/test_emg_chain.py --leadoff 3 --leadoff-frames 120-140
run c11_drop                 "X=1" python3 tb/test_emg_chain.py --drop-frame 130
run c12_nodrdy               "X=1" python3 tb/test_emg_chain.py --no-drdy
run c13_late                 "X=1" python3 tb/test_emg_chain.py --late-drdy
run c14_badc                 "X=1" python3 tb/test_emg_chain.py --bad-c
run c15_shift20              "X=1" python3 tb/test_emg_chain.py --shift 20
run c16_100x4_W3             "EMG_BANK_LEN=100 EMG_N_BANKS=4 EMG_WARMUP=3" python3 tb/test_emg_chain.py
run c17_low8_rule1           "X=1" python3 tb/test_emg_chain.py --frozen-low8 3 --dead-low8 --stuck 6
run c18_low8_rule0           "X=1" python3 tb/test_emg_chain.py --frozen-low8 3
run c19_filter               "X=1" python3 tb/test_emg_chain.py --filter
run c20_filter_faults        "X=1" python3 tb/test_emg_chain.py --stuck 2 --quiet 5 --leadoff 7 --filter
run c21_filter_drop          "X=1" python3 tb/test_emg_chain.py --filter --drop-frame 130
run c22_filter_100x4         "EMG_BANK_LEN=100 EMG_N_BANKS=4 EMG_WARMUP=3" python3 tb/test_emg_chain.py --filter
# --- D7 timing margin: conversion time of the ADS1299 (504.4 us nominal)
run c23_tconv517_clock_slow  "X=1" python3 tb/test_emg_chain.py --t-conv 517000
run c24_tconv555             "X=1" python3 tb/test_emg_chain.py --t-conv 555000
run c25_tconv565_expectFAIL  "X=1" python3 tb/test_emg_chain.py --t-conv 565000
run c26_td32                 "X=1" python3 tb/test_emg_chain.py --t-d 32
run c27_td1100_expectFAIL    "X=1" python3 tb/test_emg_chain.py --t-d 1100
# --- the board chain: 2 and 3 complete chips (decisions = processor_predict over all electrodes)
run x1_chain_2chips_8+4      "X=1" python3 tb/test_chip_chain.py 2 8+4
run x2_chain_3chips          "X=1" python3 tb/test_chip_chain.py 3 4+4+4,8+8+8
run x3_chain_3chips_8+2+2    "X=1" python3 tb/test_chip_chain.py 3 8+2+2
# --- planted bugs
run m_spi_adc                "X=1" python3 tb/mutation_check.py spi_adc
run m_cfg_regs               "X=1" python3 tb/mutation_check.py cfg_regs
run m_top                    "X=1" python3 tb/mutation_check.py top
run m_spi_slave              "X=1" python3 tb/mutation_check.py spi_slave
run m_top_chain              "X=1" python3 tb/mutation_check.py top_chain
run m_top_raw                "X=1" python3 tb/mutation_check.py top_raw
echo
cat $L/SUMMARY

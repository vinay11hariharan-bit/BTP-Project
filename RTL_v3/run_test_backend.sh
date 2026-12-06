#!/bin/bash
# Regression for the v3 back end (Phase 1-2): golden model, the three blocks, the whole back end on
# 1-3 boards, and the mutation checks. Run from RTL_v3/:   bash run_test_backend.sh   (~3-5 min)
# Logs go to logs_backend/; the summary is printed at the end and kept in logs_backend/SUMMARY.
cd "$(dirname "$0")"
L=logs_backend
mkdir -p $L
rm -f $L/SUMMARY
run() {   # name, command...
  local name=$1; shift
  printf "%-28s running...  " "$name"
  "$@" > $L/$name.log 2>&1
  local r
  if grep -q "ALL PASS\|ALL CAUGHT" $L/$name.log; then
    r=$(grep -o "ALL PASS\|ALL CAUGHT" $L/$name.log | tail -1)
  else
    local runs=$(grep -c "TESTS=" $L/$name.log)
    local bad=$(grep -o "FAIL=[0-9]*" $L/$name.log | grep -vc "FAIL=0")
    if [ "$runs" -gt 0 ] && [ "$bad" -eq 0 ]; then r="PASS ($runs runs)"; else r="FAIL, see $L/$name.log"; fi
  fi
  echo "$r"
  echo "$name | $r" >> $L/SUMMARY
}
run p1_backend_model     python3 tb/test_backend_model.py
run p2b_lda_mac          python3 tb/test_lda_mac.py
run p2c_chain_link       python3 tb/test_chain_link.py
run p2d_head_decide      python3 tb/test_head_decide.py
run p2d_backend_1to3     python3 tb/test_backend.py
run m_lda_mac            python3 tb/mutation_check.py lda_mac
run m_chain_link         python3 tb/mutation_check.py chain_link
run m_head_decide        python3 tb/mutation_check.py head_decide
echo
cat $L/SUMMARY
